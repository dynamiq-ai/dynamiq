// The stand-ins that `dynamiq site dev` runs next to a site, with nothing but Node's own modules:
//
// - On port 8080, the edge, which takes the place of Dynamiq's in front of the site. It signs the
//   Dynamiq-Identity header for the builder, keeps only the cookies a site may use, sets the browser
//   policy a live site gets, and takes and shows the files that visitors upload (see files.mjs).
// - On port 8081, the gateway for calls to connected services. It serves the signing keys and
//   answers calls from the files under samples/, after the checks Dynamiq makes: the tool is
//   declared, the visitor's identity is valid and there when a call uses the visitor's account, and
//   the limit per minute holds. The site keeps, reads and deletes uploaded files there.
//
// The edge also runs a schedule when `dynamiq site run-schedule --local` asks for it, with the key that
// only the folder of the site holds. It never does so by itself.
//
// The configuration comes from a file that the CLI writes and rewrites; it is read again for every
// request. The defaults of the settings below are those of the container; without Docker the CLI sets
// them all.
import { createHash, generateKeyPairSync, randomUUID, sign, verify } from "node:crypto";
import { readFileSync } from "node:fs";
import http from "node:http";
import { pipeline } from "node:stream";

import {
  deleteFile, described, fileIDsIn, findFile, findKeptFile, keepFile, openFile, showFile, takeUpload,
} from "./files.mjs";

const {
  EDGE_CONFIG: CONFIG_FILE = "/config/config.json",
  EDGE_SAMPLES: SAMPLES = "/project/samples",
  EDGE_SITE_HOST = "site",
  EDGE_SITE_PORT = "8080",
  EDGE_HOST,
  EDGE_PORT = "8080",
  EDGE_GATEWAY_HOST,
  EDGE_GATEWAY_PORT = "8081",
  EDGE_ENDS_WITH_CLI,
} = process.env;
const SITE = { host: EDGE_SITE_HOST, port: Number(EDGE_SITE_PORT) };
const TOKEN_TYPE = "site-identity+jwt";
const SCHEDULE_TOKEN_TYPE = "site-schedule+jwt";
const TOKEN_TTL = 60;
const RUN_LIMIT_MS = 5 * 60_000;
const UPLOAD_LIMIT_MS = 60 * 60_000;
const RESTART_LIMIT_MS = 30_000;
const RESTART_INTERVAL_MS = 250;
// What a connection to a site that isn't running fails with: the first without Docker, the others with it.
const NOT_RUNNING = new Set(["ECONNREFUSED", "EHOSTUNREACH", "ENOTFOUND", "EAI_AGAIN"]);
const MAX_FILES_IN_CALL = 10;
const MAX_KEY_LENGTH = 255;

// Where the link of a refused call leads, in place of the dashboard.
const DASHBOARD_PATH = "/_dynamiq/dashboard";

const SITE_POLICY = [
  "default-src 'self'",
  "script-src 'self' 'unsafe-inline'",
  "style-src 'self' 'unsafe-inline'",
  "img-src 'self' data: blob:",
  "media-src 'self' data: blob:",
  "font-src 'self' data:",
  "worker-src 'self' blob:",
  "object-src 'none'",
  "base-uri 'self'",
  "form-action 'self'",
  "frame-ancestors 'none'",
].join("; ");

// A file may run nothing, and only the site's own pages can show it in a frame. A browser that opens
// a picture, a video or a sound on its own builds a page around it, which loads the file again and
// has styles.
const FILE_POLICY = [
  "default-src 'none'",
  "img-src 'self'",
  "media-src 'self'",
  "style-src 'unsafe-inline'",
  "base-uri 'none'",
  "form-action 'none'",
  "frame-ancestors 'self'",
].join("; ");

const FORWARDING = new Set([
  "cf-connecting-ip", "client-ip", "fastly-client-ip", "forwarded", "true-client-ip", "via",
  "x-client-ip", "x-cluster-client-ip", "x-forwarded", "x-real-ip", "x-remote-addr", "x-remote-ip",
]);
const FORWARDING_PREFIXES = ["x-forwarded-", "x-envoy-", "x-amzn-", "x-original-"];
const REFUSED_RESPONSE = new Set([
  "alt-svc", "clear-site-data", "content-security-policy-report-only", "nel", "public-key-pins",
  "public-key-pins-report-only", "report-to", "reporting-endpoints", "service-worker-allowed",
]);
const OWN_COOKIES = new Set(["__host-dynamiq-site", "__host-dynamiq-site-sign-in"]);

const { privateKey, publicKey } = generateKeyPairSync("ml-dsa-65");
const { kty, alg, pub } = publicKey.export({ format: "jwk" });
const kid = createHash("sha256").update(JSON.stringify({ alg, kty, pub })).digest("base64url");
const keySet = { keys: [{ kty, alg, pub, kid, use: "sig" }] };

function config() {
  return JSON.parse(readFileSync(CONFIG_FILE, "utf8"));
}

function b64(value) {
  return Buffer.from(JSON.stringify(value)).toString("base64url");
}

function signIdentity(cfg) {
  return signToken(cfg, TOKEN_TYPE, {
    sub: cfg.visitor.user_id,
    email: cfg.visitor.email,
    name: cfg.visitor.name,
    org_id: cfg.visitor.org_id,
  });
}

function signToken(cfg, typ, claims) {
  const now = Math.floor(Date.now() / 1000);
  const body = `${b64({ alg, kid, typ })}.${b64({
    iss: "dynamiq",
    aud: [cfg.audience],
    iat: now,
    exp: now + TOKEN_TTL,
    ...claims,
  })}`;
  const signature = sign(null, Buffer.from(body), privateKey);
  return `${body}.${signature.toString("base64url")}`;
}

// verifyIdentity returns the visitor's user ID for a valid token of this site, or the code of the
// refusal.
function verifyIdentity(token, cfg) {
  const [header, payload, signature, ...more] = token.split(".");
  try {
    const h = JSON.parse(Buffer.from(header, "base64url"));
    const p = JSON.parse(Buffer.from(payload, "base64url"));
    const valid =
      !more.length && h.alg === alg && h.typ === TOKEN_TYPE && h.kid === kid &&
      verify(null, Buffer.from(`${header}.${payload}`), publicKey, Buffer.from(signature, "base64url")) &&
      p.iss === "dynamiq" && [].concat(p.aud).includes(cfg.audience) && p.sub;
    if (!valid) return { code: "identity_invalid" };
    return p.exp + 5 < Date.now() / 1000 ? { code: "identity_expired" } : { userId: p.sub };
  } catch {
    return { code: "identity_invalid" };
  }
}

function siteRequestHeaders(req, cfg) {
  const headers = {};
  for (const [name, value] of Object.entries(req.headers)) {
    const normalized = name.toLowerCase().replaceAll("_", "-");
    if (normalized.startsWith("dynamiq-") || FORWARDING.has(normalized) ||
      FORWARDING_PREFIXES.some((prefix) => normalized.startsWith(prefix)) || normalized === "cookie") {
      continue;
    }
    headers[name] = value;
  }
  const cookies = (req.headers.cookie ?? "")
    .split(";")
    .map((c) => c.trim())
    .filter((c) => isSiteCookie(c.split("=")[0]));
  if (cookies.length) headers.cookie = cookies.join("; ");
  // What passes requests on to the edge may name itself here instead of the address in the browser.
  const host = cfg.host ?? req.headers.host ?? "";
  headers.host = host;
  headers["x-forwarded-for"] = req.socket.remoteAddress ?? "";
  headers["x-forwarded-host"] = host;
  headers["x-forwarded-proto"] = protocol(cfg);
  headers["dynamiq-identity"] = signIdentity(cfg);
  return headers;
}

// protocol is the one the browser uses, which is HTTPS when something in front of the edge ends it.
function protocol(cfg) {
  return new URL(cfg.site_url).protocol.slice(0, -1);
}

function isSiteCookie(name) {
  name = name.trim();
  return name.startsWith("__Host-") && !OWN_COOKIES.has(name.toLowerCase());
}

function siteResponseHeaders(raw) {
  const headers = {};
  const dropped = [];
  for (const [name, value] of Object.entries(raw)) {
    const lower = name.toLowerCase();
    if (lower.startsWith("x-envoy-") || REFUSED_RESPONSE.has(lower)) continue;
    if (lower === "dynamiq-dropped-cookies" || lower === "dynamiq-file") continue;
    if (lower === "set-cookie") {
      const kept = [];
      for (const line of [].concat(value)) {
        const [first, ...attributes] = line.split(";");
        const name = first.split("=")[0].trim();
        if (!first.includes("=") || !isSiteCookie(name)) {
          if (name) dropped.push(name);
          continue;
        }
        kept.push([first, ...attributes.filter((a) => a.split("=")[0].trim().toLowerCase() !== "domain")].join(";"));
      }
      if (kept.length) headers["set-cookie"] = kept;
      continue;
    }
    headers[name] = value;
  }
  if (dropped.length) {
    headers["dynamiq-dropped-cookies"] = dropped.join(", ");
    console.log(`edge: dropped cookies ${dropped.join(", ")}: a site may set only cookies named __Host-...`);
  }
  const noReferrer = /(^|,)\s*no-referrer\s*(,|$)/i.test([].concat(raw["referrer-policy"] ?? []).join(","));
  // Browsers otherwise guess how long an answer stays good, and show an old version of the site.
  if (!raw["cache-control"] && !raw.expires) headers["cache-control"] = "no-cache";
  return { ...headers, ...browserPolicy(SITE_POLICY, noReferrer ? "no-referrer" : "same-origin") };
}

// browserPolicy leaves out Strict-Transport-Security: on localhost it would hold every other local
// server to HTTPS too.
function browserPolicy(contentPolicy, referrerPolicy) {
  return {
    "content-security-policy": contentPolicy,
    "cross-origin-opener-policy": "same-origin",
    "cross-origin-resource-policy": "same-origin",
    "origin-agent-cluster": "?1",
    "referrer-policy": referrerPolicy,
    "x-content-type-options": "nosniff",
  };
}

function edgePage(res, status, text, headers = {}) {
  res.writeHead(status, {
    "content-type": "text/plain; charset=utf-8",
    "cache-control": "no-store",
    "content-security-policy": "default-src 'none'",
    ...headers,
  });
  res.end(text + "\n");
}

// runSchedule calls the site as live does when the schedule is due, and answers with how it went.
function runSchedule(res, name, cfg) {
  const done = (error) => {
    if (res.writableEnded) return;
    console.log(`edge: schedule ${name} ${error ? `failed: ${error}` : "succeeded"}`);
    res.writeHead(200, { "content-type": "application/json" });
    res.end(JSON.stringify({ status: error ? "failed" : "succeeded", error: error ?? null }));
  };
  if (!cfg.schedules.includes(name)) {
    done(`dynamiq.site.yaml has no schedule named "${name}".`);
    return;
  }
  const path = `/_dynamiq/schedules/${name}`;
  const host = new URL(cfg.site_url).host;
  const token = signToken(cfg, SCHEDULE_TOKEN_TYPE, {
    jti: randomUUID(),
    schedule: name,
    scheduled_for: new Date().toISOString(),
  });
  const request = http.request({
    ...SITE,
    method: "POST",
    path,
    agent: false,
    signal: AbortSignal.timeout(RUN_LIMIT_MS),
    headers: {
      host,
      "user-agent": "Dynamiq",
      "content-length": "0",
      "x-forwarded-host": host,
      "x-forwarded-proto": protocol(cfg),
      "dynamiq-schedule": token,
    },
  }, (r) => {
    r.destroy();
    if (r.statusCode >= 200 && r.statusCode < 300) done();
    else if (r.statusCode === 404) done(`The site answered with the status 404. It needs a handler for POST ${path}.`);
    else done(`The site answered with the status ${r.statusCode}. Its log may say why.`);
  });
  request.on("error", (err) => done(err.name === "TimeoutError" || err.code === "ABORT_ERR"
    ? "The site did not answer within 5 minutes, so the run was given up."
    : "The site did not answer. It may have stopped or restarted during the run, and its log may say why."));
  request.end();
}

// answering ends a request whose handling fails with what `fail` answers, so that the server goes on.
function answering(handle, server = "edge", fail = (res) => edgePage(res, 502, "The request could not be passed on.")) {
  return (req, res) => {
    try {
      handle(req, res);
    } catch (err) {
      console.log(`${server}: ${req.method} ${req.url} failed: ${err.message}`);
      if (!res.headersSent) fail(res);
      else res.destroy();
    }
  };
}

const edge = http.createServer(answering((req, res) => {
  const cfg = config();
  const schedule = /^\/_dynamiq\/schedules\/([^/?]+)$/.exec(req.url)?.[1];
  if (schedule && req.method === "POST" && req.headers["dynamiq-run-key"] === cfg.run_key) {
    runSchedule(res, schedule, cfg);
    return;
  }
  if (req.url === "/_dynamiq/health") {
    const check = http.get({ ...SITE, path: cfg.health, timeout: 5000 }, (r) => {
      r.resume();
      edgePage(res, r.statusCode >= 200 && r.statusCode < 300 ? 200 : 503, String(r.statusCode));
    });
    check.on("error", () => edgePage(res, 503, "not answering"));
    check.on("timeout", () => check.destroy());
    return;
  }
  if (req.url === DASHBOARD_PATH) {
    edgePage(res, 200, "On the live site, this link opens the page of the dashboard where a person can fix it.");
    return;
  }
  if (req.url.split("?")[0] === "/_dynamiq/files" && req.method === "POST") {
    takeUpload(req, res, cfg);
    return;
  }
  if (req.url.startsWith("/_dynamiq/")) {
    edgePage(res, 404, "Paths under /_dynamiq/ are answered by Dynamiq, never by the site.");
    return;
  }
  passToSite(req, res, cfg, mayWait(req) ? Date.now() + RESTART_LIMIT_MS : 0);
}));
edge.requestTimeout = UPLOAD_LIMIT_MS;

// mayWait reports whether the request waits while the site restarts, as it does when its code
// changes. A page opens again by itself, but nothing repeats what an open page asks for, and one
// whose scripts failed stays blank. What no browser sent gets its answer at once: only browsers
// send Sec-Fetch-Site, while the fetch of Node.js sends Sec-Fetch-Mode too.
function mayWait(req) {
  const asksForPart = "sec-fetch-site" in req.headers && req.headers["sec-fetch-mode"] !== "navigate";
  const hasBody = "transfer-encoding" in req.headers || Number(req.headers["content-length"] ?? 0) > 0;
  return req.method === "GET" && !hasBody && asksForPart;
}

// passToSite passes the request on and the answer back. Until waitsUntil, it tries again while the site isn't running.
function passToSite(req, res, cfg, waitsUntil) {
  const passOn = (r) => {
    const file = r.headers["dynamiq-file"];
    if (file && r.statusCode === 200 && ["GET", "HEAD"].includes(req.method)) {
      r.destroy();
      showFile(req, res, cfg, file, browserPolicy(FILE_POLICY, "same-origin"));
      return;
    }
    if (file) {
      console.log(`edge: ignored Dynamiq-File in the answer to ${req.method} ${req.url} with the status ` +
        `${r.statusCode}: it works only with 200, for a GET`);
    }
    res.writeHead(r.statusCode, r.statusMessage, siteResponseHeaders(r.headers));
    // Either side going away ends the other, as it does live: a stream the visitor closed stops at
    // the site, and an answer the site broke off reaches the browser broken off.
    pipeline(r, res, () => upstream.destroy());
  };
  const options = { ...SITE, method: req.method, path: req.url, headers: siteRequestHeaders(req, cfg) };
  const upstream = http.request(options, (r) => answering(() => passOn(r))(req, res));
  const leave = () => {
    if (!res.writableFinished) upstream.destroy();
  };
  upstream.on("error", (err) => {
    if (res.headersSent) {
      res.destroy();
      return;
    }
    if (NOT_RUNNING.has(err.code) && Date.now() < waitsUntil) {
      res.off("close", leave);
      setTimeout(() => {
        if (!res.destroyed) answering(() => passToSite(req, res, config(), waitsUntil))(req, res);
      }, RESTART_INTERVAL_MS);
      return;
    }
    if (req.method !== "GET") {
      edgePage(res, 502, "The site is not answering. Its output above says why.");
      return;
    }
    // A site restarts when its code changes. An open page that loads right then would stay with this answer.
    const text = "The site is not answering. This page tries again by itself. If it goes on, the site's output says why.";
    edgePage(res, 502, text, { refresh: "1" });
  });
  res.on("close", leave);
  // A request that waits has no body, and could not be read again for the next try.
  if (waitsUntil) upstream.end();
  else pipeline(req, upstream, () => {});
}

function writeHead(socket, status, message, headers) {
  let head = `HTTP/1.1 ${status} ${message}\r\n`;
  for (const [name, value] of Object.entries(headers)) {
    for (const v of [].concat(value)) head += `${name}: ${v}\r\n`;
  }
  socket.write(head + "\r\n");
}

// A WebSocket handshake passes the same rules as any other request, both ways.
edge.on("upgrade", (req, socket, head) => {
  try {
    upgrade(req, socket, head);
  } catch (err) {
    console.log(`edge: ${req.url} failed: ${err.message}`);
    socket.destroy();
  }
});

function upgrade(req, socket, head) {
  const headers = siteRequestHeaders(req, config());
  headers.connection = "Upgrade";
  headers.upgrade = req.headers.upgrade;
  const upstream = http.request({ ...SITE, method: req.method, path: req.url, headers });
  // The browser's socket is read while the site decides, or its going away would go unnoticed and
  // leave the site's connection open. What it sends meanwhile is passed on after the upgrade.
  const early = [head];
  const keep = (chunk) => early.push(chunk);
  const leave = () => upstream.destroy();
  socket.on("data", keep);
  socket.on("end", leave);
  socket.on("close", leave);
  upstream.on("upgrade", (r, siteSocket, siteHead) => {
    socket.off("data", keep);
    socket.off("end", leave);
    socket.off("close", leave);
    if (socket.destroyed) {
      siteSocket.destroy();
      return;
    }
    writeHead(socket, 101, r.statusMessage || "Switching Protocols", siteResponseHeaders(r.headers));
    if (siteHead.length) socket.write(siteHead);
    for (const chunk of early) if (chunk.length) siteSocket.write(chunk);
    siteSocket.pipe(socket);
    socket.pipe(siteSocket);
    siteSocket.on("error", () => socket.destroy());
    socket.on("error", () => siteSocket.destroy());
    siteSocket.on("close", () => socket.destroy());
    socket.on("close", () => siteSocket.destroy());
  });
  upstream.on("response", (r) => {
    // The site refused the upgrade with an ordinary answer.
    const kept = siteResponseHeaders(r.headers);
    kept.connection = "close";
    delete kept["transfer-encoding"];
    writeHead(socket, r.statusCode, r.statusMessage, kept);
    pipeline(r, socket, () => socket.destroy());
  });
  upstream.on("error", () => socket.destroy());
  socket.on("error", () => upstream.destroy());
  upstream.end();
}

const STATUS = {
  limit_reached: 429,
  not_connected: 409,
  duplicate_call: 409,
  provider_error: 502,
  answer_too_large: 502,
  file_not_found: 404,
  file_scan_pending: 409,
};

const calls = new Map();
const idempotent = new Map();

// The codes that --fail gives before a call counts, as live finds them before it runs the call.
const BEFORE_ADMISSION = new Set([
  "not_declared", "not_confirmed", "not_connected", "not_agreed", "identity_required", "identity_expired", "identity_invalid",
  "file_blocked", "file_not_found", "file_scan_pending",
]);

// The codes that a person can do something about in the dashboard.
const FIXABLE = new Set(["not_confirmed", "not_connected", "not_agreed"]);

const FIRST_CALL = {
  running: "The first call with this idempotency key is still running.",
  succeeded: "The first call with this idempotency key succeeded.",
  failed: "The first call with this idempotency key failed. Use a new key to try again.",
  unknown: "Nobody can tell whether the first call with this idempotency key did what it should. Look it up at the service before you try again.",
};

// refuse answers as live does. status is set only for a call that ran, or for one that was made
// before with the same idempotency key.
function refuse(res, code, message, { url, status } = {}) {
  const headers = { "content-type": "application/json" };
  if (code === "limit_reached") headers["retry-after"] = "10";
  res.writeHead(STATUS[code] ?? 403, headers);
  res.end(JSON.stringify({ error: { code, message, url, status } }));
}

function answer(res, data) {
  res.writeHead(200, { "content-type": "application/json" });
  res.end(JSON.stringify({ data }));
}

function forcedMessage(name, code) {
  return `This call fails with "${code}" because dynamiq site dev was started with --fail ${name}=${code}.`;
}

function badRequest(res, code, message) {
  res.writeHead(400, { "content-type": "application/json" });
  res.end(JSON.stringify({ error: { code, message } }));
}

// fromSite reports whether the request has the token of the site, and answers it when it doesn't.
function fromSite(req, res, cfg) {
  if ((req.headers.authorization ?? "") === `Bearer ${cfg.site_token}`) return true;
  res.writeHead(401, { "content-type": "application/json" });
  res.end(JSON.stringify({
    error: { code: "unauthorized", message: "Send DYNAMIQ_SITE_TOKEN as a bearer token." },
  }));
  return false;
}

// visitorOf returns the visitor that the request is made for, without a userId when it is for none. It
// returns nothing after it refused an identity that isn't valid.
function visitorOf(req, res, cfg, name) {
  const identity = req.headers["dynamiq-identity"];
  if (!identity) return {};
  const visitor = verifyIdentity(identity, cfg);
  if (!visitor.code) return visitor;
  console.log(`gateway: ${name} refused: ${visitor.code}`);
  refuse(res, visitor.code, visitor.code === "identity_expired"
    ? "The visitor's identity is too old. Pass on the one of the request you are answering."
    : "The visitor's identity is not valid for this site.");
  return undefined;
}

function refuseFile(res, name, id) {
  console.log(`gateway: ${name} refused: file_not_found`);
  refuse(res, "file_not_found", `The site has no file "${id}", or has not kept it.`);
}

const FILE_ROUTES = {
  "POST /keep": (req, res, id, cfg) => {
    const name = `keeping the file ${id}`;
    const visitor = visitorOf(req, res, cfg, name);
    if (!visitor) return;
    if (!visitor.userId) {
      console.log(`gateway: ${name} refused: identity_required`);
      refuse(res, "identity_required", "Only the visitor who uploaded a file can have it kept. " +
        "Pass on the identity of the request you are answering.");
      return;
    }
    const file = findFile(cfg, id);
    if (file?.uploaded_by !== visitor.userId) {
      refuseFile(res, name, id);
      return;
    }
    keepFile(cfg, file);
    console.log(`gateway: the site keeps the file "${file.name}"`);
    answer(res, described(file));
  },
  "GET /content": (req, res, id, cfg) => {
    const file = findKeptFile(cfg, id);
    if (!file) {
      refuseFile(res, `reading the file ${id}`, id);
      return;
    }
    res.writeHead(200, { "content-type": file.mime_type, "content-length": file.size });
    pipeline(openFile(cfg, file), res, () => {});
  },
  "DELETE ": (req, res, id, cfg) => {
    deleteFile(cfg, id);
    console.log(`gateway: the site deleted the file ${id}`);
    res.writeHead(204).end();
  },
};

function refuseRepeated(res, name, first, hash) {
  // Live never answers a call twice: the second learns only what became of the first.
  console.log(`gateway: ${name} refused: duplicate_call`);
  const message = first.hash === hash
    ? FIRST_CALL[first.status]
    : "The idempotency key was used for a different call.";
  refuse(res, "duplicate_call", message, { status: first.status });
}

function call(req, res, body) {
  const cfg = config();
  if (!fromSite(req, res, cfg)) return;
  const key = req.headers["idempotency-key"];
  if (key?.length > MAX_KEY_LENGTH) {
    badRequest(res, "bad_request", `The idempotency key is longer than ${MAX_KEY_LENGTH} characters.`);
    return;
  }
  let payload;
  try {
    payload = JSON.parse(body);
  } catch {
    badRequest(res, "malformed_body", "The body is not JSON.");
    return;
  }
  const input = payload?.input ?? {};
  if (typeof input !== "object" || Array.isArray(input)) {
    badRequest(res, "malformed_body", "The input of a tool must be an object.");
    return;
  }
  const { connector_name: connector, tool } = payload ?? {};
  const name = `${connector}/${tool}`;
  const fileIDs = fileIDsIn(input);
  if (!fileIDs || fileIDs.length > MAX_FILES_IN_CALL) {
    const message = fileIDs
      ? `A call can take ${MAX_FILES_IN_CALL} files at most.`
      : 'A file in the input must be an object with only the key "$file", whose value is the ID of the file.';
    console.log(`gateway: ${name} refused: ${message}`);
    badRequest(res, "bad_request", message);
    return;
  }
  const visitor = visitorOf(req, res, cfg, name);
  if (!visitor) return;
  const { userId } = visitor;
  const max = cfg.connectors?.[connector]?.tools?.[tool];
  if (!connector || !tool || max === undefined) {
    console.log(`gateway: ${name} refused: not_declared`);
    refuse(res, "not_declared", `The site's manifest does not declare the tool "${tool}" of "${connector}". Add it to dynamiq.site.yaml.`);
    return;
  }
  const usesVisitorAccount = cfg.connectors[connector].account_owner === "visitor";
  if (usesVisitorAccount && !userId) {
    console.log(`gateway: ${name} refused: identity_required`);
    refuse(res, "identity_required", `The connector "${connector}" uses the account of the visitor. Pass on the identity of the request you are answering.`);
    return;
  }
  const forced = cfg.failures?.[name];
  if (forced && BEFORE_ADMISSION.has(forced)) {
    console.log(`gateway: ${name} refused: ${forced} (--fail)`);
    refuse(res, forced, forcedMessage(name, forced), { url: FIXABLE.has(forced) ? cfg.site_url + DASHBOARD_PATH : undefined });
    return;
  }
  // Live counts the calls with visitors' accounts for each visitor, and takes the same request of two
  // visitors for two different calls. The name that the manifest gives the connector doesn't count.
  const account = usesVisitorAccount ? `visitor ${userId}` : "site";
  const counted = `${account} ${cfg.connectors[connector].slug}/${tool}`;
  const hash = createHash("sha256").update(`${account}\n${body}`).digest("hex");
  const first = key ? idempotent.get(key) : undefined;
  if (first && fileIDs.length) {
    // Its files can be gone by now.
    refuseRepeated(res, name, first, hash);
    return;
  }
  const missing = fileIDs.find((id) => !findKeptFile(cfg, id));
  if (missing) {
    refuseFile(res, name, missing);
    return;
  }
  const now = Date.now();
  const recent = (calls.get(counted) ?? []).filter((t) => now - t < 60_000);
  if (recent.length >= max || forced === "limit_reached") {
    console.log(`gateway: ${name} refused: limit_reached (${forced ? "--fail" : `${max} a minute`})`);
    refuse(res, "limit_reached", forced ? forcedMessage(name, forced) : `The site called "${tool}" ${max} times in the last minute, its limit.`);
    return;
  }
  if (first) {
    refuseRepeated(res, name, first, hash);
    return;
  }
  calls.set(counted, [...recent, now]);
  const record = { hash, status: "running" };
  if (key) idempotent.set(key, record);
  const fail = (code, message, status) => {
    record.status = status;
    console.log(`gateway: ${name} failed: ${message}`);
    refuse(res, code, message, { status });
  };
  if (forced) {
    // An answer too large to read leaves open whether the service did it, as live.
    fail(forced, forcedMessage(name, forced), forced === "answer_too_large" ? "unknown" : "failed");
    return;
  }
  let data;
  try {
    data = JSON.parse(readFileSync(`${SAMPLES}/${connector}/${tool}.json`, "utf8"));
  } catch (err) {
    fail("provider_error", err.code === "ENOENT"
      ? `There is no sample answer for ${name}. Add samples/${connector}/${tool}.json with {"content": ..., "structured_content": ...}.`
      : `samples/${connector}/${tool}.json is not valid JSON.`, "failed");
    return;
  }
  record.status = "succeeded";
  const got = fileIDs.map((id) => `"${findKeptFile(cfg, id).name}"`).join(", ");
  console.log(`gateway: ${name} answered from samples/${connector}/${tool}.json${got && `. It got ${got}`}`);
  answer(res, { content: data?.content ?? null, structured_content: data?.structured_content ?? null });
}

const answeringSite = (handle) => answering(handle, "gateway", (res) => {
  res.writeHead(500, { "content-type": "application/json" });
  res.end(JSON.stringify({
    error: { code: "internal", message: "An unexpected error occurred. Please try again later." },
  }));
});

const gateway = http.createServer(answeringSite((req, res) => {
  if (req.method === "GET" && req.url === "/v1/signing-keys") {
    res.writeHead(200, { "content-type": "application/json", "cache-control": "public, max-age=300" });
    res.end(JSON.stringify(keySet));
    return;
  }
  if (req.method === "POST" && req.url === "/v1/call") {
    let body = "";
    req.setEncoding("utf8");
    req.on("data", (chunk) => (body += chunk));
    req.on("end", () => answeringSite(() => call(req, res, body))(req, res));
    return;
  }
  const [, id, action = ""] = /^\/v1\/files\/([^/?]+)(\/[a-z]+)?$/.exec(req.url) ?? [];
  const route = id && FILE_ROUTES[`${req.method} ${action}`];
  if (route) {
    const cfg = config();
    if (fromSite(req, res, cfg)) route(req, res, id, cfg);
    return;
  }
  res.writeHead(404, { "content-type": "application/json" });
  res.end(JSON.stringify({ error: { code: "not_found", message: "Not found." } }));
}));

// Without Docker, nothing else would end the edge and the site when the CLI is killed. The ports are
// free at once for the next run, while the site has a moment to end by itself.
if (EDGE_ENDS_WITH_CLI) {
  process.stdin.resume().on("end", () => {
    for (const server of [edge, gateway]) {
      server.close();
      server.closeAllConnections();
    }
    const group = config().site_group;
    if (!group) process.exit();
    const signal = (name) => {
      try {
        process.kill(-group, name);
      } catch {
        process.exit(); // The site has ended.
      }
    };
    signal("SIGTERM");
    setInterval(() => signal(0), 100);
    setTimeout(() => {
      signal("SIGKILL");
      process.exit(); // On Linux the group stays for as long as nobody collects its ended processes.
    }, 3000);
  });
}

edge.listen(Number(EDGE_PORT), EDGE_HOST);
gateway.listen(Number(EDGE_GATEWAY_PORT), EDGE_GATEWAY_HOST);
console.log("edge: ready");
