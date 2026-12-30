// The stand-ins that `dynamiq site dev` runs next to a site, with nothing but Node's own modules:
//
// - On port 8080, the edge, which takes the place of Dynamiq's in front of the site. It signs the
//   Dynamiq-Identity header for the builder, keeps only the cookies a site may use, and sets the
//   browser policy a live site gets.
// - On port 8081, the gateway for calls to connected services. It serves the identity keys and
//   answers calls from the files under samples/, after the checks Dynamiq makes: the tool is
//   declared, the visitor's identity is valid and there when a call uses the visitor's account, and
//   the limit per minute holds.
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

const { privateKey, publicKey } = generateKeyPairSync("ec", { namedCurve: "P-256" });
const jwk = publicKey.export({ format: "jwk" });
const kid = createHash("sha256")
  .update(`{"crv":"P-256","kty":"EC","x":"${jwk.x}","y":"${jwk.y}"}`)
  .digest("base64url");
const keySet = { keys: [{ kty: "EC", crv: "P-256", x: jwk.x, y: jwk.y, kid, use: "sig", alg: "ES256" }] };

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
  const body = `${b64({ alg: "ES256", kid, typ })}.${b64({
    iss: "dynamiq",
    aud: [cfg.audience],
    iat: now,
    exp: now + TOKEN_TTL,
    ...claims,
  })}`;
  const signature = sign("sha256", Buffer.from(body), { key: privateKey, dsaEncoding: "ieee-p1363" });
  return `${body}.${signature.toString("base64url")}`;
}

// verifyIdentity returns the visitor's user ID for a valid token of this site, or the code of the
// refusal.
function verifyIdentity(token, cfg) {
  const [header, payload, signature] = token.split(".");
  try {
    const h = JSON.parse(Buffer.from(header, "base64url"));
    const p = JSON.parse(Buffer.from(payload, "base64url"));
    const valid =
      h.alg === "ES256" && h.typ === TOKEN_TYPE && h.kid === kid &&
      verify("sha256", Buffer.from(`${header}.${payload}`), { key: publicKey, dsaEncoding: "ieee-p1363" },
        Buffer.from(signature, "base64url")) &&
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
    if (lower.startsWith("x-envoy-") || REFUSED_RESPONSE.has(lower) || lower === "dynamiq-dropped-cookies") continue;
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
  headers["content-security-policy"] = SITE_POLICY;
  headers["cross-origin-opener-policy"] = "same-origin";
  headers["cross-origin-resource-policy"] = "same-origin";
  headers["origin-agent-cluster"] = "?1";
  headers["referrer-policy"] = noReferrer ? "no-referrer" : "same-origin";
  headers["x-content-type-options"] = "nosniff";
  // Strict-Transport-Security is left out: on localhost it would hold every other local server to
  // HTTPS too.
  return headers;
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

// answering ends a request whose handling fails with an error page, so that the edge goes on.
function answering(handle) {
  return (req, res) => {
    try {
      handle(req, res);
    } catch (err) {
      console.log(`edge: ${req.method} ${req.url} failed: ${err.message}`);
      if (!res.headersSent) edgePage(res, 502, "The request could not be passed on.");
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
  if (req.url.startsWith("/_dynamiq/")) {
    edgePage(res, 404, "Paths under /_dynamiq/ are answered by Dynamiq, never by the site.");
    return;
  }
  const upstream = http.request({ ...SITE, method: req.method, path: req.url, headers: siteRequestHeaders(req, cfg) }, (r) => {
    res.writeHead(r.statusCode, r.statusMessage, siteResponseHeaders(r.headers));
    // Either side going away ends the other, as it does live: a stream the visitor closed stops at
    // the site, and an answer the site broke off reaches the browser broken off.
    pipeline(r, res, () => upstream.destroy());
  });
  upstream.on("error", () => {
    if (res.headersSent) {
      res.destroy();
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
  res.on("close", () => {
    if (!res.writableFinished) upstream.destroy();
  });
  pipeline(req, upstream, () => {});
}));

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
};

const calls = new Map();
const idempotent = new Map();

// The codes that --fail gives before a call counts, as live finds them before it runs the call.
const BEFORE_ADMISSION = new Set([
  "not_declared", "not_confirmed", "not_connected", "not_agreed", "identity_required", "identity_expired", "identity_invalid",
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

function call(req, res, body) {
  const cfg = config();
  if ((req.headers.authorization ?? "") !== `Bearer ${cfg.site_token}`) {
    res.writeHead(401, { "content-type": "application/json" });
    res.end(JSON.stringify({ error: { code: "missing_credentials", message: "Send DYNAMIQ_SITE_TOKEN as a bearer token." } }));
    return;
  }
  let payload;
  try {
    payload = JSON.parse(body);
  } catch {
    res.writeHead(400, { "content-type": "application/json" });
    res.end(JSON.stringify({ error: { code: "malformed_body", message: "The body is not JSON." } }));
    return;
  }
  const { connector_name: connector, tool } = payload ?? {};
  const name = `${connector}/${tool}`;
  const identity = req.headers["dynamiq-identity"];
  let userId;
  if (identity) {
    const verified = verifyIdentity(identity, cfg);
    const code = verified.code;
    userId = verified.userId;
    if (code) {
      console.log(`gateway: ${name} refused: ${code}`);
      refuse(res, code, code === "identity_expired"
        ? "The visitor's identity is too old. Pass on the one of the request you are answering."
        : "The visitor's identity is not valid for this site.");
      return;
    }
  }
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
  const now = Date.now();
  const recent = (calls.get(counted) ?? []).filter((t) => now - t < 60_000);
  if (recent.length >= max || forced === "limit_reached") {
    console.log(`gateway: ${name} refused: limit_reached (${forced ? "--fail" : `${max} a minute`})`);
    refuse(res, "limit_reached", forced ? forcedMessage(name, forced) : `The site called "${tool}" ${max} times in the last minute, its limit.`);
    return;
  }
  const key = req.headers["idempotency-key"];
  const hash = createHash("sha256").update(`${account}\n${body}`).digest("hex");
  const first = key ? idempotent.get(key) : undefined;
  if (first) {
    // Live never answers a call twice: the second learns only what became of the first.
    console.log(`gateway: ${name} refused: duplicate_call`);
    refuse(res, "duplicate_call", first.hash === hash ? FIRST_CALL[first.status] : "The idempotency key was used for a different call.",
      { status: first.status });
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
  console.log(`gateway: ${name} answered from samples/${connector}/${tool}.json`);
  answer(res, { content: data?.content ?? null, structured_content: data?.structured_content ?? null });
}

const gateway = http.createServer((req, res) => {
  if (req.method === "GET" && req.url === "/v1/identity-keys") {
    res.writeHead(200, { "content-type": "application/json", "cache-control": "public, max-age=300" });
    res.end(JSON.stringify(keySet));
    return;
  }
  if (req.method === "POST" && req.url === "/v1/call") {
    let body = "";
    req.setEncoding("utf8");
    req.on("data", (chunk) => (body += chunk));
    req.on("end", () => call(req, res, body));
    return;
  }
  res.writeHead(404, { "content-type": "application/json" });
  res.end(JSON.stringify({ error: { code: "not_found", message: "Not found." } }));
});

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
