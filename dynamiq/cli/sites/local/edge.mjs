// The stand-ins that `dynamiq site dev` runs next to a site, with nothing but Node's own modules:
//
// - On port 8080, the edge, which takes the place of Dynamiq's in front of the site. It signs the
//   Dynamiq-Identity header for the builder, keeps only the cookies a site may use, and sets the
//   browser policy a live site gets.
// - On port 8081, the gateway for calls to connected services. It serves the identity keys and
//   answers calls from the files under samples/, after the checks Dynamiq makes: the tool is
//   declared, the visitor's identity is valid, and the limit per minute holds.
//
// The configuration comes from /config/config.json, which the CLI writes and rewrites; it is read
// again for every request.
import { createHash, generateKeyPairSync, sign, verify } from "node:crypto";
import { readFileSync } from "node:fs";
import http from "node:http";
import net from "node:net";

const CONFIG_FILE = "/config/config.json";
const SAMPLES = "/samples";
const SITE = { host: "site", port: 8080 };
const TOKEN_TYPE = "site-identity+jwt";
const IDENTITY_TTL = 60;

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
  const now = Math.floor(Date.now() / 1000);
  const body = `${b64({ alg: "ES256", kid, typ: TOKEN_TYPE })}.${b64({
    iss: "dynamiq",
    aud: [cfg.audience],
    sub: cfg.visitor.user_id,
    iat: now,
    exp: now + IDENTITY_TTL,
    email: cfg.visitor.email,
    name: cfg.visitor.name,
    org_id: cfg.visitor.org_id,
  })}`;
  const signature = sign("sha256", Buffer.from(body), { key: privateKey, dsaEncoding: "ieee-p1363" });
  return `${body}.${signature.toString("base64url")}`;
}

// verifyIdentity returns "" for a valid token of this site, or the code of the refusal.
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
    if (!valid) return "identity_invalid";
    return p.exp + 5 < Date.now() / 1000 ? "identity_expired" : "";
  } catch {
    return "identity_invalid";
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
  headers["x-forwarded-for"] = req.socket.remoteAddress ?? "";
  headers["x-forwarded-host"] = req.headers.host ?? "";
  headers["x-forwarded-proto"] = "http";
  headers["dynamiq-identity"] = signIdentity(cfg);
  return headers;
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

function edgePage(res, status, text) {
  res.writeHead(status, {
    "content-type": "text/plain; charset=utf-8",
    "cache-control": "no-store",
    "content-security-policy": "default-src 'none'",
  });
  res.end(text + "\n");
}

const edge = http.createServer((req, res) => {
  const cfg = config();
  if (req.url === "/_dynamiq/health") {
    const check = http.get({ ...SITE, path: cfg.health, timeout: 5000 }, (r) => {
      r.resume();
      edgePage(res, r.statusCode >= 200 && r.statusCode < 300 ? 200 : 503, String(r.statusCode));
    });
    check.on("error", () => edgePage(res, 503, "not answering"));
    check.on("timeout", () => check.destroy());
    return;
  }
  if (req.url.startsWith("/_dynamiq/")) {
    edgePage(res, 404, "Paths under /_dynamiq/ are answered by Dynamiq, never by the site.");
    return;
  }
  const upstream = http.request({ ...SITE, method: req.method, path: req.url, headers: siteRequestHeaders(req, cfg) }, (r) => {
    res.writeHead(r.statusCode, r.statusMessage, siteResponseHeaders(r.headers));
    r.pipe(res);
  });
  upstream.on("error", () => {
    if (!res.headersSent) edgePage(res, 502, "The site is not answering. Its output above says why.");
    else res.destroy();
  });
  req.pipe(upstream);
});

edge.on("upgrade", (req, socket, head) => {
  const headers = siteRequestHeaders(req, config());
  headers.connection = "Upgrade";
  headers.upgrade = req.headers.upgrade;
  const upstream = net.connect(SITE.port, SITE.host, () => {
    upstream.write(`${req.method} ${req.url} HTTP/1.1\r\n`);
    for (const [name, value] of Object.entries(headers)) {
      for (const v of [].concat(value)) upstream.write(`${name}: ${v}\r\n`);
    }
    upstream.write("\r\n");
    upstream.write(head);
    upstream.pipe(socket);
    socket.pipe(upstream);
  });
  upstream.on("error", () => socket.destroy());
  socket.on("error", () => upstream.destroy());
});

const STATUS = {
  limit_reached: 429,
  not_connected: 409,
  duplicate_call: 409,
  provider_error: 502,
  answer_too_large: 502,
};

const calls = new Map();
const idempotent = new Map();

function refuse(res, code, message, extra = {}) {
  const headers = { "content-type": "application/json" };
  if (code === "limit_reached") headers["retry-after"] = "10";
  res.writeHead(STATUS[code] ?? 403, headers);
  res.end(JSON.stringify({ error: { code, message, status: "refused", ...extra } }));
}

function answer(res, data) {
  res.writeHead(200, { "content-type": "application/json" });
  res.end(JSON.stringify({ data }));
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
  const { connector_name: connector, tool } = payload;
  const name = `${connector}/${tool}`;
  const declared = cfg.connectors?.[connector];
  const max = declared?.tools?.[tool];
  if (!connector || !tool || max === undefined) {
    console.log(`gateway: ${name} refused: not declared`);
    refuse(res, "not_declared", `The site's manifest does not declare the tool "${tool}" of "${connector}". Add it to dynamiq.site.yaml.`);
    return;
  }
  const identity = req.headers["dynamiq-identity"];
  if (identity) {
    const code = verifyIdentity(identity, cfg);
    if (code) {
      console.log(`gateway: ${name} refused: ${code}`);
      refuse(res, code, code === "identity_expired"
        ? "The visitor's identity is too old. Pass on the one of the request you are answering."
        : "The visitor's identity is not valid for this site.");
      return;
    }
  }
  const key = req.headers["idempotency-key"];
  const hash = createHash("sha256").update(body).digest("hex");
  if (key) {
    const earlier = idempotent.get(key);
    if (earlier && earlier.hash !== hash) {
      console.log(`gateway: ${name} refused: duplicate_call`);
      refuse(res, "duplicate_call", "A different call was made with this idempotency key.", { status: "unknown" });
      return;
    }
    if (earlier) {
      answer(res, earlier.data);
      return;
    }
  }
  const forced = cfg.failures?.[name];
  if (forced) {
    console.log(`gateway: ${name} refused: ${forced} (--fail)`);
    refuse(res, forced, `This call fails with "${forced}" because dynamiq site dev was started with --fail ${name}=${forced}.`,
      { url: forced === "not_confirmed" || forced === "not_connected" ? (cfg.dashboard_url ?? undefined) : undefined });
    return;
  }
  const now = Date.now();
  const recent = (calls.get(name) ?? []).filter((t) => now - t < 60_000);
  if (recent.length >= max) {
    console.log(`gateway: ${name} refused: limit_reached (${max} a minute)`);
    refuse(res, "limit_reached", `The site called "${tool}" ${max} times in the last minute, its limit.`);
    return;
  }
  calls.set(name, [...recent, now]);
  let data;
  try {
    data = JSON.parse(readFileSync(`${SAMPLES}/${connector}/${tool}.json`, "utf8"));
  } catch (err) {
    const missing = err.code === "ENOENT";
    console.log(`gateway: ${name} failed: ${missing ? "no sample" : "unreadable sample"}`);
    refuse(res, "provider_error", missing
      ? `There is no sample answer for ${name}. Add samples/${connector}/${tool}.json with {"content": ..., "structured_content": ...}.`
      : `samples/${connector}/${tool}.json is not valid JSON.`, { status: "failed" });
    return;
  }
  data = { content: data.content ?? null, structured_content: data.structured_content ?? null };
  if (key) idempotent.set(key, { hash, data });
  console.log(`gateway: ${name} answered from samples/${connector}/${tool}.json`);
  answer(res, data);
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

edge.listen(8080);
gateway.listen(8081);
console.log("edge: ready");
