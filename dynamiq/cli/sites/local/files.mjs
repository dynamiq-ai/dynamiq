// The files that visitors upload, for edge.mjs. It takes, keeps and shows them by the rules of a
// live site, but doesn't check them for malware.
//
// They lie in one folder: the content of each under its ID, and what is known about it in ID.json
// beside it. Without Docker, each database that the site is given has a folder of its own, so the site
// finds a file only while it has the database that can hold its record.
import { randomUUID } from "node:crypto";
import {
  closeSync, createReadStream, createWriteStream, mkdirSync, openSync, readdirSync, readFileSync, readSync, renameSync,
  rmSync, writeFileSync,
} from "node:fs";
import { join } from "node:path";
import { pipeline } from "node:stream";

const MB = 1024 * 1024;
const MAX_SIZE = 128 * MB;
const MAX_TOTAL_SIZE = 10 * 1024 * MB;
const MAX_NAME_LENGTH = 255;

// A file that the site doesn't keep is deleted after this time.
const KEEP_WITHIN_MS = 24 * 60 * 60_000;

const ID = /^[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$/i;

const REFUSALS = {
  uploads_disabled: [403, 'The site takes no files. Add "files" to dynamiq.site.yaml.'],
  file_in_form: [415, "The body of the request must be the file itself, not a form with it."],
  file_length_required: [411, "The request must say how long the file is, in the header Content-Length."],
  invalid_file_name: [
    400,
    "The header Dynamiq-File-Name must have the name of the file, percent-encoded and with at most " +
      "255 characters.",
  ],
  file_empty: [400, "The file is empty. Choose another one."],
  file_too_large: [413, "The file is too large."],
  storage_full: [409, "The site has no room left for files. Tell the person who runs it."],
  file_blocked: [403, "The file is blocked because it contains malware."],
  file_scan_pending: [409, "The check of the file for malware takes too long. Try again in a moment."],
  upload_interrupted: [400, "The file did not arrive completely. Try again."],
  sign_in_required: [401, "Your session has ended. Sign in again."],
  file_not_found: [404, "It was deleted, or the site has not kept it."],
  internal: [500, "The file could not be saved. Try again in a moment."],
};

// The types that open in the browser. None of them can run a script. Everything else is
// downloaded.
const SHOWN = new Set([
  "application/pdf",
  "audio/aac", "audio/flac", "audio/mp4", "audio/mpeg", "audio/ogg", "audio/wav", "audio/webm", "audio/x-m4a",
  "image/avif", "image/gif", "image/jpeg", "image/png", "image/webp",
  "text/plain",
  "video/mp4", "video/ogg", "video/quicktime", "video/webm",
]);

// How files start, or what they have at the place given.
const SIGNATURES = [
  ["%PDF-", "application/pdf"],
  ["\x89PNG\r\n\x1a\n", "image/png"],
  ["\xff\xd8\xff", "image/jpeg"],
  ["GIF8", "image/gif"],
  ["WEBP", "image/webp", 8],
  ["ftypavif", "image/avif", 4],
  ["ftyphei", "image/heic", 4],
  ["ftypqt", "video/quicktime", 4],
  ["ftypM4A", "audio/x-m4a", 4],
  ["ftypM4V", "video/x-m4v", 4],
  ["ftyp3gp", "video/3gpp", 4],
  ["ftyp3g2", "video/3gpp2", 4],
  ["ftyp", "video/mp4", 4],
  ["ID3", "audio/mpeg"],
  ["\xff\xfb", "audio/mpeg"],
  ["WAVE", "audio/wav", 8],
  ["fLaC", "audio/flac"],
  ["OggS", "audio/ogg"],
];
const OPEN_XML = "application/vnd.openxmlformats-officedocument";
const OFFICE = [
  ["xl/", `${OPEN_XML}.spreadsheetml.sheet`],
  ["word/", `${OPEN_XML}.wordprocessingml.document`],
  ["ppt/", `${OPEN_XML}.presentationml.presentation`],
];

// typeOf finds the type of a file by its content, as live. Live knows many more types, and tells a
// table and JSON from other text by the content too, for which this goes by the name.
function typeOf(path, name) {
  const buffer = Buffer.alloc(64 * 1024);
  const file = openSync(path);
  const head = buffer.subarray(0, readSync(file, buffer));
  closeSync(file);

  const found = SIGNATURES.find(([text, , at = 0]) => head.toString("latin1", at, at + text.length) === text);
  if (found) return found[1];
  if (head.toString("latin1", 0, 4) === "\x1a\x45\xdf\xa3") {
    return head.subarray(0, 4096).includes("webm") ? "video/webm" : "video/matroska";
  }
  if (head.toString("latin1", 0, 4) === "PK\x03\x04") {
    return OFFICE.find(([folder]) => head.includes(folder))?.[1] ?? "application/zip";
  }
  let text;
  try {
    text = new TextDecoder("utf-8", { fatal: true }).decode(head, { stream: true });
  } catch {
    return "application/octet-stream";
  }
  if (text.includes("\0")) return "application/octet-stream";
  if (/^\s*(<!doctype html|<html)/i.test(text)) return "text/html; charset=utf-8";
  if (/^\s*(<\?xml|<svg)/i.test(text)) return text.includes("<svg") ? "image/svg+xml" : "text/xml; charset=utf-8";
  if (/\.csv$/i.test(name)) return "text/csv";
  if (/\.json$/i.test(name)) return "application/json";
  return "text/plain; charset=utf-8";
}

function answer(res, status, body) {
  res.writeHead(status, {
    "content-type": "application/json",
    "cache-control": "no-store",
    "content-security-policy": "default-src 'none'",
  });
  res.end(JSON.stringify(body));
}

function refuse(res, code, message = REFUSALS[code][1]) {
  answer(res, REFUSALS[code][0], { error: { code, message } });
}

// What the site gets to know about a file.
export function described({ id, name, size, mime_type }) {
  return { id, name, size, mime_type: mime_type.split(";")[0] };
}

// discard deletes a part of a file that nothing names. One that can't be deleted only takes room.
function discard(path) {
  try {
    rmSync(path, { force: true });
  } catch (err) {
    console.log(`edge: could not delete ${path}: ${err.message}`);
  }
}

// The folders that were used since the edge started.
const used = new Set();

// folderOf returns the folder of the files that the site has now, which in Docker is always the same.
// The first time it deletes what uploads left behind that were going on when the last run ended.
function folderOf({ uploads: folder = "/files" }) {
  mkdirSync(folder, { recursive: true });
  if (used.has(folder)) return folder;
  used.add(folder);
  const names = readdirSync(folder);
  for (const name of names) if (ID.test(name) && !names.includes(`${name}.json`)) discard(join(folder, name));
  return folder;
}

function save(folder, file) {
  const path = join(folder, `${file.id}.json`);
  writeFileSync(`${path}.tmp`, JSON.stringify(file));
  renameSync(`${path}.tmp`, path);
}

function read(folder, id) {
  if (!ID.test(id)) return undefined;
  try {
    return JSON.parse(readFileSync(join(folder, `${id.toLowerCase()}.json`), "utf8"));
  } catch {
    return undefined;
  }
}

function isExpired(file) {
  return !file.kept_at && Date.now() - Date.parse(file.uploaded_at) > KEEP_WITHIN_MS;
}

// findFile returns a file of the site, or nothing when there is none with this ID, or none any more.
export function findFile(cfg, id) {
  const file = read(folderOf(cfg), id);
  return file && !isExpired(file) ? file : undefined;
}

export function findKeptFile(cfg, id) {
  const file = findFile(cfg, id);
  return file?.kept_at ? file : undefined;
}

export function keepFile(cfg, file) {
  if (!file.kept_at) save(folderOf(cfg), { ...file, kept_at: new Date().toISOString() });
}

export function deleteFile(cfg, id) {
  if (!ID.test(id)) return;
  for (const name of [`${id.toLowerCase()}.json`, id.toLowerCase()]) rmSync(join(folderOf(cfg), name), { force: true });
}

export function openFile(cfg, file, range = {}) {
  return createReadStream(join(folderOf(cfg), file.id), range);
}

// The bytes of the uploads that are going on.
let arriving = 0;

// takenSize deletes the files that the site didn't keep in time, and returns the size of all others,
// also of those that are being uploaded.
function takenSize(cfg) {
  const folder = folderOf(cfg);
  let size = arriving;
  for (const name of readdirSync(folder)) {
    if (!name.endsWith(".json")) continue;
    const file = read(folder, name.slice(0, -5));
    if (!file) continue;
    if (isExpired(file)) deleteFile(cfg, file.id);
    else size += file.size;
  }
  return size;
}

// takeUpload stores the file that a page of the site sends, and answers with its ID.
export function takeUpload(req, res, cfg) {
  const size = Number(req.headers["content-length"] ?? NaN);
  let name = "";
  try {
    name = decodeURIComponent(req.headers["dynamiq-file-name"] ?? "");
  } catch {
    // It isn't percent-encoded, and is refused below.
  }
  const fail = (code, message) => {
    console.log(`edge: refused the upload of "${name.replace(/\p{Cc}/gu, "?")}": ${code}`);
    refuse(res, code, message);
  };
  const tooLarge = (limit) =>
    fail("file_too_large", `The file is too large. The site takes files of up to ${limit / MB} MB.`);

  if (/^multipart\/form-data\b/i.test(req.headers["content-type"] ?? "")) return fail("file_in_form");
  if (Number.isNaN(size)) return fail("file_length_required");
  if (size === 0) return fail("file_empty");
  if (size > MAX_SIZE) return tooLarge(MAX_SIZE);
  if (!name || [...name].length > MAX_NAME_LENGTH || /\p{Cc}/u.test(name)) return fail("invalid_file_name");
  if (!cfg.files) return fail("uploads_disabled");
  if (size > cfg.files.max_size_mb * MB) return tooLarge(cfg.files.max_size_mb * MB);
  if (takenSize(cfg) + size > MAX_TOTAL_SIZE) return fail("storage_full");
  if (cfg.failures.upload) return fail(cfg.failures.upload);

  const id = randomUUID();
  const folder = folderOf(cfg); // The site can get another one while the file arrives.
  const path = join(folder, id);
  arriving += size;
  pipeline(req, createWriteStream(path, { flags: "wx" }), (err) => {
    arriving -= size;
    try {
      if (err) throw err;
      const file = {
        id, name, size,
        mime_type: typeOf(path, name),
        uploaded_by: cfg.visitor.user_id,
        uploaded_at: new Date().toISOString(),
      };
      save(folder, file);
      console.log(`edge: took the file "${name}" (${file.mime_type}, ${size} bytes) as ${id}`);
      answer(res, 201, { data: described(file) });
    } catch (failure) {
      discard(path);
      if (["ECONNRESET", "ERR_STREAM_PREMATURE_CLOSE"].includes(failure.code)) return fail("upload_interrupted");
      console.log(`edge: could not store the file "${name}": ${failure.message}`);
      refuse(res, "internal");
    }
  });
}

// rangeOf returns the first and the last byte that the header asks for, nothing when the whole file
// is to be sent, or null when the file has no such part.
function rangeOf(header, size) {
  const [, first, last] = /^bytes=(\d*)-(\d*)$/.exec(header ?? "") ?? [];
  if (!first && !last) return undefined;
  const start = first ? Number(first) : Math.max(size - Number(last), 0);
  const end = first && last ? Math.min(Number(last), size - 1) : size - 1;
  return start <= end ? { start, end } : null;
}

// showFile sends a file in place of the answer of the site, which named it. `policy` are the headers
// that say what the browser lets a file do.
export function showFile(req, res, cfg, id, policy) {
  const file = findKeptFile(cfg, id);
  if (!file) {
    const why = findFile(cfg, id) ? "the site has not kept it" : "the site has no such file";
    console.log(`edge: can't show the file "${id}" that ${req.url} answered with: ${why}`);
    refuse(res, "file_not_found");
    return;
  }

  const shown = SHOWN.has(described(file).mime_type);
  const name = encodeURIComponent(file.name).replace(/['()*]/g, (c) => `%${c.charCodeAt(0).toString(16)}`);
  const etag = `"${file.id}"`;
  const headers = {
    ...policy,
    "content-type": shown ? file.mime_type : "application/octet-stream",
    "content-disposition": `${shown ? "inline" : "attachment"}; filename*=utf-8''${name}`,
    "cache-control": "private, no-cache",
    "accept-ranges": "bytes",
    etag,
    // In front of a draft, Dynamiq sets a policy of its own on what is a file.
    "dynamiq-file": file.id,
  };
  const known = req.headers["if-none-match"];
  if (known === "*" || known?.includes(etag)) {
    res.writeHead(304, headers).end();
    return;
  }
  // A browser that has a part of another file must get the whole one.
  const samePart = [undefined, etag].includes(req.headers["if-range"]);
  const range = req.method === "GET" && samePart ? rangeOf(req.headers.range, file.size) : undefined;
  if (range === null) {
    res.writeHead(416, { ...headers, "content-range": `bytes */${file.size}` }).end();
    return;
  }
  if (range) {
    headers["content-range"] = `bytes ${range.start}-${range.end}/${file.size}`;
    headers["content-length"] = range.end - range.start + 1;
  } else {
    headers["content-length"] = file.size;
  }
  res.writeHead(range ? 206 : 200, headers);
  if (req.method === "HEAD") res.end();
  else pipeline(openFile(cfg, file, range), res, () => {});
}

// fileIDsIn returns the IDs of the files in the input of a tool, each written as {"$file": "ID"}. It
// returns nothing when one of them is written in another way.
export function fileIDsIn(input) {
  const ids = [];
  const look = (value, whole) => {
    if (Array.isArray(value)) return value.every((item) => look(item));
    if (value === null || typeof value !== "object") return true;
    if (!Object.hasOwn(value, "$file")) return Object.values(value).every((item) => look(item));
    ids.push(value.$file);
    return !whole && typeof value.$file === "string" && value.$file !== "" && Object.keys(value).length === 1;
  };
  return look(input, true) ? ids : undefined;
}
