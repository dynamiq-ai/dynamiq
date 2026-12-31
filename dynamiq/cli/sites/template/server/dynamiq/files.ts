// Files that visitors upload. A page sends a file to Dynamiq with web/src/files.ts and gets its ID. It
// sends the ID to the site, which keeps the file together with a record about it. Dynamiq deletes a file
// that isn't kept within a day.
import type { Context } from "hono";

import type { Visitor } from "./identity.js";
import { type Refusal, refusalOf } from "./mediator.js";

export type SiteFile = {
  id: string;
  name: string;
  size: number;

  // Comes from the content of the file and not from its name, such as "application/pdf".
  mimeType: string;
};

// Every function here throws it when Dynamiq refuses what was asked. app.ts answers the visitor with
// its message.
export class FileRefusedError extends Error {
  constructor(readonly refusal: Refusal) {
    super(refusal.message);
  }
}

// isFileID reports whether a value that came from the browser can be the ID of a file.
export function isFileID(value: unknown): value is string {
  return typeof value === "string" && /^[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$/i.test(value);
}

// keepFile keeps a file that this visitor has uploaded, and returns what it is. The ID can come from
// the browser: a file of anybody else is refused with "file_not_found". Call it in the transaction that
// saves the record, after the record: no record is left without its file then. Keeping a file twice is
// fine, so the visitor can send the form again after a failure.
export async function keepFile(id: string, visitor: Visitor): Promise<SiteFile> {
  const response = await request("POST", id, "/keep", { visitor });
  const { data } = (await response.json()) as {
    data: { id: string; name: string; size: number; mime_type: string };
  };
  return { id: data.id, name: data.name, size: data.size, mimeType: data.mime_type };
}

// openFile returns the content of a kept file. Read it with arrayBuffer() or text(), or as a stream
// from its body when it can be large. The ID must come from a record that the visitor may see.
export async function openFile(id: string): Promise<Response> {
  return request("GET", id, "/content", { timeoutMs: 5 * 60_000 });
}

// deleteFile deletes a file for good. Call it in the transaction that deletes the record, after the
// record: a failure leaves the record then, and the visitor can try again. Deleting a file twice is
// fine. The ID must come from a record that the visitor may change.
export async function deleteFile(id: string): Promise<void> {
  await request("DELETE", id, "");
}

// sendFile answers a visitor with a kept file, which Dynamiq puts in place of this answer. It sends
// whichever file it is told to, so check before that this visitor may see the record with the ID.
export function sendFile(c: Context, id: string): Response {
  return c.body(null, 200, { "Dynamiq-File": id });
}

async function request(
  method: string,
  id: string,
  action: string,
  { visitor, timeoutMs = 30_000 }: { visitor?: Visitor; timeoutMs?: number } = {},
): Promise<Response> {
  const path = `/v1/files/${encodeURIComponent(id)}${action}`;
  let response: Response;
  try {
    response = await fetch(new URL(path, process.env.DYNAMIQ_GATEWAY_URL), {
      method,
      headers: {
        Authorization: `Bearer ${process.env.DYNAMIQ_SITE_TOKEN ?? ""}`,
        ...(visitor && { "Dynamiq-Identity": visitor.token }),
      },
      signal: AbortSignal.timeout(timeoutMs),
    });
  } catch {
    const message = "The file could not be reached. Try again in a moment.";
    throw new FileRefusedError({ code: "unreachable", message });
  }
  if (!response.ok) {
    const body = (await response.json().catch(() => null)) as Parameters<typeof refusalOf>[1];
    throw new FileRefusedError(refusalOf(response, body, "The request for the file"));
  }
  return response;
}
