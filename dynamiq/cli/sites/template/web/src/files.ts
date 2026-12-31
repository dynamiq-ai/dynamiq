import { api, type ApiError } from "./api";

export type UploadedFile = { id: string; name: string; size: number; mime_type: string };

// uploadFile sends a file that the visitor chose to Dynamiq, which checks it for malware. Send the ID it
// returns to the site's own API, which has to keep the file within a day. maxSizeMb is "max_size_mb" of
// dynamiq.site.yaml: a larger file is refused before it is sent.
export async function uploadFile(
  file: File,
  maxSizeMb: number,
): Promise<{ data?: UploadedFile; error?: ApiError }> {
  if (file.size > maxSizeMb * 1024 * 1024) {
    const message = `The file is too large. Choose one of up to ${maxSizeMb} MB.`;
    return { error: { code: "file_too_large", message } };
  }
  try {
    return await api<UploadedFile>("/_dynamiq/files", {
      method: "POST",
      headers: {
        "Content-Type": "application/octet-stream",
        "Dynamiq-File-Name": encodeURIComponent(file.name.toWellFormed()),
      },
      body: file,
      // In Chrome, a large upload otherwise holds back pictures and videos on the same HTTP/2 connection.
      priority: "low",
    });
  } catch {
    const message = "The file could not be sent. Check your connection and try again.";
    return { error: { code: "upload_failed", message } };
  }
}
