// A failed request carries an error with a sentence for a person and, when the server has one, a
// link that says what to do. Show both as they are.
export type ApiError = { code: string; message: string; url?: string };

export async function api<T>(path: string, init?: RequestInit): Promise<{ data?: T; error?: ApiError }> {
  const response = await fetch(path, {
    ...init,
    headers: { "Content-Type": "application/json", ...init?.headers },
  });
  const body = await response.json().catch(() => null);
  if (!response.ok) {
    return { error: body?.error ?? { code: "http_error", message: `The request failed with HTTP ${response.status}.` } };
  }
  return { data: body?.data as T };
}
