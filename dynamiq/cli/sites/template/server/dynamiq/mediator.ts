// Calls to the outside services the manifest declares, through the account a person connected for the
// whole site, or through the visitor's own for a connector with "account_owner: visitor". The site
// never holds a password, token or key of those services: Dynamiq makes the call.
import type { Visitor } from "./identity.js";

// A refusal says why a call did not happen, or did not finish, in a sentence meant for a person.
// Show its message and, when there is one, its link: they say what to do, such as connecting an
// account or confirming a tool in the dashboard. A connector of visitors starts out refused for each
// of them: "not_connected" until they connect their account, and "not_agreed" when the site asks for
// more than they agreed to. The link leads to the page where they do that. Codes may be added, so
// treat an unknown one as a refusal too.
export type Refusal = {
  code:
    | "not_declared"
    | "not_confirmed"
    | "not_connected"
    | "not_agreed"
    | "limit_reached"
    | "duplicate_call"
    | "provider_error"
    | "answer_too_large"
    | "identity_required"
    | "identity_expired"
    | "identity_invalid"
    | "file_not_found"
    | "file_blocked"
    | "file_scan_pending"
    | "unreachable"
    | "outcome_unknown"
    | (string & {});
  message: string;
  url?: string;

  // What became of the call, when it got that far: "failed", "unknown", "succeeded" (for
  // "answer_too_large"), or, for "duplicate_call", what became of the first call with the key.
  // Without a status the call never ran. Otherwise check before repeating a call that changes
  // something.
  status?: string;

  // For "limit_reached": how many seconds to wait before calling again.
  retryAfter?: number;
};

export type CallResult<T = unknown> =
  | { ok: true; content: unknown; structuredContent: T | null }
  | { ok: false; refusal: Refusal };

export type CallOptions = {
  // The visitor the call is made for, so it is recorded under that person. A connector with
  // "account_owner: visitor" needs it, as it says whose account to use. Leave it out only for calls
  // the site makes on its own, such as a scheduled job, which can't use a visitor's account.
  visitor?: Visitor;

  // The same key for a retry of a call that changes something, such as sending an email, so that
  // it happens once. At most 255 characters.
  idempotencyKey?: string;

  // How long to wait for the answer. Defaults to 60 seconds.
  timeoutMs?: number;
};

// call asks the connector named in dynamiq.site.yaml to run one of its tools. It never throws for a
// refused or failed call: it returns the refusal, which the caller shows to the person.
export async function call<T = unknown>(
  connector: string,
  tool: string,
  input: Record<string, unknown> = {},
  options: CallOptions = {},
): Promise<CallResult<T>> {
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    Authorization: `Bearer ${process.env.DYNAMIQ_SITE_TOKEN ?? ""}`,
  };
  if (options.visitor) {
    headers["Dynamiq-Identity"] = options.visitor.token;
  }
  if (options.idempotencyKey) {
    headers["Idempotency-Key"] = options.idempotencyKey;
  }

  let response: Response;
  try {
    response = await fetch(new URL("/v1/call", process.env.DYNAMIQ_GATEWAY_URL), {
      method: "POST",
      headers,
      body: JSON.stringify({ connector_name: connector, tool, input }),
      signal: AbortSignal.timeout(options.timeoutMs ?? 60_000),
    });
  } catch (err) {
    // Only a refused connection means the call never left. After a timeout or a broken
    // connection the call may still finish, so don't repeat one that changes something blindly.
    const cause = (err as { cause?: { code?: string } }).cause;
    if (cause?.code === "ECONNREFUSED" || cause?.code === "ENOTFOUND") {
      return refused("unreachable", `The call to ${connector} could not be made.`);
    }
    return refused(
      "outcome_unknown",
      `The call to ${connector} got no answer. It may still have happened: check before trying again.`,
    );
  }

  const body = (await response.json().catch(() => null)) as
    | {
        data?: { content: unknown; structured_content: T | null };
        error?: { code?: string; message?: string; url?: string; status?: string };
      }
    | null;
  if (response.ok && body?.data) {
    return { ok: true, content: body.data.content, structuredContent: body.data.structured_content };
  }

  return { ok: false, refusal: refusalOf(response, body, `The call to ${connector}`) };
}

// refusalOf reads the refusal in an answer of Dynamiq. `what` failed when it holds none.
export function refusalOf(
  response: Response,
  body: { error?: { code?: string; message?: string; url?: string; status?: string } } | null,
  what: string,
): Refusal {
  return {
    code: body?.error?.code ?? "unknown",
    message: body?.error?.message ?? `${what} failed with HTTP ${response.status}.`,
    url: body?.error?.url || undefined,
    status: body?.error?.status || undefined,
    retryAfter: Number(response.headers.get("Retry-After")) || undefined,
  };
}

function refused(code: Refusal["code"], message: string): CallResult<never> {
  return { ok: false, refusal: { code, message } };
}
