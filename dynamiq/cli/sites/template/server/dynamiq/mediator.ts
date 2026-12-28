// Calls to the outside services the manifest declares, through the accounts a person connected to
// the site. The site never holds a password, token or key of those services: Dynamiq makes the call.
import type { Visitor } from "./identity.js";

// A refusal says why a call did not happen, or did not finish, in a sentence meant for a person.
// Show its message and, when there is one, its link: they say what to do, such as connecting an
// account or confirming a tool in the dashboard. Codes may be added, so treat an unknown one as a
// refusal too.
export type Refusal = {
  code:
    | "not_declared"
    | "not_confirmed"
    | "not_connected"
    | "limit_reached"
    | "duplicate_call"
    | "provider_error"
    | "answer_too_large"
    | "identity_expired"
    | "identity_invalid"
    | "unreachable"
    | (string & {});
  message: string;
  url?: string;

  // For "limit_reached": how many seconds to wait before calling again.
  retryAfter?: number;
};

export type CallResult<T = unknown> =
  | { ok: true; content: unknown; structuredContent: T }
  | { ok: false; refusal: Refusal };

export type CallOptions = {
  // The visitor the call is made for, so it is recorded under that person. Leave it out for calls
  // the site makes on its own, such as a scheduled job.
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
    return refused("unreachable", `The call to ${connector} could not be made: ${(err as Error).message}`);
  }

  const body = (await response.json().catch(() => null)) as
    | { data?: { content: unknown; structured_content: T }; error?: { code?: string; message?: string; url?: string } }
    | null;
  if (response.ok && body?.data) {
    return { ok: true, content: body.data.content, structuredContent: body.data.structured_content };
  }

  const error = body?.error;
  const retryAfter = Number(response.headers.get("Retry-After")) || undefined;
  return {
    ok: false,
    refusal: {
      code: error?.code ?? "unknown",
      message: error?.message ?? `The call to ${connector} failed with HTTP ${response.status}.`,
      url: error?.url || undefined,
      retryAfter,
    },
  };
}

function refused(code: Refusal["code"], message: string): CallResult<never> {
  return { ok: false, refusal: { code, message } };
}
