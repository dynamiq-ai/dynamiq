// Who the visitor is. Dynamiq signs every request that reaches the site with the header
// Dynamiq-Identity, a token valid for a minute. Check it on every request: the site's address is
// reachable only through Dynamiq, but the check is what makes a forged header worthless.
import type { MiddlewareHandler } from "hono";
import { createRemoteJWKSet, errors, jwtVerify } from "jose";

export const IDENTITY_HEADER = "Dynamiq-Identity";

export type Visitor = {
  userId: string;
  email: string;
  name: string;
  orgId: string;

  // The header as it came, to pass on with calls to connected services made for this visitor.
  token: string;
};

// The keys are cached for 5 minutes, as their address asks, and fetched again when a token names
// a key that isn't among them. Each says which algorithm it is for, and no other is accepted, so
// this code names none and goes on working when Dynamiq changes it.
export const keys = createRemoteJWKSet(new URL(requiredEnv("DYNAMIQ_IDENTITY_KEYS_URL")), {
  cacheMaxAge: 5 * 60 * 1000,
  cooldownDuration: 30 * 1000,
});

export async function verifyIdentity(token: string): Promise<Visitor> {
  const { payload } = await jwtVerify(token, keys, {
    issuer: "dynamiq",
    audience: requiredEnv("DYNAMIQ_IDENTITY_AUDIENCE"),
    typ: "site-identity+jwt",
    requiredClaims: ["sub", "exp", "iat"],
    clockTolerance: 5,
  });
  return {
    userId: payload.sub!,
    email: String(payload.email ?? ""),
    name: String(payload.name ?? ""),
    orgId: String(payload.org_id ?? ""),
    token,
  };
}

// requireVisitor answers 401 to a request without a valid identity, and puts the visitor in
// c.get("visitor") for the rest.
export const requireVisitor: MiddlewareHandler<{ Variables: { visitor: Visitor } }> = async (c, next) => {
  const token = c.req.header(IDENTITY_HEADER);
  if (!token) {
    return c.json({ error: { code: "no_identity", message: "The request did not come through Dynamiq." } }, 401);
  }
  try {
    c.set("visitor", await verifyIdentity(token));
  } catch (err) {
    if (err instanceof errors.JOSEError) {
      return c.json({ error: { code: "invalid_identity", message: "The visitor's identity is not valid." } }, 401);
    }
    throw err;
  }
  await next();
};

export function requiredEnv(name: string): string {
  const value = process.env[name];
  if (!value) {
    throw new Error(`${name} is not set. Dynamiq sets it; run the site with "dynamiq site dev".`);
  }
  return value;
}
