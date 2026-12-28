// Which run of a schedule Dynamiq calls the site for. The header Dynamiq-Schedule says it, in a token
// valid for a minute and signed like the identity of a visitor. No visitor can reach the paths of
// schedules, and the check is what makes a forged header worthless.
import type { MiddlewareHandler } from "hono";
import { errors, jwtVerify } from "jose";

import { keys, requiredEnv } from "./identity.js";

export const SCHEDULE_HEADER = "Dynamiq-Schedule";

export type ScheduledRun = {
  // Different for every run. Good as an idempotency key for a call that changes something.
  id: string;

  // The name in dynamiq.site.yaml.
  schedule: string;

  // When the run was due, or when a person asked for it. The run starts a few seconds later.
  scheduledFor: Date;
};

export async function verifyRun(token: string): Promise<ScheduledRun> {
  const { payload } = await jwtVerify(token, keys, {
    issuer: "dynamiq",
    audience: requiredEnv("DYNAMIQ_IDENTITY_AUDIENCE"),
    algorithms: ["ES256"],
    typ: "site-schedule+jwt",
    requiredClaims: ["jti", "schedule", "scheduled_for", "exp", "iat"],
    clockTolerance: 5,
  });
  return {
    id: payload.jti!,
    schedule: String(payload.schedule),
    scheduledFor: new Date(String(payload.scheduled_for)),
  };
}

// requireRun answers 401 to a request that is not a run of the schedule in its path, and puts the run
// in c.get("run") for the rest.
export const requireRun: MiddlewareHandler<{ Variables: { run: ScheduledRun } }> = async (c, next) => {
  const token = c.req.header(SCHEDULE_HEADER);
  if (!token) {
    return c.json({ error: { code: "no_run", message: "The request did not come from Dynamiq." } }, 401);
  }
  let run: ScheduledRun;
  try {
    run = await verifyRun(token);
  } catch (err) {
    if (err instanceof errors.JOSEError) {
      return c.json({ error: { code: "invalid_run", message: "The run is not valid." } }, 401);
    }
    throw err;
  }
  if (c.req.path !== `/_dynamiq/schedules/${run.schedule}`) {
    return c.json({ error: { code: "invalid_run", message: "The run is of another schedule." } }, 401);
  }
  c.set("run", run);
  await next();
};
