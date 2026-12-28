// What the site does at the times that dynamiq.site.yaml asks for: one route for each schedule, by its
// name. Dynamiq calls it when the schedule is due, without a visitor.
//
// Finish the work before you answer, within 5 minutes. A status from 200 to 299 says that it is done,
// and any other that it failed. Dynamiq doesn't try a failed run again.
import { Hono } from "hono";

import { requireRun, type ScheduledRun } from "./dynamiq/schedule.js";

export const schedules = new Hono<{ Variables: { run: ScheduledRun } }>();

schedules.use("*", requireRun);

// An example, which also needs this import above:
// import { db } from "./db.js";
//
// schedules.post("/clean-up", async (c) => {
//   await db.query("DELETE FROM items WHERE created_at < now() - interval '1 year'");
//   return c.body(null, 204);
// });
