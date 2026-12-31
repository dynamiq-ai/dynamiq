import { serve } from "@hono/node-server";
import { serveStatic } from "@hono/node-server/serve-static";
import { Hono } from "hono";

import { db } from "./db.js";
import { requireVisitor, type Visitor } from "./dynamiq/identity.js";
import { schedules } from "./schedules.js";

const app = new Hono<{ Variables: { visitor: Visitor } }>();

// The health page answers without an identity, as Dynamiq asks for it before visitors come.
app.get("/healthz", async (c) => {
  await db.query("SELECT 1");
  return c.text("ok");
});

// Nobody visits these, so they come before the check of the visitor. A schedule without a route gets
// 404, which the dashboard explains.
app.route("/_dynamiq/schedules", schedules);
app.all("/_dynamiq/*", (c) => c.notFound());

app.use("*", requireVisitor);

app.get("/api/me", (c) => {
  const { name, email } = c.get("visitor");
  return c.json({ data: { name, email } });
});

app.get("/api/items", async (c) => {
  const { rows } = await db.query(
    "SELECT id, text, created_by_email, created_at FROM items ORDER BY created_at DESC LIMIT 100",
  );
  return c.json({ data: rows });
});

app.post("/api/items", async (c) => {
  const body = await c.req.json<{ text?: unknown }>().catch(() => ({ text: undefined }));
  const text = typeof body.text === "string" ? body.text.trim() : "";
  if (text.length < 1 || text.length > 500) {
    return c.json({ error: { code: "invalid_text", message: "Write between 1 and 500 characters." } }, 400);
  }
  const { rows } = await db.query(
    "INSERT INTO items (text, created_by_email) VALUES ($1, $2) RETURNING id, text, created_by_email, created_at",
    [text, c.get("visitor").email],
  );
  return c.json({ data: rows[0] }, 201);
});

app.use("/*", serveStatic({ root: "./dist/web" }));
app.get("*", serveStatic({ path: "./dist/web/index.html" }));

app.onError((err, c) => {
  console.error(err);
  return c.json({ error: { code: "internal", message: "Something went wrong." } }, 500);
});

const port = Number(process.env.PORT ?? 8080);
const server = serve({ fetch: app.fetch, port }, () => console.log(`Listening on port ${port}`));

// Dynamiq stops the old version only after visitors moved to the new one, then sends SIGTERM.
process.on("SIGTERM", () => {
  server.close(() => void db.end().then(() => process.exit(0)));
});
