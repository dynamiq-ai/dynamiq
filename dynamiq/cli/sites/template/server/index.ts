// The live site: the routes of app.ts and the pages that `npm run build` made from web/.
import { serve } from "@hono/node-server";
import { serveStatic } from "@hono/node-server/serve-static";

import { app } from "./app.js";
import { db } from "./db.js";

// Vite puts only files here whose names change with what is in them, so a browser never needs to ask
// for one again.
app.use(
  "/built/*",
  serveStatic({
    root: "./dist/web",
    onFound: (_path, c) => c.header("Cache-Control", "private, max-age=31536000, immutable"),
  }),
);
app.use("/*", serveStatic({ root: "./dist/web" }));
app.get("*", serveStatic({ path: "./dist/web/index.html" }));

const port = Number(process.env.PORT ?? 8080);
const server = serve({ fetch: app.fetch, port }, () => console.log(`Listening on port ${port}`));

// Dynamiq stops the old version only after visitors moved to the new one, then sends SIGTERM.
process.on("SIGTERM", () => {
  server.close(() => void db.end().then(() => process.exit(0)));
});
