// The site while you work on it, which `dynamiq site dev --no-docker` starts with `npm run dev`: the
// routes of app.ts, and the pages straight from web/ through Vite, which shows a change in an open page
// at once. A live site never runs this file.
import { createAdaptorServer, type HttpBindings } from "@hono/node-server";
import { RESPONSE_ALREADY_SENT } from "@hono/node-server/utils/response";
import type { Context } from "hono";
import type { IncomingMessage, Server } from "node:http";
import { createServer } from "vite";

import { app } from "./app.js";
import { requiredEnv } from "./dynamiq/identity.js";

const server = createAdaptorServer({
  fetch: async (request, env) => {
    const response = await app.fetch(request, env);
    return (env as HttpBindings).outgoing.headersSent ? RESPONSE_ALREADY_SENT : response;
  },
  // Vite takes only its own WebSockets. Without this, others would wait for an answer forever, unless
  // the site listens for them itself.
  serverOptions: {
    shouldUpgradeCallback: (req: IncomingMessage) => isVites(req) || server.listenerCount("upgrade") > 1,
  },
}) as Server;

const vite = await createServer({
  server: {
    middlewareMode: true,
    // Vite tells open pages about changes on the site's own port, the only one a browser reaches.
    hmr: { server },
    // The address the site is opened at. Vite refuses others, so that no other website can read it.
    allowedHosts: [new URL(requiredEnv("DYNAMIQ_DEV_URL")).hostname],
  },
});

function isVites({ headers, url }: IncomingMessage): boolean {
  const protocol = headers["sec-websocket-protocol"] ?? "";
  return ["vite-hmr", "vite-ping"].includes(protocol) && url?.split("?")[0] === vite.config.base;
}

app.use("*", (c: Context) => {
  const { incoming, outgoing } = c.env as HttpBindings;
  return new Promise<Response>((resolve, reject) => {
    outgoing.once("close", () => resolve(RESPONSE_ALREADY_SENT));
    vite.middlewares(incoming, outgoing, (err?: unknown) => (err ? reject(err) : resolve(c.notFound())));
  });
});

// Only the local edge calls it, from this computer.
const port = Number(process.env.PORT);
server.listen(port, "127.0.0.1", () => console.log(`Listening on port ${port}`));
