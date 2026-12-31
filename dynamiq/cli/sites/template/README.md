# My site

A site that Dynamiq runs: React pages, a TypeScript server on Node with Hono, and Postgres.

- `server/app.ts` holds the routes: the health page and the API the pages call. `server/index.ts` starts
  the live site and `server/dev.ts` the one you work on.
- `server/schedules.ts` holds the jobs that Dynamiq starts at certain times.
- `server/dynamiq/` checks who the visitor is, keeps the files that visitors upload and calls connected
  services. It is your code now.
- `web/` holds the pages.
- `migrations/` holds the SQL files that change the database, each run once.
- `dynamiq.site.yaml` says how Dynamiq runs the site and what it may reach.

```sh
npm install
dynamiq site dev
dynamiq site create --name "My site"
dynamiq site push
dynamiq site publish
```

`AGENTS.md` tells AI tools such as Claude Code and Codex how to work on the site.
