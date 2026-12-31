# My site

A site that Dynamiq runs: React pages, a TypeScript server on Node with Hono, and Postgres.

- `server/` is the server: the health page, the API the pages call, and the pages themselves.
- `server/schedules.ts` holds the jobs that Dynamiq starts at certain times.
- `server/dynamiq/` checks who the visitor is and calls connected services. It is your code now.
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
