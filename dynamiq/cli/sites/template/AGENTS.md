# Working on a Dynamiq site

This folder is a site: a web app that Dynamiq runs for an organization, behind its sign-in. Visitors
are the organization's own people. The site has a Postgres database of its own and reaches outside
services only through the accounts a person connected to it in the Dynamiq dashboard.

## Commands

Run them in this order. Each exits with a non-zero code when it fails. `push`, `publish` and
`status` take `--json` for output a program can read.

1. `dynamiq site dev` runs the site on this computer the way Dynamiq runs it, at
   http://localhost:8080. Use it to try every change; `--watch` builds again when a file changes.
   It needs Docker. Calls to connected services are answered from `samples/CONNECTOR/TOOL.json`,
   which holds `{"content": ..., "structured_content": ...}`: add one for every tool the site
   calls. `--fail CONNECTOR/TOOL=CODE` makes a tool fail, to try how the site shows a refusal.
2. `dynamiq site push` uploads the code as a new version and waits for its checks and build. When it
   fails, it prints why and the end of the build log: fix that and push again.
3. `dynamiq site publish` puts the newest built version live. `--version N` publishes an earlier one,
   which is how a bad version is undone.
4. `dynamiq site status` shows the address, the live version, its problems and what waits for a
   person. `dynamiq site logs` shows what the site printed.

The first time, `dynamiq site create --name "NAME"` makes the site and links this folder to it in
`.dynamiq/site.json`. Commit that file.

## What the site can rely on

- It runs from its `Dockerfile`, built for linux/amd64, as user 1000, with only `/tmp` writable and
  1 GiB of memory. It listens on the port in `PORT`, which is 8080.
- `runtime.health` in `dynamiq.site.yaml` is a path that answers with a success once the site can
  serve. It is asked without an identity.
- Every request of a visitor carries the header `Dynamiq-Identity`, a token that says who the visitor
  is. `server/dynamiq/identity.ts` checks it. Check it on every request but the health page.
- `DATABASE_URL` points to the site's database. Its login may read and write rows but not change
  tables: tables change only through the SQL files in `migrations/`.
- `server/dynamiq/mediator.ts` calls the tools of the connectors the manifest declares. The site
  never holds a password, token or key of those services.
- The site has no other way out to the internet, and its pages may load nothing from other
  addresses.

## Rules that break the site when missed

- Declare every tool in `dynamiq.site.yaml` before the code calls it, with a `max_per_minute`. Never
  ask the person for a password, token or key of a service: a person connects the account in the
  dashboard.
- Change the database only with a new SQL file, numbered after the last one with as many digits,
  such as `0002_add_due_date.sql`. Never edit or delete a file that ran. Don't write `BEGIN` or
  `COMMIT`: all new files run in one transaction.
- Use only cookies whose names start with `__Host-`. Dynamiq drops every other cookie.
- Load scripts, styles, pictures and fonts from the site itself. Pages may not load anything from
  other addresses, and `eval` doesn't run.
- Don't use paths under `/_dynamiq/`: Dynamiq answers them itself.
- When a call is refused, show the refusal's message and link to the person as they are, and don't
  retry on your own. A `limit_reached` says how long to wait. After `outcome_unknown` the call may
  have happened: check before repeating one that changes something.
- Pass the visitor to `call` when a call is made for them, and an idempotency key for a call that
  changes something, such as sending an email.
- When a command answers with a link to the dashboard, such as to connect an account or confirm a
  tool, give it to the person instead of working around it.
- Never put a secret in the code: a push that holds one is refused, with the file and line.
