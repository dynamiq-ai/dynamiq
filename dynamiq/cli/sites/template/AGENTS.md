# Working on a Dynamiq site

This folder is a site: a web app that Dynamiq runs for an organization, behind its sign-in. Visitors
are the organization's own people. The site has a Postgres database of its own and reaches outside
services only through accounts that people connected in the Dynamiq dashboard: one for the whole site,
or each visitor's own.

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

## Whose account a connector uses

Each connector in `dynamiq.site.yaml` uses one of two kinds of accounts:

- The site's own, unless the manifest says otherwise. A person who manages the site connects it once,
  and every visitor's calls go through it. Use it for what all visitors may see, such as a shared
  CRM.
- The visitor's, with `account_owner: visitor`. Each visitor connects theirs, and the site can use it
  only for them. Use it for what belongs to a person, such as their email, calendar or files, and
  when the service must hold each visitor to their own rights.

With the visitor's account:

- Pass the visitor of the request you are answering to every call. Without one it is refused with
  `identity_required`. An identity lasts a minute, so a scheduled job can't use a visitor's account.
- Expect `not_connected` at first, for every visitor. Show the refusal's message with its link as a
  button that opens in a new tab: the visitor connects the account there and agrees to what the site
  asks for. Let them try again when they come back.
- Expect `not_agreed` when a new version asks for another tool or a higher limit. Show it the same
  way.
- Never show one visitor what another one's account answered. If the site has to keep an answer,
  store the visitor's `userId` with it and read it back only for them.

Try all of these on this computer with `--fail CONNECTOR/TOOL=not_connected` and the other codes.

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
