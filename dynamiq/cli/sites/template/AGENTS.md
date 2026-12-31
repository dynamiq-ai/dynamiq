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

   Where there is no Docker, `dynamiq site dev --no-docker` runs the `dev` script of `package.json`
   instead. A change to a page shows at once, and one to the server within a second. A mistake is
   printed, and the site is back once you mended it. It needs `npm install`, `psql` and, when the site
   has a database, the address of an empty Postgres 18 database for this site alone, in `--database` or
   `DYNAMIQ_SITE_DEV_DATABASE`. Its login must be able to make others, as `postgres` can.

   Write a new SQL file in one go: it runs as soon as it is saved, and a change after that needs a start
   with `--reset`. This way doesn't show whether the `Dockerfile` builds or whether the site needs more
   than it gets live, such as the internet or a folder to write to. A push checks the build.
2. `dynamiq site push` uploads the code as a new version and waits for its checks and build. When it
   fails, it prints why and the end of the build log: fix that and push again.
3. `dynamiq site publish` puts the version that this folder pushed or pulled last live. `--version N`
   publishes another one, which is how a bad version is undone. Without a number it asks first when a
   newer version is live, and always when an SQL file could lose data. `--yes` answers those
   questions: use it only when the person you work for agreed to what was asked.
4. `dynamiq site status` shows the address, the live version, its problems and what waits for a
   person. `dynamiq site logs` shows what the site printed. `dynamiq site schedules` shows when each
   job runs next and how it went last.

The first time, `dynamiq site create --name "NAME"` makes the site and links this folder to it in
`.dynamiq/site.json`. Commit that file.

## Working on a site with others

- Run `dynamiq site pull` before you start. It brings the newest version into this folder and keeps
  what only you changed. `--version N` brings version N instead.
- When a file changed on both sides, the pull names it and writes nothing. Run it again with
  `--force`: it takes the version's copies and puts yours into a folder in `.dynamiq/local`, whose
  path it prints. Bring your changes from there back in.
- A push lists what changed since the version that this folder holds. Check that it names nothing you
  didn't mean to change.
- A push is refused when somebody pushed a version that this folder's code was not made from. Pull,
  and push again. `--force` replaces that version instead, and its changes are lost once yours is
  published. A job that pushes the main branch of a git repository needs it, since git decides there
  what is newest.
- A push is also refused when it would undo what a pull brought, for example after a git checkout. The
  message says how to get the changes back. When you meant to undo them, push with `--allow-undo`. The
  same goes for a file of the version that git ignores here: `git add --force FILE` keeps it.
- Both options drop another person's work. Ask the person you work for first, and never pass one of
  them to be safe: each answers only the question that a push asked.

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

## Files that visitors upload

Declare `files` with `max_size_mb` in `dynamiq.site.yaml`. A page then sends a file straight to
Dynamiq, which checks it for malware, and the site works with its ID:

1. The page calls `uploadFile` of `web/src/files.ts` and sends the ID it gets to a route of the site.
2. The route saves a record with the ID and keeps the file with `keepFile` of
   `server/dynamiq/files.ts`. Dynamiq deletes a file that isn't kept within a day.
3. From then on the site can show the file with `sendFile`, read it with `openFile`, delete it with
   `deleteFile` and hand it to a connected service.

```ts
// CREATE TABLE receipts (
//     id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
//     file_id uuid NOT NULL UNIQUE,
//     file_name text NOT NULL DEFAULT '',
//     owner_id text NOT NULL
// );
app.post("/api/receipts", async (c) => {
  const visitor = c.get("visitor");
  const { file_id } = await c.req.json<{ file_id?: unknown }>();
  if (!isFileID(file_id)) {
    return c.json({ error: { code: "invalid_file", message: "Choose a file." } }, 400);
  }
  const receipt = await inTransaction(async (client) => {
    // The same form can come twice.
    await client.query(
      "INSERT INTO receipts (file_id, owner_id) VALUES ($1, $2) ON CONFLICT (file_id) DO NOTHING",
      [file_id, visitor.userId],
    );
    const file = await keepFile(file_id, visitor);
    const { rows } = await client.query(
      "UPDATE receipts SET file_name = $2 WHERE file_id = $1 RETURNING id, file_name",
      [file_id, file.name],
    );
    return rows[0];
  });
  return c.json({ data: receipt }, 201);
});

app.get("/api/receipts/:id/file", async (c) => {
  const { rows } = await db.query(
    "SELECT file_id FROM receipts WHERE id = $1 AND owner_id = $2",
    [c.req.param("id"), c.get("visitor").userId],
  );
  return rows[0] ? sendFile(c, rows[0].file_id) : c.notFound();
});

app.delete("/api/receipts/:id", async (c) => {
  const found = await inTransaction(async (client) => {
    const { rows } = await client.query(
      "DELETE FROM receipts WHERE id = $1 AND owner_id = $2 RETURNING file_id",
      [c.req.param("id"), c.get("visitor").userId],
    );
    if (rows[0]) await deleteFile(rows[0].file_id);
    return rows.length > 0;
  });
  return found ? c.body(null, 204) : c.notFound();
});
```

- Dynamiq doesn't know who may see a file: the site decides. Before `sendFile`, `openFile`,
  `deleteFile` or a call with a file, look up its record, check that this visitor may use it, and take
  the file's ID from the record. Never take it from the request, but for `keepFile`, which refuses
  what another visitor uploaded.
- Save the record, keep the file, then commit, as above, so that no record is left without its file.
  Should the commit fail, the file is kept without a record, and sending the form again mends that.
- Delete the record, delete the file, then commit, as above. When a step fails, the record is still
  there and the visitor can try again. Files without a record take room that nobody sees.
- Give each file one record. If two records share a file, deleting one takes it from the other.
- Pass `max_size_mb` of the manifest to `uploadFile`, so that a file that is too large is refused before
  it is sent. Show the message of an error as it is. While a large file is on its way, show that.
- The type of a file comes from its content. Don't refuse a table only because its type is
  `text/plain`: a CSV file can have that one. This computer tells CSV and JSON by the name instead.
- To import a spreadsheet, open the file on the server and read it with a package from npm. Check every
  row before you save it, and say which ones are wrong.
- PDFs, pictures, sound, video and plain text open in the browser, and everything else is downloaded.
  Show a PDF in an `<iframe>`, never in an `<embed>` or `<object>`, and put a link next to it that opens
  the file in a new tab: Chrome shows no PDF in a frame while the site is a draft.
- To hand a file to a connected service, write `{ $file: ID }` where the tool takes a file, or the
  address of one. A call takes up to 10. When the tool has a field for the name of the file, fill it in
  too, as the service doesn't always learn it from the file. For Slack, call only
  `slack_complete_file_upload` with `file_id: { $file: ID }`, and declare only that one: Dynamiq does the
  steps before it.
- Only visitors can upload. What the site makes itself, such as a report, is the answer of a route.
- A file can have up to 128 MB, and all files of a site 10 GB together.

`dynamiq site dev` keeps the files in `.dynamiq/local/files` and doesn't check them for malware. Try
what the page shows after a refusal with `--fail upload=file_blocked` and the other codes.

## Jobs at certain times

For work that nobody waits for, such as a report every morning, declare a schedule in
`dynamiq.site.yaml` and add a route with its name to `server/schedules.ts`. Dynamiq then sends
`POST /_dynamiq/schedules/NAME` to the live site whenever it is due. Never use a timer in the code
instead: the site can be stopped and started at any time.

- Finish the work before you answer, within 5 minutes. A status from 200 to 299 says that it is done.
  Any other status, or no answer, is a failed run, which the dashboard shows. Print why to the log,
  as what the site answers isn't kept.
- A failed run isn't tried again: the next one comes at its next time. Write the job so that it picks
  up what an earlier run left undone, for example by asking the database what is still to do.
- One run of a schedule goes on at a time. A run that is due while the one before still goes on is
  skipped, and nothing runs while the site is paused.
- There is no visitor, so a job uses only the site's own accounts, never one of a visitor. Pass the
  run's `id` as part of the idempotency key of a call that changes something.
- `cron` is read in `timezone`. Ask the person which time zone they mean instead of assuming UTC.

Try a job with `dynamiq site run-schedule NAME --local` while `dynamiq site dev` runs. Without
`--local` it runs on the live site.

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
- Don't add routes under `/_dynamiq/` but those of schedules: Dynamiq answers the others itself.
- When a call is refused, show the refusal's message and link to the person as they are, and don't
  retry on your own. A `limit_reached` says how long to wait. After `outcome_unknown` the call may
  have happened: check before repeating one that changes something.
- Pass the visitor to `call` when a call is made for them, and an idempotency key for a call that
  changes something, such as sending an email.
- When a command answers with a link to the dashboard, such as to connect an account or confirm a
  tool, give it to the person instead of working around it.
- Never put a secret in the code: a push that holds one is refused, with the file and line.
