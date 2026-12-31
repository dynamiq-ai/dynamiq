"""`dynamiq site`: start a site, push its code, publish it and watch it.

Every command but logs, open and guide takes --json, which prints only JSON on stdout; what a
person reads while a command waits goes to stderr. A command that fails exits with 1 and prints
the error on stderr; push and publish still print the failed version or publish as JSON when
asked to.
"""

import contextlib
import json
import os
import queue
import shlex
import shutil
import signal
import subprocess  # nosec B404
import tempfile
import threading
import time
import webbrowser
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import click
import requests

from dynamiq.cli.client import ApiClient, ok
from dynamiq.cli.commands.context import with_api_and_settings
from dynamiq.cli.commands.workflow import require_project
from dynamiq.cli.config import Settings
from dynamiq.cli.sites import local, pull
from dynamiq.cli.sites.link import MANIFEST_FILE, find_root, read_site_id, resolve_site_id, write_link
from dynamiq.cli.sites.local import plain
from dynamiq.cli.sites.scaffold import TemplateError, copy_template, guide
from dynamiq.cli.sites.source import SourceError, list_files, pack
from dynamiq.cli.sites.state import (
    LOCAL_FOLDER,
    VERSION_FILE,
    Busy,
    Digests,
    Held,
    Pull,
    State,
    add_replaced,
    local_folder,
    locked,
    read_state,
    write_state,
)

site = click.Group(name="site", help="Build, publish and watch sites.")

POLL_SECONDS = 2.0
BUILD_TIMEOUT_SECONDS = 20 * 60
PUBLISH_TIMEOUT_SECONDS = 20 * 60
# Longer than Dynamiq waits to start a run, 10 minutes, and for the site to end it, 5 minutes.
RUN_TIMEOUT_SECONDS = 17 * 60
UPLOAD_TIMEOUT_SECONDS = 10 * 60
PAGE_SIZE = 100
# How long `logs` waits for another line before it stops, when it doesn't follow.
LOG_IDLE_SECONDS = 3.0
# Without --follow, how long to wait for a log's first line, and how long to read it at most: the
# log of a site that keeps printing never pauses.
LOG_FIRST_SECONDS = 15.0
LOG_READ_SECONDS = 10.0
LOG_TAIL_LINES = 60

VERSION_ENDED = ("ready", "failed")
DEPLOYMENT_ENDED = ("succeeded", "failed", "canceled")
RUN_ENDED = ("succeeded", "failed", "skipped", "unknown")
RUN_FAILURES = {
    "failed": "failed",
    "skipped": "was skipped",
    "unknown": "was lost, and may have done its work",
}

SITE_VARIABLE = "DYNAMIQ_SITE_ID"

site_option = click.option(
    "--site",
    "site_id",
    envvar=SITE_VARIABLE,
    help="The site to act on. Defaults to the one this folder is linked to.",
)
json_option = click.option("--json", "as_json", is_flag=True, help="Print the result as JSON.")


class ApiError(click.ClickException):
    """A refusal of the API, with its code, so --json can print it."""

    def __init__(self, response, doing: str) -> None:
        body = _body(response)
        error = body.get("error") if isinstance(body.get("error"), dict) else {}
        self.code = error.get("code")
        self.status = response.status_code
        message = error.get("message") or response.text.strip()[:500] or f"HTTP {response.status_code}"
        super().__init__(f"Could not {doing}: {message}")


def _body(response) -> dict[str, Any]:
    try:
        body = response.json()
    except ValueError:
        return {}
    return body if isinstance(body, dict) else {}


def _data(response, doing: str) -> Any:
    if not ok(response):
        raise ApiError(response, doing)
    return _body(response).get("data")


def _say(message: str) -> None:
    click.echo(message, err=True)


def _print(as_json: bool, data: Any, human: Callable[[Any], None]) -> None:
    if as_json:
        click.echo(json.dumps(data, indent=2, ensure_ascii=False))
    else:
        human(data)


def _site_id(site_id: str | None) -> str:
    return resolve_site_id(site_id, find_root())


def _dashboard_url(settings: Settings, path: str) -> str | None:
    """The dashboard's address for `path`, when the API's address follows the "api." pattern."""
    parts = urlsplit(settings.api_host or "")
    host = parts.hostname or ""
    if not host.startswith("api."):
        return None
    netloc = "app." + parts.netloc.removeprefix("api.")
    return urlunsplit((parts.scheme, netloc, path, "", ""))


def _wait(api: ApiClient, path: str, ended: tuple[str, ...], timeout: float, doing: str) -> dict:
    """Polls `path` until its status is one of `ended`, saying each new status on stderr."""
    return _wait_for(lambda: _data(api.get(path), doing), ended, timeout)


def _wait_for(read: Callable[[], dict], ended: tuple[str, ...], timeout: float) -> dict:
    deadline = time.monotonic() + timeout
    last = None
    while True:
        data = read()
        status = data.get("status")
        if status != last:
            _say(f"  {status}")
            last = status
        if status in ended:
            return data
        if time.monotonic() > deadline:
            raise click.ClickException(f"Gave up waiting after {int(timeout // 60)} minutes; it is still {status}.")
        time.sleep(POLL_SECONDS)


def _list(api: ApiClient, path: str, params: dict | None, doing: str, limit: int | None = None) -> list[dict]:
    """Reads pages until `limit` items, or every page when `limit` is None."""
    items: list[dict] = []
    page = 1
    while limit is None or len(items) < limit:
        batch = _data(api.get(path, params={**(params or {}), "page": page, "page_size": PAGE_SIZE}), doing) or []
        items.extend(batch)
        if len(batch) < PAGE_SIZE:
            break
        page += 1
    return items if limit is None else items[:limit]


def _log_lines(api: ApiClient, path: str, follow: bool):
    """Yields a log's lines as they come. The server sends no charset, so the lines are decoded as
    UTF-8 here rather than as requests would guess.

    Without `follow` it stops once no line has come for a moment or after LOG_READ_SECONDS, since
    the log of something that still runs never ends. An empty log gives no lines.
    """
    if not follow:
        yield from _log_snapshot(api, path)
        return
    try:
        response = api.stream(path, timeout=None)
    except requests.RequestException as exc:
        raise click.ClickException(f"Could not read the log: {exc}") from exc
    try:
        if not ok(response):
            raise ApiError(response, "read the log")
        for line in response.iter_lines():
            yield line.decode("utf-8", errors="replace")
    except (requests.ConnectionError, requests.exceptions.ChunkedEncodingError) as exc:
        raise click.ClickException("The log stopped: the connection was lost.") from exc
    finally:
        response.close()


_END = object()


def _log_snapshot(api: ApiClient, path: str):
    # The log is read in a thread, so that its pauses can be timed whether the server has answered
    # yet or not: it answers with the first line.
    lines: queue.Queue = queue.Queue()
    opened: dict = {}

    def read() -> None:
        try:
            response = api.stream(path, timeout=None)
            opened["response"] = response
            if not ok(response):
                lines.put(ApiError(response, "read the log"))
                return
            with response:
                for line in response.iter_lines():
                    lines.put(line)
        except requests.RequestException as exc:
            lines.put(exc)
        finally:
            lines.put(_END)

    threading.Thread(target=read, daemon=True).start()
    wait, deadline, started = LOG_FIRST_SECONDS, None, False
    try:
        while wait > 0:
            try:
                item = lines.get(timeout=wait)
            except queue.Empty:
                return
            if item is _END:
                return
            if isinstance(item, ApiError):
                raise item
            if isinstance(item, Exception):
                if started:
                    return
                raise click.ClickException(f"Could not read the log: {item}") from item
            started = True
            yield item.decode("utf-8", errors="replace")
            now = time.monotonic()
            deadline = deadline or now + LOG_READ_SECONDS
            wait = min(LOG_IDLE_SECONDS, deadline - now)
    finally:
        response = opened.get("response")
        if response is not None:
            # close() would wait for the read in the thread, and so for the next line of a quiet
            # site. This ends that read, and fails when the log has ended by itself.
            with contextlib.suppress(OSError, RuntimeError, ValueError):
                response.raw.shutdown()


def _log_tail(api: ApiClient, path: str) -> str:
    try:
        lines = list(_log_lines(api, path, follow=False))
    except click.ClickException:
        return ""
    return "\n".join(lines[-LOG_TAIL_LINES:])


@site.command("init")
@click.argument("folder", type=click.Path(file_okay=False, path_type=Path), default=".")
@json_option
def init_site(folder: Path, as_json: bool):
    """Start a site from the template in FOLDER, a new or empty folder. Needs no network."""
    try:
        written = copy_template(folder)
    except TemplateError as exc:
        raise click.ClickException(str(exc)) from exc

    def human(_):
        click.echo(f"Started a site in {folder}.")
        click.echo("Next:")
        if folder.resolve() != Path.cwd():
            click.echo(f"  cd {shlex.quote(str(folder))}")
        click.echo("  npm install")
        click.echo('  dynamiq site create --name "My site"')
        click.echo("  dynamiq site push")
        click.echo("  dynamiq site publish")
        click.echo("AGENTS.md tells AI tools such as Claude Code and Codex how to work on it.")

    _print(as_json, {"folder": str(folder.resolve()), "files": written}, human)


@site.command("guide")
def site_guide():
    """Print the guide for AI tools, for code that didn't start from the template."""
    click.echo(guide(), nl=False)


@site.command("dev")
@click.option("--port", type=int, default=8080, show_default=True, help="The port on localhost to open the site at.")
@click.option(
    "--as",
    "visitor",
    default=None,
    metavar="EMAIL",
    help='Show the site to this person, as "ada@example.com" or "Ada Lovelace <ada@example.com>". Defaults to you, '
    "as git knows you.",
)
@click.option(
    "--fail",
    "failures",
    multiple=True,
    metavar="CONNECTOR/TOOL=CODE",
    help="Make a tool's calls fail with this code. upload=CODE makes the uploads of files fail.",
)
@click.option("--reset", is_flag=True, help="Start from an empty database and without the files uploaded before.")
@click.option("--watch", is_flag=True, help="Build and start again when a file changes.")
@click.option(
    "--no-docker", is_flag=True, help="Run the site's own dev script instead. See above for what it leaves out."
)
@click.option(
    "--database",
    envvar=plain.DATABASE_ENV,
    metavar="URL",
    help="With --no-docker: an empty Postgres database, used for nothing else, with a login such as postgres that may "
    f"make others. Can also be given in {plain.DATABASE_ENV}.",
)
@click.option("--host", default=None, help="With --no-docker: the address to listen on.  [default: 127.0.0.1]")
@click.option(
    "--url", default=None, help="With --no-docker: where browsers open the site, when something passes them on to it."
)
def dev_site(
    port: int,
    visitor: str | None,
    failures: tuple[str, ...],
    reset: bool,
    watch: bool,
    no_docker: bool,
    database: str | None,
    host: str | None,
    url: str | None,
):
    """Run the site on this computer the way Dynamiq runs it. Needs Docker.

    The site is built from its Dockerfile out of the files a push uploads, and runs with a live
    site's limits on a network with no way out to the internet. Its SQL files run on a local
    Postgres. A local edge signs Dynamiq-Identity for you and applies the browser policy and the
    cookie rule; calls to connected services are answered from samples/CONNECTOR/TOOL.json.

    With --no-docker, the site runs through the "dev" script of its package.json, and a change shows
    at once. This needs Node.js and psql, and it leaves out part of what Docker shows: the site is not
    built from its Dockerfile, runs with your rights, may write files and reaches the internet. So run
    it once in Docker, or push it, before you rely on it.
    """
    root = find_root()
    if not (root / MANIFEST_FILE).is_file():
        raise click.ClickException(f"There is no {MANIFEST_FILE} in {root}.")
    if not no_docker and (host or url):
        raise click.UsageError("--host and --url work only with --no-docker.")
    try:
        shared = {
            "root": root,
            "port": port,
            "visitor": local.parse_visitor(visitor) if visitor else local.default_visitor(),
            "failures": local.parse_failures(failures),
        }
        if no_docker:
            run = plain.PlainRun(
                **shared, host=host or plain.LOCALHOST, public_url=url, database_url=database, reset=reset
            )
        else:
            run = local.Run(**shared)
        run.lock()
    except local.DevError as exc:
        raise click.ClickException(str(exc)) from exc

    # Ctrl+C, closing the terminal or a kill all stop what runs.
    for number in _STOP_SIGNALS:
        signal.signal(number, _interrupt)

    streams: list = []
    try:
        if no_docker:
            _run_plainly(run)
        else:
            _run_in_docker(run, streams, reset, watch)
    except KeyboardInterrupt:
        pass
    except (local.DevError, SourceError) as exc:
        raise click.ClickException(str(exc)) from exc
    finally:
        _ignore_stop_signals()
        _say("\nStopping")
        for stream in streams:
            stream.terminate()
        run.stop()


def _run_in_docker(run: local.Run, streams: list, reset: bool, watch: bool) -> None:
    if reset:
        run.reset()
    _say("Starting the database and the edge")
    run.start()
    streams.append(_follow(run.output(run.edge), "dynamiq"))
    _start_site(run, streams, run.manifest)
    _say_where(run)
    known = local.snapshot(run.root) if watch else {}
    while True:
        time.sleep(1)
        if not run.running(run.edge):
            raise click.ClickException("The edge stopped. Its output above says why.")
        if run.manifest.migrations is not None and not run.running(run.db):
            raise click.ClickException("The database stopped. Run with --reset to start it over.")
        if watch:
            now = local.snapshot(run.root)
            if now != known:
                known = now
                _say("\nA file changed: building again")
                try:
                    _start_site(run, streams, local.read_manifest(run.root))
                    _say(f"The site is at {run.url} again.")
                except (local.DevError, SourceError) as exc:
                    _say(str(exc))
                    _say("Waiting for the next change.")
        elif not run.running(run.site):
            raise click.ClickException("The site stopped. Its output above says why.")


def _run_plainly(run: plain.PlainRun) -> None:
    """Keeps the site running until it is stopped. A mistake in the code, in an SQL file or in the
    manifest is only shown: whoever works on the site mends it while this goes on."""
    run.start()
    _follow(run.edge, "dynamiq")
    settings = _Watch(run.snapshot)
    code = None
    try:
        _update_plainly(run)
    except (plain.DatabaseError, plain.ReplacedError):
        raise
    except local.DevError as exc:
        _say(f"{exc}\nWaiting for the next change.")
    if run.database and run.database.opened and run.database.version != plain.POSTGRES_VERSION:
        _say(f"This is Postgres {run.database.version}, and a live site has Postgres {plain.POSTGRES_VERSION}.")
    _say_where(run)
    while True:
        time.sleep(1)
        run.copy.require()
        if not run.running(run.edge):
            raise click.ClickException("The edge stopped. Its output above says why.")
        if run.running(run.site):
            code = None
        elif run.site is not None and code is None:
            _say("The site stopped. Its output above says why. It starts again when a file changes.")
            code = _Watch(run.code_snapshot, run.started_from)
        if settings.changed() or (code and code.changed()):
            _say("\nA file changed")
            try:
                _update_plainly(run)
            except plain.ReplacedError:
                raise
            except local.DevError as exc:
                _say(f"{exc}\nWaiting for the next change.")


class _Watch:
    """Notices a change of files once it has settled: an SQL file that somebody is still writing must
    not run, as it runs only once. `known` is what they are compared with first, by default what they
    are now."""

    def __init__(self, take: Callable[[], dict], known: dict | None = None) -> None:
        self._take = take
        self._seen = take()
        self._known = self._seen if known is None else known

    def changed(self) -> bool:
        now = self._take()
        if now != self._seen:
            self._seen = now
            return False
        if now == self._known:
            return False
        self._known = now
        return True


def _update_plainly(run: plain.PlainRun) -> None:
    before = run.site
    for name in run.update(local.read_manifest(run.root)):
        _say(f"Ran {name}")
    while run.undeleted:
        _say(f"Some files uploaded before could not be deleted. Delete {run.undeleted.pop()} yourself.")
    if run.site is not before:
        _follow(run.site, "site")
    _wait_until_healthy(run, seconds=20)


def _say_where(run: local.BaseRun) -> None:
    _say(f"\nThe site is at {run.url}, seen by {run.visitor.email}. Press Ctrl+C to stop.\n")
    for name in run.manifest.schedules:
        _say(f"Try the schedule {name} with `dynamiq site run-schedule {name} --local`.")


_STOP_SIGNALS = [s for s in (signal.SIGINT, signal.SIGTERM, getattr(signal, "SIGHUP", None)) if s is not None]


def _interrupt(number, frame):
    # A stop often comes twice, as Ctrl+C reaches every process of the terminal, uv among them, and
    # uv passes it on. Only the first may interrupt, so that the cleanup runs to the end.
    _ignore_stop_signals()
    raise KeyboardInterrupt


def _ignore_stop_signals() -> None:
    for number in _STOP_SIGNALS:
        signal.signal(number, signal.SIG_IGN)


def _start_site(run, streams: list, manifest) -> None:
    _say("Building the site for linux/amd64")
    for name in run.update(manifest):
        _say(f"Ran {name}")
    streams.append(_follow(run.output(run.site), "site"))
    _wait_until_healthy(run, seconds=120)


def _wait_until_healthy(run, seconds: int) -> None:
    deadline = time.monotonic() + seconds
    while not run.healthy():
        if not run.running(run.site):
            raise local.DevError("The site stopped before its health page answered. Its output above says why.")
        if time.monotonic() > deadline:
            raise local.DevError(f"The health page {run.manifest.health} did not answer within {seconds} seconds.")
        time.sleep(1)


def _follow(process: subprocess.Popen, label: str) -> subprocess.Popen:
    """Prints what the process writes, with the label in front, until it ends."""

    def pump():
        for line in process.stdout:
            # Read on when nobody reads the output any more, or the process would wait for it forever.
            with contextlib.suppress(OSError):
                click.echo(f"{label} | {line.rstrip()}")

    threading.Thread(target=pump, daemon=True).start()
    return process


@site.command("list")
@json_option
@with_api_and_settings
def list_sites(*, api: ApiClient, settings: Settings, as_json: bool):
    """List the sites of the current project."""
    sites = _list(api, "/v1/sites", {"project_id": require_project(settings)}, "list the sites")

    def human(items):
        if not items:
            _say("The project has no sites.")
        for s in items:
            live = s.get("live_version") or {}
            click.echo(f"{s['id']}  {s['name']}  {s['status']}  v{live.get('version', '-')}  {s['url']}")

    _print(as_json, sites, human)


@site.command("create")
@click.option("--name", required=True, help="The site's name, shown in the dashboard.")
@json_option
@with_api_and_settings
def create_site(*, api: ApiClient, settings: Settings, name: str, as_json: bool):
    """Create a site in the current project and link this folder to it."""
    root = find_root()
    linked = read_site_id(root)
    if linked:
        raise click.ClickException(
            f"This folder is linked to site {linked} already. Link it to another with `dynamiq site link`."
        )
    data = _data(api.post("/v1/sites", json={"project_id": require_project(settings), "name": name}), "create the site")
    path = write_link(root, data["id"])

    def human(s):
        click.echo(f"Created site {s['name']} ({s['id']}), linked in {path}.")
        click.echo(f"It will open at {s['url']} once you publish a version.")

    _print(as_json, data, human)


@site.command("link")
@click.argument("site_id")
@json_option
@with_api_and_settings
def link_site(*, api: ApiClient, settings: Settings, site_id: str, as_json: bool):
    """Link this folder to a site that exists."""
    data = _data(api.get(f"/v1/sites/{site_id}"), f"read site {site_id}")
    path = write_link(find_root(), data["id"])
    _print(as_json, data, lambda s: click.echo(f"Linked to site {s['name']} ({s['id']}) in {path}."))


@site.command("push")
@site_option
@click.option("--no-wait", is_flag=True, help="Return once the code is uploaded, without waiting for the build.")
@click.option("--force", is_flag=True, help="Don't ask before replacing a version that this folder's code lacks.")
@click.option(
    "--allow-undo",
    is_flag=True,
    help="Don't ask before undoing what a pull brought into this folder, or leaving out files that git ignores.",
)
@json_option
@with_api_and_settings
def push_site(
    *,
    api: ApiClient,
    settings: Settings,
    site_id: str | None,
    no_wait: bool,
    force: bool,
    allow_undo: bool,
    as_json: bool,
):
    """Upload the code of this folder as a new version, and wait for it to build.

    What goes in is what git would commit. .git and node_modules folders and .env files never do.

    When somebody pushed a version since this folder's code was pushed or pulled, it asks before
    replacing that one. `dynamiq site pull` gets it first.
    """
    root = find_root()
    site_id = resolve_site_id(site_id, root)
    if not (root / MANIFEST_FILE).is_file():
        raise click.ClickException(f"There is no {MANIFEST_FILE} in {root}.")
    at = _at(site_id)
    with _alone(root):
        version = _push(api, root, site_id, force, allow_undo)

    _say(f"Version {version['version']} ({version['id']})")
    if not no_wait:
        _say("Checking and building:")
        version = _wait(
            api, f"/v1/site-versions/{version['id']}", VERSION_ENDED, BUILD_TIMEOUT_SECONDS, "follow the build"
        )
        if version["status"] == "failed":
            tail = _log_tail(api, f"/v1/site-versions/{version['id']}/logs")
            if tail:
                _say(tail)
            if as_json:
                click.echo(json.dumps(version, indent=2, ensure_ascii=False))
            raise click.ClickException(f"Version {version['version']} failed: {version.get('error') or 'see the log'}")

    def human(v):
        if v["status"] == "ready":
            click.echo(f"Version {v['version']} is ready. Publish it with `dynamiq site publish{at}`.")
        else:
            click.echo(f"Version {v['version']} is {v['status']}. Follow it with `dynamiq site versions{at}`.")

    _print(as_json, version, human)


@contextlib.contextmanager
def _alone(root: Path) -> Iterator[None]:
    """Keeps a push and a pull from working on the same folder at once."""
    try:
        with locked(root):
            yield
    except Busy as exc:
        raise click.ClickException(
            "Another `dynamiq site push` or `pull` is working on this folder. Try again once it ended."
        ) from exc


def _push(api: ApiClient, root: Path, site_id: str, force: bool, allow_undo: bool) -> dict:
    """Uploads the folder's code and returns the new version, which the folder then holds."""
    state = read_state(root)
    _refuse_during_a_pull(state)
    held = state.sites.get(site_id)
    at = _at(site_id)
    try:
        source = pack(root, held.files if held else None)
    except SourceError as exc:
        raise click.ClickException(str(exc)) from exc
    try:
        if source.links:
            shown = ", ".join(source.links[:5])
            _say(f"Left out {len(source.links)} symbolic links, which a site's code can't hold: {shown}")
        if source.submodules:
            _say(f"Left out git submodules, whose code a push doesn't hold: {', '.join(source.submodules)}")
        dropped = []
        if held:
            _say_changes(held, source.files)
            dropped = _ask_about_undoing(root, held, source.files, allow_undo, at)
        replaced, brought = pull.after_push(held, source.files, dropped, root) if held else ({}, {})
        _say(f"Uploading {len(source.files)} files ({max(1, source.size >> 10)} KB) from {root}")
        version = _upload(api, site_id, source.path, held.version_id if held else None, force, at)
    finally:
        source.path.unlink(missing_ok=True)
    # Whatever becomes of the build, this is the version that the folder now holds.
    state.sites[site_id] = Held(version["id"], version["version"], source.files, replaced, brought)
    write_state(root, state)
    return version


def _ask_about_undoing(root: Path, held: Held, files: Digests, allowed: bool, at: str) -> list[str]:
    """Asks before a push that takes something away from the version that the folder holds although
    maybe nobody here meant to. Returns the files that this is about."""
    left_out = pull.left_out(files, held.files, root)
    undone = [name for name in pull.undone(files, held, root) if name not in left_out]
    # What pulls changed was looked for in the folder, so the package must hold the same files.
    if held.replaced and (changed := pull.changed_since(files, root)):
        raise click.ClickException(f"These files changed while they were packed. Push again:\n{_listed(changed)}")
    ways = []
    if left_out:
        _say(
            f"Version {held.version} has these files, and the push leaves them out although they are here, for example "
            f"because git ignores them:\n{_listed(left_out)}"
        )
        ways.append("keep a file that git ignores with `git add --force FILE`")
    if undone:
        _say(
            "What a pull changed in these files is gone, for example because of a git checkout, so the push undoes "
            f"what the pull brought:\n{_listed([_with_fate(name, files) for name in undone])}"
        )
        ways.append(f"get the changes back with `dynamiq site pull{at} --force`")
    if ways and not allowed:
        hint = f"{', '.join(ways)}, or push all the same with `dynamiq site push{at} --allow-undo`."
        _confirm("Push anyway?", hint[0].upper() + hint[1:])
    return left_out + undone


def _with_fate(name: str, files: Digests) -> str:
    return name if name in files else f"{name} (deleted)"


def _say_changes(held: Held, files: Digests) -> None:
    changed = sorted(name for name in held.files.keys() | files.keys() if held.files.get(name) != files.get(name))
    if not changed:
        _say(f"Nothing changed since version {held.version}.")
        return
    _say(f"Changed since version {held.version}:\n{_listed([_with_fate(name, files) for name in changed])}")


def _at(site_id: str) -> str:
    """The option that a command to run next needs to act on this site, if any."""
    try:
        default = resolve_site_id(os.environ.get(SITE_VARIABLE), find_root())
    except click.ClickException:
        default = None
    return "" if default == site_id else f" --site {site_id}"


def _listed(names: list[str], limit: int | None = None) -> str:
    shown = [f"  {name}" for name in names[:limit]]
    if len(shown) < len(names):
        shown.append(f"  and {len(names) - len(shown)} more")
    return "\n".join(shown)


def _refuse_during_a_pull(state: State, version_id: str | None = None) -> None:
    """Stops when a pull ended half way, unless the command brings the same version."""
    if state.pull and state.pull.version_id != version_id:
        raise click.ClickException(
            f"A pull of version {state.pull.version} did not finish, so this folder holds a mix of two versions. "
            f"Finish it with `dynamiq site pull --version {state.pull.version}{_at(state.pull.site_id)}`, or "
            f"delete {VERSION_FILE} to keep the files as they are."
        )


def _upload(api: ApiClient, site_id: str, archive: Path, base_id: str | None, force: bool, at: str) -> dict:
    """Uploads the code, made from the version `base_id`, and returns the new version. A newer one
    than that is replaced only with a yes, which counts for the version that was shown."""
    fields = {"base_version_id": base_id} if base_id else {}
    while True:
        with open(archive, "rb") as handle:
            response = api.post(
                f"/v1/sites/{site_id}/versions",
                data=fields,
                files={"source": ("site.tar.gz", handle, "application/gzip")},
                timeout=UPLOAD_TIMEOUT_SECONDS,
            )
        if ok(response) or ApiError(response, "upload the code").code != "version_conflict":
            return _data(response, "upload the code")

        newest = _newest_version(api, site_id)
        if fields.get("replace_version_id") == newest["id"]:
            raise ApiError(response, "upload the code")
        _say(f"The newest is {_describe(newest)}. This folder's code was not made from it.")
        if not force:
            _confirm(
                f"Replace version {newest['version']}?",
                f"Get it with `dynamiq site pull{at}`, or replace it with `dynamiq site push{at} --force`.",
            )
        fields["replace_version_id"] = newest["id"]


def _newest_version(api: ApiClient, site_id: str) -> dict:
    versions = _list(api, f"/v1/sites/{site_id}/versions", None, "list the versions", limit=1)
    if not versions:
        raise click.ClickException(f"The site has no versions. Push one with `dynamiq site push{_at(site_id)}`.")
    return versions[0]


def _describe(version: dict) -> str:
    return f"version {version['version']}, which {_pusher(version)} pushed at {version.get('created_at')}"


def _pusher(version: dict) -> str:
    by = version.get("created_by") or {}
    return " ".join(filter(None, (by.get("first_name"), by.get("last_name")))) or "somebody"


@site.command("pull")
@site_option
@click.option(
    "--version",
    "number",
    type=click.IntRange(min=1),
    default=None,
    help="The version to get. Defaults to the newest.",
)
@click.option(
    "--force",
    is_flag=True,
    help="Take the version's copy of a file that this folder changed too, and put this folder's copy aside.",
)
@json_option
@with_api_and_settings
def pull_site(
    *, api: ApiClient, settings: Settings, site_id: str | None, number: int | None, force: bool, as_json: bool
):
    """Bring the code of a version into this folder.

    Files that only the version changed are replaced, and those that only this folder changed stay
    as they are. When both changed a file, it names the file and writes nothing.
    """
    root = find_root()
    site_id = resolve_site_id(site_id, root)
    at = _at(site_id)
    with _alone(root):
        version = _newest_version(api, site_id) if number is None else _numbered_version(api, site_id, number)
        try:
            result, aside = _pull(api, root, site_id, version, force)
        except (pull.PullError, OSError) as exc:
            raise click.ClickException(f"Could not get version {version['version']}: {exc}") from exc

    left_out = _left_out(root, result.version)
    if left_out:
        _say(
            "A push from this folder leaves out these files of the version, because git ignores them or this folder "
            f"has them with other capital letters. `git add --force FILE` adds an ignored one:\n{_listed(left_out)}"
        )
    if result.undone:
        _say(
            "What an earlier pull changed in these files is gone, for example because of a git checkout. "
            f"`dynamiq site pull --version {version['version']}{at} --force` takes the version's copies:\n"
            f"{_listed(result.undone)}"
        )

    def human(_):
        click.echo(f"This folder holds {_describe(version)}.")
        for what, names in (
            ("Changed", result.write),
            ("Deleted", result.delete),
            ("Kept your changes to", result.kept),
        ):
            if names:
                click.echo(f"{what}:\n{_listed(names, 50)}")

    data = {
        "version": version,
        "written": result.write,
        "deleted": result.delete,
        "kept": result.kept,
        "undone": result.undone,
        "left_out_of_push": left_out,
        "own_copies": str(aside) if aside else None,
    }
    _print(as_json, data, human)


def _pull(api: ApiClient, root: Path, site_id: str, version: dict, force: bool) -> tuple[pull.Plan, Path | None]:
    """Brings the version into the folder. Returns what it did, and where it put the folder's own
    copies of the files that it replaced by force."""
    state = read_state(root)
    _refuse_during_a_pull(state, version["id"])
    held = state.sites.get(site_id)
    started = state.pull or Pull(site_id, version["id"], version["version"])
    aside = None
    with tempfile.TemporaryDirectory(prefix="pull-", dir=local_folder(root)) as folder:
        target, files = _download(api, version["id"], Path(folder) / "version")
        result = pull.plan(root, held, files)
        if force:
            own = pull.take_version(result)
            pull.check_folders(result, root)
            if own:
                aside = _put_aside(root, own, version["version"])
        elif result.conflicts:
            raise click.ClickException(_conflict(result, version, _at(site_id)))
        else:
            pull.check_folders(result, root)

        replaced = add_replaced(held.replaced if held else {}, started.replaced, result.replaced(), now=result.version)
        base = None
        if held and pull.needs_base(result):
            base, _ = _download(api, held.version_id, Path(folder) / "base")
        # The first of several tries saw what the folder had before.
        brought = pull.brought(result, held, root, target, base) | started.brought
        if result.write or result.delete:
            state.pull = Pull(site_id, version["id"], version["version"], replaced, brought)
            write_state(root, state)
            pull.apply(result, root, target)
    state.sites[site_id] = Held(version["id"], version["version"], result.version, replaced, brought)
    state.pull = None
    write_state(root, state)
    return result, aside


def _put_aside(root: Path, names: list[str], number: int) -> Path:
    """Copies the files into a new folder of their own, which git and a push leave out."""
    aside = Path(tempfile.mkdtemp(prefix=f"before-version-{number}-", dir=local_folder(root)))
    for name in names:
        (aside / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / name, aside / name)
    _say(f"Your copies of the files that the version replaces are in {aside}:\n{_listed(names)}")
    return aside


def _left_out(root: Path, names: Iterable[str]) -> list[str]:
    """Those files of the folder that a push doesn't upload under this name."""
    try:
        uploaded = set(list_files(root))
    except SourceError as exc:
        _say(f"warning: {exc}")
        return []
    return sorted(name for name in names if name not in uploaded and (root / name).exists())


def _download(api: ApiClient, version_id: str, folder: Path) -> tuple[Path, Digests]:
    """Unpacks the code of the version into a new folder in `folder`."""
    archive, target = folder / "code.tar.gz", folder / "code"
    target.mkdir(parents=True)
    try:
        with api.stream(f"/v1/site-versions/{version_id}/download", timeout=UPLOAD_TIMEOUT_SECONDS) as response:
            if not ok(response):
                raise ApiError(response, "get the code of the version")
            with open(archive, "wb") as out:
                for chunk in response.iter_content(1 << 20):
                    out.write(chunk)
    except requests.RequestException as exc:
        raise click.ClickException(f"Could not get the code of the version: {exc}") from exc
    return target, pull.unpack(archive, target)


def _conflict(result: pull.Plan, version: dict, at: str) -> str:
    message = (
        f"These files changed both here and in version {version['version']}, so the pull wrote nothing:\n"
        f"{_listed(result.conflicts)}\n"
    )
    if result.renamed:
        names = [f"{here} (there {there})" for there, here in sorted(result.renamed.items())]
        message += (
            f"These folders have other capital letters here, and --force takes the version's:\n{_listed(names)}\n"
        )
    if result.undone:
        message += (
            f"What an earlier pull changed in these is gone, and --force replaces them too:\n"
            f"{_listed(result.undone)}\n"
        )
    return message + (
        f"`dynamiq site pull --version {version['version']}{at} --force` takes the version's copies and puts yours "
        f"into a folder in {LOCAL_FOLDER}. Bring your changes from there back in."
    )


def _numbered_version(api: ApiClient, site_id: str, number: int) -> dict:
    for v in _list(api, f"/v1/sites/{site_id}/versions", None, "list the versions"):
        if v.get("version") == number:
            return v
    raise click.ClickException(f"The site has no version {number}.")


def _version_to_publish(api: ApiClient, site_id: str, number: int | None) -> dict:
    """The version with the number, or else the one that this folder pushed or pulled last: the
    newest one may be a colleague's unfinished work."""
    if number is None:
        held = read_state(find_root()).sites.get(site_id)
        if held is None:
            at = _at(site_id)
            raise click.ClickException(
                f"This folder has not pushed a version of the site. Push one with `dynamiq site push{at}`, or name one "
                f"with --version. `dynamiq site versions{at}` lists them."
            )
        version_id = held.version_id
    else:
        version_id = _numbered_version(api, site_id, number)["id"]
    version = _data(api.get(f"/v1/site-versions/{version_id}"), "read the version")
    if version.get("site_id") != site_id:
        raise click.ClickException(f"Version {version['version']} of this folder belongs to another site.")
    if version.get("status") != "ready":
        raise click.ClickException(
            f"Version {version['version']} is {version.get('status')}, so it can't be published."
        )
    return version


def _newer_live_version(api: ApiClient, version: dict) -> dict | None:
    live = _data(api.get(f"/v1/sites/{version['site_id']}"), "read the site").get("live_version")
    return live if live and live["version"] > version["version"] else None


def _waiting_for_a_person(api: ApiClient, site_id: str) -> list[str]:
    """What has to be done in the dashboard before the site's calls work, one line each."""
    connectors = _data(api.get(f"/v1/sites/{site_id}/connectors"), "read the connectors") or []
    lines = []
    for c in connectors:
        name = (c.get("connector") or {}).get("name") or (c.get("connector") or {}).get("slug")
        account = c.get("account")
        if c.get("account_owner") == "visitor":
            # Each visitor connects an account of their own, when the site first asks them to.
            name = f"{name}, with the visitor's account"
        elif not account:
            lines.append(f"{name}: no account is connected.")
        elif account.get("status") != "active":
            lines.append(f"{name}: the account is {account.get('status')}; reconnect it.")
        pending = [t["name"] for t in c.get("tools") or [] if not t.get("confirmed_at")]
        if pending:
            lines.append(f"{name}: nobody has confirmed {', '.join(pending)}.")
    return lines


@site.command("publish")
@site_option
@click.option(
    "--version",
    "number",
    type=click.IntRange(min=1),
    default=None,
    help="The version to publish. Defaults to the one this folder pushed or pulled last.",
)
@click.option(
    "--yes",
    is_flag=True,
    help="Don't ask before running SQL files that warn, replacing a newer live version, or an undo the database "
    "has moved past.",
)
@json_option
@with_api_and_settings
def publish_site(
    *, api: ApiClient, settings: Settings, site_id: str | None, number: int | None, yes: bool, as_json: bool
):
    """Put a version live and wait until visitors get it.

    Publishing an earlier version undoes a bad one. The database stays as it is: SQL files never
    run backwards.
    """
    site_id = _site_id(site_id)
    version = _version_to_publish(api, site_id, number)
    pending = [m for m in version.get("migrations") or [] if not m.get("applied")]
    warned = False
    for m in pending:
        _say(f"Runs {m['name']}")
        for warning in m.get("warnings") or []:
            _say(f"  warning: {warning}")
            warned = True
    if warned and not yes:
        _confirm("Publish anyway?")
    for s in version.get("schedules") or []:
        _say(f"Schedule {s['name']}: {_schedule_time(s)}")

    confirmed, agreed_to = yes, None
    while True:
        # Read last, and again after every question, as somebody may publish while one is open.
        newer = _newer_live_version(api, version) if number is None else None
        if newer and newer["id"] != agreed_to:
            _say(
                f"Version {newer['version']} is live, which is newer than version {version['version']} of this folder."
            )
            if not yes:
                _confirm(f"Replace it with version {version['version']}?")
            agreed_to = newer["id"]
            continue
        response = api.post(f"/v1/site-versions/{version['id']}/publish", json={"confirm": confirmed})
        refusal = None if ok(response) else ApiError(response, "publish")
        if confirmed or refusal is None or refusal.code != "confirmation_required":
            break
        _say(refusal.message.removeprefix("Could not publish: "))
        _confirm("Publish anyway?")
        confirmed = True
    deployment = _data(response, f"publish version {version['version']}")

    _say(f"Publishing version {version['version']} ({deployment['id']}):")
    deployment = _wait(
        api, f"/v1/site-deployments/{deployment['id']}", DEPLOYMENT_ENDED, PUBLISH_TIMEOUT_SECONDS, "follow the publish"
    )
    if deployment["status"] != "succeeded":
        tail = _log_tail(api, f"/v1/site-deployments/{deployment['id']}/logs")
        if tail:
            _say(tail)
        if as_json:
            click.echo(json.dumps(deployment, indent=2, ensure_ascii=False))
        raise click.ClickException(
            f"Version {version['version']} was not published: {deployment.get('error') or deployment['status']}. "
            "The live version stays as it was."
        )

    # The version is live by now, so a failure to read what follows is only a warning: an exit
    # code of 1 would have a script publish again or undo it.
    data, todo = None, []
    try:
        data = _data(api.get(f"/v1/sites/{site_id}"), "read the site")
        todo = _waiting_for_a_person(api, site_id)
    except click.ClickException as exc:
        _say(f"warning: {exc.message}")

    def human(s):
        click.echo(f"Version {version['version']} is live" + (f" at {s['url']}" if s else "."))
        _print_todo(settings, site_id, todo)

    _print(as_json, {"deployment": deployment, "site": data, "waiting_for_a_person": todo}, lambda d: human(d["site"]))


def _confirm(question: str, otherwise: str = "Run it again with --yes once you're sure.") -> None:
    """Asks, and gives up on a no. `otherwise` says what to do where nobody can be asked."""
    if not click.get_text_stream("stdin").isatty():
        raise click.ClickException(f"This needs a yes. {otherwise}")
    if not click.confirm(question, err=True):
        raise click.Abort()


def _print_todo(settings: Settings, site_id: str, todo: list[str]) -> None:
    if not todo:
        return
    click.echo("Waiting for a person in the dashboard:")
    for line in todo:
        click.echo(f"  {line}")
    url = _dashboard_url(settings, f"/sites/{site_id}")
    click.echo(f"  {url}" if url else "  Open the site's page in the dashboard.")


@site.command("status")
@site_option
@json_option
@with_api_and_settings
def site_status(*, api: ApiClient, settings: Settings, site_id: str | None, as_json: bool):
    """Show the site's address, live version, problems and what waits for a person."""
    site_id = _site_id(site_id)
    data = _data(api.get(f"/v1/sites/{site_id}"), f"read site {site_id}")
    deployments = _list(api, f"/v1/sites/{site_id}/deployments", None, "list the publishes", limit=1)
    running = [d for d in deployments if d.get("status") not in DEPLOYMENT_ENDED]
    todo = _waiting_for_a_person(api, site_id)

    def human(s):
        live = s.get("live_version")
        click.echo(f"{s['name']} ({s['id']})")
        click.echo(f"  {s['url']}")
        click.echo(f"  {s['status']}, live version: {live['version'] if live else 'none'}")
        for d in running:
            click.echo(f"  Publishing version {d['site_version']['version']}: {d['status']}")
        for p in s.get("problems") or []:
            click.echo(f"  Problem: {p['message']}")
        _print_todo(settings, site_id, todo)

    _print(as_json, {**data, "publishing": running, "waiting_for_a_person": todo}, human)


@site.command("versions")
@site_option
@click.option("--limit", type=int, default=20, show_default=True)
@json_option
@with_api_and_settings
def list_versions(*, api: ApiClient, settings: Settings, site_id: str | None, limit: int, as_json: bool):
    """List the site's versions, newest first."""
    versions = _list(api, f"/v1/sites/{_site_id(site_id)}/versions", None, "list the versions", limit)

    def human(items):
        if not items:
            _say(f"The site has no versions. Push one with `dynamiq site push{_at(site_id)}`.")
        for v in items:
            error = f"  {v['error']}" if v.get("error") else ""
            base = f"  from v{v['base_version']['version']}" if v.get("base_version") else ""
            click.echo(f"v{v['version']}  {v['status']}  {v['created_at']}  {v['id']}  {_pusher(v)}{base}{error}")

    _print(as_json, versions, human)


@site.command("deployments")
@site_option
@click.option("--limit", type=int, default=20, show_default=True)
@json_option
@with_api_and_settings
def list_deployments(*, api: ApiClient, settings: Settings, site_id: str | None, limit: int, as_json: bool):
    """List the site's publishes, newest first."""
    items = _list(api, f"/v1/sites/{_site_id(site_id)}/deployments", None, "list the publishes", limit)

    def human(rows):
        if not rows:
            _say("The site has never been published.")
        for d in rows:
            error = f"  {d['error']}" if d.get("error") else ""
            click.echo(f"v{d['site_version']['version']}  {d['status']}  {d['started_at']}  {d['id']}{error}")

    _print(as_json, items, human)


@site.command("logs")
@site_option
@click.option("--follow", "-f", is_flag=True, help="Keep printing new lines until stopped.")
@click.option(
    "--version", "number", type=click.IntRange(min=1), default=None, help="Print the build log of this version instead."
)
@click.option("--deployment", "deployment_id", default=None, help="Print the log of this publish instead.")
@with_api_and_settings
def site_logs(
    *,
    api: ApiClient,
    settings: Settings,
    site_id: str | None,
    follow: bool,
    number: int | None,
    deployment_id: str | None,
):
    """Print what the live site printed: its last 1000 lines."""
    if number is not None and deployment_id:
        raise click.UsageError("Pass --version or --deployment, not both.")
    if deployment_id:
        path = f"/v1/site-deployments/{deployment_id}/logs"
    elif number is not None:
        path = f"/v1/site-versions/{_numbered_version(api, _site_id(site_id), number)['id']}/logs"
    else:
        path = f"/v1/sites/{_site_id(site_id)}/logs"
    for line in _log_lines(api, path, follow):
        click.echo(line)


@site.command("calls")
@site_option
@click.option("--limit", type=int, default=50, show_default=True)
@json_option
@with_api_and_settings
def list_calls(*, api: ApiClient, settings: Settings, site_id: str | None, limit: int, as_json: bool):
    """List the site's calls to connected services, newest first."""
    calls = _list(api, f"/v1/sites/{_site_id(site_id)}/calls", None, "list the calls", limit)

    def human(rows):
        if not rows:
            _say("The site has made no calls yet.")
        for c in rows:
            error = f"  {c['error']}" if c.get("error") else ""
            click.echo(f"{c['started_at']}  {c['connector_name']}/{c['tool']}  {c['status']}{error}")

    _print(as_json, calls, human)


def _schedule_time(schedule: dict) -> str:
    return f"{schedule['cron']} ({schedule['timezone']})"


def _run_line(run: dict) -> str:
    error = f"  {run['error']}" if run.get("error") else ""
    return f"{run.get('scheduled_for') or run['created_at']}  {run['status']}{error}"


def _find_schedule(api: ApiClient, site_id: str, name: str) -> dict:
    schedules = _data(api.get(f"/v1/sites/{site_id}/schedules"), "list the schedules") or []
    for s in schedules:
        if s["name"] == name:
            return s
    names = ", ".join(s["name"] for s in schedules) or "none"
    raise click.ClickException(f'The live version has no schedule named "{name}". It has: {names}.')


@site.command("schedules")
@click.argument("name", required=False)
@site_option
@click.option("--limit", type=int, default=20, show_default=True, help="How many runs of NAME to list.")
@json_option
@with_api_and_settings
def list_schedules(
    *, api: ApiClient, settings: Settings, name: str | None, site_id: str | None, limit: int, as_json: bool
):
    """List the live version's schedules, or the runs of the schedule NAME, newest first."""
    site_id = _site_id(site_id)
    if name is not None:
        schedule = _find_schedule(api, site_id, name)
        runs = _list(api, f"/v1/site-schedules/{schedule['id']}/runs", None, "list the runs", limit)

        def human_runs(rows):
            if not rows:
                _say("The schedule has not run yet.")
            for r in rows:
                click.echo(_run_line(r))

        _print(as_json, runs, human_runs)
        return

    schedules = _data(api.get(f"/v1/sites/{site_id}/schedules"), "list the schedules") or []

    def human(rows):
        if not rows:
            _say("The live version has no schedules.")
        for s in rows:
            if s.get("paused_at"):
                due = "turned off"
            elif s.get("next_run_at"):
                due = f"next at {s['next_run_at']}"
            else:
                due = "not running, as the site is offline"
            click.echo(f"{s['name']}  {_schedule_time(s)}  {due}")
            if s.get("last_run"):
                click.echo(f"  last: {_run_line(s['last_run'])}")

    _print(as_json, schedules, human)


@site.command("run-schedule")
@click.argument("name")
@site_option
@click.option("--local", "on_local", is_flag=True, help="Run it on the site that `dynamiq site dev` runs here.")
@json_option
def run_schedule(name: str, site_id: str | None, on_local: bool, as_json: bool):
    """Run the schedule NAME now, on the live site, and wait until it has ended."""
    if on_local:
        try:
            error = local.run_schedule(find_root(), name)
        except local.DevError as exc:
            raise click.ClickException(str(exc)) from exc
        run = {"status": "failed" if error else "succeeded", "error": error}
    else:
        run = _run_live_schedule(name=name, site_id=site_id)

    if as_json:
        click.echo(json.dumps(run, indent=2, ensure_ascii=False))
    if run["status"] != "succeeded":
        raise click.ClickException(f"The run {RUN_FAILURES[run['status']]}: {run.get('error') or 'see the log'}")
    if not as_json:
        click.echo("The run succeeded.")


@with_api_and_settings
def _run_live_schedule(*, api: ApiClient, settings: Settings, name: str, site_id: str | None) -> dict:
    schedule = _find_schedule(api, _site_id(site_id), name)
    path = f"/v1/site-schedules/{schedule['id']}"
    started = _data(api.post(f"{path}/run"), f"run {name}")
    _say(f"Running {name} on the live site:")

    def read() -> dict:
        for run in _list(api, f"{path}/runs", None, "follow the run", PAGE_SIZE):
            if run["id"] == started["id"]:
                return run
        raise click.ClickException("The run is gone: the site or its schedule was deleted.")

    return _wait_for(read, RUN_ENDED, RUN_TIMEOUT_SECONDS)


@site.command("open")
@site_option
@click.option("--dashboard", is_flag=True, help="Open the site's page in the dashboard instead.")
@with_api_and_settings
def open_site(*, api: ApiClient, settings: Settings, site_id: str | None, dashboard: bool):
    """Open the site in the browser."""
    site_id = _site_id(site_id)
    if dashboard:
        url = _dashboard_url(settings, f"/sites/{site_id}")
        if url is None:
            raise click.ClickException("The dashboard's address is not known for this API host.")
    else:
        url = _data(api.get(f"/v1/sites/{site_id}"), "read the site")["url"]
    click.echo(url)
    webbrowser.open(url)
