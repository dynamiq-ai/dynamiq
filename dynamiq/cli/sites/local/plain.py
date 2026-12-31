"""`dynamiq site dev --no-docker`: a site as plain processes, for places without Docker, such as the
sandbox of an agent.

The site runs from its folder through the "dev" script of its package.json, next to the same edge as
in Docker, on a Postgres database that somebody gives. Nothing here holds the site's code back: it
runs with the rights of the person and reaches the internet. Only its environment is as empty as live.
"""

import hashlib
import json
import os
import re
import secrets
import shutil
import signal
import socket
import stat
import subprocess  # nosec B404
import tempfile
import uuid
from collections.abc import Iterator
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import SplitResult, parse_qsl, quote, unquote, urlencode, urlsplit

import requests

from dynamiq.cli.sites.link import MANIFEST_FILE
from dynamiq.cli.sites.local import (
    AUDIENCE,
    BaseRun,
    DevError,
    Manifest,
    Migration,
    ask_edge,
    copy_id,
    known_copy_id,
    migration_script,
    plan_migrations,
    read_manifest,
)
from dynamiq.cli.sites.source import SourceError, file_digest, list_files

LOCALHOST = "127.0.0.1"
DATABASE_ENV = "DYNAMIQ_SITE_DEV_DATABASE"

# The major version a live site's database has.
POSTGRES_VERSION = 18

STOP_SECONDS = 5
NODE_CHECK_SECONDS = 30

# What the comment on the schema "dynamiq" starts with. The copy of the code and its folder follow.
_MARK = "dynamiq site dev: "

# The only variables of this computer that the site gets. Live it has none of them, and the rest may
# hold keys and tokens.
_KEPT_ENV = ("PATH", "HOME", "USER", "LOGNAME", "SHELL", "TERM", "TMPDIR", "LANG", "LC_ALL", "LC_CTYPE")

# How long an SQL statement waits for another one that holds its table, such as one of the site.
_LOCK_TIMEOUT = "10s"

_NODE_CHECK = """
console.log(process.version);
require("node:crypto").webcrypto.subtle.generateKey("ML-DSA-65", false, ["sign", "verify"]);
"""

_SCRIPT = "script.sql"

# The folder of the files that came while the site had no database.
NO_DATABASE = "no-database"

# Whether the database has anything that a reset would drop.
_IN_USE = r"""
EXISTS (
  SELECT FROM pg_namespace
  WHERE nspname NOT IN ('public', 'information_schema') AND nspname NOT LIKE 'pg\_%'
) OR EXISTS (
  SELECT FROM pg_depend WHERE refclassid = 'pg_namespace'::regclass AND refobjid = to_regnamespace('public')
)"""

# HOST and PORT are what psql connected to, which may come from its own defaults and variables.
_STATE_SQL = f"""
SELECT :'HOST', :'PORT', current_database(), current_setting('server_version_num')::int / 10000,
  (SELECT rolsuper OR rolcreaterole FROM pg_roles WHERE rolname = current_user),
  {_IN_USE},
  to_regclass('dynamiq.migration') IS NOT NULL,
  coalesce(obj_description(to_regnamespace('dynamiq'), 'pg_namespace'), '');
"""  # nosec B608

# Leaves the ID in the database, or nothing, in a variable of psql.
_EMPTIED_ID_SQL = r"""
\set dynamiq_emptied ''
SELECT to_regclass('dynamiq.uploads') IS NOT NULL AS dynamiq_found \gset
\if :dynamiq_found
  SELECT coalesce(max(id::text), '') AS dynamiq_emptied FROM dynamiq.uploads \gset
\endif
"""

_RESET_SQL = r"""
DO $$
DECLARE s text;
BEGIN
  FOR s IN SELECT nspname FROM pg_namespace WHERE nspname <> 'information_schema' AND nspname NOT LIKE 'pg\_%'
  LOOP
    EXECUTE format('DROP SCHEMA %I CASCADE', s);
  END LOOP;
END $$;
CREATE SCHEMA public;
GRANT USAGE ON SCHEMA public TO PUBLIC;
"""


class DatabaseError(DevError):
    """The database given can't be used, which no change of the site's files mends."""


class ReplacedError(DevError):
    """The folder no longer holds the code that the run started with, so nothing in it is this run's."""


class Copy:
    """The code that a run started with. Something else can take its place in the folder meanwhile."""

    def __init__(self, root: Path) -> None:
        self._root = root
        self.id = copy_id(root)
        self._folder = self._find_folder()

    def _find_folder(self) -> tuple[int, int] | None:
        """What tells the folder from one with a copy of everything in it, the ID too."""
        try:
            found = self._root.stat()
        except OSError:
            return None
        return found.st_dev, found.st_ino

    def require(self) -> None:
        """Raises ReplacedError when the folder no longer holds this code."""
        if self._find_folder() != self._folder or known_copy_id(self._root) != self.id:
            raise ReplacedError(
                "Something else took the place of the code in this folder, or .dynamiq/local is gone. Start the run "
                "again."
            )


class Database:
    """The Postgres database given for the site, reached through psql.

    It must be there for this site's runs alone. They mark it as theirs, and one that holds anything
    without that mark is refused, in the same transaction that would change it.
    """

    def __init__(self, url: str, root: Path) -> None:
        try:
            self._parts = parts = urlsplit(url)
            valid = parts.scheme in ("postgres", "postgresql") and parts.path.strip("/") != ""
        except ValueError:
            valid = False
        if not valid:
            raise DevError("--database takes an address such as postgres://postgres:PASSWORD@localhost:5432/site_dev.")
        if "PGHOSTADDR" in os.environ or any(k == "hostaddr" for k, _ in parse_qsl(parts.query)):
            # The driver of the site knows no such setting, and would connect to the host instead.
            raise DevError("Give the address of the database's server as the host, not as hostaddr or PGHOSTADDR.")
        self._psql = shutil.which("psql")
        if self._psql is None:
            raise DevError("--no-docker needs psql, the command line of Postgres, to run the site's SQL files.")

        user, _, address = parts.netloc.rpartition("@")
        name, _, password = user.partition(":")
        # Every process of this computer can see the arguments of psql, so the password stays out.
        query = f"?{parts.query}" if parts.query else ""
        self._url = f"postgresql://{f'{name}@' if name else ''}{address}{parts.path}{query}"
        self._password = unquote(password)
        self._login_password = secrets.token_hex(16)
        self._root = root
        self._copy = Copy(root)
        self._mark = ""
        self.opened = False
        self.version = 0
        self.login = ""
        self.address = ""

        # Names the folder of the files whose records are in the database. The database holds it, and gets
        # another one with each reset, so no address and no failure can mix up the files of two databases.
        # Only migrate reads it, as another database can take the place of this one meanwhile.
        self.uploads_id = ""

        # The ID that the last migrate took from the database with a reset, if any.
        self.emptied_id: str | None = None

    def open(self) -> None:
        """Checks that the database is fit for the site. Raises DatabaseError when it isn't."""
        self._mark = f"{_MARK}{self._copy.id} {self._root.resolve()}"
        host, port, name, version, can_make_logins, in_use, _, mark = self._state()
        if in_use == "t" and mark != self._mark:
            owner = "already holds something"
            if mark.startswith(_MARK):
                folder = Path(mark.removeprefix(_MARK).partition(" ")[2])
                owner = f"belongs to the site in {folder}"
                if folder == self._root.resolve():
                    owner = "belongs to another copy of a site, which was in this folder before"
            raise DatabaseError(
                f'The database "{name}" {owner}. Give this site an empty database of its own, for example one made '
                "with `createdb`."
            )
        if can_make_logins != "t":
            raise DatabaseError(
                "--database needs a login that may make others, such as postgres, since the site gets one of its own."
            )
        # Logins belong to the whole server, so another site's database there needs another one.
        self.login = "site_dev_" + hashlib.sha256(name.encode()).hexdigest()[:10]
        self.address = _address(self._parts, host, port, name)
        self.version = int(version)
        self.opened = True

    def site_url(self) -> str:
        """The address for the site, whose login can't change tables."""
        return f"postgresql://{self.login}:{self._login_password}@{self.address}"

    def migrate(self, root: Path, folder: str, reset: bool = False) -> list[str]:
        """Runs the SQL files not run yet, all or none, and returns their names. A `reset` empties the
        database first, unless one of the files fails."""
        with tempfile.TemporaryDirectory(prefix="dynamiq-site-dev-") as copies:
            try:
                pending = plan_migrations(root, folder, {} if reset else self._applied())
                for m in pending:
                    _copy_file(root / folder, m, Path(copies))
            finally:
                # Only now is it sure whose files these are: the look at the database may have waited while
                # another copy of the code took the place of this one.
                self._copy.require()
            script = migration_script(".", pending, self.login, self._login_password, first=self._claim(reset))
            try:
                ids = self._transact(script.removesuffix("COMMIT;\n"), Path(copies))
            except DevError as exc:
                raise DevError(f"The SQL files did not run, and nothing changed:\n{exc}") from exc
        self.uploads_id = ids[0]
        self.emptied_id = ids[1] if reset and len(ids) > 1 else None
        return [m.name for m in pending]

    def _claim(self, reset: bool) -> str:
        """SQL that marks an empty database as this site's, and fails for one that is neither empty
        nor marked. A `reset` empties the marked one. Another run waits until the transaction ended."""
        mark = self._mark.replace("'", "''")
        return f"""
SET LOCAL client_min_messages = warning;
SET LOCAL lock_timeout = '{_LOCK_TIMEOUT}';
DO $claim$
BEGIN
  PERFORM pg_advisory_xact_lock(hashtext('dynamiq site dev'));
  IF obj_description(to_regnamespace('dynamiq'), 'pg_namespace') IS DISTINCT FROM '{mark}' AND ({_IN_USE}) THEN
    RAISE EXCEPTION 'The database holds something that no run of this site made.';
  END IF;
END $claim$;
{_EMPTIED_ID_SQL}
{_RESET_SQL if reset else ""}
CREATE SCHEMA IF NOT EXISTS dynamiq;
COMMENT ON SCHEMA dynamiq IS '{mark}';
CREATE TABLE IF NOT EXISTS dynamiq.uploads (id uuid NOT NULL);
INSERT INTO dynamiq.uploads SELECT '{uuid.uuid4()}'::uuid WHERE NOT EXISTS (SELECT FROM dynamiq.uploads);
SELECT max(id::text) AS dynamiq_uploads FROM dynamiq.uploads \\gset
"""  # nosec B608

    def _applied(self) -> dict[str, str]:
        *_, migrated, _ = self._state()
        if migrated != "t":
            return {}
        rows = self._query("SELECT name, checksum FROM dynamiq.migration;").splitlines()
        return dict(row.split("\t") for row in rows)

    def _state(self) -> list[str]:
        try:
            return self._query(_STATE_SQL).rstrip("\n").split("\t")
        except DevError as exc:
            raise DatabaseError(f"The database can't be reached: {exc}") from exc

    def _query(self, sql: str) -> str:
        # Without the limit it would wait for a lock for good, also after this process was killed.
        script = f"SET lock_timeout = '{_LOCK_TIMEOUT}';\n{sql}"
        result = subprocess.run(self._command(), input=script.encode(), capture_output=True, env=self._env())  # nosec
        if result.returncode != 0:
            raise DevError(_reason(result.stderr))
        return result.stdout.decode(errors="replace")

    def _transact(self, script: str, folder: Path) -> list[str]:
        """Runs the script in `folder`, which starts a transaction, and commits. When this process is
        killed before the end, psql finds its input closed, and nothing stays. Returns the ID of the
        uploads and, when the database had one before, that one."""
        (folder / _SCRIPT).write_text(script, encoding="utf-8")
        done = secrets.token_hex(16)
        errors = b""
        ids: list[str] = []
        process = subprocess.Popen(  # nosec B603
            self._command(),
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            env=self._env(),
            cwd=folder,
        )
        try:
            with suppress(BrokenPipeError):  # Its error output says why it ended.
                # \warn writes to the error output, and only once the script succeeded.
                process.stdin.write(f"\\i ./{_SCRIPT}\n\\warn {done} :dynamiq_uploads :dynamiq_emptied\n".encode())
                process.stdin.flush()
            for line in process.stderr:
                if line.startswith(done.encode()):
                    ids = line.decode().split()[1:]
                    process.stdin.write(b"COMMIT;\n")
                    process.stdin.close()
                else:
                    errors += line
            if process.wait() != 0:
                raise DevError(_reason(errors))
            return ids
        finally:
            process.kill()
            process.wait()

    def _command(self) -> list[str]:
        return [self._psql, "-X", "-w", "-qtA", "-F", "\t", "-v", "ON_ERROR_STOP=1", "-d", self._url]

    def _env(self) -> dict[str, str]:
        return {**os.environ, "PGCONNECT_TIMEOUT": "10", **({"PGPASSWORD": self._password} if self._password else {})}


def _copy_file(folder: Path, migration: Migration, target: Path) -> None:
    try:
        content = (folder / migration.name).read_bytes()
    except OSError as exc:
        raise DevError(f'Could not read "{migration.name}": {exc.strerror}.') from exc
    if hashlib.sha256(content).hexdigest() != migration.checksum:
        raise DevError(f'"{migration.name}" changed while it was read. Save it again.')
    (target / migration.name).write_bytes(content)


def _reason(errors: bytes) -> str:
    """What psql says went wrong, without the paths of temporary copies."""
    prefix = rf"^psql:(\./)?(({_SCRIPT}|<stdin>):\d+: )?"
    return re.sub(prefix, "", errors.decode(errors="replace"), flags=re.MULTILINE).strip() or "psql failed"


def _address(parts: SplitResult, host: str, port: str, name: str) -> str:
    """What follows the login in the address of the database `name` that psql reached at this host, for
    a program that knows none of psql's defaults."""
    if set("?#") & set(name) or {".", ".."} & set(name.split("/")):
        raise DatabaseError(
            f'The driver of the site can\'t read the name of the database "{name}". Give it a plain one.'
        )
    of_psql = ("host", "port", "user", "password", "dbname")
    query = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if k not in of_psql]
    if host.startswith("/"):  # The folder of a Unix socket.
        query += [("host", host), ("port", port)]
        server = ""
    else:
        server = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
    # The driver of the site, pg, decodes a name with decodeURI, which leaves these as they are.
    return f"{server}/{quote(name, safe=';/:@&=+$,')}" + (f"?{urlencode(query, quote_via=quote)}" if query else "")


@dataclass
class PlainRun(BaseRun):
    """A run without Docker: its two processes, and the database it was given."""

    UPLOADS_FOLDER = "no-docker"

    host: str = LOCALHOST
    public_url: str | None = None
    database_url: str | None = None

    # Whether to empty the database first, once the manifest asks for one.
    reset: bool = False

    def __post_init__(self) -> None:
        if os.name == "nt":
            raise DevError("--no-docker works on Linux and macOS only. Run `dynamiq site dev` without it.")
        if self.public_url is not None:
            self.public_url = _origin(self.public_url)
        self._node = _program("node")
        self._npm = _program("npm")
        self._check_package()
        self.database = Database(self.database_url, self.root) if self.database_url else None
        super().__post_init__()
        self.copy = Copy(self.root)
        self._reset_uploads = self.reset

        # Folders that a reset could not delete.
        self.undeleted: list[Path] = []
        self._sql_folder: str | None = None
        self._digests: dict[str, tuple[tuple[int, ...], str]] = {}

        # The code that the site last started from.
        self.started_from: dict[str, str] = {}
        self.edge: subprocess.Popen | None = None
        self.site: subprocess.Popen | None = None

    def first_manifest(self) -> Manifest:
        # The first update reads the real one, whose mistakes can be mended while the edge runs.
        return Manifest(health="/", migrations=None)

    @property
    def uploads(self) -> Path:
        """The folder of the files that came while the site had the database that it has now."""
        return super().uploads / (self.database.uploads_id if self.manifest.migrations is not None else NO_DATABASE)

    @property
    def url(self) -> str:
        return self.public_url or super().url

    @property
    def edge_url(self) -> str:
        host = LOCALHOST if self.host in ("", "0.0.0.0", "::") else self.host  # nosec B104 - compared only
        return f"http://[{host}]:{self.port}" if ":" in host else f"http://{host}:{self.port}"

    def _check_package(self) -> None:
        try:
            package = json.loads((self.root / "package.json").read_text(encoding="utf-8"))
            scripts = package.get("scripts") or {}
            found = "dev" in scripts
        except (OSError, ValueError, AttributeError, TypeError) as exc:
            raise DevError(
                f"--no-docker runs the site through npm, but its package.json is missing or broken: {exc}"
            ) from exc
        if not found:
            raise DevError(
                '--no-docker runs the "dev" script of package.json, which has none. It must serve the site on '
                "127.0.0.1 at the port in PORT."
            )
        if not any((folder / "node_modules").is_dir() for folder in (self.root, *self.root.parents)):
            raise DevError("The site's packages are not installed. Run `npm install` and try again.")

    def start(self) -> None:
        """Starts the edge. The site itself starts with the first update."""
        if not _is_free(self.host, self.port):
            raise DevError(f"Port {self.port} is in use. Choose another one with --port.")
        self._check_node()
        self.site_port, self.gateway_port = _free_ports(2)
        self.write_config()
        self._start_edge()
        self.announce()

    def _check_node(self) -> None:
        """Raises DevError when this Node.js can't check the tokens for the site, which its code does with
        the Web Crypto API. A Node.js that can also signs them, as the edge does."""
        try:
            check = subprocess.run(  # nosec B603
                [self._node, "-e", _NODE_CHECK],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                env=_kept_env(),
                timeout=NODE_CHECK_SECONDS,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise DevError(f"--no-docker needs Node.js 26, but {self._node} doesn't start.") from exc
        if check.returncode != 0:
            found = f"This is {check.stdout.strip()}." if check.stdout else f"This one failed:\n{check.stderr.strip()}"
            raise DevError(f"--no-docker needs Node.js 26, which knows how Dynamiq signs a visitor's identity. {found}")

    def update(self, manifest: Manifest) -> list[str]:
        """Runs the new SQL files, tells the edge about the manifest and starts the site unless it runs
        already, then returns the names of the files. The site picks up its own code by itself."""
        ran = []
        if manifest.migrations is not None:
            self._open_database()
            ran = self.database.migrate(self.root, manifest.migrations, self.reset)
            self.reset = False
            if self.database.emptied_id:
                self._delete_uploads(super().uploads / self.database.emptied_id)
        if self._reset_uploads:  # Only now, as a run that could not start should change nothing.
            self._delete_uploads(self._set_aside(super().uploads / NO_DATABASE))
            self._reset_uploads = False
        same_env = (manifest.migrations is None) == (self.manifest.migrations is None)
        self.manifest = manifest
        if not (same_env and self.running(self.site)):
            stop_group(self.site)
            self._start_site()
        self.write_config()
        return ran

    def _set_aside(self, folder: Path) -> Path:
        """Renames a folder of uploaded files, so that the site doesn't find them even if they can't be
        deleted, and returns its new path."""
        self.copy.require()
        aside = folder.with_name(f"{folder.name}-{uuid.uuid4()}")
        try:
            folder.rename(aside)
        except FileNotFoundError:
            pass  # Nothing was uploaded.
        except OSError as exc:
            raise DevError(f"The files uploaded before can't be deleted: {exc}. Delete {folder} yourself.") from exc
        return aside

    def _delete_uploads(self, folder: Path) -> None:
        """Deletes a folder of uploaded files that the site no longer finds. One that stays is only noted."""
        self.copy.require()  # The SQL files may have run for long.
        shutil.rmtree(folder, ignore_errors=True)
        if folder.exists():
            self.undeleted.append(folder)

    def _open_database(self) -> None:
        if self.database is None:
            raise DatabaseError(
                f"{MANIFEST_FILE} has a database, so --no-docker needs one: an empty Postgres {POSTGRES_VERSION} "
                f"database that is used for nothing else. Give its address with --database or in {DATABASE_ENV}."
            )
        if not self.database.opened:
            self.database.open()

    def edge_config(self) -> dict[str, Any]:
        return {
            **super().edge_config(),
            "site_group": self.site.pid if self.site else None,
            "uploads": str(self.uploads),
            "host": urlsplit(self.public_url).netloc if self.public_url else None,
        }

    def _start_edge(self) -> None:
        program = self.copy_edge(self.config_dir / "edge")
        env = {
            "EDGE_CONFIG": str(self.config_dir / "config.json"),
            "EDGE_SAMPLES": str(self.root.resolve() / "samples"),
            "EDGE_SITE_HOST": LOCALHOST,
            "EDGE_SITE_PORT": str(self.site_port),
            "EDGE_HOST": self.host,
            "EDGE_PORT": str(self.port),
            "EDGE_GATEWAY_HOST": LOCALHOST,
            "EDGE_GATEWAY_PORT": str(self.gateway_port),
            "EDGE_ENDS_WITH_CLI": "1",
        }
        # Its input stays open for as long as this process lives, and is how the edge notices the end.
        self.edge = _start([self._node, str(program)], env, self.config_dir, stdin=subprocess.PIPE)

    def _start_site(self) -> None:
        self.copy.require()  # The SQL files may have run for long.
        gateway = f"http://{LOCALHOST}:{self.gateway_port}"
        env = {
            "PORT": str(self.site_port),
            "DYNAMIQ_GATEWAY_URL": gateway,
            "DYNAMIQ_SIGNING_KEYS_URL": f"{gateway}/v1/signing-keys",
            "DYNAMIQ_TOKEN_AUDIENCE": AUDIENCE,
            "DYNAMIQ_SITE_TOKEN": self.site_token,
            "DYNAMIQ_DEV_URL": self.url,
            "TZ": "UTC",
        }
        if self.manifest.migrations is not None:
            env["DATABASE_URL"] = self.database.site_url()
        self.started_from = self.code_snapshot()
        self.site = _start([self._npm, "run", "--silent", "dev"], env, self.root, stdin=subprocess.DEVNULL)

    def healthy(self) -> bool:
        try:
            return ask_edge("GET", f"{self.edge_url}/_dynamiq/health", 10).ok
        except requests.RequestException:
            return False

    def running(self, process: subprocess.Popen | None) -> bool:
        return process is not None and process.poll() is None

    def snapshot(self) -> dict[str, tuple[int, int]]:
        """The state of the files that the site does not pick up by itself, to notice a change."""
        state = {}
        for path in self._watched():
            with suppress(OSError):
                found = path.stat()
                state[str(path)] = (found.st_mtime_ns, found.st_size)
        return state

    def code_snapshot(self) -> dict[str, str]:
        """The digests of all code, to notice a change of what a site that has ended starts from. A
        file that its start writes again as it was is no change."""
        try:
            names = list_files(self.root)
        except SourceError:
            return {}
        state = {}
        for name in names:
            with suppress(OSError):
                found = (self.root / name).stat()
                if not stat.S_ISREG(found.st_mode):  # Reading a named pipe would wait for its writer.
                    continue
                stamp = (found.st_ino, found.st_size, found.st_mtime_ns, found.st_ctime_ns)
                if self._digests.get(name, ((), ""))[0] != stamp:
                    self._digests[name] = (stamp, file_digest(self.root / name))
                state[name] = self._digests[name][1]
        return state

    def _watched(self) -> Iterator[Path]:
        with suppress(DevError):  # A manifest that is being written keeps the folder it had.
            self._sql_folder = read_manifest(self.root).migrations
        yield self.root / MANIFEST_FILE
        if self._sql_folder is not None:
            yield from (self.root / self._sql_folder).rglob("*.sql")

    def stop(self) -> None:
        stop_group(self.site)
        stop_group(self.edge)
        self.clean_up()


def _program(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise DevError(f"--no-docker needs {name}. Install Node.js, which brings it.")
    return path


def _origin(url: str) -> str:
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.path.strip("/") or parts.query:
        raise DevError(f'--url takes the start of an address, such as "https://8080-sandbox.example.com", not "{url}".')
    if not parts.netloc.isascii():
        raise DevError(f'--url takes the host the way browsers send it, such as "xn--bcher-kva.example", not "{url}".')
    default_port = ":443" if parts.scheme == "https" else ":80"
    return f"{parts.scheme}://{parts.netloc.lower().removesuffix(default_port)}"


def _kept_env() -> dict[str, str]:
    return {name: os.environ[name] for name in _KEPT_ENV if name in os.environ}


def _start(command: list[str], env: dict[str, str], folder: Path, stdin: int) -> subprocess.Popen:
    """Starts a process in a group of its own, so that Ctrl+C reaches only the CLI, which then ends
    the whole group."""
    return subprocess.Popen(  # nosec B603
        command,
        env={**_kept_env(), **env},
        cwd=folder,
        stdin=stdin,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        bufsize=1,
        start_new_session=True,
    )


def stop_group(process: subprocess.Popen | None) -> None:
    """Ends a process and everything it started, such as what npm runs."""
    if process is None:
        return
    for number in (signal.SIGTERM, signal.SIGKILL):
        # macOS answers with PermissionError once only ended processes are left in the group.
        with suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, number)
        with suppress(subprocess.TimeoutExpired):
            process.wait(STOP_SECONDS)


def _is_free(host: str, port: int) -> bool:
    try:
        family = socket.getaddrinfo(host or None, port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE)[0][0]
        with socket.socket(family, socket.SOCK_STREAM) as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind((host, port))
    except OSError:
        return False
    return True


def _free_ports(count: int) -> list[int]:
    """Ports nothing listens on right now. They are held together, so that they differ."""
    probes = [socket.socket(socket.AF_INET, socket.SOCK_STREAM) for _ in range(count)]
    try:
        for probe in probes:
            probe.bind((LOCALHOST, 0))
        return [probe.getsockname()[1] for probe in probes]
    finally:
        for probe in probes:
            probe.close()
