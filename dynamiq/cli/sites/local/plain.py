"""`dynamiq site dev --no-docker`: a site as plain processes, for places without Docker, such as the
sandbox of an agent.

The site runs from its folder through the "dev" script of its package.json, next to the same edge as
in Docker, on a Postgres database that somebody gives. Nothing here holds the site's code back: it
runs with the rights of the person and reaches the internet. Only its environment is as empty as live.
"""

import hashlib
import json
import os
import secrets
import shutil
import signal
import socket
import subprocess  # nosec B404
import tempfile
from collections.abc import Iterator
from contextlib import suppress
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

import requests

from dynamiq.cli.sites.link import MANIFEST_FILE
from dynamiq.cli.sites.local import (
    AUDIENCE,
    DATABASE_MARK,
    BaseRun,
    DevError,
    Manifest,
    ask_edge,
    migration_script,
    plan_migrations,
)

LOCALHOST = "127.0.0.1"
DATABASE_ENV = "DYNAMIQ_SITE_DEV_DATABASE"

# The major version a live site's database has.
POSTGRES_VERSION = 18

STOP_SECONDS = 5

# The only variables of this computer that the site gets. Live it has none of them, and the rest may
# hold keys and tokens.
_KEPT_ENV = ("PATH", "HOME", "USER", "LOGNAME", "SHELL", "TERM", "TMPDIR", "LANG", "LC_ALL", "LC_CTYPE")

_STATE_SQL = r"""
SELECT current_database(), current_setting('server_version_num')::int / 10000,
  coalesce(obj_description(to_regnamespace('dynamiq'), 'pg_namespace'), ''),
  to_regclass('dynamiq.migration') IS NOT NULL,
  to_regnamespace('dynamiq') IS NOT NULL OR EXISTS (
    SELECT FROM (
      SELECT oid, relnamespace AS namespace FROM pg_class UNION ALL SELECT oid, pronamespace FROM pg_proc
    ) o
    JOIN pg_namespace n ON n.oid = o.namespace
    WHERE n.nspname <> 'information_schema' AND n.nspname NOT LIKE 'pg\_%'
      AND NOT EXISTS (SELECT FROM pg_depend d WHERE d.objid = o.oid AND d.deptype = 'e')
  );
"""

_RESET_SQL = r"""
BEGIN;
SET LOCAL client_min_messages = warning;
SET LOCAL lock_timeout = '10s';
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
COMMIT;
"""


class Database:
    """The Postgres database given for the site, reached as its owner through psql.

    It must be there for site dev alone: one with anything in it that site dev did not make is refused.
    """

    def __init__(self, url: str) -> None:
        try:
            parts = urlsplit(url)
            valid = parts.scheme in ("postgres", "postgresql") and parts.path.strip("/") != ""
        except ValueError:
            valid = False
        if not valid:
            raise DevError("--database takes an address such as postgres://postgres:PASSWORD@localhost:5432/site_dev.")
        self._psql = shutil.which("psql")
        if self._psql is None:
            raise DevError("--no-docker needs psql, the command line of Postgres, to run the site's SQL files.")

        user, _, self._address = parts.netloc.rpartition("@")
        name, _, password = user.partition(":")
        self._parts = parts
        # Every process of this computer can see the arguments of psql, so the password stays out.
        self._url = _with_login(parts, self._address, name)
        self._password = unquote(password)
        self.version = 0
        self.login = ""
        self._login_password = secrets.token_hex(16)

    def open(self, reset: bool) -> None:
        """Checks that the database is fit for site dev, and empties it first when asked to. Raises
        DevError when it holds something else."""
        name, version, mark, _, used = self._state()
        if used == "t" and mark != DATABASE_MARK:
            raise DevError(
                f'The database "{name}" holds something that `dynamiq site dev` did not make. '
                "Give it an empty database that is used for nothing else."
            )
        if used == "t" and reset:
            self._run(_RESET_SQL)
        self.version = int(version)
        # Logins belong to the whole server, so another site's database there needs another one.
        self.login = "site_dev_" + hashlib.sha256(name.encode()).hexdigest()[:10]

    def site_url(self) -> str:
        """The address for the site, whose login can't change tables."""
        return _with_login(self._parts, self._address, f"{self.login}:{self._login_password}")

    def migrate(self, root: Path, folder: str) -> list[str]:
        """Runs the SQL files not run yet, all or none, and returns their names."""
        pending = plan_migrations(root, folder, self._applied())
        with tempfile.TemporaryDirectory(prefix="dynamiq-site-dev-") as copies:
            for m in pending:
                content = (root / folder / m.name).read_bytes()
                if hashlib.sha256(content).hexdigest() != m.checksum:
                    raise DevError(f'"{m.name}" changed while it was read. Save it again.')
                (Path(copies) / m.name).write_bytes(content)
            try:
                self._run(migration_script(".", pending, self.login, self._login_password), folder=copies)
            except DevError as exc:
                error = str(exc).replace("psql:./", "")
                raise DevError(f"The SQL files did not run, and nothing changed:\n{error}") from exc
        return [m.name for m in pending]

    def _applied(self) -> dict[str, str]:
        *_, migrated, _ = self._state()
        if migrated != "t":
            return {}
        rows = self._run("SELECT name, checksum FROM dynamiq.migration;").splitlines()
        return dict(row.split("\t") for row in rows)

    def _state(self) -> list[str]:
        return self._run(_STATE_SQL).rstrip("\n").split("\t")

    def _run(self, script: str, folder: str | None = None) -> str:
        env = {**os.environ, "PGCONNECT_TIMEOUT": "10"}
        if self._password:
            env["PGPASSWORD"] = self._password
        result = subprocess.run(  # nosec B603
            [self._psql, "-X", "-w", "-qtA", "-F", "\t", "-v", "ON_ERROR_STOP=1", "-d", self._url],
            input=script.encode(),
            capture_output=True,
            env=env,
            cwd=folder,
        )
        if result.returncode != 0:
            raise DevError(result.stderr.decode(errors="replace").strip() or "psql failed")
        return result.stdout.decode(errors="replace")


def _with_login(parts, address: str, login: str) -> str:
    return parts._replace(netloc=f"{login}@{address}" if login else address).geturl()


@dataclass
class PlainRun(BaseRun):
    """A run without Docker: its two processes, and the database it was given."""

    host: str = LOCALHOST
    public_url: str | None = None
    database_url: str | None = None

    def __post_init__(self) -> None:
        if os.name == "nt":
            raise DevError("--no-docker works on Linux and macOS only. Run `dynamiq site dev` without it.")
        if self.public_url is not None:
            self.public_url = _origin(self.public_url)
        self._node = _program("node")
        self._npm = _program("npm")
        self._check_package()
        self.database = Database(self.database_url) if self.database_url else None
        super().__post_init__()
        self.edge: subprocess.Popen | None = None
        self.site: subprocess.Popen | None = None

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

    def start(self, reset: bool) -> None:
        """Opens the database and starts the edge. The site itself starts with the first update."""
        self._check_database(self.manifest)
        if self.database is not None:
            self.database.open(reset)
        if not _is_free(self.host, self.port):
            raise DevError(f"Port {self.port} is in use. Choose another one with --port.")
        self.site_port, self.gateway_port = _free_ports(2)
        self.write_config()
        self._start_edge()
        self.announce()

    def update(self, manifest: Manifest) -> list[str]:
        """Runs the new SQL files, tells the edge about the manifest and starts the site unless it runs
        already, then returns the names of the files. The site picks up its own code by itself."""
        self._check_database(manifest)
        ran = self.database.migrate(self.root, manifest.migrations) if manifest.migrations is not None else []
        same_env = (manifest.migrations is None) == (self.manifest.migrations is None)
        self.manifest = manifest
        if not (same_env and self.running(self.site)):
            stop_group(self.site)
            self._start_site()
        self.write_config()
        return ran

    def _check_database(self, manifest: Manifest) -> None:
        if manifest.migrations is not None and self.database is None:
            raise DevError(
                f"{MANIFEST_FILE} has a database, so --no-docker needs one: an empty Postgres {POSTGRES_VERSION} "
                f"database that is used for nothing else. Give its address with --database or in {DATABASE_ENV}."
            )

    def edge_config(self) -> dict[str, Any]:
        return {**super().edge_config(), "site_group": self.site.pid if self.site else None}

    def _start_edge(self) -> None:
        with resources.as_file(resources.files("dynamiq.cli.sites.local") / "edge.mjs") as script:
            copy = self.config_dir / "edge.mjs"
            shutil.copyfile(script, copy)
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
        self.edge = _start([self._node, str(copy)], env, self.config_dir, stdin=subprocess.PIPE)

    def _start_site(self) -> None:
        gateway = f"http://{LOCALHOST}:{self.gateway_port}"
        env = {
            "PORT": str(self.site_port),
            "DYNAMIQ_GATEWAY_URL": gateway,
            "DYNAMIQ_IDENTITY_KEYS_URL": f"{gateway}/v1/identity-keys",
            "DYNAMIQ_IDENTITY_AUDIENCE": AUDIENCE,
            "DYNAMIQ_SITE_TOKEN": self.site_token,
            "DYNAMIQ_DEV_URL": self.url,
            "TZ": "UTC",
        }
        if self.manifest.migrations is not None:
            env["DATABASE_URL"] = self.database.site_url()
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

    def _watched(self) -> Iterator[Path]:
        yield self.root / MANIFEST_FILE
        if self.manifest.migrations is not None:
            yield from (self.root / self.manifest.migrations).rglob("*.sql")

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
    return f"{parts.scheme}://{parts.netloc}"


def _start(command: list[str], env: dict[str, str], folder: Path, stdin: int) -> subprocess.Popen:
    """Starts a process in a group of its own, so that Ctrl+C reaches only the CLI, which then ends
    the whole group."""
    kept = {name: os.environ[name] for name in _KEPT_ENV if name in os.environ}
    return subprocess.Popen(  # nosec B603
        command,
        env={**kept, **env},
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
