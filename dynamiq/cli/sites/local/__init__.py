"""`dynamiq site dev`: a site on the builder's computer, run the way Dynamiq runs it.

Three containers share a Docker network with no way out to the internet: the site, built from its
own Dockerfile out of the files a push would upload; Postgres 18, when the manifest has a
database; and edge.mjs, which stands in for Dynamiq's edge and for the gateway to connected
services. Only the edge is reachable, on localhost. What visitors upload stays in the folder of the
site, for as long as its database.

plain.py runs the same without Docker, for places that have none.
"""

import hashlib
import json
import os
import re
import secrets
import shutil
import subprocess  # nosec B404
import tempfile
import time
from contextlib import suppress
from dataclasses import dataclass, field
from email.utils import parseaddr
from importlib import resources
from pathlib import Path
from typing import Any, ClassVar
from urllib.parse import quote

import requests
import yaml

from dynamiq.cli.sites.link import MANIFEST_FILE
from dynamiq.cli.sites.local import sql
from dynamiq.cli.sites.source import list_files, pack
from dynamiq.cli.sites.state import LOCAL_FOLDER, local_folder

POSTGRES_IMAGE = "postgres:18"
EDGE_IMAGE = "node:26-alpine"

# What a live site gets, from the pod Dynamiq runs it in.
SITE_PLATFORM = "linux/amd64"
SITE_USER = "1000:1000"
SITE_MEMORY = "1g"
SITE_TMP = "2g"
SITE_PORT = 8080

# Longer than the edge waits for the site.
RUN_TIMEOUT_SECONDS = 330

# Where a run says how `run-schedule --local` reaches it, for as long as it goes on.
RUN_FILE = "dev.json"
COPY_FILE = "copy-id"

EDGE_PROGRAM = ("edge.mjs", "files.mjs")

# The largest "max_size_mb" that the server takes.
MAX_FILE_SIZE_MB = 128

# The target of --fail for uploads, and the codes it takes. No tool has such a name, as each has a "/".
UPLOAD = "upload"
UPLOAD_FAILURES = (
    "file_too_large", "storage_full", "file_blocked", "file_scan_pending", "upload_interrupted", "sign_in_required",
)  # fmt: skip

AUDIENCE = "local"
DATABASE = "site"
OWNER_PASSWORD = "owner"  # nosec B105 - the database is reachable only on the run's own network
SITE_LOGIN = "site"
SITE_PASSWORD = "site"  # nosec B105

_HEALTH_PATH = re.compile(r"/(?!/)[^?#\s\\]*")
_OCTAL = re.compile(r"[-+]?0[0-7]+")
_PREFIXED = re.compile(r"[-+]?0([xX][0-9a-fA-F]+|[oO][0-7]+|[bB][01]+)")
_DECIMAL = re.compile(r"[-+]?(\.[0-9]+|[0-9]+(\.[0-9]*)?)([eE][-+]?[0-9]+)?")
_MIGRATION_NAME = re.compile(r"^([0-9]{1,20})[_-][A-Za-z0-9._-]{1,150}\.sql$")


class DevError(Exception):
    pass


@dataclass
class Visitor:
    email: str
    name: str
    org_id: str = "local-org"
    user_id: str = ""

    def __post_init__(self) -> None:
        # A user ID of its own for every address, as the site may keep data by it.
        if not self.user_id:
            self.user_id = "local-" + hashlib.sha256(self.email.lower().encode()).hexdigest()[:16]


@dataclass
class Migration:
    name: str
    checksum: str


@dataclass
class Manifest:
    health: str
    migrations: str | None
    connectors: dict[str, dict[str, Any]] = field(default_factory=dict)
    schedules: list[str] = field(default_factory=list)

    # None for a site that takes no files.
    max_file_size_mb: int | None = None


class _ManifestLoader(yaml.SafeLoader):
    """Reads "off", "2026-12-29" and the like as text, as the server does where it expects text. YAML
    would make a boolean and a date of them."""


_ManifestLoader.yaml_implicit_resolvers = {
    first: [(tag, pattern) for tag, pattern in resolvers if tag.rpartition(":")[2] in ("null", "merge")]
    for first, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}


class _Quoted(str):
    """A text in quotes, which the server takes for no number."""


def _construct_text(loader: _ManifestLoader, node: yaml.ScalarNode) -> str:
    text = loader.construct_scalar(node)
    return _Quoted(text) if node.style else text


_ManifestLoader.add_constructor("tag:yaml.org,2002:str", _construct_text)
for _tag in ("int", "float"):  # "!!int 30" is as good as 30.
    _ManifestLoader.add_constructor(f"tag:yaml.org,2002:{_tag}", yaml.SafeLoader.construct_scalar)


def read_manifest(root: Path) -> Manifest:
    """The parts of the manifest a local run needs. Raises DevError when it can't be read; the
    server's checks on push are the complete ones."""
    try:
        text = (root / MANIFEST_FILE).read_text(encoding="utf-8")
        data = yaml.load(text, Loader=_ManifestLoader) or {}  # nosec B506 - it is a SafeLoader
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise DevError(f"Could not read {MANIFEST_FILE}: {exc}") from exc
    try:
        health = (data.get("runtime") or {}).get("health")
        database = data.get("database")
        migrations = database.get("migrations") if isinstance(database, dict) else None
        connectors = {}
        for connector in data.get("connectors") or []:
            tools = {_text(t["name"]): _number(t.get("max_per_minute")) for t in connector.get("tools") or []}
            connectors[_text(connector["name"])] = {
                "slug": _text(connector.get("connector_slug") or ""),
                "account_owner": connector.get("account_owner") or "site",
                "tools": tools,
            }
        schedules = [_text(schedule["name"]) for schedule in data.get("schedules") or []]
        files = data.get("files")
        max_file_size_mb = None if files is None else _number(files.get("max_size_mb"))
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise DevError(f"{MANIFEST_FILE} is not valid: {exc!r}. A push shows what is wrong in it.") from exc
    for name, connector in connectors.items():
        if connector["account_owner"] not in ("site", "visitor"):
            raise DevError(f'"account_owner" of the connector "{name}" in {MANIFEST_FILE} must be "site" or "visitor".')
    if not isinstance(health, str) or not _HEALTH_PATH.fullmatch(health):
        raise DevError(f'{MANIFEST_FILE} needs "runtime.health", a path such as "/healthz".')
    if migrations is not None and not isinstance(migrations, str):
        raise DevError(f'"database.migrations" in {MANIFEST_FILE} must be the name of a folder.')
    if max_file_size_mb is not None and not 1 <= max_file_size_mb <= MAX_FILE_SIZE_MB:
        raise DevError(f'"files.max_size_mb" in {MANIFEST_FILE} must be from 1 to {MAX_FILE_SIZE_MB}.')
    return Manifest(
        health=health,
        migrations=migrations,
        connectors=connectors,
        schedules=schedules,
        max_file_size_mb=max_file_size_mb,
    )


def _text(value: Any) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{value!r} is not text")
    return value


def _number(value: Any) -> int:
    """A number as the server reads it, for which both 010 and 08 are 8, and both 3e1 and 30.7 are 30."""
    if value is None:
        return 0
    text = _text(value)
    if isinstance(text, _Quoted):
        raise TypeError(f"{value!r} is text and not a number")
    digits = text if text.startswith(("_", ".")) else text.replace("_", "")
    if _OCTAL.fullmatch(digits):
        number = int(digits, 8)
    elif _PREFIXED.fullmatch(digits):
        number = int(digits, 0)
    elif _DECIMAL.fullmatch(digits):
        number = int(digits) if digits.lstrip("+-").isdigit() else float(digits)
    else:
        raise TypeError(f"{value!r} is not a number")
    if not -(2**63) <= number < 2**63:
        raise TypeError(f"{value!r} is too large")
    return int(number)


def copy_id(root: Path) -> str:
    """Tells this copy of the code from every other one, also from the next in the same folder."""
    if known := known_copy_id(root):
        return known
    made = secrets.token_hex(16)
    (local_folder(root) / COPY_FILE).write_text(made + "\n", encoding="utf-8")
    return made


def known_copy_id(root: Path) -> str | None:
    """The ID that `copy_id` gave the code in the folder, or None when it gave none."""
    with suppress(FileNotFoundError, NotADirectoryError):
        return (root / LOCAL_FOLDER / COPY_FILE).read_text(encoding="utf-8").strip() or None
    return None


def plan_migrations(root: Path, folder: str, applied: dict[str, str]) -> list[Migration]:
    """The SQL files to run, in order: those not run yet. Raises DevError for what a push or a
    publish would refuse too, such as a changed file that already ran or a new one out of order."""
    directory = root / folder
    if not directory.is_dir():
        return []
    for nested in directory.rglob("*.sql"):
        if nested.parent != directory:
            raise DevError(f'Put "{nested.relative_to(root)}" directly in {folder}: folders in it are not read.')
    digits = None
    numbers: dict[str, str] = {}
    problems = []
    files = []
    for path in sorted(directory.glob("*.sql")):
        name = path.name
        if name.endswith(".down.sql"):
            raise DevError(
                f'Remove "{name}": an SQL file runs once and is never undone. '
                "Write a new file that changes the tables back."
            )
        match = _MIGRATION_NAME.match(name)
        if not match:
            raise DevError(f'Name "{name}" with a number and a description, such as "0001_create_contacts.sql".')
        number = match.group(1)
        if digits is None:
            digits = len(number)
        elif len(number) != digits:
            raise DevError(
                f'Give the numbers of all SQL files as many digits: "{name}" has {len(number)} and others have {digits}.'
            )
        if number in numbers:
            raise DevError(f'"{numbers[number]}" and "{name}" have the same number.')
        numbers[number] = name
        try:
            content = path.read_bytes()
        except OSError as exc:
            raise DevError(f'Could not read "{name}": {exc.strerror}.') from exc
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError:
            text = None
        if text is None or "\0" in text:
            raise DevError(f'"{name}" is not UTF-8 text.')
        if text.startswith("\ufeff"):
            raise DevError(f'Save "{name}" as UTF-8 without a byte order mark, which Postgres takes for SQL.')
        problems += [f"{name}, line {line}: {reason}" for line, reason in sql.problems(text)]
        files.append(Migration(name=name, checksum=hashlib.sha256(content).hexdigest()))
    if problems:
        raise DevError(
            "Dynamiq runs all new SQL files in one transaction, which some of them would break:\n" + "\n".join(problems)
        )

    last = max(applied, default="")
    pending = []
    for m in files:
        if m.name in applied:
            if applied[m.name] != m.checksum:
                raise DevError(
                    f'"{m.name}" already ran on the database and has changed since. An SQL file runs only once, '
                    "so put it back as it was and write the change in a new file, or start the database over with --reset."
                )
        elif m.name < last:
            raise DevError(
                f'"{m.name}" is new, but "{last}" already ran and SQL files run in the order of their names. '
                "Rename the new file so that its number is higher."
            )
        else:
            pending.append(m)
    return pending


def migration_script(
    folder: str, pending: list[Migration], login: str = SITE_LOGIN, password: str = SITE_PASSWORD, first: str = ""
) -> str:
    """The psql script that runs the files in one transaction and records them, as a publish does,
    and gives the site's login its rights. `first` is SQL to run before them in the same transaction.
    Names are safe to quote as they match the pattern of file names; the folder, the login and the
    password must be safe as they are."""
    lines = [
        "\\set ON_ERROR_STOP on",
        "SET client_min_messages = warning;",
        "BEGIN;",
        first,
        "CREATE SCHEMA IF NOT EXISTS dynamiq;",
        "CREATE TABLE IF NOT EXISTS dynamiq.migration "
        "(name text PRIMARY KEY, checksum text NOT NULL, applied_at timestamptz NOT NULL);",
    ]
    for m in pending:
        lines.append(f"\\i {folder}/{m.name}")
        lines.append(f"INSERT INTO dynamiq.migration VALUES ('{m.name}', '{m.checksum}', now());")  # nosec B608
    lines.append(_rights_sql(login, password))
    lines.append("COMMIT;")
    return "\n".join(lines) + "\n"


def _rights_sql(login: str, password: str) -> str:
    """Lets the site's login read and write rows of every table but not change tables, as live."""
    return f"""
DO $$
DECLARE s text;
BEGIN
  IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = '{login}') THEN
    CREATE ROLE {login} LOGIN;
  END IF;
  ALTER ROLE {login} PASSWORD '{password}';
  EXECUTE 'REVOKE ALL ON SCHEMA dynamiq FROM PUBLIC, {login}';
  EXECUTE 'REVOKE CREATE ON SCHEMA public FROM PUBLIC';
  FOR s IN SELECT nspname FROM pg_namespace
    WHERE nspname NOT IN ('dynamiq', 'information_schema') AND nspname NOT LIKE 'pg\\_%'
  LOOP
    EXECUTE format('GRANT USAGE ON SCHEMA %I TO {login}', s);
    EXECUTE format('GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA %I TO {login}', s);
    EXECUTE format('GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA %I TO {login}', s);
  END LOOP;
END $$;
"""  # nosec B608


def default_visitor() -> Visitor:
    """The builder, as git knows them, or a stand-in."""
    email = _git_config("user.email") or "builder@example.com"
    return Visitor(email=email, name=_git_config("user.name") or email.split("@")[0])


def parse_visitor(value: str) -> Visitor:
    """The visitor given as an address, or as "Name <address>"."""
    name, email = parseaddr(value)
    if "@" not in email:
        raise DevError(f'--as takes an email address, such as "Ada Lovelace <ada@example.com>", not "{value}".')
    return Visitor(email=email, name=name or email.split("@")[0])


def _git_config(key: str) -> str:
    git = shutil.which("git")
    if git is None:
        return ""
    result = subprocess.run([git, "config", key], capture_output=True, text=True)  # nosec B603
    return result.stdout.strip()


def parse_failures(values: tuple[str, ...]) -> dict[str, str]:
    failures = {}
    for value in values:
        target, sep, code = value.partition("=")
        if target == UPLOAD:
            if code not in UPLOAD_FAILURES:
                raise DevError(f"--fail {UPLOAD}=CODE takes one of these codes: {', '.join(UPLOAD_FAILURES)}.")
            failures[target] = code
            continue
        if not sep or target.count("/") != 1 or not code:
            raise DevError(f'--fail takes CONNECTOR/TOOL=CODE, such as "crm/send_email=limit_reached", not "{value}".')
        failures[target] = code
    return failures


class Docker:
    """The docker CLI. Every call raises DevError with docker's own words when it fails."""

    def __init__(self) -> None:
        self.path = shutil.which("docker")
        if self.path is None:
            raise DevError("dynamiq site dev needs Docker. Install Docker Desktop or Docker Engine.")

    def run(self, *args: str, input: bytes | str | None = None, check: bool = True) -> str:
        result = subprocess.run(  # nosec B603
            [self.path, *args], input=input.encode() if isinstance(input, str) else input, capture_output=True
        )
        if check and result.returncode != 0:
            raise DevError(result.stderr.decode(errors="replace").strip() or f"docker {args[0]} failed")
        return result.stdout.decode(errors="replace")

    def stream(self, *args: str) -> subprocess.Popen:
        return subprocess.Popen(  # nosec B603
            [self.path, *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
        )


@dataclass
class BaseRun:
    """One `dynamiq site dev`, with Docker or without: its lock, and what it tells the edge."""

    # The files belong to the database of a run, and Docker and a run without it have one each.
    UPLOADS_FOLDER: ClassVar[str]

    root: Path
    port: int
    visitor: Visitor
    failures: dict[str, str]
    site_token: str = field(default_factory=lambda: secrets.token_urlsafe(24))
    run_key: str = field(default_factory=lambda: secrets.token_urlsafe(24))

    def __post_init__(self) -> None:
        self.manifest = self.first_manifest()
        self.prefix = container_prefix(self.root)
        self.config_dir = Path(tempfile.mkdtemp(prefix="dynamiq-site-dev-"))
        self._lock: Any = None

    def first_manifest(self) -> Manifest:
        return read_manifest(self.root)

    @property
    def uploads(self) -> Path:
        """The folder of the files that visitors upload."""
        return self.root.resolve() / LOCAL_FOLDER / "files" / self.UPLOADS_FOLDER

    @property
    def url(self) -> str:
        """The address a browser opens the site at."""
        return f"http://localhost:{self.port}"

    @property
    def edge_url(self) -> str:
        """The address the edge answers at on this computer."""
        return f"http://127.0.0.1:{self.port}"

    def lock(self) -> None:
        """Makes sure no other run uses this folder, whose containers it would replace. Raises
        DevError when one does. The lock ends with the process."""
        # In the home folder, which every terminal of the user shares, unlike the temporary one.
        folder = Path.home() / ".cache" / "dynamiq" / "site-dev"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{self.prefix}.lock"
        handle = open(path, "a+b")  # noqa: SIM115 - held until the process ends
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            handle.close()
            shutil.rmtree(self.config_dir, ignore_errors=True)
            raise DevError(f"dynamiq site dev already runs for {self.root}. Stop it first, or use that one.") from exc
        self._lock = handle

    def write_config(self) -> None:
        """Tells the edge how the site runs, which it reads for every request."""
        path = self.config_dir / "config.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.edge_config()), encoding="utf-8")
        temporary.replace(path)

    def edge_config(self) -> dict[str, Any]:
        return {
            "visitor": self.visitor.__dict__,
            "audience": AUDIENCE,
            "site_token": self.site_token,
            "run_key": self.run_key,
            "health": self.manifest.health,
            "connectors": self.manifest.connectors,
            "schedules": self.manifest.schedules,
            "files": {"max_size_mb": self.manifest.max_file_size_mb} if self.manifest.max_file_size_mb else None,
            "failures": self.failures,
            "site_url": self.url,
        }

    def copy_edge(self, folder: Path) -> Path:
        """Copies the program of the edge into the folder, and returns the file that starts it."""
        folder.mkdir(exist_ok=True)
        for name in EDGE_PROGRAM:
            with resources.as_file(resources.files("dynamiq.cli.sites.local") / name) as file:
                shutil.copyfile(file, folder / name)
        local_folder(self.root)
        self.uploads.mkdir(parents=True, exist_ok=True)
        return folder / EDGE_PROGRAM[0]

    def forget_uploads(self) -> None:
        shutil.rmtree(self.uploads, ignore_errors=True)
        if self.uploads.exists():
            raise DevError(f"The files uploaded before can't be deleted. Delete {self.uploads} yourself and try again.")
        self.uploads.mkdir(parents=True)

    def announce(self) -> None:
        """Lets `run-schedule --local` find this run."""
        path = local_folder(self.root) / RUN_FILE
        path.write_text(json.dumps({"url": self.edge_url, "run_key": self.run_key}) + "\n", encoding="utf-8")

    def clean_up(self) -> None:
        (self.root / LOCAL_FOLDER / RUN_FILE).unlink(missing_ok=True)
        shutil.rmtree(self.config_dir, ignore_errors=True)


@dataclass
class Run(BaseRun):
    """A run in Docker: the names of its containers and what they share."""

    UPLOADS_FOLDER = "docker"

    docker: Docker = field(default_factory=Docker)

    def __post_init__(self) -> None:
        super().__post_init__()
        prefix = self.prefix
        self.internal = prefix + "-internal"
        self.public = prefix + "-public"
        self.db = prefix + "-db"
        self.volume = prefix + "-db"
        self.site = prefix + "-site"
        self.edge = prefix + "-edge"
        self.image = prefix + "-site"

    def reset(self) -> None:
        self.docker.run("rm", "-f", self.db, check=False)
        self.docker.run("volume", "rm", "-f", self.volume)
        self.forget_uploads()

    def start(self) -> None:
        self.stop(keep_config=True)
        self.docker.run("network", "create", "--internal", self.internal)
        self.docker.run("network", "create", self.public)
        self.write_config()
        if self.manifest.migrations is not None:
            self.start_database()
        self.start_edge()

    def update(self, manifest: Manifest) -> list[str]:
        """Builds the site, runs its new SQL files and starts it with the manifest given, then
        returns the names of the files. When a step fails, the running site and its database stay
        as they were, except that SQL files that ran before a later step failed stay applied."""
        self.build()
        if manifest.migrations is not None and not self.running(self.db):
            self.start_database()
        ran = self.migrate(manifest)
        self.manifest = manifest
        self.write_config()
        self.start_site()
        return ran

    def start_database(self) -> None:
        self.docker.run(
            "run", "-d", "--name", self.db, "--network", self.internal, "--network-alias", "db",
            "-v", f"{self.volume}:/var/lib/postgresql",
            "-e", f"POSTGRES_PASSWORD={OWNER_PASSWORD}", "-e", f"POSTGRES_DB={DATABASE}",
            POSTGRES_IMAGE,
        )  # fmt: skip
        deadline = time.monotonic() + 60
        while "accepting" not in self.docker.run(
            "exec", self.db, "pg_isready", "-U", "postgres", "-d", DATABASE, check=False
        ):
            if time.monotonic() > deadline or not self.running(self.db):
                raise DevError(
                    "Postgres did not start within a minute:\n" + self.docker.run("logs", self.db, check=False)
                )
            time.sleep(0.5)
        # The image restarts Postgres once after creating the database, so ready may come twice.
        time.sleep(1)
        while "accepting" not in self.docker.run(
            "exec", self.db, "pg_isready", "-U", "postgres", "-d", DATABASE, check=False
        ):
            if time.monotonic() > deadline or not self.running(self.db):
                raise DevError(
                    "Postgres did not start within a minute:\n" + self.docker.run("logs", self.db, check=False)
                )
            time.sleep(0.5)

    def migrate(self, manifest: Manifest) -> list[str]:
        """Runs the SQL files not run yet and returns their names."""
        if manifest.migrations is None:
            return []
        applied = self.applied()
        pending = plan_migrations(self.root, manifest.migrations, applied)
        folder = "/migrations"
        self.docker.run("exec", self.db, "rm", "-rf", folder)
        self.docker.run("exec", self.db, "mkdir", "-p", folder)
        for m in pending:
            self.docker.run("cp", str(self.root / manifest.migrations / m.name), f"{self.db}:{folder}/{m.name}")
        script = migration_script(folder, pending)
        result = subprocess.run(  # nosec B603
            [self.docker.path, "exec", "-i", self.db, "psql", "-q", "-U", "postgres", "-d", DATABASE],
            input=script.encode(),
            capture_output=True,
        )
        if result.returncode != 0:
            error = result.stderr.decode(errors="replace").strip().replace(f"psql:{folder}/", "")
            raise DevError(f"The SQL files did not run, and nothing changed:\n{error}")
        return [m.name for m in pending]

    def applied(self) -> dict[str, str]:
        out = self.docker.run(
            "exec", self.db, "psql", "-qtAX", "-U", "postgres", "-d", DATABASE, "-F", "\t", "-c",
            "SELECT name, checksum FROM dynamiq.migration WHERE to_regclass('dynamiq.migration') IS NOT NULL",
            check=False,
        )  # fmt: skip
        rows = [line.split("\t") for line in out.splitlines() if "\t" in line]
        return {name: checksum for name, checksum in rows}

    def start_edge(self) -> None:
        edge_dir = self.copy_edge(self.config_dir / "edge").parent
        # The whole folder, so that samples/ added while the run goes on is seen too.
        mounts = [
            "-v", f"{edge_dir}:/edge:ro", "-v", f"{self.config_dir}:/config:ro", "-v", f"{self.root.resolve()}:/project:ro",
            "-v", f"{self.uploads}:/files",
        ]  # fmt: skip
        self.docker.run(
            "run", "-d", "--name", self.edge, "--network", self.public,
            "-p", f"127.0.0.1:{self.port}:8080", *mounts,
            "--read-only", "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--user", host_user(),
            EDGE_IMAGE, "node", "/edge/edge.mjs",
        )  # fmt: skip
        self.docker.run("network", "connect", "--alias", "dynamiq", self.internal, self.edge)
        self.announce()

    def build(self) -> None:
        """Builds the site's image from exactly what a push would upload."""
        source = pack(self.root)
        try:
            with open(source.path, "rb") as archive:
                result = subprocess.run(  # nosec B603
                    [self.docker.path, "build", "--platform", SITE_PLATFORM, "-t", self.image, "-"],
                    stdin=archive,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                )
        finally:
            source.path.unlink(missing_ok=True)
        if result.returncode != 0:
            log = result.stdout.decode(errors="replace").strip().splitlines()
            raise DevError("The build failed:\n" + "\n".join(log[-40:]))

    def start_site(self) -> None:
        self.docker.run("rm", "-f", self.site, check=False)
        env = {
            "PORT": str(SITE_PORT),
            "DYNAMIQ_GATEWAY_URL": "http://dynamiq:8081",
            "DYNAMIQ_SIGNING_KEYS_URL": "http://dynamiq:8081/v1/signing-keys",
            "DYNAMIQ_TOKEN_AUDIENCE": AUDIENCE,
            "DYNAMIQ_SITE_TOKEN": self.site_token,
        }
        if self.manifest.migrations is not None:
            env["DATABASE_URL"] = f"postgres://{SITE_LOGIN}:{SITE_PASSWORD}@db:5432/{DATABASE}?sslmode=disable"
        args = [f"--env={name}={value}" for name, value in env.items()]
        self.docker.run(
            "run", "-d", "--name", self.site, "--network", self.internal, "--network-alias", "site",
            "--platform", SITE_PLATFORM, "--user", SITE_USER, "--read-only",
            "--tmpfs", f"/tmp:rw,size={SITE_TMP},mode=1777", "--memory", SITE_MEMORY,  # nosec B108 - in the container
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges", *args, self.image,
        )  # fmt: skip

    def healthy(self) -> bool:
        out = self.docker.run(
            "exec", self.edge, "wget", "-q", "-O", "-", "-T", "5", "http://127.0.0.1:8080/_dynamiq/health", check=False
        )
        return out.strip().startswith("2")

    def output(self, name: str) -> subprocess.Popen:
        """Prints what a container writes, from its start: a site that fails at once has written
        already."""
        return self.docker.stream("logs", "-f", name)

    def running(self, name: str) -> bool:
        return self.docker.run("inspect", "-f", "{{.State.Running}}", name, check=False).strip() == "true"

    def stop(self, keep_config: bool = False) -> None:
        for name in (self.site, self.edge, self.db):
            self.docker.run("rm", "-f", name, check=False)
        for network in (self.internal, self.public):
            self.docker.run("network", "rm", network, check=False)
        if not keep_config:
            self.clean_up()


def container_prefix(root: Path) -> str:
    """How the names of the containers start that run the site in this folder."""
    return "dynamiq-dev-" + hashlib.sha256(str(root.resolve()).encode()).hexdigest()[:10]


def run_schedule(root: Path, name: str) -> str | None:
    """Runs a schedule on the site that `dynamiq site dev` runs from this folder, and returns why it
    failed, or None. Raises DevError when no site runs."""
    try:
        run = json.loads((root / LOCAL_FOLDER / RUN_FILE).read_text(encoding="utf-8"))
        url = f"{run['url']}/_dynamiq/schedules/{quote(name, safe='')}"
        response = ask_edge("POST", url, RUN_TIMEOUT_SECONDS, headers={"Dynamiq-Run-Key": run["run_key"]})
        return response.json()["error"]
    # A run that was killed leaves its file behind, and something else may answer at its address.
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise DevError(f"No site runs from {root}. Start it with `dynamiq site dev` and try again.") from exc


def ask_edge(method: str, url: str, timeout: float, headers: dict[str, str] | None = None) -> requests.Response:
    with requests.Session() as session:
        session.trust_env = False  # No proxy: the edge is on this computer.
        return session.request(method, url, headers=headers, timeout=timeout)


def host_user() -> str:
    """The user to run the edge as, so that it can read the files of this run, which only their
    owner may read, and the folder of the site. Docker Desktop maps any user to the owner."""
    if hasattr(os, "getuid"):
        return f"{os.getuid()}:{os.getgid()}"
    return "1000:1000"


def snapshot(root: Path) -> dict[str, float]:
    """The modification times of what a push would upload, to notice a change."""
    times = {}
    for name in list_files(root):
        try:
            times[name] = (root / name).stat().st_mtime
        except OSError:
            continue
    return times
