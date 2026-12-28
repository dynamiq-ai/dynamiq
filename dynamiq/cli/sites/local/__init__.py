"""`dynamiq site dev`: a site on the builder's computer, run the way Dynamiq runs it.

Three containers share a Docker network with no way out to the internet: the site, built from its
own Dockerfile out of the files a push would upload; Postgres 18, when the manifest has a
database; and edge.mjs, which stands in for Dynamiq's edge and for the gateway to connected
services. Only the edge is reachable, on localhost.
"""

import hashlib
import json
import re
import secrets
import shutil
import subprocess  # nosec B404
import tempfile
import time
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

from dynamiq.cli.sites.link import MANIFEST_FILE
from dynamiq.cli.sites.source import list_files, pack

POSTGRES_IMAGE = "postgres:18"
EDGE_IMAGE = "node:26-alpine"

# What a live site gets, from the pod Dynamiq runs it in.
SITE_PLATFORM = "linux/amd64"
SITE_USER = "1000:1000"
SITE_MEMORY = "1g"
SITE_TMP = "2g"
SITE_PORT = 8080

AUDIENCE = "local"
DATABASE = "site"
OWNER_PASSWORD = "owner"  # nosec B105 - the database is reachable only on the run's own network
SITE_LOGIN = "site"
SITE_PASSWORD = "site"  # nosec B105

_MIGRATION_NAME = re.compile(r"^([0-9]{1,20})[_-][A-Za-z0-9._-]{1,150}\.sql$")
_TRANSACTION = re.compile(
    r"^\s*(BEGIN|COMMIT|END|ROLLBACK|ABORT|SAVEPOINT|RELEASE|START\s+TRANSACTION)\b", re.IGNORECASE | re.MULTILINE
)


class DevError(Exception):
    pass


@dataclass
class Visitor:
    email: str
    name: str
    user_id: str = "local-user"
    org_id: str = "local-org"


@dataclass
class Migration:
    name: str
    checksum: str


@dataclass
class Manifest:
    health: str
    migrations: str | None
    connectors: dict[str, dict[str, Any]] = field(default_factory=dict)


def read_manifest(root: Path) -> Manifest:
    """The parts of the manifest a local run needs. Raises DevError when it can't be read; the
    server's checks on push are the complete ones."""
    try:
        data = yaml.safe_load((root / MANIFEST_FILE).read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise DevError(f"Could not read {MANIFEST_FILE}: {exc}") from exc
    health = (data.get("runtime") or {}).get("health")
    if not isinstance(health, str) or not health.startswith("/"):
        raise DevError(f'{MANIFEST_FILE} needs "runtime.health", a path such as "/healthz".')
    database = data.get("database")
    connectors = {}
    for connector in data.get("connectors") or []:
        tools = {t["name"]: int(t.get("max_per_minute", 0)) for t in connector.get("tools") or []}
        connectors[connector["name"]] = {"slug": connector.get("connector_slug"), "tools": tools}
    return Manifest(
        health=health,
        migrations=(database or {}).get("migrations") if isinstance(database, dict) else None,
        connectors=connectors,
    )


def plan_migrations(root: Path, folder: str, applied: dict[str, str]) -> list[Migration]:
    """The SQL files to run, in order: those not run yet. Raises DevError for what a publish would
    refuse too, such as a changed file that already ran."""
    directory = root / folder
    files = sorted(p for p in directory.glob("*.sql")) if directory.is_dir() else []
    digits = None
    pending = []
    for path in files:
        match = _MIGRATION_NAME.match(path.name)
        if not match:
            raise DevError(f'Name "{path.name}" with a number and a description, such as "0001_create_contacts.sql".')
        if digits is None:
            digits = len(match.group(1))
        elif len(match.group(1)) != digits:
            raise DevError(
                f'Give the numbers of all SQL files as many digits: "{path.name}" has {len(match.group(1))}.'
            )
        content = path.read_bytes()
        checksum = hashlib.sha256(content).hexdigest()
        if path.name in applied:
            if applied[path.name] != checksum:
                raise DevError(
                    f"{folder}/{path.name} changed after it ran. Write a new SQL file instead, "
                    "or start the database over with --reset."
                )
            continue
        statement = _TRANSACTION.search(content.decode("utf-8", errors="replace"))
        if statement:
            raise DevError(
                f"{folder}/{path.name}: remove {statement.group(1).upper()}, Dynamiq runs the files in one transaction."
            )
        pending.append(Migration(name=path.name, checksum=checksum))
    return pending


def migration_script(folder_in_container: str, pending: list[Migration]) -> str:
    """The psql script that runs the files in one transaction and records them, as a publish does.
    Names are safe to quote as they match the pattern of file names."""
    lines = [
        "\\set ON_ERROR_STOP on",
        "SET client_min_messages = warning;",
        "BEGIN;",
        "CREATE SCHEMA IF NOT EXISTS dynamiq;",
        "CREATE TABLE IF NOT EXISTS dynamiq.migration "
        "(name text PRIMARY KEY, checksum text NOT NULL, applied_at timestamptz NOT NULL);",
    ]
    for m in pending:
        lines.append(f"\\i {folder_in_container}/{m.name}")
        lines.append(f"INSERT INTO dynamiq.migration VALUES ('{m.name}', '{m.checksum}', now());")  # nosec B608
    lines.append(RIGHTS_SQL)
    lines.append("COMMIT;")
    return "\n".join(lines) + "\n"


# The site's login, SITE_LOGIN, may read and write rows of every table but not change tables, as
# live.
RIGHTS_SQL = """
DO $$
DECLARE s text;
BEGIN
  IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'site') THEN
    CREATE ROLE site LOGIN PASSWORD 'site';
  END IF;
  EXECUTE 'REVOKE ALL ON SCHEMA dynamiq FROM PUBLIC, site';
  EXECUTE 'REVOKE CREATE ON SCHEMA public FROM PUBLIC';
  FOR s IN SELECT nspname FROM pg_namespace
    WHERE nspname NOT IN ('dynamiq', 'information_schema') AND nspname NOT LIKE 'pg\\_%'
  LOOP
    EXECUTE format('GRANT USAGE ON SCHEMA %I TO site', s);
    EXECUTE format('GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA %I TO site', s);
    EXECUTE format('GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA %I TO site', s);
  END LOOP;
END $$;
"""


def default_visitor() -> Visitor:
    """The builder, as git knows them, or a stand-in."""
    email = _git_config("user.email") or "builder@example.com"
    return Visitor(email=email, name=_git_config("user.name") or email.split("@")[0])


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
class Run:
    """One `dynamiq site dev`: the names of its containers and what they share."""

    root: Path
    port: int
    visitor: Visitor
    failures: dict[str, str]
    dashboard_url: str | None = None
    docker: Docker = field(default_factory=Docker)
    site_token: str = field(default_factory=lambda: secrets.token_urlsafe(24))

    def __post_init__(self) -> None:
        prefix = "dynamiq-dev-" + hashlib.sha256(str(self.root.resolve()).encode()).hexdigest()[:10]
        self.prefix = prefix
        self.internal = prefix + "-internal"
        self.public = prefix + "-public"
        self.db = prefix + "-db"
        self.volume = prefix + "-db"
        self.site = prefix + "-site"
        self.edge = prefix + "-edge"
        self.image = prefix + "-site"
        self.config_dir = Path(tempfile.mkdtemp(prefix="dynamiq-site-dev-"))
        self.manifest = read_manifest(self.root)

    def reset(self) -> None:
        self.docker.run("rm", "-f", self.db, check=False)
        self.docker.run("volume", "rm", "-f", self.volume, check=False)

    def start(self) -> None:
        self.stop(keep_config=True)
        self.docker.run("network", "create", "--internal", self.internal)
        self.docker.run("network", "create", self.public)
        self.write_config()
        if self.manifest.migrations is not None:
            self.start_database()
        self.start_edge()

    def write_config(self) -> None:
        config = {
            "visitor": self.visitor.__dict__,
            "audience": AUDIENCE,
            "site_token": self.site_token,
            "health": self.manifest.health,
            "connectors": self.manifest.connectors,
            "failures": self.failures,
            "dashboard_url": self.dashboard_url,
        }
        path = self.config_dir / "config.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(config), encoding="utf-8")
        temporary.replace(path)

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
            if time.monotonic() > deadline:
                raise DevError(
                    "Postgres did not start within a minute:\n" + self.docker.run("logs", self.db, check=False)
                )
            time.sleep(0.5)
        # The image restarts Postgres once after creating the database, so ready may come twice.
        time.sleep(1)
        while "accepting" not in self.docker.run(
            "exec", self.db, "pg_isready", "-U", "postgres", "-d", DATABASE, check=False
        ):
            time.sleep(0.5)

    def migrate(self) -> list[str]:
        """Runs the SQL files not run yet and returns their names."""
        if self.manifest.migrations is None:
            return []
        applied = self.applied()
        pending = plan_migrations(self.root, self.manifest.migrations, applied)
        folder = "/migrations"
        self.docker.run("exec", self.db, "rm", "-rf", folder)
        self.docker.run("exec", self.db, "mkdir", "-p", folder)
        for m in pending:
            self.docker.run("cp", str(self.root / self.manifest.migrations / m.name), f"{self.db}:{folder}/{m.name}")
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
        with resources.as_file(resources.files("dynamiq.cli.sites.local") / "edge.mjs") as script:
            edge_dir = self.config_dir / "edge"
            edge_dir.mkdir(exist_ok=True)
            shutil.copyfile(script, edge_dir / "edge.mjs")
        samples = self.root / "samples"
        mounts = ["-v", f"{edge_dir}:/edge:ro", "-v", f"{self.config_dir}:/config:ro"]
        if samples.is_dir():
            mounts += ["-v", f"{samples.resolve()}:/samples:ro"]
        self.docker.run(
            "run", "-d", "--name", self.edge, "--network", self.public,
            "-p", f"127.0.0.1:{self.port}:8080", *mounts,
            "--read-only", "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--user", "1000:1000",
            EDGE_IMAGE, "node", "/edge/edge.mjs",
        )  # fmt: skip
        self.docker.run("network", "connect", "--alias", "dynamiq", self.internal, self.edge)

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
            "DYNAMIQ_IDENTITY_KEYS_URL": "http://dynamiq:8081/v1/identity-keys",
            "DYNAMIQ_IDENTITY_AUDIENCE": AUDIENCE,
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

    def running(self, name: str) -> bool:
        return self.docker.run("inspect", "-f", "{{.State.Running}}", name, check=False).strip() == "true"

    def stop(self, keep_config: bool = False) -> None:
        for name in (self.site, self.edge, self.db):
            self.docker.run("rm", "-f", name, check=False)
        for network in (self.internal, self.public):
            self.docker.run("network", "rm", network, check=False)
        if not keep_config:
            shutil.rmtree(self.config_dir, ignore_errors=True)


def snapshot(root: Path) -> dict[str, float]:
    """The modification times of what a push would upload, to notice a change."""
    times = {}
    for name in list_files(root):
        try:
            times[name] = (root / name).stat().st_mtime
        except OSError:
            continue
    return times
