import json
import os
import shutil
import time
from types import SimpleNamespace

import pytest
import requests
from click.testing import CliRunner

from dynamiq.cli.commands.site import site
from dynamiq.cli.sites import local
from dynamiq.cli.sites.local import DevError, Visitor, plain
from dynamiq.cli.sites.local.plain import Database, PlainRun

URL = "postgres://owner:p%40ss@db.example.com:5433/site_dev?sslmode=require"

pytestmark = pytest.mark.skipif(os.name == "nt", reason="Works on Linux and macOS only.")

SERVER = """
import http from "node:http";
http.createServer((req, res) => {
  if (req.url === "/_dynamiq/schedules/tidy") res.writeHead(req.headers["dynamiq-schedule"] ? 204 : 401);
  res.end(req.url === "/env" ? JSON.stringify(process.env) : JSON.stringify(req.headers));
}).listen(process.env.PORT, "127.0.0.1");
"""


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "dynamiq.site.yaml").write_text(
        "version: 1\nruntime:\n  health: /healthz\nschedules:\n  - name: tidy\n    cron: 0 8 * * *\n"
    )
    (tmp_path / "package.json").write_text(json.dumps({"scripts": {"dev": "node server.mjs"}}))
    (tmp_path / "server.mjs").write_text(SERVER)
    (tmp_path / "node_modules").mkdir()
    return tmp_path


def with_database(folder):
    path = folder / "dynamiq.site.yaml"
    path.write_text(path.read_text() + "database:\n  migrations: migrations\n")
    (folder / "migrations").mkdir()
    return local.read_manifest(folder)


def plain_run(folder, **options):
    visitor = Visitor(email="ada@example.com", name="Ada")
    return PlainRun(root=folder, port=plain._free_ports(1)[0], visitor=visitor, failures={}, **options)


@pytest.fixture
def programs(monkeypatch):
    """Finds every program, so that a test which starts none needs none."""
    monkeypatch.setattr(shutil, "which", lambda name: f"/bin/{name}")


class Psql:
    """Stands in for psql: gives the state of a database and keeps what it was asked to run."""

    def __init__(self, monkeypatch, mark="", used="f", migrated="f", rows=""):
        self.state = f"site_dev\t18\t{mark}\t{migrated}\t{used}\n"
        self.rows = rows
        self.calls = []
        self.scripts = []
        monkeypatch.setattr(plain, "subprocess", SimpleNamespace(run=self.run))

    def run(self, command, input, env, cwd, **_):
        script = input.decode()
        self.calls.append((command, env))
        if script == plain._STATE_SQL:
            out = self.state
        elif script.startswith("SELECT name, checksum"):
            out = self.rows
        else:
            self.scripts.append(script)
            out = ""
        return SimpleNamespace(returncode=0, stdout=out.encode(), stderr=b"")


def test_the_password_of_the_database_stays_out_of_the_arguments(programs, monkeypatch):
    psql = Psql(monkeypatch)

    Database(URL).open(reset=False)

    command, env = psql.calls[0]
    assert command[-1] == "postgres://owner@db.example.com:5433/site_dev?sslmode=require"
    assert env["PGPASSWORD"] == "p@ss"


def test_the_site_gets_a_login_of_its_own(programs, monkeypatch):
    Psql(monkeypatch)
    database = Database(URL)

    database.open(reset=False)

    url = database.site_url()
    assert url.startswith(f"postgres://{database.login}:")
    assert url.endswith("@db.example.com:5433/site_dev?sslmode=require")
    assert "owner" not in url and "p%40ss" not in url


@pytest.mark.parametrize("reset", [True, False])
def test_a_database_with_something_else_in_it_is_refused(programs, monkeypatch, reset):
    psql = Psql(monkeypatch, used="t")

    with pytest.raises(DevError, match="did not make"):
        Database(URL).open(reset=reset)

    assert psql.scripts == []


@pytest.mark.parametrize(("reset", "scripts"), [(True, [plain._RESET_SQL]), (False, [])])
def test_only_a_reset_empties_the_database(programs, monkeypatch, reset, scripts):
    psql = Psql(monkeypatch, mark=local.DATABASE_MARK, used="t", migrated="t")

    Database(URL).open(reset=reset)

    assert psql.scripts == scripts


@pytest.mark.parametrize("url", ["dbname=site", "postgres://localhost", "mysql://localhost/site", "postgres://[a/b"])
def test_the_address_of_the_database_is_checked(programs, url):
    with pytest.raises(DevError, match="--database takes an address"):
        Database(url)


def test_migrate_runs_only_new_files_and_marks_the_database(folder, programs, monkeypatch):
    with_database(folder)
    (folder / "migrations" / "0001_a.sql").write_text("SELECT 1;")
    (folder / "migrations" / "0002_b.sql").write_text("SELECT 2;")
    checksum = "17db4fd369edb9244b9f91d9aeed145c3d04ad8ba6e95d06247f07a63527d11a"
    psql = Psql(monkeypatch, mark=local.DATABASE_MARK, used="t", migrated="t", rows=f"0001_a.sql\t{checksum}\n")
    database = Database(URL)
    database.open(reset=False)

    assert database.migrate(folder, "migrations") == ["0002_b.sql"]

    assert "\\i ./0002_b.sql" in psql.scripts[0]
    assert "0001_a.sql" not in psql.scripts[0]
    assert f"COMMENT ON SCHEMA dynamiq IS '{local.DATABASE_MARK}'" in psql.scripts[0]
    assert f"CREATE ROLE {database.login} LOGIN" in psql.scripts[0]


def test_migrate_does_not_run_a_file_that_was_not_checked(folder, programs, monkeypatch):
    with_database(folder)
    (folder / "migrations" / "0001_a.sql").write_text("SELECT 1;")
    psql = Psql(monkeypatch)
    monkeypatch.setattr(plain, "plan_migrations", lambda *_: [local.Migration("0001_a.sql", "of what it was before")])

    with pytest.raises(DevError, match="changed while it was read"):
        Database(URL).migrate(folder, "migrations")

    assert psql.scripts == []


def test_a_site_with_a_database_needs_one(folder, programs):
    with_database(folder)
    run = plain_run(folder)

    with pytest.raises(DevError, match="--database or in DYNAMIQ_SITE_DEV_DATABASE"):
        run.start(reset=False)
    run.stop()


@pytest.mark.parametrize(
    ("package", "message"),
    [
        (None, "missing or broken"),
        ("[]", "missing or broken"),
        ('{"scripts": {"start": "node a.js"}}', 'the "dev" script'),
    ],
)
def test_the_site_needs_a_dev_script(folder, programs, package, message):
    (folder / "package.json").unlink()
    if package:
        (folder / "package.json").write_text(package)

    with pytest.raises(DevError, match=message):
        plain_run(folder)


def test_the_site_needs_its_packages(folder, programs):
    (folder / "node_modules").rmdir()

    with pytest.raises(DevError, match="npm install"):
        plain_run(folder)


@pytest.mark.parametrize("url", ["8080-box.example.com", "ftp://example.com", "https://example.com/page", "https://"])
def test_the_public_address_is_an_origin(folder, programs, url):
    with pytest.raises(DevError, match="--url takes"):
        plain_run(folder, public_url=url)


def test_the_options_of_a_plain_run_need_it(folder, monkeypatch):
    monkeypatch.chdir(folder)

    result = CliRunner().invoke(site, ["dev", "--host", "0.0.0.0"])

    assert result.exit_code == 2
    assert "only with --no-docker" in result.output


def test_a_snapshot_notices_the_manifest_and_the_sql_files_only(folder, programs):
    with_database(folder)
    run = plain_run(folder)
    before = run.snapshot()

    (folder / "server.mjs").write_text("changed")
    assert run.snapshot() == before

    (folder / "migrations" / "0001_a.sql").write_text("SELECT 1;")
    after = run.snapshot()
    assert after != before

    (folder / "dynamiq.site.yaml").write_text("version: 1\n")
    assert run.snapshot() != after
    run.stop()


needs_node = pytest.mark.skipif(
    shutil.which("node") is None or shutil.which("npm") is None, reason="Needs Node.js and npm."
)


@pytest.fixture
def running(folder, monkeypatch):
    monkeypatch.setenv("SECRET_OF_THE_BUILDER", "x")
    run = plain_run(folder, public_url="https://8080-box.example.com/")
    run.start(reset=False)
    run.update(run.manifest)
    assert eventually(run.healthy)
    yield run
    run.stop()


def eventually(check, seconds=15):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if check():
            return True
        time.sleep(0.05)
    return False


def group_is_gone(process):
    process.poll()
    try:
        os.killpg(process.pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:  # macOS, while an ended process waits to be collected.
        return False
    return False


@needs_node
def test_the_site_runs_behind_the_edge(running, folder):
    headers = requests.get(f"{running.edge_url}/page", timeout=5).json()

    assert headers["dynamiq-identity"]
    assert headers["x-forwarded-proto"] == "https"
    assert local.run_schedule(folder, "tidy") is None
    assert requests.post(f"{running.edge_url}/_dynamiq/schedules/tidy", timeout=5).status_code == 404


@needs_node
def test_the_site_gets_nothing_of_the_builders_environment(running):
    env = requests.get(f"{running.edge_url}/env", timeout=5).json()

    assert "SECRET_OF_THE_BUILDER" not in env
    assert env["DYNAMIQ_DEV_URL"] == "https://8080-box.example.com"
    assert env["TZ"] == "UTC"


@needs_node
def test_a_change_of_the_manifest_keeps_the_site_running(running, folder):
    before = running.site
    manifest = local.read_manifest(folder)
    manifest.schedules = []

    running.update(manifest)

    assert running.site is before
    assert "no schedule" in local.run_schedule(folder, "tidy")


@needs_node
def test_stop_ends_everything_the_run_started(running, folder):
    edge, server = running.edge, running.site

    running.stop()

    assert eventually(lambda: group_is_gone(edge) and group_is_gone(server))
    assert not running.config_dir.exists()
    assert not (folder / ".dynamiq" / "local" / "dev.json").exists()


@needs_node
def test_the_site_ends_when_the_cli_is_killed(running):
    running.edge.stdin.close()  # What the end of the CLI's process does.

    assert eventually(lambda: group_is_gone(running.edge) and group_is_gone(running.site))


@needs_node
def test_a_port_in_use_is_named(running, folder):
    second = plain_run(folder)
    second.port = running.port

    with pytest.raises(DevError, match=f"Port {running.port} is in use"):
        second.start(reset=False)
    shutil.rmtree(second.config_dir)
