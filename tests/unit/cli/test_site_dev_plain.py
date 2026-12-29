import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest
import requests
from click.testing import CliRunner

from dynamiq.cli.commands.site import _Watch, site
from dynamiq.cli.sites import local
from dynamiq.cli.sites.local import DevError, Visitor, plain
from dynamiq.cli.sites.local.plain import Database, DatabaseError, PlainRun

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


def test_the_password_of_the_database_stays_out_of_the_arguments(programs, tmp_path):
    database = Database(URL, tmp_path)

    assert database._command()[-1] == "postgresql://owner@db.example.com:5433/site_dev?sslmode=require"
    assert database._env()["PGPASSWORD"] == "p@ss"


@pytest.mark.parametrize(
    ("url", "address"),
    [
        (URL, "@db.example.com:5433/site_dev?sslmode=require"),
        ("postgres:///site_dev", "@/site_dev"),
        ("postgresql:///site_dev?host=/tmp", "@/site_dev?host=/tmp"),
    ],
)
def test_the_site_gets_a_login_of_its_own(programs, tmp_path, url, address):
    database = Database(url, tmp_path)
    database.login = "site_dev_1"

    assert database.site_url() == f"postgresql://site_dev_1:{database._login_password}{address}"


@pytest.mark.parametrize("url", ["dbname=site", "postgres://localhost", "mysql://localhost/site", "postgres://[a/b"])
def test_the_address_of_the_database_is_checked(programs, tmp_path, url):
    with pytest.raises(DevError, match="--database takes an address"):
        Database(url, tmp_path)


def postgres_programs():
    """The folder with the newest Postgres of this computer, or None."""
    found = shutil.which("initdb")
    if found:
        return Path(found).resolve().parent
    folders = [*Path("/usr/lib/postgresql").glob("*/bin"), *Path("/opt/homebrew/opt").glob("postgresql@*/bin")]
    return max((f for f in folders if (f / "initdb").exists()), default=None, key=lambda f: re.findall(r"\d+", str(f)))


@pytest.fixture(scope="session")
def server(tmp_path_factory):
    programs = postgres_programs()
    if programs is None or os.geteuid() == 0:
        pytest.skip("Needs a Postgres installation, and a user other than root.")
    data = tmp_path_factory.mktemp("postgres")
    subprocess.run([programs / "initdb", "-D", data, "-A", "trust", "-U", "postgres", "--no-sync"], check=True)
    port = plain._free_ports(1)[0]
    options = f"-p {port} -c listen_addresses=127.0.0.1 -c unix_socket_directories='' -c fsync=off"
    control = [programs / "pg_ctl", "-D", data, "-w"]
    subprocess.run([*control, "-l", data / "log", "-o", options, "start"], check=True)
    yield f"postgres://postgres@127.0.0.1:{port}"
    subprocess.run([*control, "-m", "immediate", "stop"], check=True)


@pytest.fixture
def database_url(server, request):
    name = "t" + hashlib.sha256(request.node.name.encode()).hexdigest()[:12]
    sql(f"{server}/postgres", f'CREATE DATABASE "{name}"')
    return f"{server}/{name}"


def sql(url, statement):
    command = ["psql", "-X", "-qtA", "-v", "ON_ERROR_STOP=1", "-d", url, "-c", statement]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()


def opened(url, root, reset=False):
    database = Database(url, root)
    database.open(reset=reset)
    return database


def write_sql(folder, name, text):
    (folder / "migrations").mkdir(exist_ok=True)
    (folder / "migrations" / name).write_text(text)


def test_migrate_runs_each_file_once_and_gives_the_site_its_rights(folder, database_url):
    write_sql(folder, "0001_a.sql", "CREATE TABLE a (id int);")
    database = opened(database_url, folder)

    assert database.migrate(folder, "migrations") == ["0001_a.sql"]
    assert database.migrate(folder, "migrations") == []

    sql(database.site_url(), "INSERT INTO a VALUES (1)")
    with pytest.raises(subprocess.CalledProcessError):
        sql(database.site_url(), "CREATE TABLE b (id int)")


def test_a_failed_file_leaves_nothing(folder, database_url):
    write_sql(folder, "0001_a.sql", "CREATE TABLE a (id int);")
    write_sql(folder, "0002_b.sql", "SELECT 1/0;")
    database = opened(database_url, folder)

    with pytest.raises(DevError, match=r"nothing changed:\n0002_b.sql:1: ERROR:  division by zero"):
        database.migrate(folder, "migrations")

    assert sql(database_url, "SELECT to_regclass('a') IS NULL AND to_regnamespace('dynamiq') IS NULL") == "t"


@pytest.mark.parametrize("reset", [True, False])
@pytest.mark.parametrize(
    "made",
    [
        "CREATE TABLE precious (id int)",
        "CREATE TYPE mood AS ENUM ('fine')",
        "CREATE SCHEMA empty",
        "CREATE SCHEMA dynamiq",
        "CREATE FUNCTION f() RETURNS int LANGUAGE sql AS 'SELECT 1'",
    ],
)
def test_a_database_with_something_else_in_it_is_refused(folder, database_url, made, reset):
    sql(database_url, made)

    with pytest.raises(DatabaseError, match="already holds something"):
        opened(database_url, folder, reset=reset)


def test_what_somebody_makes_after_the_check_is_not_claimed(folder, database_url):
    write_sql(folder, "0001_a.sql", "CREATE TABLE a (id int);")
    database = opened(database_url, folder)
    sql(database_url, "CREATE TABLE precious (id int)")

    with pytest.raises(DevError, match="no run of this site made"):
        database.migrate(folder, "migrations")

    with pytest.raises(DatabaseError, match="already holds something"):
        opened(database_url, folder, reset=True)


def test_a_reset_empties_the_database_of_this_site_only(folder, database_url):
    write_sql(folder, "0001_a.sql", "CREATE TABLE a (id int);")
    opened(database_url, folder).migrate(folder, "migrations")
    other = folder / "it's another"
    other.mkdir()

    with pytest.raises(DatabaseError, match="belongs to the site in"):
        opened(database_url, other, reset=True)
    assert sql(database_url, "SELECT to_regclass('a') IS NOT NULL") == "t"

    database = opened(database_url, folder, reset=True)
    assert sql(database_url, "SELECT to_regclass('a') IS NULL") == "t"
    assert database.migrate(folder, "migrations") == ["0001_a.sql"]


def test_the_login_must_be_able_to_make_others(folder, server, database_url):
    name = database_url.rpartition("/")[2]
    sql(database_url, f'CREATE ROLE "{name}" LOGIN; ALTER DATABASE "{name}" OWNER TO "{name}"')

    with pytest.raises(DatabaseError, match="may make others"):
        opened(database_url.replace("postgres@", f"{name}@"), folder)


def test_files_that_wait_when_the_cli_is_killed_do_not_run(folder, database_url):
    write_sql(folder, "0001_a.sql", "CREATE TABLE a (id int);")
    opened(database_url, folder).migrate(folder, "migrations")
    write_sql(folder, "0002_b.sql", "ALTER TABLE a ADD COLUMN late int;")
    holder = subprocess.Popen(["psql", "-X", "-q", "-d", database_url], stdin=subprocess.PIPE, text=True)
    holder.stdin.write("BEGIN; LOCK TABLE a;\n")
    holder.stdin.flush()
    locks = "SELECT count(*) FROM pg_locks WHERE relation = to_regclass('a') AND "
    assert eventually(lambda: sql(database_url, locks + "granted") == "1")
    script = (
        "import sys; from pathlib import Path; from dynamiq.cli.sites.local.plain import Database;"
        "d = Database(sys.argv[1], Path(sys.argv[2])); d.open(False); d.migrate(Path(sys.argv[2]), 'migrations')"
    )
    cli = subprocess.Popen([sys.executable, "-c", script, database_url, str(folder)])
    assert eventually(lambda: sql(database_url, locks + "NOT granted") == "1")

    cli.kill()
    cli.wait()
    holder.communicate("COMMIT;\n")

    others = "SELECT count(*) FROM pg_stat_activity WHERE datname = current_database() AND pid <> pg_backend_pid()"
    assert eventually(lambda: sql(database_url, others) == "0")
    assert sql(database_url, "SELECT count(*) FROM information_schema.columns WHERE column_name = 'late'") == "0"


def test_migrate_does_not_run_a_file_that_was_not_checked(folder, programs, monkeypatch):
    write_sql(folder, "0001_a.sql", "SELECT 1;")
    monkeypatch.setattr(Database, "_applied", lambda _: {})
    monkeypatch.setattr(plain, "plan_migrations", lambda *_: [local.Migration("0001_a.sql", "of what it was before")])

    with pytest.raises(DevError, match="changed while it was read"):
        Database(URL, folder).migrate(folder, "migrations")


def test_a_site_with_a_database_needs_one(folder, programs):
    run = plain_run(folder)

    with pytest.raises(DatabaseError, match="--database or in DYNAMIQ_SITE_DEV_DATABASE"):
        run.update(with_database(folder))
    run.stop()


def test_a_database_that_the_site_does_not_use_stays_as_it_is(folder, programs, monkeypatch):
    run = plain_run(folder, database_url=URL, reset=True)
    monkeypatch.setattr(Database, "open", lambda *_: pytest.fail("opened the database"))
    monkeypatch.setattr(run, "_start_site", lambda: None)

    run.update(local.read_manifest(folder))
    run.stop()


def test_a_change_counts_once_it_has_settled():
    states = iter([0, 1, 2, 2, 2])
    watch = _Watch(lambda: next(states))

    assert [watch.changed() for _ in range(4)] == [False, False, True, False]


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
    before, code = run.snapshot(), run.code_snapshot()

    (folder / "server.mjs").write_text("changed")
    assert run.snapshot() == before
    assert run.code_snapshot() != code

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
    run.start()
    run.update(local.read_manifest(folder))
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
def test_the_site_ends_when_the_cli_is_killed(running, folder):
    (folder / "server.mjs").write_text(SERVER + 'process.on("SIGTERM", () => {});')
    plain.stop_group(running.site)
    running.update(local.read_manifest(folder))
    assert eventually(running.healthy)
    running.edge.stdin.close()  # What the end of the CLI's process does.

    assert eventually(lambda: group_is_gone(running.edge) and group_is_gone(running.site))


@needs_node
def test_a_port_in_use_is_named(running, folder):
    second = plain_run(folder)
    second.port = running.port

    with pytest.raises(DevError, match=f"Port {running.port} is in use"):
        second.start()
    shutil.rmtree(second.config_dir)
