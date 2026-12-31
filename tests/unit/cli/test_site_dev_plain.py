import base64
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest
import requests
from click.testing import CliRunner
from cryptography.hazmat.primitives.asymmetric.mldsa import MLDSA65PublicKey

from dynamiq.cli.commands import site as site_commands
from dynamiq.cli.commands.site import _run_plainly, _Watch, site
from dynamiq.cli.sites import local
from dynamiq.cli.sites.local import DevError, Visitor, plain
from dynamiq.cli.sites.local.plain import Database, DatabaseError, PlainRun, ReplacedError

OPEN_XML = "application/vnd.openxmlformats-officedocument"

URL = "postgres://owner:p%40ss@db.example.com:5433/site_dev?sslmode=require"

pytestmark = pytest.mark.skipif(os.name == "nt", reason="Works on Linux and macOS only.")

SERVER = """
import http from "node:http";
let run = "";
http.createServer((req, res) => {
  if (req.url === "/_dynamiq/schedules/tidy") {
    run = req.headers["dynamiq-schedule"] ?? "";
    res.writeHead(run ? 204 : 401);
  }
  if (req.url === "/run") return res.end(run);
  const shown = req.url.match(/^\\/show\\/(.*)$/)?.[1];
  if (shown) {
    res.writeHead(req.headers["x-status"] ?? 200, { "dynamiq-file": shown, "set-cookie": "__Host-a=1" });
    return res.end("own");
  }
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
    ("url", "host", "address"),
    [
        (URL, "db.example.com", "db.example.com:5433/site_dev?sslmode=require"),
        ("postgres:///site_dev", "/tmp", "/site_dev?host=%2Ftmp&port=5433"),
        ("postgres:///other?host=/a&dbname=site_dev&sslmode=disable", "::1", "[::1]:5433/site_dev?sslmode=disable"),
    ],
)
def test_the_address_for_the_site_names_what_psql_reached(url, host, address):
    assert plain._address(urlsplit(url), host, "5433", "site_dev") == address


@pytest.mark.parametrize(
    ("name", "path"),
    [("test+dev", "test+dev"), ("ada@local/dev", "ada@local/dev"), ("my %2F site", "my%20%252F%20site")],
)
def test_the_name_of_the_database_is_written_as_the_driver_of_the_site_reads_it(name, path):
    assert plain._address(urlsplit("postgres:///x"), "localhost", "5432", name) == f"localhost:5432/{path}"


@pytest.mark.parametrize("name", ["what?", "site#1", "ada/../dev", "ada/./dev", ".."])
def test_a_database_that_the_driver_of_the_site_cannot_name_is_refused(name):
    with pytest.raises(DatabaseError, match=re.escape(name)):
        plain._address(urlsplit("postgres:///x"), "localhost", "5432", name)


def test_a_server_that_only_psql_would_reach_is_refused(programs, tmp_path, monkeypatch):
    with pytest.raises(DevError, match="hostaddr"):
        Database("postgres://db.example.com/site_dev?hostaddr=127.0.0.1", tmp_path)

    monkeypatch.setenv("PGHOSTADDR", "127.0.0.1")
    with pytest.raises(DevError, match="hostaddr"):
        Database(URL, tmp_path)


def test_the_site_reaches_the_database_that_psql_finds_by_its_variables(folder, database_url, monkeypatch):
    parts = urlsplit(database_url)
    monkeypatch.setenv("PGHOST", parts.hostname)
    monkeypatch.setenv("PGPORT", str(parts.port))
    monkeypatch.setenv("PGUSER", parts.username)

    database = opened(f"postgres://{parts.path}", folder)

    assert database.address == f"{parts.hostname}:{parts.port}{parts.path}"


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


def opened(url, root):
    database = Database(url, root)
    database.open()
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
def test_a_database_with_something_else_in_it_is_refused(folder, database_url, made):
    sql(database_url, made)

    with pytest.raises(DatabaseError, match="already holds something"):
        opened(database_url, folder)


@pytest.mark.parametrize("reset", [True, False])
def test_what_somebody_makes_after_the_check_is_not_claimed(folder, database_url, reset):
    write_sql(folder, "0001_a.sql", "CREATE TABLE a (id int);")
    database = opened(database_url, folder)
    sql(database_url, "CREATE TABLE precious (id int)")

    with pytest.raises(DevError, match="no run of this site made"):
        database.migrate(folder, "migrations", reset)

    assert sql(database_url, "SELECT to_regclass('precious') IS NOT NULL AND to_regnamespace('dynamiq') IS NULL") == "t"


def test_the_database_of_another_folder_is_refused(folder, database_url):
    other = folder / "it's another"
    other.mkdir()
    opened(database_url, other).migrate(other, "migrations")

    with pytest.raises(DatabaseError, match=f"belongs to the site in {re.escape(str(other.resolve()))}"):
        opened(database_url, folder)
    opened(database_url, other)


def test_the_database_of_a_site_that_was_in_the_same_folder_is_refused(folder, database_url):
    site_folder = folder / "site"
    site_folder.mkdir()
    opened(database_url, site_folder).migrate(site_folder, "migrations")
    site_folder.rename(folder / "moved")
    site_folder.mkdir()

    with pytest.raises(DatabaseError, match="another copy of a site, which was in this folder before"):
        opened(database_url, site_folder)


@pytest.mark.parametrize("reset", [True, False])
def test_code_that_takes_the_place_of_this_one_leaves_the_database_alone(folder, database_url, reset):
    site_folder = folder / "site"
    site_folder.mkdir()
    write_sql(site_folder, "0001_a.sql", "CREATE TABLE a (id int);")
    database = opened(database_url, site_folder)
    database.migrate(site_folder, "migrations")
    site_folder.rename(folder / "moved")
    site_folder.mkdir()
    write_sql(site_folder, "0002_b.sql", "CREATE TABLE b (id int);")

    with pytest.raises(ReplacedError):
        database.migrate(site_folder, "migrations", reset)
    assert sql(database_url, "SELECT to_regclass('a') IS NOT NULL AND to_regclass('b') IS NULL") == "t"


def test_code_that_takes_the_place_of_this_one_while_the_database_answers_leaves_it_alone(
    folder, database_url, monkeypatch
):
    site_folder = folder / "site"
    site_folder.mkdir()
    write_sql(site_folder, "0001_a.sql", "CREATE TABLE a (id int);")
    database = opened(database_url, site_folder)
    look = database._applied

    def replaced():
        applied = look()
        site_folder.rename(folder / "moved")
        site_folder.mkdir()
        write_sql(site_folder, "0001_b.sql", "CREATE TABLE b (id int);")
        return applied

    monkeypatch.setattr(database, "_applied", replaced)

    with pytest.raises(ReplacedError):
        database.migrate(site_folder, "migrations")
    assert sql(database_url, "SELECT to_regclass('a') IS NULL AND to_regclass('b') IS NULL") == "t"


def test_a_reset_starts_the_database_over_unless_a_file_fails(folder, database_url):
    write_sql(folder, "0001_a.sql", "CREATE TABLE a (id int); INSERT INTO a VALUES (1);")
    database = opened(database_url, folder)
    database.migrate(folder, "migrations")

    write_sql(folder, "0001_a.sql", "CREATE TABLE b (id int); SELECT 1/0;")
    with pytest.raises(DevError, match="nothing changed:\n0001_a.sql:1: ERROR:  division by zero"):
        database.migrate(folder, "migrations", reset=True)
    assert sql(database_url, "SELECT count(*) FROM a") == "1"

    write_sql(folder, "0001_a.sql", "CREATE TABLE b (id int);")
    assert database.migrate(folder, "migrations", reset=True) == ["0001_a.sql"]
    assert sql(database_url, "SELECT to_regclass('a') IS NULL AND to_regclass('b') IS NOT NULL") == "t"
    assert database.migrate(folder, "migrations") == []
    opened(database_url, folder)


def test_a_database_names_the_folder_of_its_uploads_anew_with_each_reset(folder, database_url):
    write_sql(folder, "0001_a.sql", "")
    database = opened(database_url, folder)

    def stored():
        return sql(database_url, "SELECT id FROM dynamiq.uploads")

    database.migrate(folder, "migrations", reset=True)
    first = database.uploads_id
    assert (str(uuid.UUID(first)), database.emptied_id) == (stored(), None)
    database.migrate(folder, "migrations")
    assert (database.uploads_id, database.emptied_id, stored()) == (first, None, first)

    write_sql(folder, "0002_b.sql", "SELECT 1/0;")
    with pytest.raises(DevError, match="division by zero"):
        database.migrate(folder, "migrations", reset=True)
    assert (database.uploads_id, database.emptied_id, stored()) == (first, None, first)

    write_sql(folder, "0002_b.sql", "")
    database.migrate(folder, "migrations", reset=True)
    assert first != database.uploads_id == stored()
    assert database.emptied_id == first


@pytest.mark.parametrize("reset", [True, False])
def test_a_database_that_takes_the_place_of_another_gets_uploads_of_its_own(folder, server, database_url, reset):
    write_sql(folder, "0001_a.sql", "")
    database = opened(database_url, folder)
    database.migrate(folder, "migrations")
    first, name = database.uploads_id, database_url.rpartition("/")[2]
    sql(f"{server}/postgres", f'ALTER DATABASE "{name}" RENAME TO "{name}_backup"')
    sql(f"{server}/postgres", f'CREATE DATABASE "{name}"')

    database.migrate(folder, "migrations", reset)

    assert database.uploads_id != first
    assert database.emptied_id is None


@pytest.fixture
def resetting(folder, programs, monkeypatch):
    """A run with --reset and a list of the resets of its database, whose uploads are in "before" and then
    in "after". SQL files that hold "fail" do."""
    run = plain_run(folder, database_url=URL, reset=True)
    run.resets = []

    def migrate(database, root, migrations, reset):
        run.resets.append(reset)
        if any("fail" in file.read_text() for file in (root / migrations).iterdir()):
            raise DevError("The SQL files did not run")
        database.uploads_id, database.emptied_id = ("after", "before") if reset else (database.uploads_id, None)
        return []

    monkeypatch.setattr(Database, "open", lambda _: None)
    monkeypatch.setattr(Database, "migrate", migrate)
    monkeypatch.setattr(run, "_start_site", lambda: None)
    yield run
    run.stop()


def put_uploads(run, *names):
    """Puts a file in each of these folders of uploads."""
    for name in names:
        folder = run.root.resolve() / local.LOCAL_FOLDER / "files" / run.UPLOADS_FOLDER / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "a").write_text("content")


def uploads_left(run):
    return {path.name for path in run.uploads.parent.iterdir()}


def test_a_reset_deletes_the_files_of_its_database_once_and_only_when_it_succeeds(resetting, folder):
    manifest = with_database(folder)
    put_uploads(resetting, "before", "other", plain.NO_DATABASE)

    write_sql(folder, "0001_a.sql", "fail")
    with pytest.raises(DevError, match="did not run"):
        resetting.update(manifest)
    assert uploads_left(resetting) == {"before", "other", plain.NO_DATABASE}

    write_sql(folder, "0001_a.sql", "")
    resetting.update(manifest)
    assert (uploads_left(resetting), resetting.uploads.name) == ({"other"}, "after")

    put_uploads(resetting, "after")
    resetting.update(manifest)
    assert uploads_left(resetting) == {"after", "other"}
    assert resetting.resets == [True, True, False]


def test_a_reset_without_the_database_keeps_its_files_until_the_site_has_it_again(resetting, folder):
    put_uploads(resetting, "before", plain.NO_DATABASE)
    resetting.update(local.read_manifest(folder))
    assert (uploads_left(resetting), resetting.uploads.name) == ({"before"}, plain.NO_DATABASE)

    put_uploads(resetting, plain.NO_DATABASE)
    resetting.update(local.read_manifest(folder))
    assert uploads_left(resetting) == {"before", plain.NO_DATABASE}

    resetting.update(with_database(folder))
    assert (uploads_left(resetting), resetting.resets) == ({plain.NO_DATABASE}, [True])


def test_a_reset_that_cannot_delete_files_goes_on_without_them_and_says_so(resetting, folder, monkeypatch, capsys):
    monkeypatch.setattr(site_commands, "_wait_until_healthy", lambda *_, **__: None)
    put_uploads(resetting, "before", plain.NO_DATABASE)
    with_database(folder)
    for path in resetting.uploads.parent.iterdir():
        path.chmod(0o500)
    try:
        site_commands._update_plainly(resetting)
    finally:
        for path in resetting.uploads.parent.iterdir():
            path.chmod(0o700)

    left = uploads_left(resetting)
    assert len(left) == 2 and "before" in left and plain.NO_DATABASE not in left
    said = capsys.readouterr().err
    assert all(f"could not be deleted. Delete {resetting.uploads.parent / name} yourself." in said for name in left)
    assert (resetting.uploads.name, resetting.undeleted) == ("after", [])
    resetting.update(local.read_manifest(folder))
    assert resetting.resets == [True, False]


def test_a_reset_that_cannot_set_files_aside_is_tried_again(resetting, folder):
    put_uploads(resetting, plain.NO_DATABASE)
    manifest = local.read_manifest(folder)
    resetting.uploads.parent.chmod(0o500)
    try:
        with pytest.raises(DevError, match="can't be deleted"):
            resetting.update(manifest)
    finally:
        resetting.uploads.parent.chmod(0o700)

    resetting.update(manifest)
    assert uploads_left(resetting) == set()


@pytest.mark.parametrize("emptied", ["before", None])
def test_a_reset_deletes_nothing_of_code_that_took_the_place_of_this_one(resetting, folder, monkeypatch, emptied):
    manifest = with_database(folder)
    put_uploads(resetting, "before", plain.NO_DATABASE)

    def replaced(database, *_):
        database.emptied_id = emptied
        (folder / local.LOCAL_FOLDER / local.COPY_FILE).write_text("another")
        return []

    monkeypatch.setattr(Database, "migrate", replaced)
    with pytest.raises(ReplacedError):
        resetting.update(manifest)
    assert uploads_left(resetting) == {"before", plain.NO_DATABASE}


def test_a_look_at_the_database_does_not_wait_for_a_lock_for_good(folder, database_url, monkeypatch):
    database = opened(database_url, folder)
    database.migrate(folder, "migrations")
    monkeypatch.setattr(plain, "_LOCK_TIMEOUT", "100ms")
    holder = subprocess.Popen(["psql", "-X", "-q", "-d", database_url], stdin=subprocess.PIPE, text=True)
    holder.stdin.write("BEGIN; LOCK TABLE dynamiq.migration; SELECT pg_sleep(5); COMMIT;\n")
    holder.stdin.flush()
    locks = "SELECT count(*) FROM pg_locks WHERE mode = 'AccessExclusiveLock' AND granted AND relation = "
    assert eventually(lambda: sql(database_url, locks + "'dynamiq.migration'::regclass") == "1")

    with pytest.raises(DevError, match="^ERROR:  canceling statement due to lock timeout"):
        database.migrate(folder, "migrations")
    holder.kill()
    holder.communicate()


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
        "d = Database(sys.argv[1], Path(sys.argv[2])); d.open(); d.migrate(Path(sys.argv[2]), 'migrations')"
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


def test_a_change_since_an_earlier_moment_counts():
    watch = _Watch(lambda: {"a.ts": "new"}, known={"a.ts": "old"})

    assert [watch.changed() for _ in range(2)] == [True, False]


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


@pytest.mark.parametrize(
    "url",
    ["8080-box.example.com", "ftp://example.com", "https://example.com/page", "https://", "https://bücher.example"],
)
def test_the_public_address_is_an_origin(folder, programs, url):
    with pytest.raises(DevError, match="--url takes"):
        plain_run(folder, public_url=url)


@pytest.mark.parametrize(
    ("url", "host"),
    [
        ("https://Box.Example.com:8443/", "box.example.com:8443"),
        ("https://box.example.com:443", "box.example.com"),
        ("http://box.example.com:80", "box.example.com"),
        ("http://box.example.com:443", "box.example.com:443"),
    ],
)
def test_the_public_address_is_the_one_that_a_browser_asks_for(folder, programs, url, host):
    run = plain_run(folder, public_url=url)

    assert run.url == f"{url.split(':')[0]}://{host}"
    assert run.edge_config()["host"] == host


def test_the_options_of_a_plain_run_need_it(folder, monkeypatch):
    monkeypatch.chdir(folder)

    result = CliRunner().invoke(site, ["dev", "--host", "0.0.0.0"])

    assert result.exit_code == 2
    assert "only with --no-docker" in result.output


def test_a_snapshot_of_the_code_does_not_read_a_named_pipe(folder, programs):
    os.mkfifo(folder / "app.pipe")
    run, found = plain_run(folder), {}
    look = threading.Thread(target=lambda: found.update(run.code_snapshot()), daemon=True)

    look.start()
    look.join(5)

    assert "server.mjs" in found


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
    answer = requests.get(f"{running.edge_url}/page", timeout=5)
    headers = answer.json()

    assert answer.headers["cache-control"] == "no-cache"
    assert headers["dynamiq-identity"]
    assert headers["x-forwarded-proto"] == "https"
    assert headers["host"] == headers["x-forwarded-host"] == "8080-box.example.com"
    assert local.run_schedule(folder, "tidy") is None
    assert requests.post(f"{running.edge_url}/_dynamiq/schedules/tidy", timeout=5).status_code == 404


def decoded(part):
    return base64.urlsafe_b64decode(part + "=" * (-len(part) % 4))


def verified(token, running):
    """The type and the claims of a token, once a key that the gateway serves has verified it."""
    keys = requests.get(f"http://127.0.0.1:{running.gateway_port}/v1/signing-keys", timeout=5).json()["keys"]
    signed, _, signature = token.rpartition(".")
    header, claims = (json.loads(decoded(part)) for part in signed.split("."))
    (key,) = (k for k in keys if k["kid"] == header["kid"])
    assert (key["kty"], key["alg"], key["use"], header["alg"]) == ("AKP", "ML-DSA-65", "sig", "ML-DSA-65")
    MLDSA65PublicKey.from_public_bytes(decoded(key["pub"])).verify(decoded(signature), signed.encode())
    assert (claims["iss"], claims["aud"], claims["exp"] - claims["iat"]) == ("dynamiq", [local.AUDIENCE], 60)
    return header["typ"], claims


@needs_node
def test_the_keys_of_the_gateway_verify_the_tokens_of_the_edge(running, folder):
    identity = requests.get(f"{running.edge_url}/page", timeout=5).json()["dynamiq-identity"]
    kind, claims = verified(identity, running)
    assert (kind, claims["email"]) == ("site-identity+jwt", "ada@example.com")

    local.run_schedule(folder, "tidy")
    kind, claims = verified(requests.get(f"{running.edge_url}/run", timeout=5).text, running)
    assert (kind, claims["schedule"]) == ("site-schedule+jwt", "tidy")


@needs_node
def test_the_gateway_takes_the_token_of_a_visitor_only_as_the_edge_signed_it(running):
    def refusal(identity):
        headers = {"Authorization": f"Bearer {running.site_token}", "Dynamiq-Identity": identity}
        body = {"connector_name": "crm", "tool": "find"}
        answer = requests.post(
            f"http://127.0.0.1:{running.gateway_port}/v1/call", json=body, headers=headers, timeout=5
        )
        return answer.json()["error"]["code"]

    identity = requests.get(f"{running.edge_url}/page", timeout=5).json()["dynamiq-identity"]
    header, claims, signature = identity.split(".")
    other = base64.urlsafe_b64encode(decoded(claims).replace(b"ada@", b"eve@")).decode().rstrip("=")
    changed = ("B" if signature[0] == "A" else "A") + signature[1:]

    assert refusal(identity) == "not_declared"  # What comes after the check of the identity.
    assert refusal(f"{header}.{other}.{signature}") == "identity_invalid"
    assert refusal(f"{header}.{claims}.{changed}") == "identity_invalid"
    assert refusal(f"{identity}.more") == "identity_invalid"


PDF = b"%PDF-1.7 receipt"


@pytest.fixture
def uploading(folder):
    path = folder / "dynamiq.site.yaml"
    connectors = "connectors:\n  - name: chat\n    tools:\n      - name: post\n        max_per_minute: 9\n"
    path.write_text(path.read_text() + "files:\n  max_size_mb: 1\n" + connectors)
    (folder / "samples" / "chat").mkdir(parents=True)
    (folder / "samples" / "chat" / "post.json").write_text('{"content": "sent"}')
    run = plain_run(folder)
    run.start()
    run.update(local.read_manifest(folder))
    assert eventually(run.healthy)
    yield run
    run.stop()


def upload(run, content=PDF, name="Beleg%20M%C3%A4rz.pdf", **headers):
    headers = {"Dynamiq-File-Name": name, **headers}
    return requests.post(f"{run.edge_url}/_dynamiq/files", data=content, headers=headers, timeout=5)


def ask_gateway(run, method, path, visitor=True, **options):
    headers = {"Authorization": f"Bearer {run.site_token}"}
    if visitor:
        headers["Dynamiq-Identity"] = requests.get(f"{run.edge_url}/page", timeout=5).json()["dynamiq-identity"]
    return requests.request(method, f"http://127.0.0.1:{run.gateway_port}{path}", headers=headers, timeout=5, **options)


def keep(run, **options):
    file = upload(run, **options).json()["data"]
    assert ask_gateway(run, "POST", f"/v1/files/{file['id']}/keep").status_code == 200
    return file["id"]


def error_code(answer):
    return answer.status_code, answer.json()["error"]["code"]


@needs_node
def test_the_site_keeps_shows_and_deletes_an_uploaded_file(uploading):
    answer = upload(uploading)
    file = answer.json()["data"]
    assert answer.status_code == 201
    assert file == {"id": file["id"], "name": "Beleg März.pdf", "size": len(PDF), "mime_type": "application/pdf"}

    show = f"{uploading.edge_url}/show/{file['id']}"
    content = f"/v1/files/{file['id']}/content"
    assert error_code(requests.get(show, timeout=5)) == (404, "file_not_found")
    assert error_code(ask_gateway(uploading, "GET", content)) == (404, "file_not_found")

    kept = ask_gateway(uploading, "POST", f"/v1/files/{file['id'].upper()}/keep")
    assert (kept.status_code, kept.json()["data"]) == (200, file)

    shown = requests.get(show, timeout=5)
    assert (shown.status_code, shown.content) == (200, PDF)
    assert shown.headers["content-type"] == "application/pdf"
    assert shown.headers["content-disposition"] == "inline; filename*=utf-8''Beleg%20M%C3%A4rz.pdf"
    assert shown.headers["x-content-type-options"] == "nosniff"
    assert shown.headers["content-security-policy"] == (
        "default-src 'none'; img-src 'self'; media-src 'self'; style-src 'unsafe-inline'; base-uri 'none'; "
        "form-action 'none'; frame-ancestors 'self'"
    )
    assert shown.headers["dynamiq-file"] == file["id"]
    assert "set-cookie" not in shown.headers
    read = ask_gateway(uploading, "GET", content, visitor=False)
    assert (read.content, read.headers["content-type"]) == (PDF, "application/pdf")

    for _ in range(2):
        assert ask_gateway(uploading, "DELETE", f"/v1/files/{file['id']}", visitor=False).status_code == 204
    assert error_code(requests.get(show, timeout=5)) == (404, "file_not_found")
    assert list(uploading.uploads.iterdir()) == []


@needs_node
def test_an_upload_is_refused_as_live(uploading, folder):
    def chunks():
        yield PDF

    form = {"Content-Type": "multipart/form-data; boundary=x"}
    assert error_code(upload(uploading, **form)) == (415, "file_in_form")
    assert error_code(upload(uploading, chunks())) == (411, "file_length_required")
    assert error_code(upload(uploading, b"")) == (400, "file_empty")
    assert error_code(upload(uploading, b"a" * (1 << 20) + b"b")) == (413, "file_too_large")
    for name in ("", "100%.pdf", "a%0Ab.pdf", "%FF.pdf", "%C3%A4" * 256):
        assert error_code(upload(uploading, name=name)) == (400, "invalid_file_name"), name
    assert upload(uploading, b"a" * (1 << 20), name="%C3%A4" * 255).status_code == 201

    other = requests.put(f"{uploading.edge_url}/_dynamiq/files", data=PDF, timeout=5)
    assert other.status_code == 404

    for code, status in (("file_blocked", 403), ("storage_full", 409)):
        uploading.failures = {"upload": code}
        uploading.write_config()
        assert error_code(upload(uploading)) == (status, code)

    uploading.failures = {}
    uploading.manifest.max_file_size_mb = None
    uploading.write_config()
    assert error_code(upload(uploading)) == (403, "uploads_disabled")
    assert len(list(uploading.uploads.glob("*.json"))) == 1


@needs_node
def test_an_upload_that_breaks_off_leaves_nothing(uploading):
    parts = urlsplit(uploading.edge_url)
    with socket.create_connection((parts.hostname, parts.port)) as connection:
        head = "POST /_dynamiq/files HTTP/1.1\r\nHost: x\r\nDynamiq-File-Name: a\r\nContent-Length: 99\r\n\r\npart"
        connection.sendall(head.encode())
        assert eventually(lambda: list(uploading.uploads.iterdir()))
    assert eventually(lambda: not list(uploading.uploads.iterdir()))


@needs_node
def test_uploads_at_the_same_time_share_the_room(uploading):
    other = {"id": str(uuid.uuid4()), "size": 10 * 1024**3 - 9, "uploaded_at": "2026-12-31T00:00:00Z", "kept_at": "x"}
    (uploading.uploads / f"{other['id']}.json").write_text(json.dumps(other))
    parts = urlsplit(uploading.edge_url)
    with socket.create_connection((parts.hostname, parts.port)) as connection:
        head = "POST /_dynamiq/files HTTP/1.1\r\nHost: x\r\nDynamiq-File-Name: a\r\nContent-Length: 9\r\n\r\npart"
        connection.sendall(head.encode())
        assert eventually(lambda: len(list(uploading.uploads.iterdir())) == 2)
        assert error_code(upload(uploading, b"a")) == (409, "storage_full")
    assert eventually(lambda: upload(uploading, b"a" * 9).status_code == 201)


@needs_node
@pytest.mark.parametrize(
    ("content", "name", "kind", "shown"),
    [
        (b"\x89PNG\r\n\x1a\n", "a.png", "image/png", True),
        (b"\0\0\0\x18ftypisom", "a.mp4", "video/mp4", True),
        (b"\0\0\0\x18ftypM4V ", "a.mp4", "video/x-m4v", False),
        (b"\0\0\0\x18ftyp3gp4", "a.mp4", "video/3gpp", False),
        (b"\x1a\x45\xdf\xa3\x42\x82\x84webm", "a.webm", "video/webm", True),
        (b"\x1a\x45\xdf\xa3\x42\x82\x88matroska", "a.webm", "video/matroska", False),
        ("Grüße".encode(), "a.txt", "text/plain", True),
        (b"<!DOCTYPE html><script>alert(1)</script>", "a.png", "text/html", False),
        (b"<svg><script/></svg>", "a.svg", "image/svg+xml", False),
        (b"a,b\n1,2\n", "a.csv", "text/csv", False),
        (b"PK\x03\x04 xl/workbook.xml", "a", f"{OPEN_XML}.spreadsheetml.sheet", False),
        (b"PK\x03\x04 a.txt", "a.xlsx", "application/zip", False),
        (b"\xff\0", "a.txt", "application/octet-stream", False),
    ],
)
def test_the_type_of_a_file_comes_from_its_content(uploading, content, name, kind, shown):
    file = upload(uploading, content, name=name).json()["data"]
    assert file["mime_type"] == kind
    ask_gateway(uploading, "POST", f"/v1/files/{file['id']}/keep")

    headers = requests.get(f"{uploading.edge_url}/show/{file['id']}", timeout=5).headers
    assert headers["content-disposition"].startswith("inline" if shown else "attachment")
    assert headers["content-type"].split(";")[0] == (kind if shown else "application/octet-stream")


@needs_node
def test_a_browser_can_ask_for_a_part_of_a_file(uploading):
    show = f"{uploading.edge_url}/show/{keep(uploading)}"

    def ask(method="GET", **headers):
        answer = requests.request(method, show, headers=headers, timeout=5)
        return answer.status_code, answer.content, answer.headers.get("content-range")

    assert ask(Range="bytes=1-3") == (206, b"PDF", "bytes 1-3/16")
    assert ask(Range="bytes=9-") == (206, b"receipt", "bytes 9-15/16")
    assert ask(Range="bytes=-7") == (206, b"receipt", "bytes 9-15/16")
    assert ask(Range="bytes=16-") == (416, b"", "bytes */16")
    assert ask(Range="bytes=0-0,2-2") == (200, PDF, None)
    assert ask("HEAD", Range="bytes=1-3") == (200, b"", None)
    etag = requests.get(show, timeout=5).headers["etag"]
    assert ask(**{"If-None-Match": etag}) == (304, b"", None)
    assert ask(**{"If-None-Match": "*"}) == (304, b"", None)
    assert ask(Range="bytes=1-3", **{"If-Range": etag}) == (206, b"PDF", "bytes 1-3/16")
    assert ask(Range="bytes=1-3", **{"If-Range": '"another"'}) == (200, PDF, None)


@needs_node
def test_only_a_successful_answer_to_a_get_shows_a_file(uploading):
    show = f"{uploading.edge_url}/show/{keep(uploading)}"

    for answer in (
        requests.get(show, headers={"X-Status": "403"}, timeout=5),
        requests.post(show, timeout=5),
    ):
        assert answer.text == "own"
        assert "dynamiq-file" not in answer.headers


@needs_node
def test_only_the_visitor_who_uploaded_a_file_can_have_it_kept(uploading):
    file = upload(uploading).json()["data"]["id"]
    path = f"/v1/files/{file}/keep"
    assert error_code(ask_gateway(uploading, "POST", path, visitor=False)) == (403, "identity_required")

    uploading.visitor = Visitor(email="eve@example.com", name="Eve")
    uploading.write_config()
    assert error_code(ask_gateway(uploading, "POST", path)) == (404, "file_not_found")
    assert error_code(ask_gateway(uploading, "POST", "/v1/files/receipt.pdf/keep")) == (404, "file_not_found")

    answer = requests.delete(f"http://127.0.0.1:{uploading.gateway_port}/v1/files/{file}", timeout=5)
    assert error_code(answer) == (401, "unauthorized")


@needs_node
def test_a_call_hands_kept_files_over(uploading):
    kept, other = keep(uploading), upload(uploading).json()["data"]["id"]

    def call(input, key=None):
        body = {"connector_name": "chat", "tool": "post", "input": input}
        headers = {"Authorization": f"Bearer {uploading.site_token}", **({"Idempotency-Key": key} if key else {})}
        url = f"http://127.0.0.1:{uploading.gateway_port}/v1/call"
        return requests.post(url, json=body, headers=headers, timeout=5)

    hand_over = {"text": "Hi", "files": [{"file": {"$file": kept}}]}
    assert call(hand_over, "1").json()["data"]["content"] == "sent"
    assert error_code(call({"file": {"$file": other}})) == (404, "file_not_found")
    for wrong in (
        {"$file": kept},
        {"file": {"$file": kept, "name": "a.pdf"}},
        {"file": {"$file": ""}},
        {"file": {"$file": 1}},
        {"files": [{"$file": kept}] * 11},
    ):
        assert error_code(call(wrong)) == (400, "bad_request"), wrong
    assert error_code(call([{"file": {"$file": kept}}])) == (400, "malformed_body")
    assert call(None).status_code == call({}, "k" * 255).status_code == 200
    assert error_code(call({}, "k" * 256)) == (400, "bad_request")

    ask_gateway(uploading, "DELETE", f"/v1/files/{kept}")
    assert error_code(call(hand_over, "1")) == (409, "duplicate_call")
    assert error_code(call(hand_over, "2")) == (404, "file_not_found")


@needs_node
def test_files_stay_for_the_next_run(uploading, folder):
    kept, late = keep(uploading), upload(uploading).json()["data"]["id"]
    late_facts = uploading.uploads / f"{late}.json"
    late_facts.write_text(re.sub(r"uploaded_at\":\"20..", 'uploaded_at":"2020', late_facts.read_text()))
    uploading.stop()
    unfinished = uploading.uploads / str(uuid.uuid4())
    unfinished.write_bytes(b"part")

    again = plain_run(folder)
    again.start()
    try:
        again.update(local.read_manifest(folder))
        assert eventually(again.healthy)
        assert requests.get(f"{again.edge_url}/show/{kept}", timeout=5).content == PDF
        assert not unfinished.exists()
        assert error_code(ask_gateway(again, "POST", f"/v1/files/{late}/keep")) == (404, "file_not_found")

        assert upload(again).status_code == 201
        assert not late_facts.exists()
    finally:
        again.stop()

    emptied = plain_run(folder, reset=True)
    emptied.start()
    try:
        assert (emptied.uploads / kept).exists()  # The first update may still find a mistake.
        emptied.update(local.read_manifest(folder))
        assert not emptied.uploads.exists()
        assert eventually(emptied.healthy)
        kept = keep(emptied)
        emptied.update(local.read_manifest(folder))
        assert (emptied.uploads / kept).exists()
    finally:
        emptied.stop()


@needs_node
def test_a_reset_that_finds_no_database_keeps_the_files(uploading, folder):
    kept = keep(uploading)
    uploading.stop()

    run = plain_run(folder, reset=True)
    run.start()
    try:
        with pytest.raises(DatabaseError, match="Give its address with --database"):
            run.update(with_database(folder))
        assert (run.uploads / kept).exists()
    finally:
        run.stop()


@needs_node
def test_the_site_finds_a_file_only_while_it_has_the_database_that_the_file_came_with(uploading):
    file, kept = upload(uploading).json()["data"]["id"], keep(uploading)
    uploading.database = SimpleNamespace(uploads_id="mine")

    def look(migrations):
        uploading.manifest.migrations = migrations
        uploading.write_config()
        return [
            ask_gateway(uploading, "POST", f"/v1/files/{file}/keep").status_code,
            ask_gateway(uploading, "GET", f"/v1/files/{kept}/content").status_code,
            requests.get(f"{uploading.edge_url}/show/{kept}", timeout=5).status_code,
        ]

    assert look("migrations") == [404, 404, 404]
    ask_gateway(uploading, "DELETE", f"/v1/files/{kept}")
    assert look(None) == [200, 200, 200]


@needs_node
def test_the_gateway_goes_on_after_a_file_cannot_be_saved(uploading):
    file = upload(uploading).json()["data"]["id"]
    uploading.uploads.chmod(0o500)
    try:
        assert error_code(ask_gateway(uploading, "POST", f"/v1/files/{file}/keep")) == (500, "internal")
    finally:
        uploading.uploads.chmod(0o700)
    assert ask_gateway(uploading, "POST", f"/v1/files/{file}/keep").status_code == 200


@needs_node
def test_the_edge_goes_on_when_it_cannot_delete_what_an_upload_left_behind(uploading, folder):
    kept = keep(uploading)
    uploading.stop()
    unfinished = uploading.uploads / str(uuid.uuid4())
    unfinished.write_bytes(b"part")

    again = plain_run(folder)
    again.start()
    uploading.uploads.chmod(0o500)
    try:
        again.update(local.read_manifest(folder))
        assert eventually(again.healthy)
        assert requests.get(f"{again.edge_url}/show/{kept}", timeout=5).content == PDF
        assert error_code(upload(again)) == (500, "internal")
        assert unfinished.exists()
    finally:
        uploading.uploads.chmod(0o700)
        again.stop()


@needs_node
def test_the_edge_goes_on_when_it_cannot_use_the_folder_of_the_files(uploading):
    kept = keep(uploading)
    uploading.database = SimpleNamespace(uploads_id=f"{plain.NO_DATABASE}/{kept}/x")  # Below a file.
    uploading.manifest.migrations = "migrations"
    uploading.write_config()

    assert requests.get(f"{uploading.edge_url}/show/{kept}", timeout=5).status_code == 502
    assert uploading.healthy()


def replace_node(folder, monkeypatch, script):
    programs = folder / "bin"
    programs.mkdir()
    for name, content in (("node", script), ("npm", "exit 1")):  # Not every computer has an npm.
        (programs / name).write_text(f"#!/bin/sh\n{content}\n")
        (programs / name).chmod(0o755)
    monkeypatch.setenv("PATH", f"{programs}{os.pathsep}{os.environ['PATH']}")


@needs_node
def test_a_node_that_can_sign_but_not_check_the_tokens_is_named(folder, monkeypatch):
    (folder / "old.cjs").write_text(
        """
Object.defineProperty(process, "version", { value: "v24.6.0" });
const { subtle } = require("node:crypto").webcrypto;
for (const name of ["generateKey", "importKey"]) {
  Object.getPrototypeOf(subtle)[name] = async () => {
    throw new DOMException("Unrecognized algorithm name", "NotSupportedError");
  };
}
"""
    )
    replace_node(folder, monkeypatch, f"exec '{shutil.which('node')}' --require '{folder / 'old.cjs'}' \"$@\"")
    run = plain_run(folder)

    with pytest.raises(DevError, match=r"needs Node.js 26.*This is v24\.6\.0\."):
        run.start()
    run.stop()


@pytest.mark.parametrize(
    ("script", "message"), [("echo broken >&2; exit 1", "This one failed:\nbroken"), ("exec sleep 60", "doesn't start")]
)
def test_a_node_that_does_not_work_is_named(folder, monkeypatch, script, message):
    monkeypatch.setattr(plain, "NODE_CHECK_SECONDS", 1)
    replace_node(folder, monkeypatch, script)
    run = plain_run(folder)

    with pytest.raises(DevError, match=message):
        run.start()
    run.stop()


@needs_node
def test_a_page_opened_while_the_site_restarts_tries_again(running):
    plain.stop_group(running.site)

    answer = requests.get(f"{running.edge_url}/page", timeout=5)
    assert answer.status_code == 502
    assert answer.headers["refresh"] == "1"

    # The browser would ask again without what a form sent, and hide that it was lost.
    sent = requests.post(f"{running.edge_url}/page", data={"name": "Ada"}, timeout=5)
    assert sent.status_code == 502
    assert "refresh" not in sent.headers


@needs_node
def test_what_an_open_page_asks_for_waits_while_the_site_restarts(running):
    plain.stop_group(running.site)

    of_a_page = {"Sec-Fetch-Site": "same-origin", "Sec-Fetch-Mode": "no-cors"}
    with ThreadPoolExecutor() as pool:
        script = pool.submit(requests.get, f"{running.edge_url}/page", headers=of_a_page, timeout=20)
        time.sleep(1)
        assert not script.done()
        running._start_site()

        assert script.result().status_code == 200


@needs_node
@pytest.mark.parametrize(
    "headers",
    [
        pytest.param({"Sec-Fetch-Site": "same-origin", "Sec-Fetch-Mode": "navigate"}, id="a page the browser opens"),
        pytest.param({"Sec-Fetch-Mode": "cors"}, id="fetch of Node.js"),
    ],
)
def test_a_request_that_can_be_sent_again_does_not_wait_for_the_site(running, headers):
    plain.stop_group(running.site)

    answer = requests.get(f"{running.edge_url}/page", headers=headers, timeout=5)

    assert answer.status_code == 502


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


@needs_node
@pytest.mark.parametrize("with_id", [False, True], ids=["another copy", "a copy with the same ID"])
def test_the_run_ends_when_other_code_takes_the_place_of_its_own(folder, monkeypatch, with_id):
    site_folder = folder / "site"
    site_folder.mkdir()
    for name in ("dynamiq.site.yaml", "package.json", "server.mjs"):
        shutil.copy(folder / name, site_folder / name)
    run = plain_run(site_folder)
    deadline = time.monotonic() + 20

    def replace_once_healthy(seconds):
        assert time.monotonic() < deadline
        if run.healthy():
            site_folder.rename(folder / "moved")
            left_out = shutil.ignore_patterns(*([] if with_id else [".dynamiq"]))
            shutil.copytree(folder / "moved", site_folder, ignore=left_out)
        time.sleep(seconds)

    monkeypatch.setattr(site_commands, "time", SimpleNamespace(monotonic=time.monotonic, sleep=replace_once_healthy))
    try:
        with pytest.raises(ReplacedError, match="Start the run again"):
            _run_plainly(run)
    finally:
        run.stop()


def test_code_in_the_same_folder_with_another_id_takes_the_place_of_this_one(tmp_path):
    copy = plain.Copy(tmp_path)
    copy.require()
    shutil.rmtree(tmp_path / ".dynamiq")
    plain.Copy(tmp_path)

    with pytest.raises(ReplacedError):
        copy.require()


def test_code_that_takes_the_place_of_this_one_while_the_sql_files_run_does_not_start(folder, programs, monkeypatch):
    site_folder = folder / "site"
    site_folder.mkdir()
    for name in ("dynamiq.site.yaml", "package.json", "server.mjs"):
        shutil.copy(folder / name, site_folder / name)
    run = plain_run(site_folder, database_url=URL)

    def migrate(*_):
        site_folder.rename(folder / "moved")
        shutil.copytree(folder / "moved", site_folder)
        return []

    monkeypatch.setattr(run, "_open_database", lambda: None)
    monkeypatch.setattr(run.database, "migrate", migrate)
    monkeypatch.setattr(plain, "_start", lambda *_, **__: pytest.fail("It started."))

    with pytest.raises(ReplacedError):
        run.update(local.Manifest(health="/healthz", migrations="migrations"))


@needs_node
def test_a_site_that_ended_starts_again_for_code_that_changed_since_its_start(folder, monkeypatch):
    ends = 'import fs from "node:fs"; fs.writeFileSync("node_modules/read", ""); setTimeout(process.exit, 500, 1);'
    (folder / "server.mjs").write_text(ends)
    run = plain_run(folder)
    start, starts, deadline = run._start_site, [], time.monotonic() + 20

    def started():
        start()
        starts.append(run.site.pid)
        assert eventually((folder / "node_modules" / "read").exists)
        (folder / "server.mjs").write_text(SERVER)

    def sleep_until_healthy(seconds):
        if run.healthy() or time.monotonic() > deadline:
            raise KeyboardInterrupt
        time.sleep(seconds)

    monkeypatch.setattr(run, "_start_site", started)
    monkeypatch.setattr(site_commands, "time", SimpleNamespace(monotonic=time.monotonic, sleep=sleep_until_healthy))
    try:
        with pytest.raises(KeyboardInterrupt):
            _run_plainly(run)
        healthy = run.healthy()
    finally:
        run.stop()

    assert healthy
    assert len(starts) == 2
