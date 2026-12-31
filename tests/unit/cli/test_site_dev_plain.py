import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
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


def test_a_reset_happens_once(folder, programs, monkeypatch):
    run = plain_run(folder, database_url=URL, reset=True)
    resets = []
    monkeypatch.setattr(Database, "open", lambda _: None)
    monkeypatch.setattr(run, "_start_site", lambda: None)

    def migrate(_, root, migrations, reset):
        resets.append(reset)
        if len(resets) == 1:
            raise DevError("The SQL files did not run")
        return []

    monkeypatch.setattr(Database, "migrate", migrate)
    manifest = with_database(folder)
    with pytest.raises(DevError):
        run.update(manifest)
    run.update(manifest)
    run.update(manifest)
    run.stop()

    assert resets == [True, True, False]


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
    keys = requests.get(f"http://127.0.0.1:{running.gateway_port}/v1/identity-keys", timeout=5).json()["keys"]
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
