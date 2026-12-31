import hashlib
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from dynamiq.cli.sites import local
from dynamiq.cli.sites.local import DevError, Run, Visitor, migration_script, parse_failures, plan_migrations


class FakeDocker:
    path = "docker"

    def __init__(self):
        self.calls = []

    def run(self, *args, input=None, check=True):
        self.calls.append(args)
        return ""


def manifest(root, extra=""):
    (root / "dynamiq.site.yaml").write_text(
        "version: 1\nruntime:\n  health: /healthz\ndatabase:\n  migrations: migrations\n" + extra
    )
    (root / "migrations").mkdir(exist_ok=True)


def test_read_manifest(tmp_path):
    manifest(
        tmp_path,
        "connectors:\n  - name: crm\n    connector_slug: hubspot\n    tools:\n"
        "      - name: search\n        max_per_minute: 30\n",
    )

    m = local.read_manifest(tmp_path)

    assert m.health == "/healthz"
    assert m.migrations == "migrations"
    assert m.connectors == {"crm": {"slug": "hubspot", "account_owner": "site", "tools": {"search": 30}}}


def test_read_manifest_with_a_connector_of_visitors(tmp_path):
    (tmp_path / "dynamiq.site.yaml").write_text(
        "version: 1\nruntime:\n  health: /up\nconnectors:\n  - name: mail\n    connector_slug: gmail\n"
        "    account_owner: visitor\n    tools: []\n"
    )

    assert local.read_manifest(tmp_path).connectors["mail"]["account_owner"] == "visitor"


def test_read_manifest_refuses_an_unknown_account_owner(tmp_path):
    (tmp_path / "dynamiq.site.yaml").write_text(
        "version: 1\nruntime:\n  health: /up\nconnectors:\n  - name: mail\n    connector_slug: gmail\n"
        "    account_owner: visitors\n"
    )

    with pytest.raises(DevError, match='"account_owner" of the connector "mail"'):
        local.read_manifest(tmp_path)


def test_read_manifest_with_schedules(tmp_path):
    manifest(tmp_path, "schedules:\n  - name: report\n    cron: 0 8 * * *\n")

    assert local.read_manifest(tmp_path).schedules == ["report"]


@pytest.mark.parametrize(("files", "want"), [("", None), ("files:\n", None), ("files:\n  max_size_mb: 128\n", 128)])
def test_read_manifest_with_files(tmp_path, files, want):
    manifest(tmp_path, files)

    assert local.read_manifest(tmp_path).max_file_size_mb == want


@pytest.mark.parametrize("files", ["files: {}", "files:\n  max_size_mb: 0", "files:\n  max_size_mb: 129"])
def test_read_manifest_refuses_a_size_that_a_push_refuses(tmp_path, files):
    manifest(tmp_path, files)

    with pytest.raises(DevError, match='"files.max_size_mb" in dynamiq.site.yaml must be from 1 to 128'):
        local.read_manifest(tmp_path)


def test_read_manifest_keeps_names_that_yaml_has_another_meaning_for(tmp_path):
    manifest(tmp_path, "schedules:\n  - name: off\n    cron: 0 8 * * *\n  - name: true\n    cron: 0 9 * * *\n")

    assert local.read_manifest(tmp_path).schedules == ["off", "true"]


@pytest.mark.parametrize("name", ["2026-12-29", "007", "1e3", ".inf"])
def test_read_manifest_takes_every_name_as_it_is_written(tmp_path, name):
    manifest(
        tmp_path,
        f"connectors:\n  - name: {name}\n    connector_slug: {name}\n    tools:\n"
        f"      - name: {name}\n        max_per_minute: 30\n"
        f"schedules:\n  - name: {name}\n    cron: 0 8 * * *\n",
    )

    m = local.read_manifest(tmp_path)

    assert m.schedules == [name]
    assert m.connectors == {name: {"slug": name, "account_owner": "site", "tools": {name: 30}}}


@pytest.mark.parametrize(
    ("limit", "want"),
    [
        ("30", 30),
        ("+5", 5),
        ("-5", -5),
        ("010", 8),
        ("08", 8),
        ("019", 19),
        ("0_8", 8),
        ("0O10", 8),
        ("-0o7", -7),
        ("0x1F", 31),
        ("0b11", 3),
        ("1_000", 1000),
        ("1_", 1),
        ("30.7", 30),
        ("3.", 3),
        (".5", 0),
        ("1_0.5", 10),
        ("3e1", 30),
        ("1e-1", 0),
        ("1e18", 10**18),
        ("9223372036854775807", 2**63 - 1),
        ("null", 0),
        ("~", 0),
        ("", 0),
        ("!!int 30", 30),
        ("!!float 30.7", 30),
    ],
)
def test_read_manifest_reads_numbers_as_the_server_does(tmp_path, limit, want):
    manifest(tmp_path, f"connectors:\n  - name: a\n    tools:\n      - name: b\n        max_per_minute: {limit}\n")

    assert local.read_manifest(tmp_path).connectors["a"]["tools"] == {"b": want}


@pytest.mark.parametrize(
    "limit",
    ["many", "on", "true", "_1", ".5_", "0o9", "0x", "1:30", "3 0", "2026-12-29", ".inf", ".nan", "1e400", "1e19", "١"]
    + [str(2**63), "'30'", '"30"', '""', "[]", "{}"],
)
def test_read_manifest_refuses_a_number_that_the_server_refuses(tmp_path, limit):
    manifest(tmp_path, f"connectors:\n  - name: a\n    tools:\n      - name: b\n        max_per_minute: {limit}\n")

    with pytest.raises(DevError, match="dynamiq.site.yaml is not valid"):
        local.read_manifest(tmp_path)


@pytest.mark.parametrize("name", ["!!timestamp 2026-12-29", "!!timestamp 2026-13-45", "!!set {a}", "[a]", "null"])
def test_read_manifest_refuses_a_name_that_is_not_text(tmp_path, name):
    manifest(tmp_path, f"schedules:\n  - name: {name}\n    cron: 0 8 * * *\n")

    with pytest.raises(DevError, match="dynamiq.site.yaml"):
        local.read_manifest(tmp_path)


def test_read_manifest_with_empty_lists(tmp_path):
    manifest(tmp_path, "connectors: null\nschedules: ~\n")

    m = local.read_manifest(tmp_path)

    assert m.connectors == {}
    assert m.schedules == []


def test_read_manifest_without_a_database(tmp_path):
    (tmp_path / "dynamiq.site.yaml").write_text("version: 1\nruntime:\n  health: /up\n")

    assert local.read_manifest(tmp_path).migrations is None


def test_read_manifest_needs_a_health_page(tmp_path):
    (tmp_path / "dynamiq.site.yaml").write_text("version: 1\n")

    with pytest.raises(DevError, match="runtime.health"):
        local.read_manifest(tmp_path)


def test_plan_runs_new_files_in_order(tmp_path):
    manifest(tmp_path)
    (tmp_path / "migrations" / "0002_b.sql").write_text("SELECT 2;")
    (tmp_path / "migrations" / "0001_a.sql").write_text("SELECT 1;")
    applied = {"0001_a.sql": hashlib.sha256(b"SELECT 1;").hexdigest()}

    assert [m.name for m in plan_migrations(tmp_path, "migrations", applied)] == ["0002_b.sql"]


@pytest.mark.parametrize(
    ("files", "applied", "message"),
    [
        ({"0001_a.sql": "SELECT 1;"}, {"0001_a.sql": "other"}, "has changed since"),
        ({"0001_a.sql": "SELECT 1;"}, {"0002_b.sql": "x"}, '"0001_a.sql" is new, but "0002_b.sql" already ran'),
        ({"0001_a.sql": "BEGIN;\nSELECT 1;"}, {}, "0001_a.sql, line 1: remove BEGIN"),
        ({"0001_a.sql": "SELECT 1;\ncommit;"}, {}, "line 2: remove COMMIT"),
        ({"0001_a.sql": "CREATE INDEX CONCURRENTLY i ON t (a);"}, {}, "remove CONCURRENTLY"),
        ({"0001_a.sql": "REINDEX (VERBOSE, CONCURRENTLY) INDEX i;"}, {}, "remove CONCURRENTLY"),
        ({"0001_a.sql": "REINDEX SCHEMA public;"}, {}, "REINDEX cannot run in a transaction"),
        ({"0001_a.sql": "REINDEX (VERBOSE) DATABASE;"}, {}, "REINDEX cannot run in a transaction"),
        ({"0001_a.sql": "\\i other.sql"}, {}, "work only in psql"),
        ({"0001_a.sql": "SELECT 'x;"}, {}, "not closed"),
        ({"0001_a.sql": "CREATE PROCEDURE p() BEGIN ATOMIC SELECT 1; COMMIT;"}, {}, "not closed"),
        (
            {"0001_a.sql": "CREATE FUNCTION f() RETURNS int BEGIN ATOMIC SELECT 1 AS case; END;\nCOMMIT;"},
            {},
            "line 2: remove COMMIT",
        ),
        (
            {"0001_a.sql": "CREATE PROCEDURE p() BEGIN ATOMIC SELECT CASE WHEN true THEN 1_000. END; END;\nCOMMIT;"},
            {},
            "line 2: remove COMMIT",
        ),
        (
            {"0001_a.sql": "CREATE FUNCTION begin.atomic() RETURNS int LANGUAGE sql AS 'select 1';\nCOMMIT;"},
            {},
            "line 2: remove COMMIT",
        ),
        ({"0001_a.sql": "-- a\rCOMMIT;"}, {}, "remove COMMIT"),
        ({"0001_a.sql": "CREATE TABLE atomic (i int);\nCOMMIT;"}, {}, "line 2: remove COMMIT"),
        ({"0001_a.sql": "CREATE OR REPLACE VIEW begin AS SELECT 1;\nEND;"}, {}, "line 2: remove END"),
        ({"0001_a.sql": "\ufeffCOMMIT;"}, {}, "without a byte order mark"),
        ({"0001_a.sql": "x", "02_b.sql": "y"}, {}, "as many digits"),
        ({"0001_a.sql": "x", "0001_b.sql": "y"}, {}, "have the same number"),
        ({"0002_a.down.sql": "x"}, {}, "never undone"),
        ({"first.sql": "x"}, {}, "with a number"),
    ],
)
def test_plan_refuses_what_a_publish_refuses(tmp_path, files, applied, message):
    manifest(tmp_path)
    for name, sql in files.items():
        (tmp_path / "migrations" / name).write_text(sql)

    with pytest.raises(DevError, match=message):
        plan_migrations(tmp_path, "migrations", applied)


@pytest.mark.parametrize(
    "sql",
    [
        "CREATE FUNCTION f() RETURNS int AS $$ BEGIN RETURN 1; END $$ LANGUAGE plpgsql;",
        "CREATE FUNCTION f() RETURNS int AS $body$\nBEGIN\n  COMMIT;\nEND\n$body$ LANGUAGE plpgsql;",
        "CREATE FUNCTION f() RETURNS int LANGUAGE sql BEGIN ATOMIC SELECT 1; SELECT CASE WHEN true THEN 1 END; END;",
        "CREATE FUNCTION f() RETURNS int BEGIN ATOMIC SELECT begin FROM a; END; SELECT 1;",
        "CREATE FUNCTION f() RETURNS int BEGIN /* x */ ATOMIC SELECT a.case AS end, 1 end FROM a; SELECT 2; END;",
        "CREATE PROCEDURE p() BEGIN ATOMIC SELECT CASE WHEN true THEN 1. END; END; SELECT 1;",
        "CREATE PROCEDURE p() BEGIN ATOMIC SELECT 1; -- a\rEND;",
        "CREATE PROCEDURE p() BEGIN ATOMIC END; SELECT 1;",
        "CREATE FUNCTION begin() RETURNS int LANGUAGE sql AS 'select 1';",
        "REINDEX (VERBOSE) INDEX i; REINDEX TABLE system;",
        "DO $$ BEGIN PERFORM 1; END $$;",
        "INSERT INTO t VALUES ('BEGIN; COMMIT;'); -- COMMIT;\n/* BEGIN; /* nested */ COMMIT; */ SELECT 1;",
        "SELECT E'it\\'s; BEGIN';",
    ],
)
def test_plan_allows_transaction_words_that_start_no_statement(tmp_path, sql):
    manifest(tmp_path)
    (tmp_path / "migrations" / "0001_a.sql").write_text(sql)

    assert [m.name for m in plan_migrations(tmp_path, "migrations", {})] == ["0001_a.sql"]


def test_plan_names_a_file_that_cannot_be_read(tmp_path):
    manifest(tmp_path)
    (tmp_path / "migrations" / "0001_a.sql").mkdir()

    with pytest.raises(DevError, match='Could not read "0001_a.sql"'):
        plan_migrations(tmp_path, "migrations", {})


@pytest.mark.parametrize("health", ["up", "//up", "/up page", "/up?a", "/"])
def test_read_manifest_takes_the_health_pages_that_a_push_takes(tmp_path, health):
    (tmp_path / "dynamiq.site.yaml").write_text(f"version: 1\nruntime:\n  health: {health}\n")

    if health == "/":
        assert local.read_manifest(tmp_path).health == "/"
        return
    with pytest.raises(DevError, match="runtime.health"):
        local.read_manifest(tmp_path)


def test_plan_refuses_files_in_folders(tmp_path):
    manifest(tmp_path)
    (tmp_path / "migrations" / "old").mkdir()
    (tmp_path / "migrations" / "old" / "0001_a.sql").write_text("SELECT 1;")

    with pytest.raises(DevError, match="directly in migrations"):
        plan_migrations(tmp_path, "migrations", {})


@pytest.mark.parametrize(
    "text",
    [
        "- a\n",
        "version: 1\nruntime: up\n",
        "version: 1\nruntime:\n  health: /up\nconnectors:\n  - tools: []\n",
        "version: 1\nruntime:\n  health: /up\ndatabase:\n  migrations: [a]\n",
        "version: 1\nruntime:\n  health: /up\nschedules:\n  - cron: 0 8 * * *\n",
    ],
)
def test_read_manifest_refuses_a_broken_manifest_with_a_dev_error(tmp_path, text):
    (tmp_path / "dynamiq.site.yaml").write_text(text)

    with pytest.raises(DevError):
        local.read_manifest(tmp_path)


def test_read_manifest_refuses_a_manifest_that_is_not_utf8(tmp_path):
    (tmp_path / "dynamiq.site.yaml").write_bytes(b"version: 1\nruntime:\n  health: /\xff\n")

    with pytest.raises(DevError, match="Could not read"):
        local.read_manifest(tmp_path)


def test_a_large_file_is_read_in_linear_time():
    values = ",".join(f"({i}, 'x')" for i in range(40000))

    start = time.monotonic()
    statements = local.sql.split(f"INSERT INTO t VALUES {values};\nSELECT $a$;$a$;")
    assert time.monotonic() - start < 2

    assert [st.words[:2] for st in statements] == [["INSERT", "INTO"], ["SELECT"]]


def test_every_address_is_a_user_of_its_own():
    a = Visitor(email="a@example.com", name="A")

    assert a.user_id == Visitor(email="A@example.com", name="Other").user_id
    assert a.user_id != Visitor(email="b@example.com", name="A").user_id


def test_a_second_run_from_the_same_folder_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    manifest(tmp_path)
    visitor = Visitor(email="a@example.com", name="A")
    first = Run(root=tmp_path, port=8080, visitor=visitor, failures={}, docker=FakeDocker())
    second = Run(root=tmp_path, port=8081, visitor=visitor, failures={}, docker=FakeDocker())
    first.lock()
    try:
        with pytest.raises(DevError, match="already runs"):
            second.lock()
    finally:
        first._lock.close()
        first.stop()


def test_a_failed_build_changes_neither_the_database_nor_the_config(tmp_path, monkeypatch):
    manifest(tmp_path)
    run = Run(
        root=tmp_path, port=8080, visitor=Visitor(email="a@example.com", name="A"), failures={}, docker=FakeDocker()
    )
    changed = []

    def fail():
        raise DevError("The build failed")

    monkeypatch.setattr(run, "build", fail)
    monkeypatch.setattr(run, "migrate", lambda m: changed.append("migrate"))
    monkeypatch.setattr(run, "write_config", lambda: changed.append("config"))
    monkeypatch.setattr(run, "start_site", lambda: changed.append("site"))

    with pytest.raises(DevError, match="build failed"):
        run.update(local.read_manifest(tmp_path))

    assert changed == []
    run.stop()


def test_the_script_runs_every_file_in_one_transaction():
    script = migration_script("/migrations", [local.Migration("0001_a.sql", "abc")])

    assert script.index("BEGIN;") < script.index("\\i /migrations/0001_a.sql") < script.index("COMMIT;")
    assert "INSERT INTO dynamiq.migration VALUES ('0001_a.sql', 'abc', now());" in script
    assert "GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES" in script


def test_parse_failures():
    assert parse_failures(("crm/send=limit_reached",)) == {"crm/send": "limit_reached"}
    with pytest.raises(DevError, match="CONNECTOR/TOOL=CODE"):
        parse_failures(("crm=limit_reached",))


def test_parse_failures_of_uploads():
    assert parse_failures(("upload=file_blocked", "upload/file=x")) == {"upload": "file_blocked", "upload/file": "x"}
    with pytest.raises(DevError, match="one of these codes: file_too_large, storage_full"):
        parse_failures(("upload=blocked",))


def test_the_site_runs_with_a_live_sites_limits(tmp_path):
    manifest(tmp_path)
    docker = FakeDocker()
    run = Run(root=tmp_path, port=8080, visitor=Visitor(email="a@example.com", name="A"), failures={}, docker=docker)

    run.start_site()

    args = docker.calls[-1]
    assert args[0] == "run"
    for flag in ("--read-only", "--cap-drop", "no-new-privileges"):
        assert flag in args
    assert args[args.index("--user") + 1] == "1000:1000"
    assert args[args.index("--memory") + 1] == "1g"
    assert args[args.index("--network") + 1] == run.internal
    assert "-p" not in args
    assert any(a.startswith("--env=DATABASE_URL=postgres://site:site@db:5432/site") for a in args)


def test_a_reset_forgets_the_uploaded_files_too(tmp_path):
    manifest(tmp_path)
    run = Run(
        root=tmp_path, port=9000, visitor=Visitor(email="a@example.com", name="A"), failures={}, docker=FakeDocker()
    )
    run.uploads.mkdir(parents=True)
    (run.uploads / "a").write_text("content")

    run.reset()

    assert not (run.uploads / "a").exists()
    run.stop()


def test_a_reset_says_when_the_uploaded_files_cannot_be_deleted(tmp_path, monkeypatch):
    manifest(tmp_path)
    run = Run(
        root=tmp_path, port=9000, visitor=Visitor(email="a@example.com", name="A"), failures={}, docker=FakeDocker()
    )
    run.uploads.mkdir(parents=True)
    monkeypatch.setattr("dynamiq.cli.sites.local.shutil.rmtree", lambda *_, **__: None)

    with pytest.raises(DevError, match="uploaded before can't be deleted"):
        run.reset()


def test_only_the_edge_is_published_and_only_on_localhost(tmp_path):
    manifest(tmp_path)
    docker = FakeDocker()
    run = Run(root=tmp_path, port=9000, visitor=Visitor(email="a@example.com", name="A"), failures={}, docker=docker)

    run.start_edge()

    edge = next(c for c in docker.calls if c[0] == "run")
    assert edge[edge.index("-p") + 1] == "127.0.0.1:9000:8080"
    assert f"{tmp_path.resolve()}:/project:ro" in edge
    assert f"{run.uploads}:/files" in edge
    assert run.uploads.is_dir()
    assert ("network", "connect", "--alias", "dynamiq", run.internal, run.edge) in docker.calls
    run.stop()


class Edge(BaseHTTPRequestHandler):
    """Answers as the edge does to somebody who has its key."""

    def do_POST(self):
        known = self.headers["Dynamiq-Run-Key"] == "key"
        self.send_response(200 if known else 404)
        self.end_headers()
        answer = json.dumps({"status": "failed", "error": f"why {self.path}"})
        self.wfile.write(answer.encode() if known else b"Not found")

    def log_message(self, *args):
        pass


@pytest.fixture
def edge():
    server = HTTPServer(("127.0.0.1", 0), Edge)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def announce(root, url, key="key"):
    folder = root / ".dynamiq" / "local"
    folder.mkdir(parents=True)
    (folder / "dev.json").write_text(json.dumps({"url": url, "run_key": key}))


def test_run_schedule_asks_the_edge_of_this_folder(tmp_path, edge, monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    announce(tmp_path, edge)

    assert local.run_schedule(tmp_path, "a/b") == "why /_dynamiq/schedules/a%2Fb"


def test_run_schedule_needs_a_site_that_runs(tmp_path):
    with pytest.raises(DevError, match="dynamiq site dev"):
        local.run_schedule(tmp_path, "report")


def test_run_schedule_does_not_take_another_server_for_the_site(tmp_path, edge):
    announce(tmp_path, edge, key="the key of a run that was killed")

    with pytest.raises(DevError, match="No site runs"):
        local.run_schedule(tmp_path, "report")


def test_a_run_says_where_it_is_until_it_stops(tmp_path):
    manifest(tmp_path)
    run = Run(
        root=tmp_path, port=9000, visitor=Visitor(email="a@example.com", name="A"), failures={}, docker=FakeDocker()
    )
    file = tmp_path / ".dynamiq" / "local" / "dev.json"

    run.start_edge()
    assert json.loads(file.read_text()) == {"url": "http://127.0.0.1:9000", "run_key": run.run_key}

    run.stop()
    assert not file.exists()


@pytest.mark.parametrize(
    ("value", "email", "name"),
    [
        ("ada@example.com", "ada@example.com", "ada"),
        ("Ada Lovelace <ada@example.com>", "ada@example.com", "Ada Lovelace"),
    ],
)
def test_parse_visitor(value, email, name):
    visitor = local.parse_visitor(value)

    assert (visitor.email, visitor.name) == (email, name)


def test_parse_visitor_needs_an_address():
    with pytest.raises(DevError, match="--as takes an email address"):
        local.parse_visitor("ada")
