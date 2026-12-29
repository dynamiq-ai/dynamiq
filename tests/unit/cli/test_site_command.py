import io
import json
import os
import subprocess
import tarfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from dynamiq.cli.client import ApiClient
from dynamiq.cli.commands import site as site_module
from dynamiq.cli.commands.context import DynamiqCtx
from dynamiq.cli.commands.site import site
from dynamiq.cli.config import Settings
from dynamiq.cli.sites import pull as pull_module
from dynamiq.cli.sites.link import LINK_FILE, MANIFEST_FILE
from dynamiq.cli.sites.source import pack
from dynamiq.cli.sites.state import Held, State, read_state, write_state

SITE_ID = "site-1"


def response(status: int, body: dict):
    return SimpleNamespace(status_code=status, text=json.dumps(body), json=lambda: body)


class LogStream:
    def __init__(self, lines):
        self.status_code = 200
        self.lines = lines
        self.closed = False
        self.raw = SimpleNamespace(shutdown=lambda: None)

    def iter_lines(self):
        if callable(self.lines):
            yield from (line.encode() for line in self.lines())
            return
        for line in self.lines:
            yield line.encode()

    def close(self):
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class Download(LogStream):
    def __init__(self, content):
        super().__init__([])
        self.content = content
        if content is None:
            self.status_code = 404
            self.json = lambda: {"error": {"code": "not_found", "message": "version not found"}}

    def iter_content(self, size):
        yield self.content


class FakeApi:
    """Answers each (method, path) from a list, one entry per call, repeating the last."""

    def __init__(self, answers=None, logs=None):
        self.answers = answers or {}
        self.logs = logs or {}
        self.calls = []

    def _answer(self, method, path, **kwargs):
        if method == "POST" and kwargs.get("files"):
            # The command closes the file and changes the fields before it tries again.
            kwargs["uploaded"] = kwargs["files"]["source"][1].read()
            kwargs["data"] = dict(kwargs["data"])
        self.calls.append((method, path, kwargs))
        queue = self.answers.get((method, path))
        if not queue:
            return response(200, {"data": {}})
        return queue.pop(0) if len(queue) > 1 else queue[0]

    def get(self, path, **kwargs):
        return self._answer("GET", path, **kwargs)

    def post(self, path, **kwargs):
        return self._answer("POST", path, **kwargs)

    def stream(self, path, *, timeout):
        self.calls.append(("STREAM", path, {"timeout": timeout}))
        if path.endswith("/download"):
            return Download(self.files.get(path))
        log = self.logs.get(path, [])
        if isinstance(log, Exception):
            raise log
        if isinstance(log, tuple):
            delay, log = log
            time.sleep(delay)
        return LogStream(log)

    def calls_of(self, method):
        return [kwargs for m, _, kwargs in self.calls if m == method]

    def paths(self, method):
        return [path for m, path, _ in self.calls if m == method]


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DYNAMIQ_SITE_ID", raising=False)
    monkeypatch.setattr(site_module, "POLL_SECONDS", 0)
    return tmp_path


def linked(folder, site_id=SITE_ID, version_id=None):
    (folder / MANIFEST_FILE).write_text("name: test\n")
    (folder / LINK_FILE).parent.mkdir(exist_ok=True)
    (folder / LINK_FILE).write_text(json.dumps({"site_id": site_id}))
    if version_id:
        write_state(folder, State(sites={site_id: Held(version_id)}))


def versions(folder):
    return {site_id: held.version_id for site_id, held in read_state(folder).sites.items()}


def run(api, args, api_host="https://api.getdynamiq.ai"):
    dctx = DynamiqCtx()
    dctx.settings = Settings(project_id="proj-1", api_host=api_host)
    dctx.api = api
    return CliRunner().invoke(site, args, obj=dctx)


def site_body(**overrides):
    body = {
        "id": SITE_ID,
        "name": "Test",
        "url": "https://test.dynamiq.site",
        "status": "live",
        "live_version": {"id": "v-2", "version": 2},
        "problems": [],
    }
    return {**body, **overrides}


def test_create_links_the_folder(folder):
    api = FakeApi({("POST", "/v1/sites"): [response(201, {"data": site_body(status="not_published")})]})

    result = run(api, ["create", "--name", "Test"])

    assert result.exit_code == 0, result.output
    assert api.calls[0][2]["json"] == {"project_id": "proj-1", "name": "Test"}
    assert json.loads((folder / LINK_FILE).read_text()) == {"site_id": SITE_ID}


def test_create_refuses_a_linked_folder(folder):
    linked(folder)

    result = run(FakeApi(), ["create", "--name", "Test"])

    assert result.exit_code == 1
    assert "linked to site site-1 already" in result.output


def test_create_links_the_root_from_a_subfolder(folder, monkeypatch):
    (folder / MANIFEST_FILE).write_text("name: test\n")
    (folder / "web").mkdir()
    monkeypatch.chdir(folder / "web")
    api = FakeApi({("POST", "/v1/sites"): [response(201, {"data": site_body()})]})

    result = run(api, ["create", "--name", "Test"])

    assert result.exit_code == 0, result.output
    assert (folder / LINK_FILE).exists()
    assert not (folder / "web" / LINK_FILE).exists()


def _ctx(api):
    dctx = DynamiqCtx()
    dctx.settings = Settings(project_id="proj-1")
    dctx.api = api
    return dctx


def test_link_checks_the_site_first(folder):
    api = FakeApi(
        {("GET", "/v1/sites/missing"): [response(404, {"error": {"code": "not_found", "message": "site not found"}})]}
    )

    result = run(api, ["link", "missing"])

    assert result.exit_code == 1
    assert "site not found" in result.output
    assert not (folder / LINK_FILE).exists()


def test_a_command_without_a_site_says_how_to_get_one(folder):
    result = run(FakeApi(), ["status"])

    assert result.exit_code == 1
    assert "dynamiq site create" in result.output


def test_the_site_option_wins_over_the_link(folder):
    linked(folder)
    api = FakeApi({("GET", "/v1/sites/other"): [response(200, {"data": site_body(id="other")})]})

    result = run(api, ["status", "--site", "other"])

    assert result.exit_code == 0, result.output
    assert api.paths("GET")[0] == "/v1/sites/other"


def test_push_uploads_and_waits_for_the_build(folder):
    linked(folder)
    (folder / "server.ts").write_text("export {}\n")
    (folder / ".env").write_text("SECRET=1\n")
    version = {"id": "v-3", "version": 3}
    api = FakeApi(
        {
            ("POST", f"/v1/sites/{SITE_ID}/versions"): [response(201, {"data": {**version, "status": "building"}})],
            ("GET", "/v1/site-versions/v-3"): [
                response(200, {"data": {**version, "status": "building"}}),
                response(200, {"data": {**version, "status": "ready"}}),
            ],
        }
    )

    result = run(api, ["push"])

    assert result.exit_code == 0, result.output
    assert "Version 3 is ready" in result.output
    upload = next(kwargs for method, _, kwargs in api.calls if method == "POST")
    with tarfile.open(fileobj=io.BytesIO(upload["uploaded"]), mode="r:gz") as archive:
        names = archive.getnames()
    assert sorted(names) == [MANIFEST_FILE, "server.ts"]


def test_push_shows_the_build_log_when_it_fails(folder):
    linked(folder)
    failed = {"id": "v-3", "version": 3, "status": "failed", "error": "npm ci failed"}
    api = FakeApi(
        {
            ("POST", f"/v1/sites/{SITE_ID}/versions"): [response(201, {"data": {**failed, "status": "building"}})],
            ("GET", "/v1/site-versions/v-3"): [response(200, {"data": failed})],
        },
        logs={"/v1/site-versions/v-3/logs": ["step 1", "npm ERR! missing script"]},
    )

    result = run(api, ["push"])

    assert result.exit_code == 1
    assert "npm ERR! missing script" in result.output
    assert "npm ci failed" in result.output


NEWER = {
    "id": "v-5",
    "version": 5,
    "status": "ready",
    "created_at": "2026-12-29T09:41:00Z",
    "created_by": {"first_name": "Anna", "last_name": "Smith"},
}
CONFLICT = {"error": {"code": "version_conflict", "message": "Your code was not made from version 5."}}


def push_api(*answers):
    pushed = {"id": "v-6", "version": 6, "status": "ready"}
    return FakeApi(
        {
            ("POST", f"/v1/sites/{SITE_ID}/versions"): [*answers, response(200, {"data": pushed})],
            ("GET", f"/v1/sites/{SITE_ID}/versions"): [response(200, {"data": [NEWER]})],
            ("GET", "/v1/site-versions/v-6"): [response(200, {"data": pushed})],
        }
    )


def pushed_fields(api):
    return [kwargs["data"] for kwargs in api.calls_of("POST")]


def test_push_names_the_version_the_code_was_made_from(folder):
    linked(folder)
    api = push_api()

    assert run(api, ["push"]).exit_code == 0
    assert run(api, ["push"]).exit_code == 0

    assert pushed_fields(api) == [{}, {"base_version_id": "v-6"}]


def test_push_keeps_a_version_for_each_site(folder):
    linked(folder, site_id="other", version_id="v-1")

    assert run(push_api(), ["push", "--site", SITE_ID]).exit_code == 0

    assert versions(folder) == {"other": "v-1", SITE_ID: "v-6"}


def test_push_does_not_replace_a_newer_version_without_a_yes(folder):
    linked(folder, version_id="v-3")
    api = push_api(response(409, CONFLICT))

    result = run(api, ["push"])

    assert result.exit_code == 1
    assert "version 5, which Anna Smith pushed at 2026-12-29T09:41:00Z" in result.output
    assert "dynamiq site pull" in result.output
    assert pushed_fields(api) == [{"base_version_id": "v-3"}]
    assert versions(folder) == {SITE_ID: "v-3"}


def test_push_with_force_replaces_the_version_it_showed(folder):
    linked(folder, version_id="v-3")
    api = push_api(response(409, CONFLICT))

    result = run(api, ["push", "--force"])

    assert result.exit_code == 0, result.output
    assert pushed_fields(api)[-1] == {"base_version_id": "v-3", "replace_version_id": "v-5"}
    assert versions(folder) == {SITE_ID: "v-6"}


def test_push_gives_up_when_the_yes_does_not_help(folder):
    linked(folder)
    api = push_api(response(409, CONFLICT), response(409, CONFLICT))

    result = run(api, ["push", "--force"])

    assert result.exit_code == 1
    assert "Your code was not made from version 5." in result.output


def test_push_remembers_a_version_whose_build_failed(folder):
    linked(folder)
    api = push_api()
    api.answers[("GET", "/v1/site-versions/v-6")] = [
        response(200, {"data": {"id": "v-6", "version": 6, "status": "failed"}})
    ]

    assert run(api, ["push"]).exit_code == 1

    assert versions(folder) == {SITE_ID: "v-6"}


def archive(files):
    packed = io.BytesIO()
    with tarfile.open(fileobj=packed, mode="w:gz") as tar:
        for name, content in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content.encode()))
    return packed.getvalue()


def pull_api(newest, base=None):
    api = FakeApi({("GET", f"/v1/sites/{SITE_ID}/versions"): [response(200, {"data": [NEWER]})]})
    api.files = {"/v1/site-versions/v-5/download": archive(newest)}
    if base is not None:
        api.files["/v1/site-versions/v-3/download"] = archive(base)
    return api


def test_pull_brings_the_newest_version_into_a_new_folder(folder):
    (folder / LINK_FILE).parent.mkdir()
    (folder / LINK_FILE).write_text(json.dumps({"site_id": SITE_ID}))

    result = run(pull_api({MANIFEST_FILE: "version: 1\n", "web/App.tsx": "new"}), ["pull"])

    assert result.exit_code == 0, result.output
    assert (folder / "web" / "App.tsx").read_text() == "new"
    assert versions(folder) == {SITE_ID: "v-5"}
    assert "This folder holds version 5, which Anna Smith pushed" in result.output


def test_pull_keeps_what_only_this_folder_changed(folder):
    linked(folder, version_id="v-3")
    (folder / "mine.ts").write_text("mine")
    (folder / "theirs.ts").write_text("old")
    base = {MANIFEST_FILE: "name: test\n", "mine.ts": "old", "theirs.ts": "old"}

    result = run(pull_api({**base, "theirs.ts": "theirs"}, base), ["pull", "--json"])

    assert result.exit_code == 0, result.output
    assert (folder / "mine.ts").read_text() == "mine"
    assert (folder / "theirs.ts").read_text() == "theirs"
    data = json.loads(result.output)
    assert (data["written"], data["deleted"], data["kept"]) == (["theirs.ts"], [], ["mine.ts"])


def test_pull_writes_nothing_when_a_file_changed_on_both_sides(folder):
    linked(folder, version_id="v-3")
    (folder / "app.ts").write_text("mine")
    (folder / "other.ts").write_text("old")
    base = {MANIFEST_FILE: "name: test\n", "app.ts": "old", "other.ts": "old"}
    newest = {MANIFEST_FILE: "name: test\n", "app.ts": "theirs", "other.ts": "theirs"}

    result = run(pull_api(newest, base), ["pull"])

    assert result.exit_code == 1
    assert "  app.ts\n" in result.output
    assert "other.ts" not in result.output
    assert (folder / "app.ts").read_text() == "mine"
    assert (folder / "other.ts").read_text() == "old"
    assert versions(folder) == {SITE_ID: "v-3"}

    result = run(pull_api(newest, base), ["pull", "--force"])

    assert result.exit_code == 0, result.output
    assert (folder / "app.ts").read_text() == "theirs"
    assert versions(folder) == {SITE_ID: "v-5"}


def test_pull_changes_nothing_when_the_folder_holds_the_version(folder):
    linked(folder, version_id="v-5")
    (folder / "app.ts").write_text("mine")

    result = run(pull_api({MANIFEST_FILE: "name: test\n", "app.ts": "theirs"}), ["pull"])

    assert result.exit_code == 0, result.output
    assert (folder / "app.ts").read_text() == "mine"
    assert "Kept your changes to:\n  app.ts" in result.output


def git(folder, *args):
    identity = ["-c", "user.name=Test", "-c", "user.email=test@example.com", "-c", "commit.gpgsign=false"]
    subprocess.run(["git", *identity, *args], cwd=folder, check=True, capture_output=True)


def uploaded_files(api):
    with tarfile.open(fileobj=io.BytesIO(api.calls_of("POST")[-1]["uploaded"]), mode="r:gz") as tar:
        return {m.name: tar.extractfile(m).read().decode() for m in tar.getmembers()}


BASE = {MANIFEST_FILE: "name: test\n", "app.ts": "old", "gone.ts": "old"}
NEWEST = {MANIFEST_FILE: "name: test\n", "app.ts": "theirs", "added.ts": "theirs"}


def pulled_into_git(folder):
    """A git checkout of version 3 into which version 5 was pulled."""
    linked(folder, version_id="v-3")
    (folder / "app.ts").write_text("old")
    (folder / "gone.ts").write_text("old")
    git(folder, "init", "-q")
    git(folder, "add", ".")
    git(folder, "commit", "-qm", "Start")
    result = run(pull_api(NEWEST, BASE), ["pull"])
    assert result.exit_code == 0, result.output


def test_push_asks_when_a_checkout_took_out_what_a_pull_brought(folder):
    pulled_into_git(folder)
    git(folder, "restore", ".")

    api = push_api()
    result = run(api, ["push"])

    assert result.exit_code == 1
    assert "  app.ts\n  gone.ts\n" in result.output
    assert "dynamiq site pull`" in result.output
    assert api.calls_of("POST") == []

    # A pull brings it back, although the folder counts as made from version 5 already.
    result = run(pull_api(NEWEST), ["pull"])
    assert result.exit_code == 0, result.output
    api = push_api()
    assert run(api, ["push"]).exit_code == 0
    assert uploaded_files(api) == NEWEST


def test_push_with_force_undoes_what_a_pull_brought_and_asks_no_more(folder):
    pulled_into_git(folder)
    git(folder, "restore", ".")

    assert run(push_api(), ["push", "--force"]).exit_code == 0

    api = push_api()
    result = run(api, ["push"])
    assert result.exit_code == 0, result.output
    assert uploaded_files(api)["app.ts"] == "old"


def test_push_does_not_ask_about_own_changes_after_a_pull(folder):
    pulled_into_git(folder)
    (folder / "app.ts").write_text("theirs and mine")
    git(folder, "add", ".")
    git(folder, "commit", "-qm", "Change")

    result = run(push_api(), ["push"])

    assert result.exit_code == 0, result.output


def stop_after(monkeypatch, name):
    """Has the next pull fail when it would write the file after `name`."""
    replace = os.replace

    def failing(source, target):
        if Path(source).parent.name == "target":
            if (Path(source).parent / name).exists():
                return replace(source, target)
            raise OSError("No space left on device")
        return replace(source, target)

    monkeypatch.setattr(pull_module.os, "replace", failing)


def test_a_pull_that_stopped_half_way_has_to_finish_first(folder, monkeypatch):
    linked(folder, version_id="v-5")
    for name in ("a.ts", "b.ts"):
        (folder / name).write_text("new")
    old, new = ({MANIFEST_FILE: "name: test\n", "a.ts": x, "b.ts": x} for x in ("old", "new"))
    api = pull_api(new, old)
    api.answers[("GET", f"/v1/sites/{SITE_ID}/versions")] = [
        response(200, {"data": [NEWER, {**NEWER, "id": "v-3", "version": 3}]})
    ]

    with monkeypatch.context() as patched:
        stop_after(patched, "a.ts")
        result = run(api, ["pull", "--version", "3"])
    assert result.exit_code == 1
    assert "No space left on device" in result.output
    assert {(folder / name).read_text() for name in ("a.ts", "b.ts")} == {"old", "new"}

    for command in (["push"], ["pull"]):
        result = run(api, command)
        assert result.exit_code == 1
        assert "`dynamiq site pull --version 3`" in result.output
    assert api.calls_of("POST") == []

    result = run(api, ["pull", "--version", "3"])
    assert result.exit_code == 0, result.output
    assert {(folder / name).read_text() for name in ("a.ts", "b.ts")} == {"old"}
    assert versions(folder) == {SITE_ID: "v-3"}
    assert read_state(folder).pull is None
    assert [p.name for p in (folder / ".dynamiq").iterdir() if p.is_dir()] == []


def test_push_refuses_code_that_a_pull_changed_meanwhile(folder, monkeypatch):
    linked(folder, version_id="v-3")

    def packing(root):
        source = pack(root)
        write_state(root, State(sites={SITE_ID: Held("v-5")}))
        return source

    monkeypatch.setattr(site_module, "pack", packing)
    api = push_api()

    result = run(api, ["push"])

    assert result.exit_code == 1
    assert "Push again." in result.output
    assert api.calls_of("POST") == []


def test_pull_names_the_files_that_a_push_leaves_out(folder):
    linked(folder)
    git(folder, "init", "-q")
    (folder / ".git" / "info" / "exclude").write_text("*.generated.ts\n")

    result = run(pull_api({MANIFEST_FILE: "name: test\n", "api.generated.ts": "new"}), ["pull"])

    assert result.exit_code == 0, result.output
    assert "leaves out" in result.output
    assert "  api.generated.ts" in result.output

    git(folder, "add", "--force", "api.generated.ts")
    result = run(pull_api({MANIFEST_FILE: "name: test\n", "api.generated.ts": "new"}), ["pull"])
    assert "leaves out" not in result.output


@pytest.mark.parametrize(
    "here, want",
    [
        pytest.param("theirs", {"other": "v-1", SITE_ID: "v-5"}, id="no file changed"),
        pytest.param("old", {SITE_ID: "v-5"}, id="files changed"),
    ],
)
def test_pull_forgets_the_versions_of_other_sites_once_the_code_changes(folder, here, want):
    linked(folder)
    write_state(folder, State(sites={"other": Held("v-1"), SITE_ID: Held("v-3")}))
    (folder / "app.ts").write_text(here)
    base = {MANIFEST_FILE: "name: test\n", "app.ts": "old"}

    result = run(pull_api({**base, "app.ts": "theirs"}, base), ["pull"])

    assert result.exit_code == 0, result.output
    assert versions(folder) == want


def test_messages_name_the_site_and_the_version_to_use(folder):
    linked(folder, site_id="other")
    write_state(folder, State(sites={SITE_ID: Held("v-3")}))
    (folder / "app.ts").write_text("mine")

    result = run(push_api(response(409, CONFLICT)), ["push", "--site", SITE_ID])
    assert f"`dynamiq site pull --site {SITE_ID}`" in result.output
    assert f"`dynamiq site push --site {SITE_ID} --force`" in result.output

    result = run(pull_api(NEWEST, BASE), ["pull", "--site", SITE_ID, "--version", "5"])
    assert f"`dynamiq site pull --version 5 --site {SITE_ID} --force`" in result.output


@pytest.mark.parametrize("command", ["pull", "publish"])
def test_a_version_below_one_is_refused(folder, command):
    linked(folder)
    api = pull_api({})

    result = run(api, [command, "--version", "0"])

    assert result.exit_code == 2
    assert api.calls == []


def test_pull_reports_a_version_it_may_not_read(folder):
    linked(folder)
    api = pull_api({})
    api.files = {}

    result = run(api, ["pull"])

    assert result.exit_code == 1
    assert "not found" in result.output


def test_push_needs_the_manifest(folder):
    (folder / LINK_FILE).parent.mkdir()
    (folder / LINK_FILE).write_text(json.dumps({"site_id": SITE_ID}))

    result = run(FakeApi(), ["push"])

    assert result.exit_code == 1
    assert MANIFEST_FILE in result.output


def test_push_reports_a_refused_upload(folder):
    linked(folder)
    (folder / "config.ts").write_text("x\n")
    refusal = {"error": {"code": "secret_found", "message": "config.ts:1 looks like an API key"}}
    api = FakeApi({("POST", f"/v1/sites/{SITE_ID}/versions"): [response(400, refusal)]})

    result = run(api, ["push"])

    assert result.exit_code == 1
    assert "config.ts:1 looks like an API key" in result.output


def publish_api(publish_answers, migrations=None, connectors=None, deployment_status="succeeded"):
    version = {"id": "v-2", "site_id": SITE_ID, "version": 2, "status": "ready", "migrations": migrations or []}
    deployment = {"id": "d-1", "site_version": {"id": "v-2", "version": 2}}
    return FakeApi(
        {
            ("GET", f"/v1/sites/{SITE_ID}/versions"): [
                response(200, {"data": [{"id": "v-3", "version": 3, "status": "failed"}, version]})
            ],
            ("GET", "/v1/site-versions/v-2"): [response(200, {"data": version})],
            ("POST", "/v1/site-versions/v-2/publish"): publish_answers,
            ("GET", "/v1/site-deployments/d-1"): [
                response(200, {"data": {**deployment, "status": "migrating"}}),
                response(200, {"data": {**deployment, "status": deployment_status, "error": "boom"}}),
            ],
            ("GET", f"/v1/sites/{SITE_ID}"): [response(200, {"data": site_body()})],
            ("GET", f"/v1/sites/{SITE_ID}/connectors"): [response(200, {"data": connectors or []})],
        },
        logs={"/v1/site-deployments/d-1/logs": ["migration 002 failed"]},
    )


def test_publish_puts_the_version_of_the_folder_live_and_lists_what_waits(folder):
    linked(folder, version_id="v-2")
    connectors = [
        {
            "connector": {"slug": "gmail", "name": "Gmail"},
            "account": None,
            "tools": [{"name": "send_email", "confirmed_at": None}],
        }
    ]
    api = publish_api([response(201, {"data": {"id": "d-1"}})], connectors=connectors)

    result = run(api, ["publish"])

    assert result.exit_code == 0, result.output
    assert "Version 2 is live at https://test.dynamiq.site" in result.output
    assert "Gmail: no account is connected." in result.output
    assert "Gmail: nobody has confirmed send_email." in result.output
    assert "https://app.getdynamiq.ai/sites/site-1" in result.output
    publish = [kwargs for method, path, kwargs in api.calls if path.endswith("/publish")]
    assert publish == [{"json": {"confirm": False}}]


def test_a_connector_of_visitors_waits_only_for_its_tools(folder):
    linked(folder, version_id="v-2")
    connectors = [
        {
            "connector": {"slug": "gmail", "name": "Gmail"},
            "account_owner": "visitor",
            "connected_visitors": 0,
            "tools": [{"name": "send_email", "confirmed_at": None}],
        }
    ]
    api = publish_api([response(201, {"data": {"id": "d-1"}})], connectors=connectors)

    result = run(api, ["publish"])

    assert result.exit_code == 0, result.output
    assert "Gmail, with the visitor's account: nobody has confirmed send_email." in result.output
    assert "no account is connected" not in result.output


def test_publish_succeeds_when_reading_the_live_site_fails(folder):
    linked(folder, version_id="v-2")
    api = publish_api([response(201, {"data": {"id": "d-1"}})])
    unavailable = response(503, {"error": {"message": "unavailable"}})
    api.answers[("GET", f"/v1/sites/{SITE_ID}")] = [response(200, {"data": site_body()}), unavailable]

    result = run(api, ["publish"])

    assert result.exit_code == 0, result.output
    assert "warning: Could not read the site" in result.output
    assert "Version 2 is live." in result.output


def test_publish_without_a_terminal_needs_yes_for_a_confirmation(folder):
    linked(folder, version_id="v-2")
    refusal = {"error": {"code": "confirmation_required", "message": "version 1 predates 002_drop.sql"}}
    api = publish_api([response(409, refusal)])

    result = run(api, ["publish"])

    assert result.exit_code == 1
    assert "version 1 predates 002_drop.sql" in result.output
    assert "--yes" in result.output


def test_publish_with_yes_confirms(folder):
    linked(folder, version_id="v-2")
    migrations = [{"name": "002_drop.sql", "warnings": ["drops column email"], "applied": False}]
    api = publish_api([response(201, {"data": {"id": "d-1"}})], migrations=migrations)

    result = run(api, ["publish", "--yes"])

    assert result.exit_code == 0, result.output
    assert "warning: drops column email" in result.output
    publish = [kwargs for method, path, kwargs in api.calls if path.endswith("/publish")]
    assert publish == [{"json": {"confirm": True}}]


def test_publish_shows_the_log_when_it_fails(folder):
    linked(folder, version_id="v-2")
    api = publish_api([response(201, {"data": {"id": "d-1"}})], deployment_status="failed")

    result = run(api, ["publish"])

    assert result.exit_code == 1
    assert "migration 002 failed" in result.output
    assert "The live version stays as it was." in result.output


def test_publish_needs_a_version_when_the_folder_pushed_none(folder):
    linked(folder)
    api = publish_api([response(201, {"data": {"id": "d-1"}})])

    result = run(api, ["publish"])

    assert result.exit_code == 1
    assert "name one with --version" in result.output
    assert api.paths("POST") == []

    assert run(api, ["publish", "--version", "2"]).exit_code == 0


def test_publish_does_not_replace_a_newer_live_version_without_a_yes(folder):
    linked(folder, version_id="v-2")
    api = publish_api([response(201, {"data": {"id": "d-1"}})])
    newer = site_body(live_version={"id": "v-5", "version": 5})
    api.answers[("GET", f"/v1/sites/{SITE_ID}")] = [response(200, {"data": newer})]

    result = run(api, ["publish"])

    assert result.exit_code == 1
    assert "Version 5 is live, which is newer than version 2 of this folder." in result.output
    assert api.paths("POST") == []

    assert run(api, ["publish", "--yes"]).exit_code == 0


def test_publish_asks_again_when_somebody_publishes_during_a_question(folder, monkeypatch):
    linked(folder, version_id="v-2")
    refusal = {"error": {"code": "confirmation_required", "message": "version 1 predates 002_drop.sql"}}
    api = publish_api([response(409, refusal), response(201, {"data": {"id": "d-1"}})])
    api.answers[("GET", f"/v1/sites/{SITE_ID}")] = [
        response(200, {"data": site_body(live_version={"id": "v-1", "version": 1})}),
        response(200, {"data": site_body(live_version={"id": "v-3", "version": 3})}),
    ]
    questions = []
    monkeypatch.setattr(site_module, "_confirm", questions.append)

    result = run(api, ["publish"])

    assert result.exit_code == 0, result.output
    assert questions == ["Publish anyway?", "Replace it with version 2?"]


def test_publish_refuses_a_version_of_another_site(folder):
    linked(folder, site_id="other", version_id="v-2")
    api = publish_api([])

    result = run(api, ["publish"])

    assert result.exit_code == 1
    assert "belongs to another site" in result.output
    assert api.calls_of("POST") == []


def test_publish_refuses_a_version_that_is_not_built(folder):
    linked(folder)

    api = publish_api([])
    api.answers[("GET", "/v1/site-versions/v-3")] = [
        response(200, {"data": {"id": "v-3", "site_id": SITE_ID, "version": 3, "status": "failed"}})
    ]

    result = run(api, ["publish", "--version", "3"])

    assert result.exit_code == 1
    assert "Version 3 is failed" in result.output


def test_status_json_prints_only_json(folder):
    linked(folder)
    api = FakeApi(
        {
            ("GET", f"/v1/sites/{SITE_ID}"): [
                response(200, {"data": site_body(problems=[{"code": "crashing", "message": "It keeps crashing."}])})
            ]
        }
    )

    result = CliRunner(mix_stderr=False).invoke(site, ["status", "--json"], obj=_ctx(api))

    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert data["problems"][0]["code"] == "crashing"
    assert data["waiting_for_a_person"] == []


@pytest.fixture
def quick_logs(monkeypatch):
    monkeypatch.setattr(site_module, "LOG_FIRST_SECONDS", 1.0)
    monkeypatch.setattr(site_module, "LOG_IDLE_SECONDS", 0.1)
    monkeypatch.setattr(site_module, "LOG_READ_SECONDS", 0.5)


def quiet_after(*lines):
    def iterate():
        yield from lines
        threading.Event().wait(5)

    return iterate


def test_logs_stops_when_quiet_unless_following(folder, quick_logs):
    linked(folder)
    api = FakeApi(logs={f"/v1/sites/{SITE_ID}/logs": quiet_after("listening on 8080")})

    start = time.monotonic()
    result = run(api, ["logs"])

    assert result.exit_code == 0, result.output
    assert "listening on 8080" in result.output
    assert time.monotonic() - start < 1

    api.logs[f"/v1/sites/{SITE_ID}/logs"] = ["listening on 8080"]
    follow = run(api, ["logs", "--follow"])
    assert follow.exit_code == 0
    assert "listening on 8080" in follow.output


@pytest.fixture
def quiet_server():
    """An API whose log has one line, and then stays open without another one."""
    ended = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            self.send_response(200)
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            line = b"listening on 8080\n"
            self.wfile.write(b"%x\r\n%s\r\n" % (len(line), line))
            self.wfile.flush()
            ended.wait(10)
            self.close_connection = True

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    ended.set()
    server.shutdown()
    server.server_close()


def test_logs_of_a_quiet_site_end_although_the_connection_stays_open(folder, quick_logs, quiet_server):
    linked(folder)
    api = ApiClient(Settings(project_id="proj-1", api_host=quiet_server, api_key="token"))

    start = time.monotonic()
    result = run(api, ["logs"])

    assert result.exit_code == 0, result.output
    assert result.output == "listening on 8080\n"
    assert time.monotonic() - start < 5


def test_logs_of_a_site_that_never_pauses_end(folder, quick_logs):
    linked(folder)

    def busy():
        while True:
            time.sleep(0.01)
            yield "GET /healthz 200"

    api = FakeApi(logs={f"/v1/sites/{SITE_ID}/logs": busy})

    start = time.monotonic()
    result = run(api, ["logs"])

    assert result.exit_code == 0, result.output
    assert "GET /healthz 200" in result.output
    assert time.monotonic() - start < 2


def test_logs_wait_longer_for_the_first_line_than_between_lines(folder, quick_logs):
    linked(folder)
    api = FakeApi(logs={f"/v1/sites/{SITE_ID}/logs": (0.3, quiet_after("built"))})

    result = run(api, ["logs"])

    assert result.exit_code == 0, result.output
    assert "built" in result.output


def test_logs_of_a_version(folder):
    linked(folder)
    api = FakeApi(
        {("GET", f"/v1/sites/{SITE_ID}/versions"): [response(200, {"data": [{"id": "v-2", "version": 2}]})]},
        logs={"/v1/site-versions/v-2/logs": ["built"]},
    )

    result = run(api, ["logs", "--version", "2"])

    assert result.exit_code == 0, result.output
    assert "built" in result.output


@pytest.mark.parametrize(
    ("api_host", "expected"),
    [
        ("https://api.getdynamiq.ai", "https://app.getdynamiq.ai/sites/x"),
        ("https://api.dynamiq.example.com/", "https://app.dynamiq.example.com/sites/x"),
        ("http://localhost:8080", None),
    ],
)
def test_dashboard_url(api_host, expected):
    assert site_module._dashboard_url(Settings(api_host=api_host), "/sites/x") == expected


def test_logs_are_utf8(folder):
    linked(folder)
    api = FakeApi(logs={f"/v1/sites/{SITE_ID}/logs": ["déjà vu"]})

    result = run(api, ["logs"])

    assert result.exit_code == 0
    assert "déjà vu" in result.output


def test_an_empty_log_is_not_an_error(folder, quick_logs):
    linked(folder)
    api = FakeApi(logs={f"/v1/sites/{SITE_ID}/logs": (5, [])})

    result = run(api, ["logs"])

    assert result.exit_code == 0, result.output


def test_list_reads_every_page(folder):
    first = [site_body(id=f"s-{i}") for i in range(site_module.PAGE_SIZE)]
    api = FakeApi(
        {
            ("GET", "/v1/sites"): [
                response(200, {"data": first}),
                response(200, {"data": [site_body(id="s-last")]}),
            ]
        }
    )

    result = run(api, ["list", "--json"])

    assert result.exit_code == 0, result.output
    assert len(json.loads(result.output)) == site_module.PAGE_SIZE + 1
    assert [kwargs["params"]["page"] for _, _, kwargs in api.calls] == [1, 2]


def schedule_body(**overrides):
    body = {
        "id": "s-1",
        "name": "report",
        "cron": "0 8 * * *",
        "timezone": "Europe/Kyiv",
        "next_run_at": "2026-12-29T06:00:00Z",
        "paused_at": None,
    }
    return {**body, **overrides}


def run_body(status, run_id="r-1", **overrides):
    body = {
        "id": run_id,
        "status": status,
        "scheduled_for": None,
        "created_at": "2026-12-28T09:00:00Z",
        "error": None,
    }
    return {**body, **overrides}


def schedules_api(schedules, runs=None):
    return FakeApi(
        {
            ("GET", f"/v1/sites/{SITE_ID}/schedules"): [response(200, {"data": schedules})],
            ("GET", "/v1/site-schedules/s-1/runs"): [response(200, {"data": r}) for r in runs or []],
            ("POST", "/v1/site-schedules/s-1/run"): [response(200, {"data": run_body("pending")})],
        }
    )


def test_schedules_say_when_they_run_next_and_how_they_went(folder):
    linked(folder)
    failed = run_body("failed", scheduled_for="2026-12-28T06:00:00Z", error="The site answered with the status 500.")
    api = schedules_api(
        [
            schedule_body(last_run=failed),
            schedule_body(id="s-2", name="off", next_run_at=None, paused_at="2026-12-28T06:00:00Z"),
            schedule_body(id="s-3", name="offline", next_run_at=None),
        ]
    )

    result = run(api, ["schedules"])

    assert result.exit_code == 0, result.output
    assert "report  0 8 * * * (Europe/Kyiv)  next at 2026-12-29T06:00:00Z" in result.output
    assert "last: 2026-12-28T06:00:00Z  failed  The site answered with the status 500." in result.output
    assert "off  0 8 * * * (Europe/Kyiv)  turned off" in result.output
    assert "offline  0 8 * * * (Europe/Kyiv)  not running, as the site is offline" in result.output


def test_schedules_lists_the_runs_of_one(folder):
    linked(folder)
    api = schedules_api([schedule_body()], [[run_body("succeeded")]])

    result = run(api, ["schedules", "report"])

    assert result.exit_code == 0, result.output
    assert result.output == "2026-12-28T09:00:00Z  succeeded\n"


def test_run_schedule_waits_for_its_own_run(folder):
    linked(folder)
    newer = run_body("skipped", run_id="r-2")
    api = schedules_api([schedule_body()], [[run_body("running")], [newer, run_body("succeeded")]])

    result = run(api, ["run-schedule", "report"])

    assert result.exit_code == 0, result.output
    assert "The run succeeded." in result.output
    assert api.paths("POST") == ["/v1/site-schedules/s-1/run"]


@pytest.mark.parametrize(
    ("status", "message"),
    [
        ("failed", "The run failed: why"),
        ("skipped", "The run was skipped: why"),
        ("unknown", "The run was lost, and may have done its work: why"),
    ],
)
def test_run_schedule_fails_unless_the_run_succeeds(folder, status, message):
    linked(folder)
    api = schedules_api([schedule_body()], [[run_body(status, error="why")]])

    result = run(api, ["run-schedule", "report"])

    assert result.exit_code == 1
    assert message in result.output


def test_run_schedule_names_the_schedules_there_are(folder):
    linked(folder)

    result = run(schedules_api([schedule_body()]), ["run-schedule", "daily"])

    assert result.exit_code == 1
    assert 'no schedule named "daily". It has: report.' in result.output


@pytest.mark.parametrize(("error", "exit_code"), [(None, 0), ("The site answered with the status 500.", 1)])
def test_run_schedule_on_the_local_site_needs_no_site(folder, monkeypatch, error, exit_code):
    (folder / MANIFEST_FILE).write_text("version: 1\n")
    monkeypatch.setattr(site_module.local, "run_schedule", lambda root, name: error)
    api = FakeApi()

    result = run(api, ["run-schedule", "report", "--local", "--json"])

    assert result.exit_code == exit_code
    assert json.JSONDecoder().raw_decode(result.output)[0]["error"] == error
    assert api.calls == []


def test_publish_names_the_schedules(folder):
    linked(folder, version_id="v-2")
    api = publish_api([response(200, {"data": {"id": "d-1", "status": "pending"}})])
    version = api.answers[("GET", "/v1/site-versions/v-2")][0].json()["data"]
    version["schedules"] = [{"name": "report", "cron": "0 8 * * *", "timezone": "UTC"}]

    result = run(api, ["publish"])

    assert result.exit_code == 0, result.output
    assert "Schedule report: 0 8 * * * (UTC)" in result.output
