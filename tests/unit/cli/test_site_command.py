import dataclasses
import hashlib
import io
import itertools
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
from dynamiq.cli.sites.state import Held, State, locked, read_state, write_state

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


def holding(version_id, files=None):
    """The folder holds this version, whose files have these contents."""
    digests = {name: hashlib.sha256(content.encode()).hexdigest() for name, content in (files or {}).items()}
    return Held(version_id, int(version_id.removeprefix("v-")), digests)


def linked(folder, site_id=SITE_ID, version_id=None, files=None):
    (folder / MANIFEST_FILE).write_text("name: test\n")
    (folder / LINK_FILE).parent.mkdir(exist_ok=True)
    (folder / LINK_FILE).write_text(json.dumps({"site_id": site_id}))
    if version_id:
        write_state(folder, State(sites={site_id: holding(version_id, files)}))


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


def pull_api(newest):
    api = FakeApi({("GET", f"/v1/sites/{SITE_ID}/versions"): [response(200, {"data": [NEWER]})]})
    api.files = {
        "/v1/site-versions/v-5/download": archive(newest),
        "/v1/site-versions/v-3/download": archive(BASE),
    }
    return api


def test_pull_brings_the_newest_version_into_a_new_folder(folder):
    (folder / LINK_FILE).parent.mkdir()
    (folder / LINK_FILE).write_text(json.dumps({"site_id": SITE_ID}))

    result = run(pull_api({MANIFEST_FILE: "version: 1\n", "web/App.tsx": "new"}), ["pull"])

    assert result.exit_code == 0, result.output
    assert (folder / "web" / "App.tsx").read_text() == "new"
    assert versions(folder) == {SITE_ID: "v-5"}
    assert "This folder holds version 5, which Anna Smith pushed" in result.output


MANIFEST = {MANIFEST_FILE: "name: test\n"}
BASE = {**MANIFEST, "app.ts": "old", "gone.ts": "old"}
NEWEST = {**MANIFEST, "app.ts": "theirs", "added.ts": "theirs"}


def write(folder, files):
    for name, content in files.items():
        (folder / name).write_text(content)


def git(folder, *args):
    identity = ["-c", "user.name=Test", "-c", "user.email=test@example.com", "-c", "commit.gpgsign=false"]
    subprocess.run(["git", *identity, *args], cwd=folder, check=True, capture_output=True)


def uploaded_files(api):
    with tarfile.open(fileobj=io.BytesIO(api.calls_of("POST")[-1]["uploaded"]), mode="r:gz") as tar:
        return {m.name: tar.extractfile(m).read().decode() for m in tar.getmembers()}


def test_pull_keeps_what_only_this_folder_changed(folder):
    base = {**MANIFEST, "mine.ts": "old", "theirs.ts": "old"}
    linked(folder, version_id="v-3", files=base)
    write(folder, {"mine.ts": "mine", "theirs.ts": "old"})

    result = run(pull_api({**base, "theirs.ts": "theirs"}), ["pull", "--json"])

    assert result.exit_code == 0, result.output
    assert (folder / "mine.ts").read_text() == "mine"
    assert (folder / "theirs.ts").read_text() == "theirs"
    data = json.loads(result.output)
    assert (data["written"], data["deleted"], data["kept"]) == (["theirs.ts"], [], ["mine.ts"])


def test_pull_writes_nothing_when_a_file_changed_on_both_sides(folder):
    linked(folder, version_id="v-3", files=BASE)
    write(folder, {**BASE, "app.ts": "mine"})

    result = run(pull_api(NEWEST), ["pull"])

    assert result.exit_code == 1
    assert "  app.ts\n" in result.output
    assert "added.ts" not in result.output
    assert {name: (folder / name).read_text() for name in BASE} == {**BASE, "app.ts": "mine"}
    assert versions(folder) == {SITE_ID: "v-3"}

    result = run(pull_api(NEWEST), ["pull", "--force"])

    assert result.exit_code == 0, result.output
    assert {name: (folder / name).read_text() for name in NEWEST} == NEWEST
    assert versions(folder) == {SITE_ID: "v-5"}
    assert [p.read_text() for p in folder.glob(".dynamiq/local/before-version-5-*/app.ts")] == ["mine"]


def test_pull_names_every_file_that_changed_on_both_sides(folder):
    names = [f"{number:02}.ts" for number in range(60)]
    linked(folder, version_id="v-3")
    write(folder, dict.fromkeys(names, "mine"))

    result = run(pull_api({**MANIFEST, **dict.fromkeys(names, "theirs")}), ["pull"])

    assert result.exit_code == 1
    assert [name for name in names if f"  {name}\n" not in result.output] == []


def test_pull_changes_nothing_when_the_folder_holds_the_version(folder):
    linked(folder, version_id="v-5", files={**MANIFEST, "app.ts": "theirs"})
    write(folder, {"app.ts": "mine"})

    result = run(pull_api({**MANIFEST, "app.ts": "theirs"}), ["pull"])

    assert result.exit_code == 0, result.output
    assert (folder / "app.ts").read_text() == "mine"
    assert "Kept your changes to:\n  app.ts" in result.output


@pytest.mark.parametrize(
    "here, force",
    [
        pytest.param("old", False, id="unchanged here"),
        pytest.param("mine", True, id="changed here"),
        pytest.param("theirs", False, id="the same change here"),
    ],
)
def test_push_asks_when_a_checkout_took_out_what_a_pull_brought(folder, here, force):
    linked(folder, version_id="v-3", files=BASE)
    write(folder, BASE)
    git(folder, "init", "-q")
    git(folder, "add", ".")
    git(folder, "commit", "-qm", "Start")
    write(folder, {"app.ts": here})
    result = run(pull_api(NEWEST), ["pull", *(["--force"] if force else [])])
    assert result.exit_code == 0, result.output
    git(folder, "restore", ".")

    api = push_api()
    result = run(api, ["push"])

    assert result.exit_code == 1
    assert "Changed since version 5:\n  app.ts\n  gone.ts\n" in result.output
    assert "undoes what the pull brought:\n  app.ts\n  gone.ts\n" in result.output
    assert api.calls_of("POST") == []

    # A pull may not take the files back by itself: the person may have wanted the old ones.
    result = run(pull_api(NEWEST), ["pull"])
    assert result.exit_code == 0, result.output
    assert (folder / "app.ts").read_text() == "old"
    assert "dynamiq site pull --version 5 --force` takes the version's copies:\n  app.ts\n  gone.ts" in result.output

    result = run(pull_api(NEWEST), ["pull", "--force"])
    assert result.exit_code == 0, result.output
    api = push_api()
    assert run(api, ["push"]).exit_code == 0
    assert uploaded_files(api) == NEWEST


def test_push_asks_before_it_leaves_out_a_file_of_the_version_that_git_ignores(folder):
    linked(folder, version_id="v-3", files=BASE)
    write(folder, {**BASE, ".gitignore": "app.ts\n"})
    git(folder, "init", "-q")
    assert run(pull_api(NEWEST), ["pull"]).exit_code == 0

    api = push_api()
    result = run(api, ["push"])

    assert result.exit_code == 1
    assert "because git ignores them:\n  app.ts\n" in result.output
    assert "Keep a file that git ignores with `git add --force FILE`, or push all the same with" in result.output
    assert api.calls_of("POST") == []

    git(folder, "add", "--force", "app.ts")
    api = push_api()
    assert run(api, ["push"]).exit_code == 0
    assert uploaded_files(api)["app.ts"] == NEWEST["app.ts"]


def test_push_leaves_out_ignored_files_after_a_yes_and_asks_no_more(folder):
    linked(folder, version_id="v-3", files=BASE)
    write(folder, {**BASE, ".gitignore": "app.ts\n"})
    git(folder, "init", "-q")

    assert run(push_api(), ["push", "--allow-undo"]).exit_code == 0

    result = run(push_api(), ["push"])
    assert result.exit_code == 0, result.output


def pulled(folder):
    linked(folder, version_id="v-3", files=BASE)
    write(folder, BASE)
    result = run(pull_api(NEWEST), ["pull"])
    assert result.exit_code == 0, result.output


def test_push_undoes_what_a_pull_brought_after_a_yes_and_asks_no_more(folder):
    pulled(folder)
    write(folder, BASE)

    # A yes to one question is no yes to the other.
    api = push_api()
    assert run(api, ["push", "--force"]).exit_code == 1
    assert api.calls_of("POST") == []
    api = push_api(response(409, CONFLICT))
    assert run(api, ["push", "--allow-undo"]).exit_code == 1
    assert pushed_fields(api) == [{"base_version_id": "v-5"}]

    assert run(push_api(), ["push", "--allow-undo"]).exit_code == 0

    api = push_api()
    result = run(api, ["push"])
    assert result.exit_code == 0, result.output
    assert "Nothing changed since version 6." in result.output
    assert uploaded_files(api)["app.ts"] == "old"


def test_push_does_not_ask_about_own_changes_after_a_pull(folder):
    pulled(folder)
    write(folder, {"app.ts": "theirs\nmine\n"})
    (folder / "added.ts").unlink()
    write(folder, {"other.ts": "mine"})

    api = push_api()
    result = run(api, ["push"])

    # The pull brought "added.ts", so leaving it out needs a yes, and the others don't.
    assert result.exit_code == 1
    assert "Changed since version 5:\n  added.ts (deleted)\n  app.ts\n  other.ts\n" in result.output
    assert "undoes what the pull brought:\n  added.ts (deleted)\nError" in result.output


CODE = "".join(f"line {number}\n" for number in range(20))
THEIRS = CODE.replace("line 7\n", "their line\ntheir other line\n")


def pulled_on_a_branch(folder, start, **files):
    """Pushes `files` from a new branch of a repository that starts with `start`, pulls what a colleague
    makes of "app.ts" there, commits that and goes back to the first branch."""
    linked(folder)
    write(folder, start)
    git(folder, "init", "-q", "-b", "main")
    git(folder, "add", ".")
    git(folder, "commit", "-qm", "Start")
    git(folder, "switch", "-qc", "feature")
    write(folder, {"app.ts": CODE, **files})
    assert run(push_api(), ["push"]).exit_code == 0
    api = pull_api({**MANIFEST, **files, "app.ts": THEIRS})
    assert run(api, ["pull"]).exit_code == 0
    git(folder, "add", ".")
    git(folder, "commit", "-qm", "Feature")
    git(folder, "switch", "-q", "main")
    return api


@pytest.mark.parametrize(
    "start, lost",
    [
        pytest.param({}, "app.ts (deleted)", id="the file is not there"),
        pytest.param({"app.ts": CODE.replace("line 15", "older line")}, "app.ts", id="the file is older"),
        pytest.param({"app.ts": "all other\n"}, "app.ts", id="the file is another one"),
    ],
)
def test_push_asks_when_another_branch_lacks_what_a_pull_brought(folder, start, lost):
    api = pulled_on_a_branch(folder, start)

    # Another pull in between brings nothing back by itself.
    result = run(api, ["pull"])
    assert result.exit_code == 0, result.output
    assert "What an earlier pull changed in these files is gone" in result.output

    result = run(push_api(), ["push"])
    assert result.exit_code == 1
    assert f"undoes what the pull brought:\n  {lost}\nError" in result.output

    assert run(api, ["pull", "--force"]).exit_code == 0
    api = push_api()
    assert run(api, ["push"]).exit_code == 0
    assert uploaded_files(api)["app.ts"] == THEIRS


def pulled_code(folder, theirs, own=CODE, version_id="v-3"):
    """Has a colleague make `theirs` of the folder's "app.ts", and pulls that."""
    linked(folder, version_id=version_id, files={**MANIFEST, "app.ts": CODE})
    write(folder, {"app.ts": own})
    result = run(pull_api({**MANIFEST, "app.ts": theirs}), ["pull", *([] if version_id else ["--force"])])
    assert result.exit_code == 0, result.output


def asked_about(folder, *args):
    """Pushes, and returns the files that it asks about because a pull changed them."""
    result = run(push_api(), ["push", *args])
    _, found, names = result.output.partition("undoes what the pull brought:\n")
    assert result.exit_code == (1 if found and not args else 0), result.output
    listed = itertools.takewhile(lambda line: line.startswith("  "), names.splitlines())
    return [line.strip() for line in listed]


def test_push_asks_when_a_file_that_a_pull_deleted_is_back_in_another_form(folder):
    pulled(folder)
    write(folder, {"gone.ts": "older"})

    assert asked_about(folder) == ["gone.ts"]


def test_push_asks_when_a_checkout_brings_back_what_the_first_pull_replaced(folder):
    pulled_code(folder, THEIRS, version_id=None)
    (folder / "app.ts").write_bytes(CODE.replace("\n", "\r\n").encode())

    assert asked_about(folder) == ["app.ts"]


def test_push_looks_for_the_changes_of_each_pull(folder):
    pulled_code(folder, THEIRS)
    both = THEIRS.replace("line 12\n", "their third\ntheir fourth\n")
    api = pull_api({**MANIFEST, "app.ts": both})
    api.files["/v1/site-versions/v-3/download"] = archive({**MANIFEST, "app.ts": THEIRS})
    held = read_state(folder).sites[SITE_ID]
    write_state(folder, State(sites={SITE_ID: dataclasses.replace(held, version_id="v-3")}))
    assert run(api, ["pull"]).exit_code == 0

    # One pull's change is there, and the other's isn't.
    write(folder, {"app.ts": both.replace("their line\ntheir other line\n", "line 7\n")})
    assert asked_about(folder) == ["app.ts"]
    write(folder, {"app.ts": both.replace("their third\ntheir fourth\n", "line 12\n")})
    assert asked_about(folder) == ["app.ts"]


def test_push_does_not_look_for_lines_that_a_later_version_dropped(folder):
    pulled_code(folder, THEIRS)
    later = CODE.replace("line 12\n", "their third\n")
    held = read_state(folder).sites[SITE_ID]
    write_state(folder, State(sites={SITE_ID: dataclasses.replace(held, version_id="v-3")}))
    assert run(pull_api({**MANIFEST, "app.ts": later}), ["pull"]).exit_code == 0

    write(folder, {"app.ts": later + "mine\n"})
    assert asked_about(folder) == []


def test_push_looks_only_for_what_the_last_push_still_had(folder):
    lines = ["one of theirs\n", "two of theirs\n", "three of theirs\n", "four of theirs\n"]
    pulled_code(folder, CODE + "".join(lines))

    write(folder, {"app.ts": CODE + lines[0]})
    assert asked_about(folder) == ["app.ts"]
    write(folder, {"app.ts": CODE + "".join(lines[:2])})
    assert asked_about(folder) == []
    write(folder, {"app.ts": CODE + lines[0]})
    assert asked_about(folder) == []
    write(folder, {"app.ts": CODE})
    assert asked_about(folder) == ["app.ts"]


def test_push_asks_no_more_about_a_file_that_it_left_out(folder):
    write(folder, {".gitignore": "app.ts\n"})
    git(folder, "init", "-q")
    pulled_code(folder, THEIRS)
    assert run(push_api(), ["push", "--allow-undo"]).exit_code == 0

    git(folder, "add", "--force", "app.ts")
    assert asked_about(folder) == []


def test_a_second_try_of_the_first_pull_knows_what_the_first_replaced(folder, monkeypatch):
    linked(folder)
    write(folder, {"app.ts": CODE, "other.ts": CODE})
    api = pull_api({**MANIFEST, "app.ts": THEIRS, "other.ts": THEIRS})
    with monkeypatch.context() as patched:
        stop_after(patched, "app.ts")
        assert run(api, ["pull", "--force"]).exit_code == 1
    assert run(api, ["pull", "--force"]).exit_code == 0

    (folder / "app.ts").write_bytes(CODE.replace("\n", "\r\n").encode())
    assert asked_about(folder) == ["app.ts"]


def test_push_asks_when_a_file_came_with_git_and_another_branch_lacks_it(folder):
    linked(folder, version_id="v-3", files={**MANIFEST, "app.ts": CODE})
    write(folder, {"app.ts": THEIRS})
    api = pull_api({**MANIFEST, "app.ts": THEIRS})
    api.files["/v1/site-versions/v-3/download"] = archive({**MANIFEST, "app.ts": CODE})
    assert run(api, ["pull"]).exit_code == 0

    write(folder, {"app.ts": CODE.replace("line 15", "older line")})

    assert asked_about(folder) == ["app.ts"]


FUNCTIONS = "function submit() {\n  save();\n}\nfunction close() {\n  check();\n  save();\n}\n"


@pytest.mark.parametrize("new", [{}, {"other.ts": "check();\n"}], ids=["alone", "and in a new file"])
def test_push_asks_about_a_line_that_the_file_has_elsewhere_too(folder, new):
    linked(folder, version_id="v-3", files={**MANIFEST, "app.ts": FUNCTIONS})
    write(folder, {"app.ts": FUNCTIONS})
    theirs = FUNCTIONS.replace("submit() {\n", "submit() {\n  check();\n")
    assert run(pull_api({**MANIFEST, "app.ts": theirs}), ["pull"]).exit_code == 0

    write(folder, {"app.ts": "// mine\n" + FUNCTIONS, **new})
    assert asked_about(folder) == ["app.ts"]


@pytest.mark.parametrize(
    "theirs, push",
    [
        pytest.param(THEIRS, {"main.ts": THEIRS}, id="renamed"),
        pytest.param(THEIRS, {"main.ts": THEIRS.replace("line 3\n", "mine\n")}, id="renamed and changed"),
        pytest.param("\n", {"main.ts": "\n"}, id="renamed without a line in it"),
        pytest.param(
            THEIRS, {"app.ts": CODE + "mine\n", "main.ts": "their line\ntheir other line\n"}, id="partly moved"
        ),
    ],
)
def test_push_looks_for_what_a_pull_brought_where_it_moved_to(folder, theirs, push):
    pulled_code(folder, theirs)
    (folder / "app.ts").unlink()
    write(folder, push)
    assert asked_about(folder) == []

    (folder / "main.ts").unlink()
    write(folder, {"app.ts": CODE.replace("line 15", "older line")})
    assert "main.ts (deleted)" in asked_about(folder)


def test_push_asks_when_git_gave_a_file_other_line_endings(folder):
    pulled_code(folder, THEIRS)

    # What `git restore` writes when core.autocrlf is on.
    (folder / "app.ts").write_bytes(CODE.replace("\n", "\r\n").encode())
    assert asked_about(folder) == ["app.ts"]

    (folder / "app.ts").write_bytes(THEIRS.replace("\n", "\r\n").encode())
    assert asked_about(folder) == []


def test_push_asks_after_the_first_pull_when_a_checkout_takes_files_out(folder):
    linked(folder)
    git(folder, "init", "-q")
    git(folder, "add", ".")
    git(folder, "commit", "-qm", "Start")
    # One file came with git before, and the pull only takes a line out of the other.
    write(folder, {"app.ts": THEIRS, "main.ts": CODE + "mine\n"})
    assert run(pull_api({**MANIFEST, "app.ts": THEIRS, "main.ts": CODE}), ["pull", "--force"]).exit_code == 0

    git(folder, "stash", "--include-untracked", "--", "app.ts", "main.ts")

    result = run(push_api(), ["push"])
    assert "undoes what the pull brought:\n  app.ts (deleted)\n  main.ts (deleted)\nError" in result.output


def changed(folder, content):
    write(folder, {"app.ts": content})


def moved(folder, content):
    (folder / "app.ts").unlink()
    write(folder, {"main.ts": content})


def split(folder, content):
    write(folder, {"app.ts": CODE.replace("line 7\n", ""), "part.ts": content})


@pytest.mark.parametrize(
    "change, content",
    [
        pytest.param(changed, THEIRS.replace("line 3\n", "mine\n"), id="changed elsewhere"),
        pytest.param(changed, THEIRS.replace("their line\n", "mine\n"), id="a part of it changed"),
        pytest.param(changed, "  " + THEIRS.replace("\n", "\n  "), id="formatted"),
        pytest.param(moved, THEIRS, id="moved"),
        pytest.param(moved, THEIRS.replace("line 3\n", "mine\n"), id="moved and changed"),
        pytest.param(split, "their line\ntheir other line\n", id="partly moved"),
    ],
)
@pytest.mark.parametrize("own", [CODE, THEIRS], ids=["pulled", "the same at the first pull"])
def test_push_does_not_ask_about_a_file_that_somebody_goes_on_with(folder, change, content, own):
    pulled_code(folder, THEIRS, own, version_id="v-3" if own == CODE else None)

    change(folder, content)

    assert asked_about(folder) == []


def test_push_asks_no_more_after_a_yes(folder):
    pulled_code(folder, THEIRS)
    write(folder, {"app.ts": THEIRS.replace("their line\ntheir other line\n", "mine\n")})
    assert asked_about(folder) == ["app.ts"]
    assert asked_about(folder, "--allow-undo") == ["app.ts"]

    write(folder, {"app.ts": CODE})
    assert asked_about(folder) == []


@pytest.mark.parametrize("path", ["app.ts", "other.ts"])
def test_push_asks_when_lines_that_a_pull_took_out_are_back(folder, path):
    pulled_code(folder, CODE.replace("line 7\nline 8\n", ""))

    write(folder, {path: CODE.replace("line 15", "older line")})

    assert asked_about(folder) == (["app.ts"] if path == "app.ts" else [])


def test_push_looks_for_a_file_that_a_pull_added_under_its_new_name(folder):
    linked(folder, version_id="v-3", files=MANIFEST)
    assert run(pull_api({**MANIFEST, "added.ts": THEIRS}), ["pull"]).exit_code == 0
    (folder / "added.ts").rename(folder / "main.ts")
    assert asked_about(folder) == []

    (folder / "main.ts").unlink()
    write(folder, {"own.ts": "mine\n"})
    assert asked_about(folder) == ["main.ts (deleted)"]


def test_push_looks_for_moved_code_only_in_what_it_uploads(folder, monkeypatch):
    pulled_code(folder, THEIRS)
    write(folder, {"app.ts": CODE + "mine\n"})

    def packing(root, held):
        source = pack(root, held)
        write(root, {"part.ts": "their line\ntheir other line\n"})
        return source

    monkeypatch.setattr(site_module, "pack", packing)
    assert asked_about(folder) == ["app.ts"]


def test_push_looks_for_the_lines_of_a_pull_in_a_renamed_file(folder):
    pulled_code(folder, THEIRS)
    (folder / "app.ts").rename(folder / "main.ts")
    assert asked_about(folder) == []

    write(folder, {"main.ts": CODE.replace("line 15", "older line")})
    assert asked_about(folder) == ["main.ts"]


@pytest.mark.parametrize("moved", [False, True], ids=["a copy", "next to a renamed file"])
def test_push_does_not_ask_about_an_own_file_that_is_gone_again(folder, moved):
    pulled_code(folder, THEIRS)
    write(folder, {"app.ts": THEIRS + "mine\n", "own.ts": "mine\n" if moved else THEIRS})
    if moved:
        (folder / "app.ts").rename(folder / "main.ts")
    assert asked_about(folder) == []

    (folder / "own.ts").unlink()
    assert asked_about(folder) == []


def test_push_uploads_nothing_when_files_change_while_they_are_packed(folder, monkeypatch):
    pulled_code(folder, THEIRS)
    write(folder, {"app.ts": CODE.replace("line 15", "older line")})

    def packing(root, held):
        source = pack(root, held)
        write(root, {"app.ts": THEIRS})
        return source

    monkeypatch.setattr(site_module, "pack", packing)
    api = push_api()

    result = run(api, ["push"])

    assert result.exit_code == 1
    assert "changed while they were packed. Push again:\n  app.ts\n" in result.output
    assert api.calls_of("POST") == []


@pytest.mark.parametrize("command", ["push", "pull"])
def test_a_push_and_a_pull_wait_for_each_other(folder, command):
    linked(folder, version_id="v-3")
    api = FakeApi()

    with locked(folder):
        result = run(api, [command])

    assert result.exit_code == 1
    assert "Try again once it ended." in result.output
    assert api.calls == []


def stop_after(monkeypatch, name):
    """Has the next pull fail when it would write another file after `name`."""
    replace = os.replace

    def failing(source, target):
        if Path(source).parent.name == "code" and not (Path(source).parent / name).exists():
            raise OSError("No space left on device")
        return replace(source, target)

    monkeypatch.setattr(pull_module.os, "replace", failing)


def two_versions(files_3, files_5):
    api = pull_api(files_5)
    api.files["/v1/site-versions/v-3/download"] = archive(files_3)
    api.answers[("GET", f"/v1/sites/{SITE_ID}/versions")] = [
        response(200, {"data": [NEWER, {**NEWER, "id": "v-3", "version": 3}]})
    ]
    return api


def test_a_pull_that_stopped_half_way_has_to_finish_first(folder, monkeypatch):
    old, new = ({**MANIFEST, "a.ts": content, "b.ts": content} for content in ("old", "new"))
    linked(folder, version_id="v-5", files=new)
    write(folder, new)
    api = two_versions(old, new)

    with monkeypatch.context() as patched:
        stop_after(patched, "a.ts")
        result = run(api, ["pull", "--version", "3"])
    assert result.exit_code == 1
    assert "No space left on device" in result.output
    assert [(folder / name).read_text() for name in ("a.ts", "b.ts")] == ["old", "new"]

    for command in (["push"], ["pull"]):
        result = run(api, command)
        assert result.exit_code == 1
        assert "`dynamiq site pull --version 3`" in result.output
        assert "delete .dynamiq/local/version.json" in result.output
    assert api.calls_of("POST") == []

    result = run(api, ["pull", "--version", "3"])
    assert result.exit_code == 0, result.output
    assert [(folder / name).read_text() for name in ("a.ts", "b.ts")] == ["old", "old"]
    assert versions(folder) == {SITE_ID: "v-3"}
    assert read_state(folder).pull is None

    # What the first try replaced counts too.
    write(folder, {"a.ts": "new"})
    assert "undoes what the pull brought:\n  a.ts\n" in run(push_api(), ["push"]).output


def test_a_yes_to_replace_own_files_does_not_count_for_the_next_try(folder, monkeypatch):
    base, newest = ({**MANIFEST, "a.ts": content, "b.ts": content} for content in ("old", "theirs"))
    linked(folder, version_id="v-3", files=base)
    write(folder, {"a.ts": "mine", "b.ts": "mine"})
    api = pull_api(newest)
    api.files["/v1/site-versions/v-3/download"] = archive(base)
    with monkeypatch.context() as patched:
        stop_after(patched, "a.ts")
        result = run(api, ["pull", "--force"])
    assert result.exit_code == 1
    assert "Your copies of the files that the version replaces are in" in result.output

    result = run(api, ["pull"])

    assert result.exit_code == 1
    assert "wrote nothing:\n  b.ts\n" in result.output
    assert (folder / "b.ts").read_text() == "mine"

    # The next push knows the files that the first try replaced.
    assert run(api, ["pull", "--force"]).exit_code == 0
    write(folder, {"a.ts": "mine"})
    assert "undoes what the pull brought:\n  a.ts\n" in run(push_api(), ["push"]).output


def test_pull_names_the_files_that_a_push_leaves_out(folder):
    linked(folder)
    git(folder, "init", "-q")
    (folder / ".git" / "info" / "exclude").write_text("*.generated.ts\n")
    newest = {**MANIFEST, "api.generated.ts": "new"}

    result = run(pull_api(newest), ["pull"])
    assert result.exit_code == 0, result.output
    assert "leaves out" in result.output
    assert "  api.generated.ts" in result.output

    api = push_api()
    assert run(api, ["push"]).exit_code == 1
    assert api.calls_of("POST") == []

    git(folder, "add", "--force", "api.generated.ts")
    assert "leaves out" not in run(pull_api(newest), ["pull"]).output
    assert run(api, ["push"]).exit_code == 0


def test_pull_leaves_the_versions_of_other_sites(folder):
    linked(folder)
    write_state(folder, State(sites={"other": holding("v-1", BASE), SITE_ID: holding("v-3", BASE)}))
    write(folder, BASE)

    result = run(pull_api(NEWEST), ["pull"])

    assert result.exit_code == 0, result.output
    assert versions(folder) == {"other": "v-1", SITE_ID: "v-5"}


def test_messages_name_the_site_and_the_version_to_use(folder):
    linked(folder, site_id="other")
    write_state(folder, State(sites={SITE_ID: holding("v-3", BASE)}))
    write(folder, {"app.ts": "mine"})

    result = run(push_api(response(409, CONFLICT)), ["push", "--site", SITE_ID])
    assert f"`dynamiq site pull --site {SITE_ID}`" in result.output
    assert f"`dynamiq site push --site {SITE_ID} --force`" in result.output

    result = run(pull_api(NEWEST), ["pull", "--site", SITE_ID])
    assert f"`dynamiq site pull --version 5 --site {SITE_ID} --force`" in result.output

    result = run(push_api(), ["push", "--site", SITE_ID])
    assert f"`dynamiq site publish --site {SITE_ID}`" in result.output


def test_messages_name_the_site_when_the_environment_names_another(folder, monkeypatch):
    linked(folder)
    monkeypatch.setenv("DYNAMIQ_SITE_ID", "other")

    result = run(push_api(response(409, CONFLICT)), ["push", "--site", SITE_ID])

    assert f"`dynamiq site push --site {SITE_ID} --force`" in result.output


def test_push_names_every_file_that_changed(folder):
    names = [f"{number:02}.ts" for number in range(60)]
    linked(folder, version_id="v-5", files=MANIFEST)
    write(folder, dict.fromkeys(names, "mine"))

    result = run(push_api(), ["push"])

    assert [name for name in names if f"  {name}\n" not in result.output] == []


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
