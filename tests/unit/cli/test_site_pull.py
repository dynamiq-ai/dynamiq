import io
import os
import tarfile

import pytest

from dynamiq.cli.sites import pull, source
from dynamiq.cli.sites.pull import PullError, digests, undone, unpack
from dynamiq.cli.sites.state import Held


def write(folder, files):
    folder.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    return folder


def read(folder):
    return {p.relative_to(folder).as_posix(): p.read_text() for p in folder.rglob("*") if p.is_file()}


class Merge:
    """A folder made from the version `base`, into which the version `target` comes."""

    def __init__(self, tmp_path, here, base, target, replaced=None, brought=None):
        self.root = write(tmp_path / "here", here)
        self.held = None
        if base is not None:
            self.held = Held("v-1", 1, digests(write(tmp_path / "base", base)), replaced or {}, brought or {})
        self.target = write(tmp_path / "target", target)
        self.plan()

    def plan(self):
        self.result = pull.plan(self.root, self.held, digests(self.target))

    def finish(self):
        """Has the folder hold the version that came, as the end of a pull does."""
        self.held = Held("v-2", 2, self.result.version, self.result.replaced())

    def undone(self):
        return undone(digests(self.root), self.held, self.root)

    def take_version(self):
        return pull.take_version(self.result)

    def apply(self):
        pull.check_folders(self.result, self.root)
        pull.apply(self.result, self.root, self.target)
        return read(self.root)


@pytest.mark.parametrize(
    "here, base, target, want, conflicts",
    [
        pytest.param("old", "old", "new", "new", False, id="changed there"),
        pytest.param("old", "old", None, None, False, id="deleted there"),
        pytest.param(None, None, "new", "new", False, id="added there"),
        pytest.param("mine", "old", "old", "mine", False, id="changed here"),
        pytest.param(None, "old", "old", None, False, id="deleted here"),
        pytest.param("new", "old", "new", "new", False, id="the same change on both sides"),
        pytest.param("mine", "old", "new", "new", True, id="changed on both sides"),
        pytest.param(None, "old", "new", "new", True, id="deleted here and changed there"),
        pytest.param("mine", "old", None, None, True, id="changed here and deleted there"),
        pytest.param("mine", None, "new", "new", True, id="added on both sides"),
    ],
)
def test_plan_and_apply(tmp_path, here, base, target, want, conflicts):
    def side(content):
        return {"same.ts": "same", **({"web/a.ts": content} if content else {})}

    merge = Merge(tmp_path, side(here), side(base), side(target))
    assert merge.result.conflicts == (["web/a.ts"] if conflicts else [])

    # A conflict that the person settles for the version ends like a change that only it made.
    assert merge.take_version() == (["web/a.ts"] if conflicts and here else [])
    assert merge.apply() == side(want)
    if want is None:
        assert not (merge.root / "web").exists()


def test_plan_without_a_base_keeps_the_files_that_only_the_folder_has(tmp_path):
    merge = Merge(
        tmp_path,
        here={"a.ts": "mine", "b.ts": "same", "notes.md": "mine"},
        base=None,
        target={"a.ts": "new", "b.ts": "same", "c.ts": "new"},
    )

    assert merge.result.conflicts == ["a.ts"]
    assert merge.result.write == ["c.ts"]
    assert merge.result.delete == []


@pytest.fixture
def ignores_case(tmp_path):
    (tmp_path / "Case").touch()
    if not (tmp_path / "case").exists():
        pytest.skip("The disk keeps names that differ only in case apart.")


def test_a_file_that_got_another_case_stays(tmp_path):
    merge = Merge(tmp_path, here={"App.tsx": "same"}, base={"App.tsx": "same"}, target={"app.tsx": "same"})

    assert merge.apply() == {"app.tsx": "same"}
    merge.finish()
    assert merge.undone() == []


def test_a_file_with_other_capitals_is_not_overwritten(tmp_path, ignores_case):
    merge = Merge(tmp_path, here={"App.tsx": "mine"}, base={}, target={"app.tsx": "new"})
    assert (merge.result.conflicts, merge.result.write) == (["app.tsx"], [])

    assert merge.take_version() == ["App.tsx"]
    assert merge.apply() == {"app.tsx": "new"}


def test_an_edited_file_that_got_another_case_there_can_be_taken(tmp_path):
    merge = Merge(tmp_path, here={"app.tsx": "mine"}, base={"app.tsx": "old"}, target={"App.tsx": "old"})
    assert "app.tsx" in merge.result.conflicts

    assert merge.take_version() == ["app.tsx"]
    assert merge.apply() == {"App.tsx": "old"}


def test_a_folder_that_got_another_case_keeps_the_other_files_in_it(tmp_path, ignores_case):
    merge = Merge(
        tmp_path,
        here={"web/ui/a.ts": "same", "web/ui/.DS_Store": "mine"},
        base={"web/ui/a.ts": "same"},
        target={"Web/UI/a.ts": "same"},
    )

    assert merge.apply() == {"Web/UI/a.ts": "same", "Web/UI/.DS_Store": "mine"}


def test_a_folder_that_got_another_case_here_is_not_renamed_back(tmp_path, ignores_case):
    merge = Merge(
        tmp_path,
        here={"Web/ui/a.ts": "same"},
        base={"web/ui/a.ts": "same"},
        target={"web/ui/a.ts": "same", "web/ui/b.ts": "new", "c.ts": "new"},
    )
    assert (merge.result.conflicts, merge.result.write) == (["web/ui/b.ts"], ["c.ts"])

    merge.take_version()
    assert merge.apply() == {"web/ui/a.ts": "same", "web/ui/b.ts": "new", "c.ts": "new"}


def test_a_file_that_got_another_case_here_is_left_out_unless_it_is_pushed_under_that_name(tmp_path, ignores_case):
    root = write(tmp_path / "here", {"web/App.ts": "same"})
    held = {"web/app.ts": "digest", "deleted.ts": "digest"}

    assert pull.left_out({}, held, root) == ["web/app.ts"]
    assert pull.left_out({"web/App.ts": "digest"}, held, root) == []


@pytest.mark.parametrize("base", [{}, {"WEB/old.ts": "same"}], ids=["made here", "renamed on both sides"])
def test_a_folder_that_was_named_here_is_not_renamed(tmp_path, ignores_case, base):
    old = {name.replace("WEB", "Web"): content for name, content in base.items()}
    new = {name.replace("WEB", "web"): content for name, content in base.items()}
    merge = Merge(tmp_path, here={"Web/mine.ts": "mine", **old}, base=base, target={"web/peer.ts": "new", **new})

    assert "web/peer.ts" in merge.result.conflicts
    assert merge.result.renamed == {"web": "Web"}

    merge.take_version()
    assert merge.apply() == {"web/mine.ts": "mine", "web/peer.ts": "new", **new}


@pytest.mark.parametrize(
    "here, target",
    [
        pytest.param({"web": "same"}, {"Web/a.ts": "new"}, id="a file becomes a folder"),
        pytest.param({"Web/a.ts": "same"}, {"web": "new"}, id="a folder becomes a file"),
    ],
)
def test_a_file_and_a_folder_can_differ_in_case(tmp_path, here, target):
    merge = Merge(tmp_path, here=here, base=here, target=target)

    assert merge.apply() == target


def test_a_file_can_become_a_folder_and_a_folder_a_file(tmp_path):
    as_file, as_folder = {"app": "file"}, {"app/index.ts": "folder", "app/ui/a.ts": "folder"}
    merge = Merge(tmp_path, here=as_file, base=as_file, target=as_folder)
    assert merge.apply() == as_folder

    # What the file had before doesn't stand in the way of the next pull.
    merge.finish()
    merge.target = write(tmp_path / "next", {**as_folder, "app/index.ts": "next"})
    merge.plan()
    assert merge.apply() == {**as_folder, "app/index.ts": "next"}

    merge.finish()
    merge.target = write(tmp_path / "last", as_file)
    (merge.root / "app" / "empty").mkdir()
    merge.plan()
    assert merge.apply() == as_file


@pytest.mark.parametrize(
    "here, target, message",
    [
        pytest.param({"web": "mine"}, {"web/a.ts": "new"}, "web is a folder there, and a file here", id="a file"),
        pytest.param({"web/a.ts": "mine"}, {"web": "new"}, "a folder with web/a.ts here", id="a folder"),
    ],
)
def test_nothing_changes_while_something_of_the_folder_is_in_the_way(tmp_path, here, target, message):
    merge = Merge(tmp_path, here={**here, "old.ts": "old"}, base={"old.ts": "old"}, target=target)

    with pytest.raises(PullError, match=message):
        merge.apply()

    assert read(merge.root) == {**here, "old.ts": "old"}


def test_apply_leaves_a_file_that_was_saved_after_the_plan(tmp_path):
    merge = Merge(tmp_path, here={"a.ts": "old"}, base={"a.ts": "old"}, target={"a.ts": "new"})
    write(merge.root, {"a.ts": "saved"})

    with pytest.raises(PullError, match="a.ts changed while the pull went on"):
        merge.apply()

    assert read(merge.root) == {"a.ts": "saved"}


@pytest.mark.parametrize("in_place", [True, False], ids=["written over", "put in its place"])
def test_apply_leaves_a_file_that_is_saved_while_it_is_checked(tmp_path, monkeypatch, in_place):
    merge = Merge(tmp_path, here={"a.ts": "old"}, base={"a.ts": "old"}, target={"a.ts": "new"})
    digest = source.file_digest

    def saved_meanwhile(path, held=None):
        found = digest(path, held)
        if in_place:
            path.write_text("own")
        else:
            (tmp_path / "saved").write_text("own")
            os.replace(tmp_path / "saved", path)
        return found

    monkeypatch.setattr(pull, "file_digest", saved_meanwhile)

    with pytest.raises(PullError, match="a.ts changed while the pull went on"):
        merge.apply()

    assert read(merge.root) == {"a.ts": "own"}


def test_a_file_that_only_became_executable_is_taken(tmp_path):
    merge = Merge(tmp_path, here={"run.sh": "same"}, base={"run.sh": "same"}, target={"run.sh": "same"})
    (merge.target / "run.sh").chmod(0o755)
    merge.plan()

    merge.apply()

    assert os.access(merge.root / "run.sh", os.X_OK)


def test_windows_keeps_what_the_version_says_about_executables(tmp_path, monkeypatch):
    monkeypatch.setattr(source, "WINDOWS", True)
    # Python calls every file executable there.
    monkeypatch.setattr(source.os, "access", lambda path, mode: True)
    script = tarfile.TarInfo("run.sh")
    script.mode = 0o755
    target = write(tmp_path / "target", {})
    files = unpack(pack(tmp_path, script, tarfile.TarInfo("a.ts")), target)
    root = write(tmp_path / "here", {})
    pull.apply(pull.plan(root, None, files), root, target)
    write(root, {"run.sh": "mine"})

    result = pull.plan(root, Held("v-1", 1, files), files)
    packed = source.pack(root, files)
    packed.path.unlink()

    assert result.kept == ["run.sh"]
    assert {name: digest.endswith("+x") for name, digest in packed.files.items()} == {"a.ts": False, "run.sh": True}


def test_windows_notices_an_undone_file_that_also_became_executable(tmp_path, monkeypatch):
    monkeypatch.setattr(source, "WINDOWS", True)
    merge = Merge(tmp_path, here={"run.sh": "old"}, base={"run.sh": "old"}, target={"run.sh": "new"})
    version = {name: f"{digest}+x" for name, digest in digests(merge.target).items()}
    result = pull.plan(merge.root, merge.held, version)
    replaced = result.replaced()
    pull.apply(result, merge.root, merge.target)
    write(merge.root, {"run.sh": "old"})

    packed = source.pack(merge.root, version)
    packed.path.unlink()

    held = Held("v-2", 2, version, replaced)
    assert undone(packed.files, held, merge.root) == ["run.sh"]
    assert pull.plan(merge.root, held, version).undone == ["run.sh"]


def test_windows_does_not_miss_that_a_file_could_not_be_run(tmp_path, monkeypatch):
    monkeypatch.setattr(source, "WINDOWS", True)
    merge = Merge(tmp_path, here={"run.sh": "same"}, base={"run.sh": "same"}, target={"run.sh": "same"})
    version = {name: f"{digest}+x" for name, digest in digests(merge.target).items()}

    assert pull.plan(merge.root, merge.held, version).replaced() == {}


@pytest.mark.parametrize("target", ["old", "mine"], ids=["edited here", "edited on both sides"])
def test_windows_does_not_take_an_executable_file_for_a_conflict(tmp_path, monkeypatch, target):
    monkeypatch.setattr(source, "WINDOWS", True)
    merge = Merge(tmp_path, here={"run.sh": "mine"}, base={"run.sh": "old"}, target={"run.sh": target})
    version = {name: f"{digest}+x" for name, digest in digests(merge.target).items()}

    result = pull.plan(merge.root, merge.held, version)

    assert (result.conflicts, result.write, result.kept) == ([], [], ["run.sh"] if target == "old" else [])


def test_a_file_as_it_was_before_an_earlier_pull_is_named_and_kept(tmp_path):
    first, second = {"a.ts": "first", "b.ts": "same"}, {"a.ts": "second", "b.ts": "same"}
    merge = Merge(tmp_path, here=first, base=first, target=second)
    merge.apply()
    replaced = merge.result.replaced()
    merge.finish()
    assert merge.undone() == []

    here = {"a.ts": "first", "b.ts": "mine"}
    merge = Merge(tmp_path, here=here, base=second, target=second, replaced=replaced)

    assert merge.undone() == ["a.ts"]
    assert (merge.result.undone, merge.result.kept) == (["a.ts"], ["a.ts", "b.ts"])
    assert merge.apply() == here

    # Only a yes takes it, and leaves the files that the folder changed otherwise.
    assert merge.take_version() == ["a.ts"]
    assert merge.apply() == {"a.ts": "second", "b.ts": "mine"}


@pytest.mark.parametrize("version", [{"app.ts": "peer"}, {}], ids=["changed there", "deleted there"])
def test_a_file_that_came_back_with_its_earlier_capitals_is_undone(tmp_path, ignores_case, version):
    first = Merge(tmp_path / "first", here={"app.ts": "old"}, base={"app.ts": "old"}, target=version)
    replaced = first.result.replaced()
    merge = Merge(tmp_path, here={"App.ts": "old"}, base=version, target=version, replaced=replaced)

    assert merge.undone() == ["app.ts"]
    assert merge.result.undone == ["app.ts"]
    assert merge.take_version() == ["App.ts"]
    assert merge.apply() == version


@pytest.mark.parametrize("name", ["App.ts", "app.ts"])
def test_the_file_of_the_version_comes_where_one_with_other_capitals_goes(tmp_path, ignores_case, name):
    version, other = {name: "peer"}, {"App.ts": "app.ts", "app.ts": "App.ts"}[name]
    replaced = {other: list(digests(write(tmp_path / "old", {"a": "old"})).values())}
    merge = Merge(tmp_path, here={"App.ts": "old"}, base=version, target=version, replaced=replaced)

    assert merge.take_version() == ["App.ts"]
    assert merge.apply() == version


@pytest.mark.parametrize("name", ["app.ts", "APP.ts"])
def test_a_file_of_the_version_that_got_other_capitals_is_not_undone(tmp_path, ignores_case, name):
    replaced = {"app.ts": list(digests(write(tmp_path / "same", {"a": "same"})).values())}
    version = {name.replace("a", "A"): "same"}
    merge = Merge(tmp_path, here={"App.ts": "same"}, base=version, target=version, replaced=replaced)

    assert merge.undone() == []
    assert merge.result.undone == []


def test_plan_does_not_write_through_a_link(tmp_path):
    outside = write(tmp_path / "outside", {"a.ts": "outside"})
    root = write(tmp_path / "here", {})
    (root / "web").symlink_to(outside)

    with pytest.raises(PullError, match="symbolic link"):
        Merge(tmp_path, here={}, base=None, target={"web/a.ts": "new"})


def pack(tmp_path, *members):
    path = tmp_path / "code.tar.gz"
    with tarfile.open(path, mode="w:gz") as tar:
        for member in members:
            member.size = 1
            tar.addfile(member, io.BytesIO(b"x"))
    return path


@pytest.mark.parametrize(
    "name", ["../a.ts", "/tmp/a.ts", "web\\a.ts", ".git/hooks/pre-commit", ".GIT/config", ".dynamiq/site.json"]
)
def test_unpack_refuses_paths_that_reach_further_than_the_code(tmp_path, name):
    target = write(tmp_path / "target", {})

    with pytest.raises(PullError, match="not written"):
        unpack(pack(tmp_path, tarfile.TarInfo(name)), target)

    assert read(target) == {}


def test_unpack_keeps_scripts_executable(tmp_path):
    script = tarfile.TarInfo("run.sh")
    script.mode = 0o755
    target = write(tmp_path / "target", {})
    unpack(pack(tmp_path, script, tarfile.TarInfo("a.ts")), target)

    merge = Merge(tmp_path, here={}, base=None, target={})
    merge.apply()

    assert (merge.root / "run.sh").stat().st_mode & 0o100
    assert not (merge.root / "a.ts").stat().st_mode & 0o100


def test_unpack_refuses_names_that_the_disk_takes_for_one(tmp_path, ignores_case):
    target = write(tmp_path / "target", {})

    with pytest.raises(PullError, match="capital letters"):
        unpack(pack(tmp_path, tarfile.TarInfo("App.tsx"), tarfile.TarInfo("app.tsx")), target)


def test_unpack_reports_a_damaged_archive(tmp_path):
    path = pack(tmp_path, tarfile.TarInfo("a.ts"))
    path.write_bytes(path.read_bytes()[:-20])

    with pytest.raises(PullError, match="damaged"):
        unpack(path, write(tmp_path / "target", {}))
