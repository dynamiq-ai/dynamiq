import io
import tarfile

import pytest

from dynamiq.cli.sites.pull import PullError, apply, plan, take_conflicts, unpack


def write(folder, files):
    folder.mkdir(exist_ok=True)
    for name, content in files.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    return folder


def read(folder):
    return {p.relative_to(folder).as_posix(): p.read_text() for p in folder.rglob("*") if p.is_file()}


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
    def side(name, content):
        return write(tmp_path / name, {"same.ts": "same", **({"web/a.ts": content} if content else {})})

    root, base, target = side("here", here), side("base", base), side("target", target)

    result = plan(root, base, target)
    assert result.conflicts == (["web/a.ts"] if conflicts else [])

    # A conflict that the person settles for the version ends like a change that only it made.
    take_conflicts(result, target)
    apply(result, root, target)
    assert read(root) == {"same.ts": "same", **({"web/a.ts": want} if want else {})}
    if want is None:
        assert not (root / "web").exists()


def test_plan_without_a_base_keeps_the_files_that_only_the_folder_has(tmp_path):
    root = write(tmp_path / "here", {"a.ts": "mine", "b.ts": "same", "notes.md": "mine"})
    target = write(tmp_path / "target", {"a.ts": "new", "b.ts": "same", "c.ts": "new"})

    result = plan(root, None, target)

    assert result.conflicts == ["a.ts"]
    assert result.write == ["c.ts"]
    assert result.delete == []


def test_a_file_that_got_another_case_stays(tmp_path):
    root = write(tmp_path / "here", {"App.tsx": "same"})
    base = write(tmp_path / "base", {"App.tsx": "same"})
    target = write(tmp_path / "target", {"app.tsx": "same"})

    apply(plan(root, base, target), root, target)

    assert read(root) == {"app.tsx": "same"}


def test_plan_does_not_write_through_a_link(tmp_path):
    outside = write(tmp_path / "outside", {"a.ts": "outside"})
    root = write(tmp_path / "here", {})
    (root / "web").symlink_to(outside)
    target = write(tmp_path / "target", {"web/a.ts": "new"})

    with pytest.raises(PullError, match="symbolic link"):
        plan(root, None, target)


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

    root = write(tmp_path / "here", {})
    apply(plan(root, None, target), root, target)

    assert (root / "run.sh").stat().st_mode & 0o100
    assert not (root / "a.ts").stat().st_mode & 0o100


def test_unpack_reports_a_damaged_archive(tmp_path):
    path = pack(tmp_path, tarfile.TarInfo("a.ts"))
    path.write_bytes(path.read_bytes()[:-20])

    with pytest.raises(PullError, match="damaged"):
        unpack(path, write(tmp_path / "target", {}))
