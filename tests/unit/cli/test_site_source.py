import subprocess
import tarfile
from types import SimpleNamespace

import pytest

from dynamiq.cli.sites import source
from dynamiq.cli.sites.link import find_root, read_site_id, resolve_site_id, write_link
from dynamiq.cli.sites.source import SourceError, file_digest, is_skipped, list_files, pack


@pytest.mark.parametrize(
    ("name", "skipped"),
    [
        (".env", True),
        (".env.local", True),
        ("server/.env.production", True),
        (".env.example", False),
        (".env.template", False),
        ("node_modules/react/index.js", True),
        ("web/node_modules/x.js", True),
        (".git/config", True),
        (".dynamiq/site.json", True),
        ("src/environment.ts", False),
    ],
)
def test_is_skipped(name, skipped):
    assert is_skipped(name) is skipped


def test_list_files_follows_gitignore(tmp_path):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / ".gitignore").write_text("dist/\n")
    (tmp_path / "dist").mkdir()
    (tmp_path / "dist" / "bundle.js").write_text("x")
    (tmp_path / "index.ts").write_text("x")
    (tmp_path / ".env").write_text("x")

    assert list_files(tmp_path) == [".gitignore", "index.ts"]


def test_list_files_takes_the_names_from_the_disk(tmp_path):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / "App.tsx").write_text("x")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    (tmp_path / "App.tsx").rename(tmp_path / "app.tsx")

    assert list_files(tmp_path) == ["app.tsx"]


def test_list_files_leaves_accents_as_the_disk_has_them(tmp_path):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    decomposed = "cafe\u0301.ts"
    (tmp_path / decomposed).write_text("x")

    # Git on macOS answers with the composed name, which the folder's version doesn't have.
    assert list_files(tmp_path) == [decomposed]


def test_list_files_without_git(tmp_path, monkeypatch):
    monkeypatch.setattr(source, "_in_git_repository", lambda root: False)
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "a.js").write_text("x")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.ts").write_text("x")

    assert list_files(tmp_path) == ["src/a.ts"]


def test_pack_is_the_same_for_the_same_code(tmp_path):
    (tmp_path / "a.ts").write_text("a")
    (tmp_path / "run.sh").write_text("#!/bin/sh\n")
    (tmp_path / "run.sh").chmod(0o755)
    (tmp_path / "link.ts").symlink_to(tmp_path / "a.ts")

    first, second = pack(tmp_path), pack(tmp_path)
    try:
        assert first.path.read_bytes() == second.path.read_bytes()
        assert first.links == ["link.ts"]
        with tarfile.open(first.path) as archive:
            modes = {m.name: m.mode for m in archive.getmembers()}
        assert modes == {"a.ts": 0o644, "run.sh": 0o755}
        assert first.files == {name: file_digest(tmp_path / name) for name in modes}
        assert first.files["run.sh"].endswith("+x")
    finally:
        first.path.unlink()
        second.path.unlink()


def test_pack_refuses_an_empty_folder(tmp_path):
    with pytest.raises(SourceError):
        pack(tmp_path)


def test_link_round_trip(tmp_path):
    (tmp_path / "dynamiq.site.yaml").write_text("name: x\n")
    (tmp_path / "sub").mkdir()
    root = find_root(tmp_path / "sub")
    assert root == tmp_path
    assert read_site_id(root) is None
    write_link(root, "site-9")
    assert resolve_site_id(None, find_root(tmp_path / "sub")) == "site-9"
    assert resolve_site_id("other", root) == "other"


def test_pack_leaves_out_paths_under_a_linked_folder(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("x")
    code = tmp_path / "code"
    code.mkdir()
    (code / "a.ts").write_text("a")
    subprocess.run(["git", "init", "-q"], cwd=code, check=True)
    (code / "lib").mkdir()
    (code / "lib" / "secret.txt").write_text("x")
    subprocess.run(["git", "add", "."], cwd=code, check=True)
    (code / "lib" / "secret.txt").unlink()
    (code / "lib").rmdir()
    (code / "lib").symlink_to(outside)

    packed = pack(code)
    try:
        assert list(packed.files) == ["a.ts"]
        assert packed.links == ["lib", "lib/secret.txt"]
    finally:
        packed.path.unlink()


def test_a_git_failure_stops_the_push(tmp_path):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / "a.ts").write_text("a")
    (tmp_path / ".git" / "index").write_text("not an index")

    with pytest.raises(SourceError, match="git could not list"):
        list_files(tmp_path)


def test_a_repository_without_git_stops_the_push(tmp_path, monkeypatch):
    (tmp_path / ".git").mkdir()
    (tmp_path / "a.ts").write_text("a")
    monkeypatch.setattr(source.shutil, "which", lambda name: None)

    with pytest.raises(SourceError, match="git is not installed"):
        list_files(tmp_path)


def test_pack_stops_when_a_file_shrinks(tmp_path, monkeypatch):
    (tmp_path / "a.ts").write_text("abc")
    real_fstat = source.os.fstat
    monkeypatch.setattr(source.os, "fstat", lambda fd: SimpleNamespace(st_size=real_fstat(fd).st_size + 10))

    with pytest.raises(SourceError, match="Could not read a.ts"):
        pack(tmp_path)
