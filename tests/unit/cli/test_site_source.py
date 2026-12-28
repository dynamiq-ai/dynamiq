import subprocess
import tarfile

import pytest

from dynamiq.cli.sites import source
from dynamiq.cli.sites.link import find_root, read_site_id, resolve_site_id, write_link
from dynamiq.cli.sites.source import SourceError, is_skipped, list_files, pack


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


def test_list_files_without_git(tmp_path, monkeypatch):
    monkeypatch.setattr(source, "_git_files", lambda root: None)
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
