import json
import zipfile

from click.testing import CliRunner

from dynamiq.cli.commands.site import site
from dynamiq.cli.sites import scaffold
from dynamiq.cli.sites.source import list_files


def init(folder, *args):
    return CliRunner().invoke(site, ["init", str(folder), *args])


def test_init_copies_the_template(tmp_path):
    folder = tmp_path / "Team Board"

    result = init(folder)

    assert result.exit_code == 0, result.output
    names = (
        "dynamiq.site.yaml",
        "Dockerfile",
        "AGENTS.md",
        ".gitignore",
        "server/dynamiq/files.ts",
        "web/src/files.ts",
    )
    for name in names:
        assert (folder / name).is_file(), name
    assert not (folder / "gitignore").exists()
    assert json.loads((folder / "package.json").read_text())["name"] == "team-board"
    lock = json.loads((folder / "package-lock.json").read_text())
    assert lock["name"] == lock["packages"][""]["name"] == "team-board"


def test_init_refuses_a_folder_with_files(tmp_path):
    (tmp_path / "notes.txt").write_text("x")

    result = init(tmp_path)

    assert result.exit_code == 1
    assert "not empty" in result.output
    assert not (tmp_path / "Dockerfile").exists()


def test_init_takes_a_folder_with_only_git(tmp_path):
    (tmp_path / ".git").mkdir()

    assert init(tmp_path).exit_code == 0


def test_a_new_site_pushes_what_it_should(tmp_path):
    init(tmp_path)

    files = list_files(tmp_path)

    assert "dynamiq.site.yaml" in files
    assert "migrations/0001_create_items.sql" in files
    assert not [f for f in files if f.startswith(".env") or "node_modules" in f]


def test_init_json(tmp_path):
    result = CliRunner().invoke(site, ["init", str(tmp_path / "x"), "--json"])

    assert result.exit_code == 0, result.output
    assert "AGENTS.md" in json.loads(result.output)["files"]


def test_guide_prints_the_rules():
    result = CliRunner().invoke(site, ["guide"])

    assert result.exit_code == 0
    assert "__Host-" in result.output
    assert "dynamiq.site.yaml" in result.output


def test_init_from_a_zipped_install(tmp_path, monkeypatch):
    archive = tmp_path / "package.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("template/gitignore", "node_modules/\n")
        zf.writestr("template/server/index.ts", "export {}\n")
    monkeypatch.setattr(scaffold, "_root", lambda: zipfile.Path(archive, "template/"))

    written = scaffold.copy_template(tmp_path / "site")

    assert written == [".gitignore", "server/index.ts"]
    assert (tmp_path / "site" / "server" / "index.ts").read_text() == "export {}\n"


def test_init_quotes_the_folder_to_change_to(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    result = init("Team Board")

    assert "cd 'Team Board'" in result.output
