import subprocess

import pytest

from dynamiq.cli.sites.state import VERSION_FILE, Held, Pull, State, read_state, state_folder, write_state


def test_state_round_trip(tmp_path):
    state = State(
        sites={"site-1": Held("v-5", {"a.ts": ["digest", None]})}, pull=Pull("site-1", "v-3", 3, {"b.ts": [None]})
    )

    write_state(tmp_path, state)

    assert read_state(tmp_path) == state


@pytest.mark.parametrize("content", ["", "[]", "{}", '{"sites": {"site-1": "v-5"}, "pull": null}'])
def test_a_damaged_file_counts_as_none(tmp_path, content):
    (state_folder(tmp_path) / VERSION_FILE.name).write_text(content)

    assert read_state(tmp_path) == State()


@pytest.mark.parametrize("before", [None, "", "notes.txt", "version.json\n"])
def test_git_ignores_the_state_whatever_the_ignore_file_held(tmp_path, before):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    folder = tmp_path / ".dynamiq"
    folder.mkdir()
    (folder / "site.json").write_text("{}")
    (folder / "notes.txt").write_text("x")
    if before is not None:
        (folder / ".gitignore").write_text(before)

    write_state(tmp_path, State())
    write_state(tmp_path, State())
    (folder / "pull-1").mkdir()
    (folder / "pull-1" / "a.ts").write_text("x")

    seen = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard"], cwd=tmp_path, check=True, capture_output=True, text=True
    ).stdout.split()
    want = {".dynamiq/.gitignore", ".dynamiq/site.json", ".dynamiq/notes.txt"}
    assert set(seen) == want - ({".dynamiq/notes.txt"} if before == "notes.txt" else set())
    lines = (folder / ".gitignore").read_text().splitlines()
    assert len(lines) == len(set(lines))
