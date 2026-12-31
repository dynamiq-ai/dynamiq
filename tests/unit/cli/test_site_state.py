import subprocess

import pytest

from dynamiq.cli.sites.state import (
    VERSION_FILE,
    Busy,
    Held,
    Pull,
    State,
    add_replaced,
    local_folder,
    locked,
    read_state,
    write_state,
)


def test_state_round_trip(tmp_path):
    state = State(
        sites={"site-1": Held("v-5", 5, {"a.ts": "digest"}, {"a.ts": ["old", None]})},
        pull=Pull("site-1", "v-3", 3, {"b.ts": [None]}),
    )

    write_state(tmp_path, state)

    assert read_state(tmp_path) == state


@pytest.mark.parametrize("content", ["", "[]", "{}", '{"sites": {"site-1": "v-5"}, "pull": null}'])
def test_a_damaged_file_counts_as_none(tmp_path, content):
    (local_folder(tmp_path) / VERSION_FILE.name).write_text(content)

    assert read_state(tmp_path) == State()


def test_git_ignores_the_state(tmp_path):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    write_state(tmp_path, State())
    (tmp_path / ".dynamiq" / "site.json").write_text("{}")

    seen = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard"], cwd=tmp_path, check=True, capture_output=True, text=True
    )

    assert seen.stdout.split() == [".dynamiq/site.json"]


def test_only_one_command_has_the_folder(tmp_path):
    with locked(tmp_path):
        with pytest.raises(Busy):
            with locked(tmp_path):
                pass

    with locked(tmp_path):
        pass


def test_add_replaced_leaves_out_what_the_files_have_now():
    before = {"a.ts": ["1", "2"], "b.ts": [None], "c.ts": ["1"]}
    more = {"a.ts": ["2", "3", None], "b.ts": ["1"]}

    assert add_replaced(before, more, now={"a.ts": "1", "c.ts": "1"}) == {"a.ts": ["2", "3", None], "b.ts": ["1"]}
