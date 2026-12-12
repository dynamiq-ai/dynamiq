import pytest

from dynamiq.connections import E2B
from dynamiq.sandboxes.e2b import E2BSandbox
from dynamiq.sandboxes.exceptions import SandboxFileCollectionError


def _sandbox(mocker, contents: dict) -> E2BSandbox:
    def retrieve(self, path):
        content = contents[path]
        if isinstance(content, Exception):
            raise content
        return content

    mocker.patch.object(E2BSandbox, "retrieve", retrieve)
    return E2BSandbox(connection=E2B(api_key="test"))


def test_one_failed_download_keeps_the_other_files(mocker):
    broken = ConnectionError("too_many_data_frames")
    sandbox = _sandbox(mocker, {"/out/deck.pptx": broken, "/out/notes.md": b"notes"})

    with pytest.raises(SandboxFileCollectionError) as error:
        sandbox.collect_files(file_paths=["/out/deck.pptx", "/out/notes.md"])

    assert [f.name for f in error.value.files] == ["notes.md"]
    assert error.value.failed_paths == ["/out/deck.pptx"]
    assert error.value.__cause__ is broken


def test_the_tool_outputs_an_agent_kept_are_not_collected_with_its_files(mocker):
    contents = {"/home/user/report.csv": b"a,b", "/home/user/.tools/sql/call-7.txt": b"rows"}
    sandbox = _sandbox(mocker, contents)
    mocker.patch.object(E2BSandbox, "list_files", lambda self, target_dir=None: list(contents))

    assert [f.name for f in sandbox.collect_files()] == ["report.csv"]
