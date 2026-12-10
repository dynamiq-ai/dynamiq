"""A file on disk a node hands over: what it says about itself, who deletes it, and how it serializes."""

import copy
import gc
import json
import os
import pickle
import subprocess
import sys

import orjson
import pytest
from pydantic import ValidationError

from dynamiq.nodes.agents.base import StreamChunkChoiceDelta
from dynamiq.runnables import RunnableResult, RunnableStatus
from dynamiq.types.streaming import AgentToolData, AgentToolResultEventMessageData
from dynamiq.utils.files import DiskFile
from dynamiq.utils.utils import (
    JsonWorkflowEncoder,
    encode_reversible,
    format_value,
    format_value_for_log,
    orjson_encode,
    serialize_files_in_value,
)

ORDERS = b'{"id": 1}\n{"id": 2}\n'


@pytest.fixture
def orders(tmp_path):
    path = tmp_path / "tmp4f2a.part"
    path.write_bytes(ORDERS)
    return path


def written(name: str = "orders.jsonl", **kwargs) -> DiskFile:
    """A file made for a node's output, as a node makes one: a temporary file, then its content written to it."""
    file = DiskFile.temporary(name, **kwargs)
    with open(file.path, "wb") as handle:
        handle.write(ORDERS)
    return file


def made_in() -> str:
    """The folder the framework makes its temporary files in."""
    return os.path.dirname(DiskFile.temporary("probe").path)


@pytest.mark.parametrize(
    ("given", "name", "content_type"),
    [
        ({}, "tmp4f2a.part", "application/octet-stream"),
        ({"name": "orders.csv"}, "orders.csv", "text/csv"),
        ({"name": "orders.jsonl", "content_type": "application/jsonl"}, "orders.jsonl", "application/jsonl"),
    ],
)
def test_a_disk_file_reads_what_it_is_not_told_from_the_file(orders, given, name, content_type):
    file = DiskFile(path=orders, **given)

    assert (file.path, file.name, file.content_type, file.size) == (str(orders), name, content_type, 20)


def test_a_temporary_file_is_described_by_what_is_written_to_it():
    file = DiskFile.temporary("orders.jsonl", "application/jsonl", overwrite_allowed=True)
    with open(file.path, "wb") as handle:
        handle.write(ORDERS)

    assert (file.name, file.content_type, file.size, file.overwrite_allowed) == (
        "orders.jsonl",
        "application/jsonl",
        20,
        True,
    )


@pytest.mark.parametrize(
    ("name", "content_type"),
    [
        ("orders.csv", "text/csv"),
        ("../../orders.csv", "text/csv"),
        ("reports/q1/orders.csv", "text/csv"),
        ("orders.csv\n../x", "application/octet-stream"),
    ],
)
def test_a_temporary_file_is_made_where_the_framework_keeps_its_own_whatever_its_name(name, content_type):
    file = DiskFile.temporary(name)

    assert (os.path.dirname(file.path), file.name, file.content_type) == (made_in(), name, content_type)


def test_closing_a_disk_file_deletes_it_once_and_it_is_described_as_it_was():
    file = written(content_type="application/jsonl")
    path = file.path

    file.close()
    file.close()

    assert not os.path.exists(path)
    assert file.closed
    with pytest.raises(ValueError, match="closed"):
        file.open()
    assert file.model_dump() == {"name": "orders.jsonl", "path": "", "size": 20, "mime_type": "application/jsonl"}


def test_what_a_disk_file_serializes_to_never_becomes_a_second_owner_of_its_file(orders):
    file = DiskFile(path=orders, name="orders.jsonl")

    with pytest.raises(ValidationError, match="mime_type"):
        DiskFile.model_validate(file.model_dump())


def test_a_disk_file_nobody_keeps_deletes_its_file():
    path = written().path
    gc.collect()

    assert not os.path.exists(path)


def test_a_copied_result_holds_the_same_file():
    file = written()
    path = file.path
    copied = copy.deepcopy({"files": [file]})
    del file
    gc.collect()

    with open(path, "rb") as handle:
        assert handle.read() == ORDERS
    copied["files"][0].close()
    assert not os.path.exists(path)


def test_a_process_leaves_no_folder_of_temporary_files_behind():
    kept = "from dynamiq.utils.files import DiskFile; kept = DiskFile.temporary('orders.jsonl'); print(kept.path)"

    run = subprocess.run([sys.executable, "-c", kept], capture_output=True, text=True, check=True, timeout=300)

    assert not os.path.exists(os.path.dirname(run.stdout.strip()))


COPIES = {
    "copy": copy.copy,
    "model_copy": lambda file: file.model_copy(),
    "model_copy renamed": lambda file: file.model_copy(update={"name": "paid.jsonl"}),
}


@pytest.mark.parametrize("copy_of", COPIES.values(), ids=COPIES.keys())
def test_a_copy_keeps_the_file_once_its_original_is_gone_and_closing_it_deletes_the_file(copy_of):
    file = written()
    path = file.path
    copied = copy_of(file)
    del file
    gc.collect()

    assert not copied.closed
    with copied.open() as handle:
        assert handle.read() == ORDERS
    copied.close()
    assert not os.path.exists(path)


def test_a_disk_file_is_not_pickled():
    file = written()

    with pytest.raises(TypeError, match="pickled"):
        pickle.dumps({"files": [file]})
    assert not file.closed


PATHS = {
    "elsewhere": str,
    "led out of the framework's folder": lambda orders: os.path.join(made_in(), os.path.relpath(orders, made_in())),
}


@pytest.mark.parametrize("path_to", PATHS.values(), ids=PATHS.keys())
def test_a_disk_file_deletes_no_file_the_framework_did_not_make(orders, path_to):
    path = path_to(orders)
    closed, dropped = DiskFile(path=path), DiskFile.model_validate({"path": path})

    closed.close()
    del dropped
    gc.collect()

    assert orders.exists()


def _event(file: DiskFile) -> dict:
    tool = AgentToolData(name="sql", type="SQLExecutor")
    event = AgentToolResultEventMessageData(
        tool_run_id="r1", name="sql", tool=tool, input={}, result="Exported.", files=[file], loop_num=1
    )
    return event.to_dict()["files"][0]


SERIALIZERS = {
    "event": _event,
    "event fallback": lambda file: serialize_files_in_value({"files": [file]})["files"][0],
    "stream chunk": lambda file: StreamChunkChoiceDelta(
        content={"files": [file]}, source="sql", step="tool"
    ).model_dump()["content"]["files"][0],
    "trace": lambda file: format_value({"files": [file]}, for_tracing=True)["files"][0],
    "result": lambda file: RunnableResult(status=RunnableStatus.SUCCESS, output={"files": [file]}).to_dict()["output"][
        "files"
    ][0],
    "workflow json": lambda file: json.loads(json.dumps({"files": [file]}, cls=JsonWorkflowEncoder))["files"][0],
    "orjson": lambda file: orjson.loads(orjson.dumps({"files": [file]}, default=orjson_encode))["files"][0],
    "checkpoint": lambda file: json.loads(json.dumps({"files": [file]}, default=encode_reversible))["files"][0],
}


@pytest.mark.parametrize("serialize", SERIALIZERS.values(), ids=SERIALIZERS.keys())
def test_a_disk_file_serializes_as_its_metadata(orders, serialize):
    file = DiskFile(path=orders, name="orders.jsonl", content_type="application/jsonl")

    assert serialize(file) == {
        "name": "orders.jsonl",
        "path": str(orders),
        "size": 20,
        "mime_type": "application/jsonl",
    }


def test_a_disk_file_is_logged_by_its_name(orders):
    file = DiskFile(path=orders, name="orders.jsonl")

    assert format_value_for_log({"files": [file], "file": file}) == {"files": ["orders.jsonl"], "file": "orders.jsonl"}
