"""SQLite memory backend must handle malformed or non-object metadata JSON gracefully."""

import sqlite3

import pytest

from dynamiq.memory.backends.sqlite import SQLite
from dynamiq.prompts import Message, MessageRole


@pytest.fixture
def backend(tmp_path):
    return SQLite(db_path=str(tmp_path / "memory.db"))


def _insert_raw_row(backend: SQLite, msg_id: str, role: str, content: str, metadata, timestamp: float) -> None:
    with sqlite3.connect(backend.db_path) as conn:
        conn.execute(
            f"INSERT INTO {backend.index_name} (id, role, content, metadata, timestamp) VALUES (?, ?, ?, ?, ?)",
            (msg_id, role, content, metadata, timestamp),
        )
        conn.commit()


def test_get_all_handles_corrupted_json_metadata(backend):
    backend.add(Message(role=MessageRole.USER, content="valid", metadata={"k": "v", "timestamp": 1.0}))
    _insert_raw_row(backend, "bad-json", "user", "corrupted", "{not valid json", 2.0)

    messages = backend.get_all()

    assert [m.content for m in messages] == ["valid", "corrupted"]
    assert messages[0].metadata == {"k": "v", "timestamp": 1.0}
    assert messages[1].metadata == {}


@pytest.mark.parametrize("raw_metadata", ["[1, 2]", '"a string"', "42", "null", "", None])
def test_get_all_handles_non_object_or_empty_metadata(backend, raw_metadata):
    _insert_raw_row(backend, "non-dict", "user", "non-object", raw_metadata, 1.0)

    messages = backend.get_all()

    assert len(messages) == 1
    assert messages[0].content == "non-object"
    assert messages[0].metadata == {}


def test_search_handles_corrupted_and_non_object_metadata(backend):
    backend.add(Message(role=MessageRole.USER, content="hello valid", metadata={"k": "v", "timestamp": 1.0}))
    _insert_raw_row(backend, "bad-json", "user", "hello corrupted", "{broken", 2.0)
    _insert_raw_row(backend, "list-json", "user", "hello list", '["a", "b"]', 3.0)

    messages = backend.search(query="hello")

    by_content = {m.content: m.metadata for m in messages}
    assert by_content == {
        "hello valid": {"k": "v", "timestamp": 1.0},
        "hello corrupted": {},
        "hello list": {},
    }
