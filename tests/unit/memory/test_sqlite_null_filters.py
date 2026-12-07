"""SQLite search filters must match None like the other memory backends."""

import pytest

from dynamiq.memory.backends.sqlite import SQLite
from dynamiq.prompts import Message, MessageRole


@pytest.fixture
def backend(tmp_path):
    backend = SQLite(db_path=str(tmp_path / "memory.db"))
    backend.add(Message(role=MessageRole.USER, content="anonymous", metadata={"user_id": None}))
    backend.add(Message(role=MessageRole.USER, content="no user key", metadata={"session_id": "s1"}))
    backend.add(Message(role=MessageRole.USER, content="from u1", metadata={"user_id": "u1"}))
    backend.add(Message(role=MessageRole.USER, content="from u2", metadata={"user_id": "u2"}))
    return backend


def _contents(messages):
    return sorted(message.content for message in messages)


def test_none_filter_matches_null_or_missing_key(backend):
    assert _contents(backend.search(filters={"user_id": None})) == ["anonymous", "no user key"]


def test_list_with_none_matches_values_or_null(backend):
    assert _contents(backend.search(filters={"user_id": ["u1", None]})) == ["anonymous", "from u1", "no user key"]


def test_list_without_none_is_unchanged(backend):
    assert _contents(backend.search(filters={"user_id": ["u1", "u2"]})) == ["from u1", "from u2"]
