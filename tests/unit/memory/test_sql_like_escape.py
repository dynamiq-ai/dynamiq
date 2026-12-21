"""SQLite and PostgreSQL memory search must escape LIKE/ILIKE wildcards in query."""

from types import SimpleNamespace

import pytest

from dynamiq.memory.backends.postgresql import PostgreSQL
from dynamiq.memory.backends.sqlite import SQLite
from dynamiq.prompts import Message, MessageRole


@pytest.fixture
def sqlite_backend(tmp_path):
    backend = SQLite(db_path=str(tmp_path / "memory.db"))
    backend.add(Message(role=MessageRole.USER, content="discount is 50% off", metadata={}))
    backend.add(Message(role=MessageRole.USER, content="discount is 500 dollars", metadata={}))
    backend.add(Message(role=MessageRole.USER, content="column user_id is set", metadata={}))
    backend.add(Message(role=MessageRole.USER, content="column userXid is set", metadata={}))
    backend.add(Message(role=MessageRole.USER, content=r"path C:\temp\file", metadata={}))
    backend.add(Message(role=MessageRole.USER, content="path C:tempfile", metadata={}))
    return backend


def _contents(messages):
    return sorted(message.content for message in messages)


def test_sqlite_search_escapes_percent(sqlite_backend):
    assert _contents(sqlite_backend.search(query="50%")) == ["discount is 50% off"]


def test_sqlite_search_escapes_underscore(sqlite_backend):
    assert _contents(sqlite_backend.search(query="user_id")) == ["column user_id is set"]


def test_sqlite_search_escapes_backslash(sqlite_backend):
    assert _contents(sqlite_backend.search(query=r"C:\temp")) == [r"path C:\temp\file"]


@pytest.mark.parametrize(
    "query, expected_param",
    [
        ("50%", r"%50\%%"),
        ("user_id", r"%user\_id%"),
        (r"C:\temp", r"%C:\\temp%"),
        (r"50%_a\b", r"%50\%\_a\\b%"),
    ],
)
def test_postgresql_where_clause_escapes_like_wildcards(query, expected_param):
    clause, params = PostgreSQL._build_where_clause(
        SimpleNamespace(metadata_col="metadata", content_col="content"), query, None
    )
    sql = clause.as_string(None)
    assert sql == """WHERE "content" ILIKE %s ESCAPE '\\'"""
    assert params == [expected_param]
