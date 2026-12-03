"""Every memory backend must honour the same get_all/search contract.

MemoryBackend.get_all documents "returns the most recent messages ... sorted by
timestamp (oldest first)". InMemory and SQLite implemented that; PostgreSQL ordered
ASC and then LIMIT-ed, so it returned the *oldest* N. The effect was silent: past
memory_limit an agent would only ever see the opening messages of a conversation.

SQLite.search had a related bug -- it ordered by `id`, a random uuid4, so "the n most
recent matches" was an arbitrary n in arbitrary order.

These run against the backends that need no live server. The PostgreSQL SQL is
asserted separately below, since it cannot be exercised without a database.
"""

import pytest

from dynamiq.memory import Memory
from dynamiq.memory.backends import InMemory, SQLite
from dynamiq.prompts import Message, MessageRole
from dynamiq.types import Document

TOTAL = 10
LIMIT = 3


def _messages() -> list[Message]:
    """Ten user messages, monotonically increasing timestamps."""
    return [
        Message(role=MessageRole.USER, content=f"msg-{i}", metadata={"timestamp": float(i)})
        for i in range(TOTAL)
    ]


@pytest.fixture(params=["in_memory", "sqlite"])
def backend(request, tmp_path):
    if request.param == "in_memory":
        return InMemory()
    return SQLite(db_path=str(tmp_path / "conv.db"), index_name="conversations")


def test_get_all_with_limit_returns_the_most_recent(backend):
    for message in _messages():
        backend.add(message)

    result = backend.get_all(limit=LIMIT)

    assert [m.content for m in result] == ["msg-7", "msg-8", "msg-9"], (
        f"{backend.name}.get_all(limit={LIMIT}) must return the newest {LIMIT} "
        "messages, oldest-first"
    )


def test_get_all_without_limit_returns_everything_oldest_first(backend):
    for message in _messages():
        backend.add(message)

    assert [m.content for m in backend.get_all()] == [f"msg-{i}" for i in range(TOTAL)]


def test_get_all_limit_larger_than_stored_is_not_padded_or_truncated(backend):
    for message in _messages()[:2]:
        backend.add(message)

    assert [m.content for m in backend.get_all(limit=LIMIT)] == ["msg-0", "msg-1"]


@pytest.mark.parametrize("timestamps", [(1, 1, 1, 1), (1, 2, 2, 3), (2, 1, 2, 1)])
@pytest.mark.parametrize("limit", [2, 4, 10])
def test_memory_retrieval_preserves_insertion_order_for_equal_timestamps(backend, timestamps, limit):
    memory = Memory(backend=backend)
    for i, timestamp in enumerate(timestamps):
        memory.add(role=MessageRole.USER, content=f"msg-{i}", metadata={"timestamp": timestamp})

    ordered = sorted(range(len(timestamps)), key=lambda i: timestamps[i])
    assert [m.content for m in memory.get_all(limit=limit)] == [f"msg-{i}" for i in ordered[-limit:]]


@pytest.mark.parametrize("limit", [2, 4])
def test_sqlite_search_preserves_recency_for_equal_timestamps_after_reopen(tmp_path, limit):
    db_path = str(tmp_path / "conv.db")
    backend = SQLite(db_path=db_path)
    for i in range(4):
        backend.add(Message(role=MessageRole.USER, content=f"msg-{i}", metadata={"timestamp": 1}))

    reopened = SQLite(db_path=db_path)
    assert [m.content for m in reopened.get_all()] == [f"msg-{i}" for i in range(4)]
    assert [m.content for m in reopened.search(query="msg", limit=limit)] == [
        f"msg-{i}" for i in reversed(range(4 - limit, 4))
    ]


def test_sqlite_search_with_limit_returns_the_most_recent_matches(tmp_path):
    """SQLite search is substring + recency (unlike InMemory, which is BM25-ranked).

    It ordered by `id` -- a random uuid4 -- so the "n most recent matches" were an
    arbitrary n in arbitrary order. This is the path Memory.get_agent_conversation
    uses for every retrieval strategy.
    """
    backend = SQLite(db_path=str(tmp_path / "conv.db"), index_name="conversations")
    for message in _messages():
        backend.add(message)

    result = backend.search(query="msg", limit=LIMIT)

    assert sorted(m.content for m in result) == ["msg-7", "msg-8", "msg-9"], (
        f"SQLite.search must return the newest {LIMIT} matches, not an arbitrary subset"
    )


@pytest.fixture
def postgres_backend(mocker):
    """A PostgreSQL backend whose SQL execution is captured instead of run.

    Postgres needs a live server, so this stubs _execute_sql and model_post_init
    (which would otherwise connect to create the table).
    """
    from dynamiq.memory.backends.postgresql import PostgreSQL

    mocker.patch.object(PostgreSQL, "model_post_init", lambda self, __context: None)
    backend = PostgreSQL(table_name="conversations")
    executed = mocker.patch.object(PostgreSQL, "_execute_sql", return_value=[])
    return backend, executed


def _rendered_sql(executed_mock) -> str:
    """Render the psycopg Composable that was handed to _execute_sql."""
    return executed_mock.call_args.args[0].as_string(None)


def test_postgres_get_all_takes_newest_rows_when_limited(postgres_backend):
    """ASC + LIMIT is the bug: it takes the oldest N rows."""
    backend, executed = postgres_backend

    backend.get_all(limit=LIMIT)

    sql = _rendered_sql(executed)
    assert "DESC" in sql and "LIMIT" in sql, (
        f"limited get_all must order DESC so LIMIT takes the newest rows; got: {sql}"
    )


def test_postgres_get_all_unlimited_stays_ascending(postgres_backend):
    backend, executed = postgres_backend

    backend.get_all()

    sql = _rendered_sql(executed)
    assert "ASC" in sql and "LIMIT" not in sql


def test_postgres_get_all_returns_oldest_first(postgres_backend, mocker):
    """Rows arrive newest-first when limited; the caller must still see oldest-first."""
    backend, executed = postgres_backend
    executed.return_value = [
        {"message_id": f"id-{i}", "role": "user", "content": f"msg-{i}",
         "metadata": {}, "timestamp": float(i)}
        for i in (9, 8, 7)  # DESC order, as the database would return it
    ]

    result = backend.get_all(limit=LIMIT)

    assert [m.content for m in result] == ["msg-7", "msg-8", "msg-9"]


def test_postgres_backends_of_one_process_create_their_table_once(mocker):
    """Every run builds its own backend, and concurrent CREATE TABLE IF NOT EXISTS for a new table can fail."""
    from dynamiq.connections import PostgreSQL as PostgreSQLConnection
    from dynamiq.memory.backends.postgresql import PostgreSQL

    mocker.patch.object(PostgreSQLConnection, "connect")
    executed = mocker.patch.object(PostgreSQL, "_execute_sql")

    for _ in range(3):
        PostgreSQL(table_name="conversations_created_once")

    assert executed.call_count == 4  # the lock, the table and its two indices
    assert "pg_advisory_xact_lock" in executed.call_args_list[0].args[0]


@pytest.fixture(params=["qdrant", "pinecone"])
def vector_backend(request, mocker):
    """A vector-store memory backend whose store returns documents newest-last-shuffled.

    The stores need a live server, so the vector store is a stub; list_documents
    returns the ten messages out of order, the way a vector DB gives no ordering.
    """
    from dynamiq.memory.backends.pinecone import Pinecone
    from dynamiq.memory.backends.qdrant import Qdrant
    from dynamiq.types import Document

    cls = Qdrant if request.param == "qdrant" else Pinecone
    store = mocker.MagicMock()
    documents = [
        Document(id=str(i), content=f"msg-{i}", metadata={"role": "user", "timestamp": float(i)})
        for i in (4, 9, 0, 7, 2, 8, 1, 6, 3, 5)
    ]
    store.list_documents.return_value = documents
    return cls.model_construct(vector_store=store, embedder=mocker.MagicMock(), connection=mocker.MagicMock())


def test_vector_backend_get_all_with_limit_returns_the_most_recent(vector_backend):
    result = vector_backend.get_all(limit=LIMIT)

    assert [m.content for m in result] == ["msg-7", "msg-8", "msg-9"]


def test_vector_backend_get_all_without_limit_returns_everything_oldest_first(vector_backend):
    assert [m.content for m in vector_backend.get_all()] == [f"msg-{i}" for i in range(TOTAL)]


@pytest.mark.parametrize("limit", [0, -1])
def test_vector_backend_get_all_with_non_positive_limit_returns_everything(vector_backend, limit):
    """Like SQLite, PostgreSQL and Weaviate, a limit <= 0 means no limit, not a slice."""
    assert [m.content for m in vector_backend.get_all(limit=limit)] == [f"msg-{i}" for i in range(TOTAL)]


def test_pinecone_get_all_without_limit_is_not_capped(mocker):
    """A bare get_all() must return every message, not a hidden default of 10000."""
    from dynamiq.memory.backends.pinecone import Pinecone

    store = mocker.MagicMock()
    store.list_documents.return_value = [
        Document(id=str(i), content=f"msg-{i}", metadata={"role": "user", "timestamp": float(i)}) for i in range(10_001)
    ]
    backend = Pinecone.model_construct(vector_store=store, embedder=mocker.MagicMock(), connection=mocker.MagicMock())

    assert len(backend.get_all()) == 10_001


def test_weaviate_filter_only_search_with_limit_returns_the_most_recent(mocker):
    """filter_documents returns an unordered set; the limit must keep the newest, oldest first."""
    from dynamiq.memory.backends.weaviate import Weaviate

    mocker.patch.object(Weaviate, "model_post_init", lambda self, __context: None)
    backend = Weaviate.model_construct(collection_name="c", content_property_name="message_content")
    store = mocker.Mock()
    # Stored out of order, as a vector DB is free to return them.
    order = [5, 1, 9, 0, 7, 3, 8, 2, 6, 4]
    store.filter_documents.return_value = [
        Document(
            id=str(i),
            content=f"msg-{i}",
            metadata={"message_role": "user", "message_timestamp": float(i), "message_id": str(i)},
        )
        for i in order
    ]
    backend._vector_store = store

    result = backend.search(query=None, filters={"field": "user_id", "operator": "==", "value": "u"}, limit=LIMIT)

    assert [m.content for m in result] == ["msg-7", "msg-8", "msg-9"]


def test_qdrant_filter_only_search_with_limit_returns_the_most_recent(mocker):
    """filter_documents returns an unordered set; the limit must keep the newest, oldest first."""
    from dynamiq.memory.backends.qdrant import Qdrant

    mocker.patch.object(Qdrant, "_collection_exists", return_value=True)
    store = mocker.Mock()
    # Stored out of order, as a vector DB is free to return them.
    store.filter_documents.return_value = [
        Document(id=str(i), content=f"msg-{i}", metadata={"role": "user", "timestamp": float(i)})
        for i in [5, 1, 9, 0, 7, 3, 8, 2, 6, 4]
    ]
    backend = Qdrant.model_construct(vector_store=store, embedder=mocker.Mock(), connection=mocker.Mock())

    result = backend.search(query=None, filters={"user_id": "u"}, limit=LIMIT)

    assert [m.content for m in result] == ["msg-7", "msg-8", "msg-9"]


def test_pinecone_filter_only_search_returns_matches_oldest_first(mocker):
    """The zero-vector query scores every match alike; the result must still be ordered by timestamp."""
    from dynamiq.memory.backends.pinecone import Pinecone

    store = mocker.Mock()
    store.dimension = 4
    # Returned in score-arbitrary order, as the zero-vector query gives no ordering.
    store._embedding_retrieval.return_value = [
        Document(id=str(i), content=f"msg-{i}", metadata={"role": "user", "timestamp": float(i)})
        for i in [5, 1, 9, 0, 7, 3, 8, 2, 6, 4]
    ]
    backend = Pinecone.model_construct(
        vector_store=store, embedder=mocker.Mock(), connection=mocker.Mock(), namespace="ns"
    )

    result = backend.search(query=None, filters={"user_id": "u"}, limit=TOTAL)

    assert [m.content for m in result] == [f"msg-{i}" for i in range(TOTAL)]


def test_pinecone_filter_only_search_with_limit_returns_the_most_recent(mocker):
    """A zero-vector query returns only top_k matches, in no useful order.

    Passing top_k=limit throws away messages before they can be sorted, so the
    newest ones never come back. The limit has to keep the newest, oldest first.
    """
    from dynamiq.memory.backends.pinecone import Pinecone

    store = mocker.Mock()
    store.dimension = 4
    # Score-arbitrary order. The first `limit` of these are not the newest.
    order = [5, 1, 9, 0, 7, 3, 8, 2, 6, 4]
    documents = [
        Document(id=str(i), content=f"msg-{i}", metadata={"role": "user", "timestamp": float(i)})
        for i in order
    ]

    def _page(*_args, top_k=10, **_kwargs):
        return documents[:top_k]

    store._embedding_retrieval.side_effect = _page
    backend = Pinecone.model_construct(
        vector_store=store, embedder=mocker.Mock(), connection=mocker.Mock(), namespace="ns"
    )

    result = backend.search(query=None, filters={"user_id": "u"}, limit=LIMIT)

    assert [m.content for m in result] == ["msg-7", "msg-8", "msg-9"]


def test_pinecone_filter_only_search_halves_top_k_when_the_response_is_too_large(mocker):
    """A wide page can exceed Pinecone's 4 MB response cap; retry narrower, down to limit."""
    from dynamiq.memory.backends.pinecone import Pinecone

    store = mocker.Mock()
    store.dimension = 4
    documents = [
        Document(id=str(i), content=f"msg-{i}", metadata={"role": "user", "timestamp": float(i)})
        for i in range(10)
    ]
    calls = []

    def _page(*_args, top_k=10, **_kwargs):
        calls.append(top_k)
        if top_k > 250:
            raise RuntimeError("Response size exceeds 4MB")
        return documents[:top_k]

    store._embedding_retrieval.side_effect = _page
    backend = Pinecone.model_construct(
        vector_store=store, embedder=mocker.Mock(), connection=mocker.Mock(), namespace="ns"
    )

    result = backend.search(query=None, filters={"user_id": "u"}, limit=LIMIT)

    assert calls == [1000, 500, 250]
    assert [m.content for m in result] == ["msg-7", "msg-8", "msg-9"]


def test_pinecone_filter_only_search_orders_a_match_without_timestamp_first(mocker):
    from dynamiq.memory.backends.pinecone import Pinecone

    store = mocker.Mock()
    store.dimension = 4
    store._embedding_retrieval.return_value = [
        Document(id="b", content="msg-b", metadata={"role": "user", "timestamp": 2.0}),
        Document(id="a", content="msg-a", metadata={"role": "user", "timestamp": None}),
    ]
    backend = Pinecone.model_construct(
        vector_store=store, embedder=mocker.Mock(), connection=mocker.Mock(), namespace="ns"
    )

    result = backend.search(query=None, filters={"user_id": "u"}, limit=TOTAL)

    assert [m.content for m in result] == ["msg-a", "msg-b"]


def test_pinecone_filter_only_search_does_not_retry_an_error_a_smaller_page_cannot_fix(mocker):
    from dynamiq.memory.backends.pinecone import Pinecone
    from dynamiq.storages.vector.exceptions import VectorStoreFilterException

    store = mocker.Mock()
    store.dimension = 4
    store._embedding_retrieval.side_effect = VectorStoreFilterException("bad filter")
    backend = Pinecone.model_construct(
        vector_store=store, embedder=mocker.Mock(), connection=mocker.Mock(), namespace="ns"
    )

    with pytest.raises(Exception, match="bad filter"):
        backend.search(query=None, filters={"user_id": "u"}, limit=LIMIT)

    assert store._embedding_retrieval.call_count == 1


def test_pinecone_filter_only_search_does_not_retry_an_auth_error(mocker):
    from dynamiq.memory.backends.pinecone import Pinecone

    class _ApiError(Exception):
        status = 401

    store = mocker.Mock()
    store.dimension = 4
    store._embedding_retrieval.side_effect = _ApiError("unauthorized")
    backend = Pinecone.model_construct(
        vector_store=store, embedder=mocker.Mock(), connection=mocker.Mock(), namespace="ns"
    )

    with pytest.raises(Exception, match="unauthorized"):
        backend.search(query=None, filters={"user_id": "u"}, limit=LIMIT)

    assert store._embedding_retrieval.call_count == 1


def test_pinecone_filter_only_search_caps_top_k_above_the_api_limit(mocker):
    from dynamiq.memory.backends.pinecone import Pinecone

    store = mocker.Mock()
    store.dimension = 4
    store._embedding_retrieval.return_value = []
    backend = Pinecone.model_construct(
        vector_store=store, embedder=mocker.Mock(), connection=mocker.Mock(), namespace="ns"
    )

    backend.search(query=None, filters={"user_id": "u"}, limit=3000)

    assert store._embedding_retrieval.call_args.kwargs["top_k"] == 1000
