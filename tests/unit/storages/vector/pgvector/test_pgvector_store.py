import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock

import numpy as np
import pytest
from psycopg import errors as psycopg_errors

from dynamiq.components.retrievers.pgvector import PGVectorDocumentRetriever
from dynamiq.storages.vector import PGVectorStore
from dynamiq.storages.vector.pgvector.pgvector import PGVectorIndexMethod, PGVectorVectorFunction
from dynamiq.types import Document
from dynamiq.types.dry_run import DryRunConfig


def test_stores_sharing_a_connection_register_the_vector_types_once(monkeypatch):
    connection = MagicMock(closed=False)
    connection.adapters.types.get.return_value = None
    registrations = []

    def register_vector(conn):
        registrations.append(conn)
        time.sleep(0.05)
        conn.adapters.types.get.return_value = object()

    monkeypatch.setattr("dynamiq.storages.vector.pgvector.pgvector.register_vector", register_vector)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda _: PGVectorStore(client=connection, table_name="docs"), range(8)))

    assert registrations == [connection]


def test_searches_sharing_a_connection_each_query_with_their_own_index_setting(monkeypatch):
    monkeypatch.setattr("dynamiq.storages.vector.pgvector.pgvector.register_vector", lambda conn: None)
    connection = MagicMock(closed=False)
    store = PGVectorStore(
        client=connection,
        table_name="docs",
        dimension=2,
        index_method=PGVectorIndexMethod.HNSW,
        vector_function=PGVectorVectorFunction.L2_DISTANCE,
    )
    current, queried = {}, []

    def execute(sql, *args, **kwargs):
        current["ef_search"] = int(sql.rsplit(" ", 1)[1])
        time.sleep(0.1)  # room for another search to set its own value

    connection.execute.side_effect = execute
    cursor = connection.cursor.return_value.__enter__.return_value
    cursor.execute.side_effect = lambda *args, **kwargs: queried.append(current["ef_search"]) or cursor
    cursor.fetchall.return_value = []

    with ThreadPoolExecutor(max_workers=2) as pool:
        large = pool.submit(store._embedding_retrieval, [0.1, 0.2], top_k=100)
        time.sleep(0.05)
        small = pool.submit(store._embedding_retrieval, [0.1, 0.2], top_k=5)
        large.result(), small.result()

    assert queried == [200, 40]  # HNSW returns at most ef_search rows, so 40 would cut the first search short


def _store_capturing_sql(monkeypatch, **store_params):
    monkeypatch.setattr("dynamiq.storages.vector.pgvector.pgvector.register_vector", lambda conn: None)
    connection = MagicMock(closed=False)
    store = PGVectorStore(client=connection, table_name="docs", dimension=2, **store_params)
    cursor = connection.cursor.return_value.__enter__.return_value
    cursor.reset_mock()  # drop the table check the constructor ran
    cursor.fetchall.return_value = []
    return store, cursor


@pytest.mark.parametrize("keys", [{}, {"content_key": "body", "embedding_key": "vec"}], ids=["default", "custom"])
@pytest.mark.parametrize(
    "search",
    [None, {}, {"query": "q", "alpha": 1.0}, {"query": "q", "alpha": 0.0}, {"query": "q", "alpha": 0.5}],
    ids=["list", "embedding", "semantic", "keyword", "hybrid"],
)
def test_reads_documents_from_requested_columns(monkeypatch, keys, search):
    store, cursor = _store_capturing_sql(monkeypatch)
    cursor.execute.return_value.fetchall.return_value = [
        {
            "id": "a",
            "metadata": {},
            keys.get("content_key", "content"): "text",
            keys.get("embedding_key", "embedding"): "[0.1,0.2]",
        }
    ]

    if search is None:
        documents = store.list_documents(include_embeddings=True, **keys)
    else:
        retriever = PGVectorDocumentRetriever(vector_store=store)
        result = retriever.run(query_embedding=[0.3, 0.4], exclude_document_embeddings=False, **search, **keys)
        documents = result["documents"]

    assert documents == [Document(id="a", content="text", metadata={}, embedding=[0.1, 0.2])]


@pytest.mark.parametrize(
    "retrieve",
    [
        lambda s, ck, ek: s._embedding_retrieval([0.1, 0.2], content_key=ck, embedding_key=ek),
        lambda s, ck, ek: s._keyword_retrieval("q", content_key=ck, embedding_key=ek),
        lambda s, ck, ek: s._hybrid_retrieval("q", [0.1, 0.2], alpha=0.5, content_key=ck, embedding_key=ek),
    ],
)
def test_retrieval_quotes_content_and_embedding_keys(monkeypatch, retrieve):
    store, cursor = _store_capturing_sql(monkeypatch)
    content_key = 'content", (SELECT 1) AS "x'
    embedding_key = 'embedding" <-> NULL) --'

    retrieve(store, content_key, embedding_key)

    sql = cursor.execute.call_args.args[0].as_string(None)
    assert '"content"", (SELECT 1) AS ""x"' in sql
    assert content_key not in sql
    assert embedding_key not in sql.replace('""', "")


@pytest.mark.parametrize("query", [None, "word"], ids=["dense", "hybrid"])
@pytest.mark.parametrize(
    "method, metric, expression",
    [
        (PGVectorIndexMethod.EXACT, PGVectorVectorFunction.L1_DISTANCE, 'l1_distance("vec", '),
        (PGVectorIndexMethod.EXACT, PGVectorVectorFunction.L2_DISTANCE, 'l2_distance("vec", '),
        (PGVectorIndexMethod.HNSW, PGVectorVectorFunction.L1_DISTANCE, '"vec" <+> '),
        (PGVectorIndexMethod.HNSW, PGVectorVectorFunction.L2_DISTANCE, '"vec" <-> '),
        (PGVectorIndexMethod.IVFFLAT, PGVectorVectorFunction.L2_DISTANCE, '"vec" <-> '),
    ],
)
def test_exact_distance_search_avoids_approximate_indexes(monkeypatch, method, metric, expression, query):
    store, cursor = _store_capturing_sql(monkeypatch, vector_function=metric, index_method=method)

    PGVectorDocumentRetriever(vector_store=store).run(
        query_embedding=[0.25, 0.5],
        query=query,
        embedding_key="vec",
        filters={"field": "topic", "operator": "==", "value": "x"},
    )

    sql = cursor.execute.call_args.args[0].as_string(None)
    assert expression + "'[0.25,0.5]'" in sql


def test_embedding_retrieval_renders_query_embedding_as_literal(monkeypatch):
    store, cursor = _store_capturing_sql(monkeypatch)

    store._embedding_retrieval([0.1, np.float32(0.5)])

    sql = cursor.execute.call_args.args[0].as_string(None)
    assert "1 - (\"embedding\" <=> '[0.1,0.5]') AS score" in sql


@pytest.mark.parametrize("element", ["0.2]'::vector) --", True, None])
def test_embedding_retrieval_rejects_non_numeric_embedding(monkeypatch, element):
    store, cursor = _store_capturing_sql(monkeypatch)

    with pytest.raises(ValueError, match="only numbers"):
        store._embedding_retrieval([0.1, element])
    cursor.execute.assert_not_called()


def test_keyword_search_uses_the_store_language_and_binds_the_query(monkeypatch):
    store, cursor = _store_capturing_sql(monkeypatch, language="german")

    store._keyword_retrieval("Die Katzen schlafen im Garten")

    sql = cursor.execute.call_args.args[0].as_string(None)
    assert "plainto_tsquery('german', %s)" in sql
    assert cursor.execute.call_args.args[1] == ("Die Katzen schlafen im Garten",)


def test_hybrid_retrieval_limits_each_search_to_its_best_ranked_rows(monkeypatch):
    store, cursor = _store_capturing_sql(monkeypatch)

    store._hybrid_retrieval("q", [0.1, 0.2], alpha=0.5, top_k=5)

    sql = " ".join(cursor.execute.call_args.args[0].as_string(None).split())
    # A LIMIT without ORDER BY keeps arbitrary rows of a search, not its best-ranked ones.
    assert "ORDER BY rank, id LIMIT 50 ), keyword_search AS (" in sql
    assert "ORDER BY rank, id LIMIT 50 ) SELECT" in sql


@pytest.mark.parametrize(
    "query",
    ["What was the YoY % change in revenue?", "cats %s", "cats %% garden", "cats %(x)s", "O'Reilly's \"cats\" \\'"],
)
@pytest.mark.parametrize("filters", [None, {"field": "topic", "operator": "==", "value": "x"}], ids=["", "filtered"])
def test_hybrid_retrieval_binds_the_query_text_as_a_parameter(monkeypatch, query, filters):
    store, cursor = _store_capturing_sql(monkeypatch)

    store._hybrid_retrieval(query, [0.1, 0.2], alpha=0.5, filters=filters)

    sql = cursor.execute.call_args.args[0].as_string(None)
    params = cursor.execute.call_args.args[1]
    # psycopg reads a % in the SQL text as a placeholder, so query text inlined there would fail the whole query.
    assert "%" not in sql.replace("%s", "")
    assert sql.count("%s") == len(params)
    # The semantic search's filter values come first, then the query text, then the keyword search's filter values.
    filter_values = ("x",) if filters else ()
    assert params == (*filter_values, query, *filter_values)


def test_write_documents_rejects_a_document_without_embedding(monkeypatch):
    store, cursor = _store_capturing_sql(monkeypatch)
    documents = [Document(id="a", content="x", embedding=[0.1, 0.2]), Document(id="b", content="y")]

    with pytest.raises(ValueError, match=r"\['b'\] have no embedding"):
        store.write_documents(documents)
    cursor.executemany.assert_not_called()


@pytest.mark.parametrize(
    "retrieve",
    [
        lambda s, f: s._embedding_retrieval([0.1, 0.2], filters=f),
        lambda s, f: s._hybrid_retrieval("q", [0.1, 0.2], alpha=0.5, filters=f),
    ],
    ids=["semantic", "hybrid"],
)
@pytest.mark.parametrize("filters", [None, {"field": "topic", "operator": "==", "value": "x"}], ids=["", "filtered"])
def test_vector_ranking_leaves_out_rows_without_embedding(monkeypatch, retrieve, filters):
    store, cursor = _store_capturing_sql(monkeypatch)

    retrieve(store, filters)

    sql = " ".join(cursor.execute.call_args.args[0].as_string(None).split())
    # Rows written without an embedding score NULL, which ORDER BY score DESC puts first.
    expected = 'FROM "public"."docs" WHERE "embedding" IS NOT NULL'
    if filters:
        expected += " AND (metadata->>'topic')::text = %s"
    assert expected in sql


def test_a_store_reconnects_through_its_connection_keeping_its_tls(monkeypatch):
    from dynamiq.connections import PostgreSQL
    from dynamiq.connections.connections import PostgreSQLSSL

    monkeypatch.setattr("dynamiq.storages.vector.pgvector.pgvector.register_vector", lambda conn: None)
    first, second = MagicMock(closed=False), MagicMock(closed=False)
    connect = MagicMock(side_effect=[first, second])
    monkeypatch.setattr(PostgreSQL, "connect", connect)
    plain = MagicMock(side_effect=AssertionError("reconnected without the connection's TLS settings"))
    monkeypatch.setattr("dynamiq.storages.vector.pgvector.pgvector.psycopg.connect", plain)
    connection = PostgreSQL(host="db", ssl=PostgreSQLSSL(mode="verify-full", root_cert="ca"))
    store = PGVectorStore(connection=connection, table_name="docs", create_extension=False)
    first.closed = True

    with store._get_connection() as conn:
        assert conn is second
    assert connect.call_count == 2


def _store_created_in_schema(monkeypatch, schema_exists, schema_holds_other_tables=False):
    """A store that created its table in schema "kb", on a connection answering the way a server would."""
    monkeypatch.setattr("dynamiq.storages.vector.pgvector.pgvector.register_vector", lambda conn: None)
    connection = MagicMock(closed=False)
    cursor = connection.cursor.return_value.__enter__.return_value
    executed = []

    def execute(query, params=None):
        sql = query.as_string(None)
        executed.append(sql)
        if "DROP SCHEMA" in sql and schema_holds_other_tables and "CASCADE" not in sql:
            raise psycopg_errors.DependentObjectsStillExist("cannot drop schema kb because other objects depend on it")
        cursor.fetchone.return_value = {"exists": schema_exists and "schemata" in sql}
        return cursor

    cursor.execute.side_effect = execute
    store = PGVectorStore(client=connection, schema_name="kb", table_name="docs", dimension=2, create_if_not_exist=True)
    executed.clear()
    return store, executed


def test_dry_run_cleanup_keeps_an_existing_schema_and_its_other_tables(monkeypatch):
    store, executed = _store_created_in_schema(monkeypatch, schema_exists=True)

    store.dry_run_cleanup(DryRunConfig())

    assert any('DROP TABLE IF EXISTS "kb"."docs"' in sql for sql in executed)
    assert not any("DROP SCHEMA" in sql for sql in executed)


def test_delete_collection_drops_a_schema_it_created_without_cascade(monkeypatch):
    store, executed = _store_created_in_schema(monkeypatch, schema_exists=False)

    store.delete_collection()

    drops = [sql for sql in executed if "DROP SCHEMA" in sql]
    assert len(drops) == 1
    assert "CASCADE" not in drops[0]


def test_delete_collection_keeps_a_created_schema_that_now_holds_other_tables(monkeypatch):
    store, executed = _store_created_in_schema(monkeypatch, schema_exists=False, schema_holds_other_tables=True)

    store.delete_collection()

    assert any('DROP TABLE IF EXISTS "kb"."docs"' in sql for sql in executed)
    assert not any("CASCADE" in sql for sql in executed)


def test_derived_vector_index_name_stays_the_one_earlier_versions_created(monkeypatch):
    # Another name would make create_if_not_exist build a second index on the same column of every existing table.
    monkeypatch.setattr("dynamiq.storages.vector.pgvector.pgvector.register_vector", lambda conn: None)

    store = PGVectorStore(
        client=MagicMock(closed=False), table_name="docs", dimension=2, index_method=PGVectorIndexMethod.HNSW
    )

    assert store.index_name == "docs_PGVectorIndexMethod.HNSW_index"


def _vector_index_statements(monkeypatch, index_method, has_vector_index=False, has_rows=True):
    """Create a store over "docs" on a server that answers whether the table has rows and a vector index."""
    monkeypatch.setattr("dynamiq.storages.vector.pgvector.pgvector.register_vector", lambda conn: None)
    connection = MagicMock(closed=False)
    cursor = connection.cursor.return_value.__enter__.return_value
    statements = []

    def execute(query, params=None):
        sql = query.as_string(None)
        statements.append(sql)
        if "pg_index" in sql:
            answer = {"exists": has_vector_index}
        elif "LIMIT 1" in sql:
            answer = {"exists": has_rows}
        else:
            answer = {"exists": True, "count": 5000 if has_rows else 0}
        cursor.fetchone.return_value = answer
        return cursor

    cursor.execute.side_effect = execute
    PGVectorStore(
        client=connection, table_name="docs", dimension=2, index_method=index_method, create_if_not_exist=True
    )
    return [sql for sql in statements if "CREATE INDEX" in sql and "USING " + index_method.value in sql]


@pytest.mark.parametrize("index_method", [PGVectorIndexMethod.HNSW, PGVectorIndexMethod.IVFFLAT])
def test_vector_index_is_built_once_whatever_the_existing_index_is_named(monkeypatch, index_method):
    # An index made by a store given the method as a string is named "docs_hnsw_index", not after the enum.
    assert len(_vector_index_statements(monkeypatch, index_method, has_vector_index=False)) == 1
    assert _vector_index_statements(monkeypatch, index_method, has_vector_index=True) == []


def test_ivfflat_index_waits_for_rows_to_compute_its_lists_from(monkeypatch):
    assert _vector_index_statements(monkeypatch, PGVectorIndexMethod.IVFFLAT, has_rows=False) == []
    assert len(_vector_index_statements(monkeypatch, PGVectorIndexMethod.IVFFLAT, has_rows=True)) == 1


def _keyword_index_created(monkeypatch, language, existing_language):
    """Create a store over "docs" where the default keyword index exists, built for existing_language."""
    monkeypatch.setattr("dynamiq.storages.vector.pgvector.pgvector.register_vector", lambda conn: None)
    connection = MagicMock(closed=False)
    cursor = connection.cursor.return_value.__enter__.return_value
    statements = []

    def execute(query, params=None):
        sql = query.as_string(None)
        statements.append(sql)
        cursor.fetchone.return_value = (
            {"indexdef": f"CREATE INDEX x ON docs USING gin (to_tsvector('{existing_language}'::regconfig, content))"}
            if "indexdef" in sql
            else {"exists": True}
        )
        return cursor

    cursor.execute.side_effect = execute
    store = PGVectorStore(
        client=connection, table_name="docs", dimension=2, language=language, create_if_not_exist=True
    )
    return store.keyword_index_name, [sql for sql in statements if "USING gin" in sql]


def test_keyword_index_built_in_another_language_is_not_taken_for_this_one(monkeypatch):
    name, created = _keyword_index_created(monkeypatch, language="german", existing_language="english")

    assert name == "docs_keyword_index_v2_german"
    assert len(created) == 1 and "'german'" in created[0] and '"docs_keyword_index_v2_german"' in created[0]


def test_keyword_index_in_the_stores_language_is_kept(monkeypatch):
    name, _ = _keyword_index_created(monkeypatch, language="german", existing_language="german")

    assert name == "docs_keyword_index_v2"


@pytest.mark.parametrize(
    "retrieve",
    [
        lambda s, f: s._embedding_retrieval([0.1, 0.2], filters=f),
        lambda s, f: s._keyword_retrieval("q", filters=f),
        lambda s, f: s._hybrid_retrieval("q", [0.1, 0.2], alpha=0.5, filters=f),
    ],
    ids=["semantic", "keyword", "hybrid"],
)
def test_a_filter_group_without_conditions_searches_unfiltered(monkeypatch, retrieve):
    def sql_for(filters):
        store, cursor = _store_capturing_sql(monkeypatch)
        retrieve(store, filters)
        return cursor.execute.call_args.args[0].as_string(None), cursor.execute.call_args.args[1]

    assert sql_for({"operator": "AND", "conditions": []}) == sql_for(None)
