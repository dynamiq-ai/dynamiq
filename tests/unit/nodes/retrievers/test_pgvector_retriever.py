from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

from dynamiq import Workflow
from dynamiq.components.retrievers.pgvector import PGVectorDocumentRetriever as PGVectorDocumentRetrieverComponent
from dynamiq.connections import PostgreSQL
from dynamiq.connections.managers import ConnectionManager
from dynamiq.flows import Flow
from dynamiq.nodes.retrievers.base import RetrieverInputSchema
from dynamiq.nodes.retrievers.pgvector import PGVectorDocumentRetriever
from dynamiq.runnables import RunnableConfig
from dynamiq.storages.vector import PGVectorStore
from dynamiq.storages.vector.pgvector.pgvector import PGVectorIndexMethod, PGVectorVectorFunction


@pytest.fixture
def mock_pg_vector_store():
    mock_store = MagicMock(spec=PGVectorStore)
    mock_store.client = MagicMock()
    mock_store.vector_function = PGVectorVectorFunction.COSINE_SIMILARITY
    return mock_store


@pytest.fixture(autouse=True)
def mock_pgvector_connect():
    with patch("dynamiq.connections.connections.PostgreSQL.connect", return_value=MagicMock()) as mock_connect:
        yield mock_connect


@pytest.fixture
def pgvector_document_retriever(mock_pg_vector_store):
    retriever = PGVectorDocumentRetriever(vector_store=mock_pg_vector_store)
    return retriever


@patch.object(PGVectorDocumentRetriever, "connect_to_vector_store")
def test_initialization_with_defaults(mock_connect_to_vector_store):
    mock_pg_vector_store = MagicMock(spec=PGVectorStore)
    mock_connect_to_vector_store.return_value = mock_pg_vector_store
    mock_pg_vector_store.vector_function = PGVectorVectorFunction.COSINE_SIMILARITY

    retriever = PGVectorDocumentRetriever()

    mock_connect_to_vector_store.assert_called_once()
    assert retriever.vector_store == mock_pg_vector_store


def test_initialization_with_vector_store(mock_pg_vector_store):
    retriever = PGVectorDocumentRetriever(vector_store=mock_pg_vector_store)
    assert retriever.vector_store == mock_pg_vector_store
    assert retriever.connection is None


def test_vector_store_cls(pgvector_document_retriever):
    assert pgvector_document_retriever.vector_store_cls == PGVectorStore


def test_to_dict_exclude_params(pgvector_document_retriever):
    exclude_params = pgvector_document_retriever.to_dict_exclude_params
    assert "document_retriever" in exclude_params


def test_init_components(pgvector_document_retriever, mock_pg_vector_store):
    connection_manager = MagicMock(spec=ConnectionManager)
    pgvector_document_retriever.init_components(connection_manager)
    assert isinstance(
        pgvector_document_retriever.document_retriever,
        PGVectorDocumentRetrieverComponent,
    )
    assert pgvector_document_retriever.document_retriever.vector_store == mock_pg_vector_store


def test_execute(pgvector_document_retriever):
    input_data = RetrieverInputSchema(embedding=[0.1, 0.2, 0.3], filters={"field": "value"}, top_k=5)
    config = RunnableConfig(callbacks=[])

    mock_output = {"documents": [{"id": "1", "content": "Document 1"}]}
    pgvector_document_retriever.document_retriever = MagicMock(spec=PGVectorDocumentRetrieverComponent)
    pgvector_document_retriever.document_retriever.run.return_value = mock_output

    result = pgvector_document_retriever.execute(input_data, config)

    pgvector_document_retriever.document_retriever.run.assert_called_once_with(
        input_data.embedding,
        filters=input_data.filters,
        top_k=input_data.top_k,
        content_key=None,
        embedding_key=None,
        query=None,
        alpha=0.5,
        similarity_threshold=None,
    )

    assert result == {"documents": mock_output["documents"]}


def test_execute_hybrid(pgvector_document_retriever):
    input_data = RetrieverInputSchema(embedding=[0.1, 0.2, 0.3], query="query", filters={"field": "value"}, top_k=5)
    config = RunnableConfig(callbacks=[])

    mock_output = {"documents": [{"id": "1", "content": "Document 1"}]}
    pgvector_document_retriever.document_retriever = MagicMock(spec=PGVectorDocumentRetrieverComponent)
    pgvector_document_retriever.document_retriever.run.return_value = mock_output

    result = pgvector_document_retriever.execute(input_data, config)

    pgvector_document_retriever.document_retriever.run.assert_called_once_with(
        input_data.embedding,
        filters=input_data.filters,
        top_k=input_data.top_k,
        content_key=None,
        embedding_key=None,
        query=input_data.query,
        alpha=0.5,
        similarity_threshold=None,
    )

    assert result == {"documents": mock_output["documents"]}


def test_execute_preserves_zero_alpha(pgvector_document_retriever):
    input_data = RetrieverInputSchema(
        embedding=[0.1, 0.2, 0.3],
        query="query",
        filters={"field": "value"},
        top_k=5,
        alpha=0.0,
    )
    config = RunnableConfig(callbacks=[])

    mock_output = {"documents": [{"id": "1", "content": "Document 1"}]}
    pgvector_document_retriever.document_retriever = MagicMock(spec=PGVectorDocumentRetrieverComponent)
    pgvector_document_retriever.document_retriever.run.return_value = mock_output

    result = pgvector_document_retriever.execute(input_data, config)

    pgvector_document_retriever.document_retriever.run.assert_called_once_with(
        input_data.embedding,
        filters=input_data.filters,
        top_k=input_data.top_k,
        content_key=None,
        embedding_key=None,
        query=input_data.query,
        alpha=0.0,
        similarity_threshold=None,
    )

    assert result == {"documents": mock_output["documents"]}


def test_component_defaults_none_alpha_to_balanced_hybrid(mock_pg_vector_store):
    mock_pg_vector_store._hybrid_retrieval.return_value = []
    retriever = PGVectorDocumentRetrieverComponent(vector_store=mock_pg_vector_store)

    result = retriever.run(query_embedding=[0.1, 0.2, 0.3], query="query", alpha=None)

    mock_pg_vector_store._hybrid_retrieval.assert_called_once()
    assert mock_pg_vector_store._hybrid_retrieval.call_args.kwargs["alpha"] == 0.5
    assert result == {"documents": []}


def test_execute_with_missing_embedding_key(pgvector_document_retriever):
    config = RunnableConfig(callbacks=[])

    with pytest.raises(ValidationError):
        pgvector_document_retriever.execute(RetrieverInputSchema(), config)


def test_execute_with_default_filters_and_top_k(pgvector_document_retriever):
    input_data = RetrieverInputSchema(embedding=[0.1, 0.2, 0.3])
    config = RunnableConfig(callbacks=[])

    mock_output = {"documents": [{"id": "1", "content": "Document 1"}]}
    pgvector_document_retriever.document_retriever = MagicMock(spec=PGVectorDocumentRetrieverComponent)
    pgvector_document_retriever.document_retriever.run.return_value = mock_output

    result = pgvector_document_retriever.execute(input_data, config)

    pgvector_document_retriever.document_retriever.run.assert_called_once_with(
        input_data.embedding,
        filters=pgvector_document_retriever.filters,
        top_k=pgvector_document_retriever.top_k,
        content_key=None,
        embedding_key=None,
        query=None,
        alpha=0.5,
        similarity_threshold=None,
    )

    assert result == {"documents": mock_output["documents"]}


def test_language_and_index_method_reach_the_store_and_survive_a_yaml_round_trip(tmp_path):
    retriever = PGVectorDocumentRetriever(
        id="retriever",
        connection=PostgreSQL(host="db", user="u", password="p", database="d"),
        table_name="docs",
        dimension=2,
        language="german",
        index_method=PGVectorIndexMethod.HNSW,
    )
    yaml_path = tmp_path / "workflow.yaml"
    Workflow(flow=Flow(nodes=[retriever])).to_yaml_file(yaml_path)
    loaded = Workflow.from_yaml_file(str(yaml_path), init_components=True).flow.nodes[0]

    for node in (retriever, loaded):
        # The language stems keyword queries, and the index method picks the search parameter set per query.
        assert node.vector_store.language == "german"
        assert node.vector_store.index_method == PGVectorIndexMethod.HNSW
