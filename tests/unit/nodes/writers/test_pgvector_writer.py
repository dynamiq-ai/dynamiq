from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

from dynamiq import Workflow
from dynamiq.connections import PostgreSQL
from dynamiq.flows import Flow
from dynamiq.nodes.retrievers.pgvector import PGVectorDocumentRetriever
from dynamiq.nodes.writers.base import WriterInputSchema
from dynamiq.nodes.writers.pgvector import PGVectorDocumentWriter
from dynamiq.runnables import RunnableConfig
from dynamiq.storages.vector.base import BaseWriterVectorStoreParams
from dynamiq.storages.vector.pgvector.pgvector import PGVectorIndexMethod, PGVectorStore


@pytest.fixture
def mock_pgvector_vector_store():
    mock_store = MagicMock(spec=PGVectorStore)
    mock_store.write_documents.return_value = 2
    mock_store.client = MagicMock()
    return mock_store


@pytest.fixture
def pgvector_document_writer(mock_pgvector_vector_store):
    writer = PGVectorDocumentWriter(vector_store=mock_pgvector_vector_store)
    return writer


def test_initialization_with_vector_store(mock_pgvector_vector_store):
    writer = PGVectorDocumentWriter(vector_store=mock_pgvector_vector_store)
    assert writer.vector_store == mock_pgvector_vector_store


def test_vector_store_cls(pgvector_document_writer):
    assert pgvector_document_writer.vector_store_cls == PGVectorStore
    assert isinstance(pgvector_document_writer.vector_store, PGVectorStore)


def test_vector_store_params(pgvector_document_writer):
    expected_store_params = BaseWriterVectorStoreParams.model_fields

    with patch.object(pgvector_document_writer, "client", new_callable=MagicMock):
        params = pgvector_document_writer.vector_store_params
        for store_param in expected_store_params:
            assert store_param in params


def test_execute(pgvector_document_writer, mock_pgvector_vector_store):
    input_data = WriterInputSchema(
        documents=[
            {"id": "1", "content": "Document 1", "embedding": [0.1, 0.2, 0.3]},
            {"id": "2", "content": "Document 2", "embedding": [0.4, 0.5, 0.6]},
        ]
    )
    config = RunnableConfig(callbacks=[])

    result = pgvector_document_writer.execute(input_data, config)

    mock_pgvector_vector_store.write_documents.assert_called_once_with(
        input_data.documents, content_key=None, embedding_key=None
    )

    assert result == {"upserted_count": 2}


def test_execute_with_missing_documents_key(pgvector_document_writer):
    config = RunnableConfig(callbacks=[])

    with pytest.raises(ValidationError):
        pgvector_document_writer.execute(WriterInputSchema(), config)


def test_language_and_index_method_reach_the_store_and_survive_a_yaml_round_trip(tmp_path):
    with patch("dynamiq.connections.connections.PostgreSQL.connect", return_value=MagicMock()):
        writer = PGVectorDocumentWriter(
            id="writer",
            connection=PostgreSQL(host="db", user="u", password="p", database="d"),
            table_name="docs",
            dimension=2,
            language="german",
            index_method=PGVectorIndexMethod.HNSW,
        )
        yaml_path = tmp_path / "workflow.yaml"
        Workflow(flow=Flow(nodes=[writer])).to_yaml_file(yaml_path)
        loaded = Workflow.from_yaml_file(str(yaml_path), init_components=True).flow.nodes[0]

    for node in (writer, loaded):
        assert node.vector_store.language == "german"
        assert node.vector_store.index_method == PGVectorIndexMethod.HNSW


def test_writers_of_different_tables_give_their_vector_indexes_different_names():
    with patch("dynamiq.connections.connections.PostgreSQL.connect", return_value=MagicMock()):
        index_names = {
            PGVectorDocumentWriter(
                connection=PostgreSQL(host="db", user="u", password="p", database="d"),
                table_name=table_name,
                dimension=2,
                index_method=PGVectorIndexMethod.HNSW,
            ).vector_store.index_name
            for table_name in ("docs_a", "docs_b")
        }

    # An index name is unique in its schema, so CREATE INDEX IF NOT EXISTS would skip the second table's index.
    assert len(index_names) == 2


def test_index_name_default_saved_by_older_workflows_still_names_the_index_after_its_table():
    with patch("dynamiq.connections.connections.PostgreSQL.connect", return_value=MagicMock()):
        index_names = {
            PGVectorDocumentWriter(
                connection=PostgreSQL(host="db", user="u", password="p", database="d"),
                table_name=table_name,
                dimension=2,
                index_method=PGVectorIndexMethod.HNSW,
                index_name="default",
            ).vector_store.index_name
            for table_name in ("docs_a", "docs_b")
        }

    assert len(index_names) == 2


def test_unset_index_name_is_left_out_of_the_saved_node_for_earlier_versions_to_load():
    # Earlier versions type index_name as a string and fail to load a workflow that saved it as null.
    with patch("dynamiq.connections.connections.PostgreSQL.connect", return_value=MagicMock()):
        connection = PostgreSQL(host="db", user="u", password="p", database="d")
        nodes = [PGVectorDocumentWriter(connection=connection), PGVectorDocumentRetriever(connection=connection)]
        named = PGVectorDocumentWriter(connection=connection, index_name="docs_vectors")

    assert all("index_name" not in node.to_dict() for node in nodes)
    assert named.to_dict()["index_name"] == "docs_vectors"
