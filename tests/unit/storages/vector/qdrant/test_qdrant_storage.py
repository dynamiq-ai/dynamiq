from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest
from qdrant_client import QdrantClient
from qdrant_client.http import models as rest
from qdrant_client.http.exceptions import UnexpectedResponse

from dynamiq.storages.vector.exceptions import VectorStoreException
from dynamiq.storages.vector.qdrant.converters import convert_id
from dynamiq.storages.vector.qdrant.qdrant import QdrantVectorStore
from dynamiq.types import Document


def _qdrant_points(*original_ids):
    """Retrieve() stubs: points whose ids normalise (via convert_id) back to the originals."""
    return [SimpleNamespace(id=convert_id(_id)) for _id in original_ids]


@pytest.fixture
def mock_qdrant_client():
    return MagicMock()


@pytest.fixture
def qdrant_vector_store(mock_qdrant_client):
    with patch("qdrant_client.QdrantClient", return_value=mock_qdrant_client):
        return QdrantVectorStore(content_key="content")


def test_initialization(qdrant_vector_store):
    assert qdrant_vector_store.client is not None


def test_count_documents(qdrant_vector_store, mock_qdrant_client):
    mock_qdrant_client.count.return_value.count = 5
    assert qdrant_vector_store.count_documents() == 5


def test_filter_documents(qdrant_vector_store, mock_qdrant_client):
    mock_qdrant_client.scroll.return_value = ([], None)
    filters = {"operator": "==", "field": "field", "value": "value"}
    assert qdrant_vector_store.filter_documents(filters) == []


def test_write_documents(qdrant_vector_store, mock_documents):
    with patch.object(qdrant_vector_store, "_set_up_collection", return_value=None):
        assert qdrant_vector_store.write_documents(mock_documents) == 2


def test_replace_document_metadata(qdrant_vector_store, mock_qdrant_client):
    mock_qdrant_client.retrieve.return_value = _qdrant_points("1")
    qdrant_vector_store.replace_document_metadata("1", {"tags": ["x", "y"]})
    mock_qdrant_client.set_payload.assert_called_once_with(
        collection_name=qdrant_vector_store.index_name,
        payload={"metadata": {"tags": ["x", "y"]}},
        points=[convert_id("1")],
        wait=qdrant_vector_store.wait_result_from_api,
    )


def test_replace_document_metadata_multiple_ids(qdrant_vector_store, mock_qdrant_client):
    mock_qdrant_client.retrieve.return_value = _qdrant_points("1", "2")
    qdrant_vector_store.replace_document_metadata(["1", "2"], {"tags": ["x"]})
    mock_qdrant_client.set_payload.assert_called_once_with(
        collection_name=qdrant_vector_store.index_name,
        payload={"metadata": {"tags": ["x"]}},
        points=[convert_id("1"), convert_id("2")],
        wait=qdrant_vector_store.wait_result_from_api,
    )


def test_replace_document_metadata_missing_id_fails_fast(qdrant_vector_store, mock_qdrant_client):
    # Only "1" exists; "2" is missing -> raise before set_payload so nothing is written.
    mock_qdrant_client.retrieve.return_value = _qdrant_points("1")
    with pytest.raises(VectorStoreException, match="2"):
        qdrant_vector_store.replace_document_metadata(["1", "2"], {"tags": ["x"]})
    mock_qdrant_client.set_payload.assert_not_called()


def test_delete_documents_by_ids(qdrant_vector_store, mock_qdrant_client):
    document_ids = ["1", "2", "3"]
    qdrant_vector_store.delete_documents(document_ids=document_ids)
    mock_qdrant_client.delete.assert_called_once_with(
        collection_name=qdrant_vector_store.index_name,
        points_selector=[convert_id(_id) for _id in document_ids],
        wait=qdrant_vector_store.wait_result_from_api,
    )


def test_delete_all_documents(qdrant_vector_store, mock_qdrant_client):
    qdrant_vector_store.delete_documents(delete_all=True)
    mock_qdrant_client.delete_collection.assert_called_once_with(collection_name=qdrant_vector_store.index_name)


def test_delete_documents_raises_value_error(qdrant_vector_store):
    with pytest.raises(ValueError, match="Either `document_ids` or `delete_all` must be provided."):
        qdrant_vector_store.delete_documents()


def test_delete_documents_by_filters(qdrant_vector_store, mock_qdrant_client, mock_documents, mock_filters):
    with patch.object(qdrant_vector_store, "filter_documents", return_value=mock_documents):
        qdrant_vector_store.delete_documents_by_filters(mock_filters)
    mock_qdrant_client.delete.assert_called_once_with(
        collection_name=qdrant_vector_store.index_name,
        points_selector=[convert_id(doc.id) for doc in mock_documents],
        wait=qdrant_vector_store.wait_result_from_api,
    )


def test_delete_documents_by_filters_without_matches_deletes_nothing(qdrant_vector_store, mock_qdrant_client):
    with patch.object(qdrant_vector_store, "filter_documents", return_value=[]):
        qdrant_vector_store.delete_documents_by_filters({"field": "file_id", "operator": "in", "value": ["missing"]})

    mock_qdrant_client.delete.assert_not_called()


def test_creating_a_missing_collection_keeps_one_another_writer_created(qdrant_vector_store, mock_qdrant_client):
    mock_qdrant_client.collection_exists.side_effect = [False, True]
    mock_qdrant_client.create_collection.side_effect = UnexpectedResponse(409, "Conflict", b"", httpx.Headers())

    qdrant_vector_store._set_up_collection(
        "Docs",
        3,
        create_if_not_exist=True,
        recreate_collection=False,
        similarity="cosine",
        use_sparse_embeddings=False,
        sparse_idf=False,
    )

    mock_qdrant_client.delete_collection.assert_not_called()


def test_delete_documents_by_filters_raises_value_error(qdrant_vector_store):
    with pytest.raises(ValueError, match="No filters provided to delete documents."):
        qdrant_vector_store.delete_documents_by_filters(filters=None)


def test_delete_documents_by_file_id(qdrant_vector_store, mock_qdrant_client, mock_documents):
    file_id = "file_id"

    with patch.object(qdrant_vector_store, "filter_documents", return_value=mock_documents):
        qdrant_vector_store.delete_documents_by_file_id(file_id)
    mock_qdrant_client.delete.assert_called_once_with(
        collection_name=qdrant_vector_store.index_name,
        points_selector=[convert_id(doc.id) for doc in mock_documents],
        wait=qdrant_vector_store.wait_result_from_api,
    )


def test_get_documents_generator(qdrant_vector_store, mock_qdrant_client):
    mock_qdrant_client.scroll.return_value = ([], None)
    generator = qdrant_vector_store.get_documents_generator()
    assert list(generator) == []


def test_list_documents(qdrant_vector_store, mock_qdrant_client):
    mock_qdrant_client.scroll.return_value = ([], None)
    assert qdrant_vector_store.list_documents() == []


def test_get_documents_by_id(qdrant_vector_store, mock_qdrant_client):
    mock_qdrant_client.retrieve.return_value = []
    assert qdrant_vector_store.get_documents_by_id(["1"]) == []


def test_query_by_embedding(qdrant_vector_store, mock_qdrant_client):
    query_embedding = [0.1, 0.2, 0.3]
    mock_qdrant_client.query_points.return_value.points = []
    assert qdrant_vector_store._query_by_embedding(query_embedding) == []


def test_get_distance(qdrant_vector_store):
    assert qdrant_vector_store.get_distance("cosine") == rest.Distance.COSINE


def test_create_payload_index(qdrant_vector_store, mock_qdrant_client):
    qdrant_vector_store._create_payload_index("collection", [{"field_name": "field", "field_schema": "schema"}])
    mock_qdrant_client.create_payload_index.assert_called_once()


def test_set_up_collection(qdrant_vector_store, mock_qdrant_client):
    mock_qdrant_client.collection_exists.return_value = False
    qdrant_vector_store._set_up_collection("collection", 128, True, False, "cosine", False, False)
    mock_qdrant_client.create_collection.assert_called_once()


def test_recreate_collection(qdrant_vector_store, mock_qdrant_client):
    qdrant_vector_store.recreate_collection("collection", rest.Distance.COSINE, 128)
    mock_qdrant_client.create_collection.assert_called_once()


def test_handle_duplicate_documents(qdrant_vector_store):
    documents = [Document(id="1", content="Document 1")]
    assert qdrant_vector_store._handle_duplicate_documents(documents) == documents


def test_drop_duplicate_documents(qdrant_vector_store):
    documents = [Document(id="1", content="Document 1"), Document(id="1", content="Document 1")]
    assert qdrant_vector_store._drop_duplicate_documents(documents) == [documents[0]]


def test_write_and_query_against_local_qdrant():
    store = QdrantVectorStore(
        client=QdrantClient(location=":memory:"), index_name="docs", dimension=3, create_if_not_exist=True
    )
    store.write_documents(
        [
            Document(id="1", content="tea", embedding=[1.0, 0.0, 0.0]),
            Document(id="2", content="chess", embedding=[0.0, 1.0, 0.0]),
        ]
    )

    assert store.count_documents() == 2
    assert [document.content for document in store._query_by_embedding([1.0, 0.1, 0.0], top_k=1)] == ["tea"]


def test_write_after_delete_all_without_create_if_not_exist():
    client = QdrantClient(location=":memory:")
    client.create_collection("docs", vectors_config=rest.VectorParams(size=3, distance=rest.Distance.COSINE))
    store = QdrantVectorStore(client=client, index_name="docs", dimension=3)
    store.write_documents([Document(id="1", content="tea", embedding=[1.0, 0.0, 0.0])])

    store.delete_documents(delete_all=True)

    assert store.count_documents() == 0
    assert store.write_documents([Document(id="2", content="chess", embedding=[0.0, 1.0, 0.0])]) == 1


def test_delete_all_documents_restores_payload_indexes(mock_qdrant_client):
    store = QdrantVectorStore(
        client=mock_qdrant_client,
        payload_fields_to_index=[{"field_name": "metadata.user_id", "field_schema": "keyword"}],
    )

    store.delete_documents(delete_all=True)

    mock_qdrant_client.create_collection.assert_called_once()
    mock_qdrant_client.create_payload_index.assert_called_once()


def test_delete_all_documents_does_not_copy_init_from(mock_qdrant_client):
    store = QdrantVectorStore(client=mock_qdrant_client, init_from={"collection": "source"})

    store.delete_documents(delete_all=True)

    assert "init_from" not in mock_qdrant_client.create_collection.call_args.kwargs


FILE_IDS = {
    "a": "report-2024",
    "b": "report-2024-v2",
    "c": "REPORT-2024",
    "d": "2024 report",
    "e": "2024 report final",
}


@pytest.fixture
def local_store_with_file_ids():
    store = QdrantVectorStore(
        client=QdrantClient(location=":memory:"), index_name="docs", dimension=3, create_if_not_exist=True
    )
    store.write_documents(
        [
            Document(id=doc_id, content=doc_id, metadata={"file_id": file_id}, embedding=[1.0, 0.0, 0.0])
            for doc_id, file_id in FILE_IDS.items()
        ]
    )
    return store


def _sorted_ids(documents):
    return sorted(document.id for document in documents)


@pytest.mark.parametrize(
    "operator, value, expected_ids",
    [
        ("==", "report-2024", ["a"]),
        ("==", "2024 report", ["d"]),
        ("in", ["report-2024", "2024 report"], ["a", "d"]),
        ("!=", "report-2024", ["b", "c", "d", "e"]),
        ("!=", "2024 report", ["a", "b", "c", "e"]),
        ("not in", ["report-2024", "2024 report"], ["b", "c", "e"]),
    ],
)
def test_string_filters_match_whole_values(local_store_with_file_ids, operator, value, expected_ids):
    documents = local_store_with_file_ids.filter_documents({"field": "file_id", "operator": operator, "value": value})

    assert _sorted_ids(documents) == expected_ids


def test_filter_documents_by_field_value_pairs(local_store_with_file_ids):
    documents = local_store_with_file_ids.filter_documents({"file_id": ["report-2024", "2024 report"]})

    assert _sorted_ids(documents) == ["a", "d"]


def test_delete_documents_by_file_ids_keeps_other_files(local_store_with_file_ids):
    local_store_with_file_ids.delete_documents_by_file_ids(["report-2024", "2024 report"])

    assert _sorted_ids(local_store_with_file_ids.list_documents()) == ["b", "c", "e"]


def test_delete_documents_by_file_id_keeps_other_files(local_store_with_file_ids):
    local_store_with_file_ids.delete_documents_by_file_id("2024 report")

    assert _sorted_ids(local_store_with_file_ids.list_documents()) == ["a", "b", "c", "e"]


def test_write_documents_without_embeddings_raises_and_writes_nothing():
    store = QdrantVectorStore(
        client=QdrantClient(location=":memory:"), index_name="docs", dimension=3, create_if_not_exist=True
    )
    documents = [Document(id="embedded", content="tea", embedding=[1.0, 0.0, 0.0])]
    documents += [Document(id=f"plain-{number}", content="chess") for number in range(12)]

    with pytest.raises(ValueError, match="12 document") as error:
        store.write_documents(documents)

    assert "plain-0" in str(error.value)
    assert "plain-9" in str(error.value)
    assert "plain-10" not in str(error.value)
    assert "and 2 more" in str(error.value)
    assert store.count_documents() == 0


def test_delete_documents_by_a_native_qdrant_filter(local_store_with_file_ids):
    native = rest.Filter(must=[rest.FieldCondition(key="metadata.file_id", match=rest.MatchValue(value="report-2024"))])

    local_store_with_file_ids.delete_documents_by_filters(native)

    assert _sorted_ids(local_store_with_file_ids.filter_documents()) == ["b", "c", "d", "e"]
