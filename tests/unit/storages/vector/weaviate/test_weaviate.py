from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest
from weaviate.classes.config import DataType, Tokenization, Vectorizers
from weaviate.exceptions import UnexpectedStatusCodeError
from weaviate.util import generate_uuid5

from dynamiq.nodes.dry_run import DryRunMixin
from dynamiq.storages.vector.exceptions import VectorStoreException
from dynamiq.storages.vector.policies import DuplicatePolicy
from dynamiq.storages.vector.weaviate.weaviate import WeaviateVectorStore
from dynamiq.types import Document


@pytest.mark.parametrize(
    "name",
    [
        "ValidName",
        "A",
        "ABC_123",
        "Z_MyCollection",
    ],
)
def test_valid_collection_names(name: str) -> None:
    assert WeaviateVectorStore.is_valid_collection_name(name) is True


@pytest.mark.parametrize(
    "name",
    [
        "",  # empty string
        "invalid",  # does not start with uppercase
        "123ABC",  # starts with a digit
        "_ABC",  # starts with underscore
        "A!B",  # invalid character
        "A-Collection",  # contains a hyphen which is not allowed
    ],
)
def test_invalid_collection_names(name: str) -> None:
    assert WeaviateVectorStore.is_valid_collection_name(name) is False


@pytest.mark.parametrize(
    "input_name, expected",
    [
        ("a", "A"),
        ("default", "Default"),
        ("ValidIndex", "ValidIndex"),
    ],
)
def test_fix_and_validate_index_name(input_name: str, expected: str) -> None:
    fixed = WeaviateVectorStore._fix_and_validate_index_name(input_name)
    assert fixed == expected


@pytest.mark.parametrize(
    "name",
    [
        "validProperty",
        "valid_property",
        "ValidProperty",
        "_property",
        "a",
        "a_1_2_3",
        "_underscore_first",
    ],
)
def test_valid_property_names(name: str) -> None:
    """Test that valid property names are correctly identified."""
    assert WeaviateVectorStore.is_valid_property_name(name) is True


@pytest.mark.parametrize(
    "name",
    [
        "",  # empty string
        "1property",  # starts with a digit
        "property-name",  # contains a hyphen
        "property.name",  # contains a period
        "property name",  # contains a space
        "$property",  # starts with special character
        "property!",  # contains special character
        "property@name",  # contains special character
    ],
)
def test_invalid_property_names(name: str) -> None:
    """Test that invalid property names are correctly identified."""
    assert WeaviateVectorStore.is_valid_property_name(name) is False


def test_get_query_properties_includes_searchable_metadata_fields() -> None:
    store = WeaviateVectorStore.__new__(WeaviateVectorStore)
    store.content_key = "content"
    properties = [
        SimpleNamespace(name="content", data_type=DataType.TEXT, index_searchable=True),
        SimpleNamespace(name="filename", data_type=DataType.TEXT, index_searchable=True),
        SimpleNamespace(name="file_name", data_type=DataType.TEXT, index_searchable=True),
        SimpleNamespace(name="file_path", data_type=DataType.TEXT, index_searchable=True),
        SimpleNamespace(name="dynamiq_item_source_provider_title", data_type=DataType.TEXT, index_searchable=True),
        SimpleNamespace(name="file_content_hash", data_type=DataType.TEXT, index_searchable=True),
    ]

    assert store._get_query_properties(properties) == [
        "content",
        "filename",
        "file_name",
        "file_path",
        "dynamiq_item_source_provider_title",
    ]


def test_get_query_properties_excludes_uuid_and_non_searchable_properties() -> None:
    store = WeaviateVectorStore.__new__(WeaviateVectorStore)
    store.content_key = "content"
    properties = [
        SimpleNamespace(name="content", data_type=DataType.TEXT, index_searchable=True),
        SimpleNamespace(name="source", data_type=DataType.UUID, index_searchable=False),
        SimpleNamespace(name="title", data_type=DataType.TEXT, index_searchable=False),
        SimpleNamespace(name="url", data_type=DataType.TEXT, index_searchable=True),
    ]

    assert store._get_query_properties(properties) == ["content", "url"]


def test_get_query_properties_does_not_fallback_to_non_searchable_content() -> None:
    store = WeaviateVectorStore.__new__(WeaviateVectorStore)
    store.content_key = "content"
    properties = [SimpleNamespace(name="content", data_type=DataType.TEXT, index_searchable=False)]

    assert store._get_query_properties(properties) == []


def test_to_document_does_not_mutate_weaviate_properties() -> None:
    store = WeaviateVectorStore.__new__(WeaviateVectorStore)
    store.content_key = "content"
    properties = {"_original_id": "doc-1", "content": "Body", "filename": "guide.md"}
    data = SimpleNamespace(properties=properties, vector=None, metadata=None)

    document = store._to_document(data)

    assert document.content == "Body"
    assert properties == {"_original_id": "doc-1", "content": "Body", "filename": "guide.md"}


def test_hybrid_retrieval_forwards_custom_content_key_to_document_conversion() -> None:
    store = WeaviateVectorStore.__new__(WeaviateVectorStore)
    store.content_key = "content"
    store.alpha = 0.5

    collection_properties = [
        SimpleNamespace(name="custom_content", data_type=DataType.TEXT, index_searchable=True),
        SimpleNamespace(name="file_name", data_type=DataType.TEXT, index_searchable=True),
        SimpleNamespace(name="source", data_type=DataType.UUID, index_searchable=False),
    ]
    result_object = SimpleNamespace(objects=[SimpleNamespace(properties={"_original_id": "1", "custom_content": "ok"})])
    store._collection = MagicMock()
    store._collection.config.get.return_value.properties = collection_properties
    store._collection.query.hybrid.return_value = result_object
    store._to_document = MagicMock(return_value=Document(content="ok"))

    docs = store._hybrid_retrieval(
        query_embedding=[0.1, 0.2],
        query="Ticket #5485",
        top_k=1,
        content_key="custom_content",
    )

    assert len(docs) == 1
    assert docs[0].content == "ok"
    store._to_document.assert_called_once_with(result_object.objects[0], content_key="custom_content")
    store._collection.query.hybrid.assert_called_once()
    assert store._collection.query.hybrid.call_args.kwargs["query_properties"] == ["custom_content", "file_name"]


def test_get_documents_by_id_fetches_by_generated_uuid() -> None:
    from weaviate.util import generate_uuid5

    store = WeaviateVectorStore.__new__(WeaviateVectorStore)
    store.content_key = "content"

    collection_properties = [
        SimpleNamespace(name="content"),
        SimpleNamespace(name="file_name"),
    ]
    result_object = SimpleNamespace(objects=[SimpleNamespace(properties={"_original_id": "1", "content": "ok"})])
    store._collection = MagicMock()
    store._collection.config.get.return_value.properties = collection_properties
    store._collection.query.fetch_objects.return_value = result_object
    store._to_document = MagicMock(return_value=Document(content="ok"))

    docs = store.get_documents_by_id(["1", "2"], content_key="content")

    assert len(docs) == 1
    assert docs[0].content == "ok"
    store._to_document.assert_called_once_with(result_object.objects[0], content_key="content")

    call_kwargs = store._collection.query.fetch_objects.call_args.kwargs
    assert call_kwargs["include_vector"] is False
    assert call_kwargs["limit"] == 2
    assert call_kwargs["return_properties"] == ["content", "file_name"]
    # ids are resolved to the same deterministic UUIDs used by the write/delete paths
    filter_ids = call_kwargs["filters"].value
    assert set(filter_ids) == {generate_uuid5("1"), generate_uuid5("2")}


def test_get_documents_by_id_empty_returns_empty_without_query() -> None:
    store = WeaviateVectorStore.__new__(WeaviateVectorStore)
    store.content_key = "content"
    store._collection = MagicMock()

    assert store.get_documents_by_id([]) == []
    store._collection.query.fetch_objects.assert_not_called()


def test_get_documents_by_id_chunks_large_batches(monkeypatch) -> None:
    # A batch larger than DEFAULT_QUERY_LIMIT must be split into multiple capped fetches, not one
    # oversized call that could hit Weaviate's max-results cap. Patch the limit small to keep it fast.
    import dynamiq.storages.vector.weaviate.weaviate as weaviate_mod

    monkeypatch.setattr(weaviate_mod, "DEFAULT_QUERY_LIMIT", 2)

    store = WeaviateVectorStore.__new__(WeaviateVectorStore)
    store.content_key = "content"
    store._collection = MagicMock()
    store._collection.config.get.return_value.properties = [SimpleNamespace(name="content")]
    store._to_document = lambda obj, content_key=None: Document(content=str(obj))

    # Echo each chunk's ids back as its objects so we can verify chunk sizes and full accumulation.
    store._collection.query.fetch_objects.side_effect = lambda **kwargs: SimpleNamespace(
        objects=list(kwargs["filters"].value)
    )

    docs = store.get_documents_by_id(["1", "2", "3", "4", "5"])

    calls = store._collection.query.fetch_objects.call_args_list
    # 5 ids, chunk size 2 -> 3 calls of sizes 2, 2, 1
    assert [len(c.kwargs["filters"].value) for c in calls] == [2, 2, 1]
    # each call's limit matches its chunk size (never the full 5, never > DEFAULT_QUERY_LIMIT)
    assert all(c.kwargs["limit"] == len(c.kwargs["filters"].value) for c in calls)
    assert len(docs) == 5


@patch("dynamiq.storages.vector.weaviate.weaviate.Weaviate")
def test_to_data_object_with_valid_properties(mock_weaviate):
    """Test the _to_data_object method with valid property names."""
    # Bypass the initialization that connects to Weaviate
    store = WeaviateVectorStore.__new__(WeaviateVectorStore)

    store.content_key = "content"

    doc = Document(
        content="Test content",
        document_id="test_id_1",
        metadata={
            "validProperty": "value1",
            "valid_property": "value2",
            "_property": "value3",
            "anotherValid_1_2_3": 123,
        },
        embedding=[0.1, 0.2, 0.3],
    )

    data_obj = store._to_data_object(doc)

    assert data_obj["validProperty"] == "value1"
    assert data_obj["valid_property"] == "value2"
    assert data_obj["_property"] == "value3"
    assert data_obj["anotherValid_1_2_3"] == 123
    assert "embedding" not in data_obj
    assert "metadata" not in data_obj


@patch("dynamiq.storages.vector.weaviate.weaviate.Weaviate")
def test_to_data_object_with_invalid_properties(mock_weaviate):
    """Test the _to_data_object method with invalid property names."""
    # Bypass the initialization that connects to Weaviate
    store = WeaviateVectorStore.__new__(WeaviateVectorStore)

    store.content_key = "content"

    doc = Document(
        content="Test content",
        document_id="test_id_2",
        metadata={
            "valid_property": "value1",
            "1invalid_property": "value2",  # Starts with a number
            "invalid-property": "value3",  # Contains a hyphen
        },
        embedding=[0.1, 0.2, 0.3],
    )

    with pytest.raises(ValueError) as excinfo:
        store._to_data_object(doc)

    assert "Invalid property name" in str(excinfo.value)
    assert "1invalid_property" in str(excinfo.value)


def test_deletes_repeat_past_the_server_limit_of_one_call() -> None:
    store = WeaviateVectorStore.__new__(WeaviateVectorStore)
    store._collection = MagicMock()
    store._collection.data.delete_many.side_effect = [
        SimpleNamespace(successful=10_000, failed=0),
        SimpleNamespace(successful=500, failed=0),
        SimpleNamespace(successful=0, failed=0),
    ]

    store.delete_documents_by_filters({"field": "file_id", "operator": "==", "value": "f1"})

    assert store._collection.data.delete_many.call_count == 3


def test_deletes_that_leave_objects_raise() -> None:
    store = WeaviateVectorStore.__new__(WeaviateVectorStore)
    store._collection = MagicMock()
    # A read-only shard, as Weaviate sets under disk pressure, fails every delete.
    store._collection.data.delete_many.return_value = SimpleNamespace(successful=0, failed=1, matches=20)

    with pytest.raises(VectorStoreException, match="failed to delete 20 objects"):
        store.delete_documents_by_filters({"field": "file_id", "operator": "==", "value": "f1"})


def test_delete_all_of_an_empty_collection_deletes_nothing() -> None:
    store = WeaviateVectorStore.__new__(WeaviateVectorStore)
    store._collection = MagicMock()
    store._collection.iterator.return_value = []

    store.delete_documents(delete_all=True)

    store._collection.data.delete_many.assert_not_called()


def test_batch_write_reports_its_own_failures_when_clones_share_a_collection() -> None:
    store = WeaviateVectorStore.__new__(WeaviateVectorStore)
    store._collection = MagicMock()
    store._tenant_name = None
    store._to_data_object = MagicMock(return_value={})
    # Another batch on the shared client or the shared collection object replaced their results.
    store.client = MagicMock()
    store.client.batch.failed_objects = []
    store._collection.batch.failed_objects = []
    handle = store.client.collections.get.return_value
    batch = handle.batch.dynamic.return_value.__enter__.return_value
    batch.number_errors = 1
    failed = SimpleNamespace(object_=SimpleNamespace(properties={"_original_id": "doc-1"}, uuid="u1"), message="boom")
    handle.batch.failed_objects = [failed]

    with pytest.raises(VectorStoreException, match="doc-1"):
        store._batch_write([Document(id="doc-1", content="text", embedding=[0.1])])


def test_collection_created_by_another_writer_is_used() -> None:
    store = WeaviateVectorStore.__new__(WeaviateVectorStore)
    store.content_key = "content"
    store.client = MagicMock()
    response = httpx.Response(422, json={"error": [{"message": "class name Docs already exists"}]})
    store.client.collections.create.side_effect = UnexpectedStatusCodeError(
        "Collection may not have been created", response
    )
    store.client.collections.exists.return_value = True

    assert store._create_collection("Docs", tenant_name=None) is False


def test_collection_name_that_differs_only_in_case_raises() -> None:
    store = WeaviateVectorStore.__new__(WeaviateVectorStore)
    store.content_key = "content"
    store.client = MagicMock()
    response = httpx.Response(422, json={"error": [{"message": 'class already exists: found similar class "Docs"'}]})
    store.client.collections.create.side_effect = UnexpectedStatusCodeError(
        "Collection may not have been created", response
    )
    store.client.collections.exists.return_value = False

    with pytest.raises(UnexpectedStatusCodeError):
        store._create_collection("DOcs", tenant_name=None)


def test_created_collection_compares_ids_whole() -> None:
    store = WeaviateVectorStore.__new__(WeaviateVectorStore)
    store.content_key = "content"
    store.client = MagicMock()

    store._create_collection("Docs", tenant_name=None)

    properties = {prop.name: prop for prop in store.client.collections.create.call_args.kwargs["properties"]}
    assert properties["file_id"].dataType == DataType.TEXT
    assert properties["file_id"].tokenization == Tokenization.FIELD
    assert properties["_original_id"].tokenization == Tokenization.FIELD


class WordTokenizedCollection:
    """Stands in for a collection whose file_id property Weaviate created on the first write.

    Such a property is tokenized into words, so a file_id filter for "report-2024" matches every object below: each
    stored file id holds the words "report" and "2024". Filters on object ids match those ids.
    """

    def __init__(self, file_ids: dict[str, str]):
        self.objects = {generate_uuid5(doc_id): file_id for doc_id, file_id in file_ids.items()}
        self.query = MagicMock()
        self.query.fetch_objects.side_effect = self._fetch_objects
        self.data = MagicMock()
        self.data.delete_many.side_effect = self._delete_many

    def _fetch_objects(self, **kwargs):
        return SimpleNamespace(
            objects=[
                SimpleNamespace(uuid=uuid, properties={"file_id": file_id}) for uuid, file_id in self.objects.items()
            ]
        )

    def _delete_many(self, where):
        if getattr(where, "target", None) == "_id":
            matched = [uuid for uuid in where.value if uuid in self.objects]
        else:
            matched = list(self.objects)
        for uuid in matched:
            del self.objects[uuid]
        return SimpleNamespace(successful=len(matched), failed=0, matches=len(matched))


FILE_IDS = {"a": "report-2024", "b": "report-2024-v2", "c": "REPORT-2024", "d": "2024 report"}


@pytest.mark.parametrize(
    "delete",
    [
        pytest.param(lambda store: store.delete_documents_by_file_id("report-2024"), id="one-file-id"),
        pytest.param(lambda store: store.delete_documents_by_file_ids(["report-2024"]), id="file-ids"),
    ],
)
def test_file_id_deletes_keep_documents_of_other_files(delete) -> None:
    store = WeaviateVectorStore.__new__(WeaviateVectorStore)
    store._collection = WordTokenizedCollection(FILE_IDS)

    delete(store)

    assert sorted(store._collection.objects.values()) == ["2024 report", "REPORT-2024", "report-2024-v2"]


def test_file_id_deletes_go_in_batches() -> None:
    store = WeaviateVectorStore.__new__(WeaviateVectorStore)
    store._collection = WordTokenizedCollection(FILE_IDS)

    store.delete_documents_by_file_ids(["report-2024", "2024 report", "other"], batch_size=2)

    assert store._collection.query.fetch_objects.call_count == 2
    assert sorted(store._collection.objects.values()) == ["REPORT-2024", "report-2024-v2"]


def _store_with_vectorizer(vectorizer: Vectorizers) -> WeaviateVectorStore:
    store = WeaviateVectorStore.__new__(WeaviateVectorStore)
    DryRunMixin.__init__(store)
    store.content_key = "content"
    store._tenant_name = None
    store._collection = MagicMock()
    store._collection.config.get.return_value = SimpleNamespace(
        vectorizer=None, vector_config={"default": SimpleNamespace(vectorizer=SimpleNamespace(vectorizer=vectorizer))}
    )
    store.client = MagicMock()
    store.client.collections.get.return_value.batch.dynamic.return_value.__enter__.return_value.number_errors = 0
    return store


@pytest.mark.parametrize("policy", [DuplicatePolicy.NONE, DuplicatePolicy.SKIP])
def test_write_documents_without_embeddings_raises_and_writes_nothing(policy) -> None:
    # Collections Dynamiq creates take the vectors it sends and have no vectorizer to make one.
    store = _store_with_vectorizer(Vectorizers.NONE)

    with pytest.raises(ValueError, match="plain"):
        store.write_documents([Document(id="plain", content="tea", metadata={"topic": "tea"})], policy=policy)

    store.client.collections.get.assert_not_called()
    store._collection.data.insert.assert_not_called()


def test_write_documents_without_embeddings_to_a_collection_that_vectorizes() -> None:
    store = _store_with_vectorizer(Vectorizers.TEXT2VEC_OPENAI)

    assert store.write_documents([Document(id="plain", content="tea", metadata={"topic": "tea"})]) == 1
