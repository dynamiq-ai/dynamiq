"""ChromaVectorStore against chromadb 1.x behavior, with the client mocked."""

from unittest.mock import MagicMock

import numpy as np
import pytest
from chromadb.errors import DuplicateIDError, NotFoundError

from dynamiq.storages.vector.chroma.chroma import ChromaVectorStore
from dynamiq.storages.vector.exceptions import VectorStoreDuplicateDocumentException
from dynamiq.storages.vector.policies import DuplicatePolicy
from dynamiq.storages.vector.utils import merge_filters
from dynamiq.types import Document


@pytest.fixture
def store_and_collection():
    client = MagicMock()
    collection = client.get_collection.return_value
    collection.query.return_value = {
        "ids": [[]],
        "documents": [[]],
        "metadatas": [[]],
        "embeddings": [[]],
        "distances": [[]],
    }
    return ChromaVectorStore(client=client, index_name="docs"), collection


def test_search_with_empty_filters_sends_no_filter(store_and_collection):
    store, collection = store_and_collection

    store.search_embeddings(query_embeddings=[[0.1, 0.2]], top_k=1, filters={})

    assert collection.query.call_args.kwargs["where"] is None
    assert collection.query.call_args.kwargs["where_document"] is None


def test_content_filter_sends_no_metadata_filter(store_and_collection):
    store, collection = store_and_collection

    store.delete_documents_by_filters({"operator": "==", "field": "content", "value": "tea"})

    assert collection.delete.call_args.kwargs == {"ids": None, "where": None, "where_document": {"$contains": "tea"}}


def test_create_if_not_exist_creates_a_missing_collection():
    client = MagicMock()
    client.get_collection.side_effect = NotFoundError("Collection [docs] does not exist")

    ChromaVectorStore(client=client, index_name="docs", create_if_not_exist=True)

    client.create_collection.assert_called_once_with(name="docs")


def test_documents_without_metadata_and_numpy_embeddings_are_read(store_and_collection):
    store, collection = store_and_collection
    collection.query.return_value = {
        "ids": [["a"]],
        "documents": [["tea"]],
        "metadatas": [[None]],
        "embeddings": [np.array([[0.1, 0.2]])],
        "distances": [[0.5]],
    }
    collection.get.return_value = {
        "ids": ["a"],
        "documents": ["tea"],
        "metadatas": [None],
        "embeddings": np.array([[0.1, 0.2]]),
    }

    [[found]] = store.search_embeddings(query_embeddings=[[0.1, 0.2]], top_k=1)
    [fetched] = store.get_documents_by_id(["a"], include_embeddings=True)

    assert found.metadata == fetched.metadata == {}
    assert found.embedding == fetched.embedding == [0.1, 0.2]
    # Python floats, which every JSON encoder accepts, rather than NumPy ones.
    assert {type(value) for value in found.embedding + fetched.embedding} == {float}


def _holds_any(field, values):
    """A field holding one of the values, as a single value or as an item of a list."""
    return {"$or": [{field: {"$in": values}}, *({field: {"$contains": value}} for value in values)]}


def test_old_format_filters_are_not_mutated_across_calls(store_and_collection):
    store, collection = store_and_collection
    collection.get.return_value = {
        "ids": [],
        "documents": [],
        "metadatas": [],
    }

    filters = {
        "id": "doc-1",
        "content": "tea",
        "tag": ["green", "oolong"],
        "category": "drinks",
    }
    expected_filters = dict(filters)

    store.search_embeddings(query_embeddings=[[0.1, 0.2]], top_k=1, filters=filters)
    store.search_embeddings(query_embeddings=[[0.1, 0.2]], top_k=1, filters=filters)

    assert filters == expected_filters
    first_query_kwargs = collection.query.call_args_list[0].kwargs
    second_query_kwargs = collection.query.call_args_list[1].kwargs
    assert (
        first_query_kwargs["where"]
        == second_query_kwargs["where"]
        == {
            "$and": [_holds_any("tag", ["green", "oolong"]), {"category": "drinks"}],
        }
    )
    assert first_query_kwargs["where_document"] == second_query_kwargs["where_document"] == {"$contains": "tea"}

    store.filter_documents(filters=filters)
    store.filter_documents(filters=filters)

    assert filters == expected_filters
    first_get_kwargs = collection.get.call_args_list[0].kwargs
    second_get_kwargs = collection.get.call_args_list[1].kwargs
    assert (
        first_get_kwargs
        == second_get_kwargs
        == {
            "ids": ["doc-1"],
            "where": {"$and": [_holds_any("tag", ["green", "oolong"]), {"category": "drinks"}]},
            "where_document": {"$contains": "tea"},
        }
    )


TOPIC_FILTER = {"field": "metadata.topic", "operator": "==", "value": "cats"}
TOPIC_AND_YEAR_FILTER = {
    "operator": "AND",
    "conditions": [TOPIC_FILTER, {"field": "metadata.year", "operator": ">", "value": 2020}],
}


@pytest.mark.parametrize(
    "filters, where",
    [
        pytest.param(TOPIC_FILTER, {"topic": {"$eq": "cats"}}, id="comparison"),
        pytest.param(
            TOPIC_AND_YEAR_FILTER, {"$and": [{"topic": {"$eq": "cats"}}, {"year": {"$gt": 2020}}]}, id="nested"
        ),
    ],
)
def test_metadata_prefixed_fields_filter_on_the_metadata_key(store_and_collection, filters, where):
    store, collection = store_and_collection
    collection.get.return_value = {"ids": [], "documents": [], "metadatas": []}

    store.filter_documents(filters)
    store.search_embeddings(query_embeddings=[[0.1, 0.2]], top_k=1, filters=filters)
    store.delete_documents_by_filters(filters)

    assert collection.get.call_args.kwargs["where"] == where
    assert collection.query.call_args.kwargs["where"] == where
    assert collection.delete.call_args.kwargs["where"] == where


@pytest.mark.parametrize(
    ("filters", "ids"),
    [
        ({"field": "metadata.id", "operator": "==", "value": "doc-1"}, ["doc-1"]),
        ({"field": "metadata.id", "operator": "in", "value": ["doc-1", "doc-2"]}, ["doc-1", "doc-2"]),
        (
            {
                "operator": "AND",
                "conditions": [
                    {"field": "metadata.id", "operator": "in", "value": ["doc-1", "doc-2"]},
                    {"field": "metadata.id", "operator": "==", "value": "doc-2"},
                ],
            },
            ["doc-2"],
        ),
        ({"id": ["doc-1", "doc-2"]}, ["doc-1", "doc-2"]),
        ({"field": "metadata.id", "operator": "==", "value": ["doc-1", "doc-2"]}, ["doc-1", "doc-2"]),
    ],
)
def test_metadata_id_filter_selects_document_ids_in_every_call(store_and_collection, filters, ids):
    store, collection = store_and_collection

    store.filter_documents(filters)
    store.search_embeddings(query_embeddings=[[0.1, 0.2]], top_k=1, filters=filters)
    store.delete_documents_by_filters(filters)

    assert collection.get.call_args.kwargs["ids"] == ids
    assert collection.query.call_args.kwargs["ids"] == ids
    assert collection.delete.call_args.kwargs["ids"] == ids
    assert collection.delete.call_args.kwargs["where"] is None


def test_id_pairs_select_documents_when_combined_with_other_filters(store_and_collection):
    store, collection = store_and_collection

    store.search_embeddings(
        query_embeddings=[[0.1, 0.2]], top_k=1, filters=merge_filters({"tenant": "acme"}, {"id": ["d1", "d2"]})
    )

    assert collection.query.call_args.kwargs["ids"] == ["d1", "d2"]
    assert collection.query.call_args.kwargs["where"] == {"tenant": {"$eq": "acme"}}


def test_field_value_pairs_all_apply_and_a_list_matches_any_of_its_items(store_and_collection):
    store, collection = store_and_collection

    store.filter_documents({"tenant": ["acme", "globex"], "dept": ["sales", "legal"]})

    # Each pair narrows the result; neither list may widen it to documents that match only the other.
    assert collection.get.call_args.kwargs["where"] == {
        "$and": [_holds_any("tenant", ["acme", "globex"]), _holds_any("dept", ["sales", "legal"])]
    }


@pytest.mark.parametrize(
    "filters",
    [
        {"field": "metadata.id", "operator": "in", "value": []},
        {"operator": "AND", "conditions": [{"field": "metadata.id", "operator": "in", "value": []}, {"topic": "ai"}]},
        {"tags": [], "id": "doc-1"},
    ],
)
def test_filter_that_no_document_can_match_returns_and_deletes_nothing(store_and_collection, filters):
    store, collection = store_and_collection

    assert store.filter_documents(filters) == []
    assert store.search_embeddings(query_embeddings=[[0.1, 0.2]], top_k=1, filters=filters) == [[]]
    store.delete_documents_by_filters(filters)

    assert not collection.get.called
    assert not collection.query.called
    assert not collection.delete.called


@pytest.mark.parametrize(
    "filters",
    [
        {"field": "metadata.id", "operator": "!=", "value": "doc-1"},
        {"field": "metadata.id", "operator": "not in", "value": ["doc-1"]},
        {"field": "content", "operator": "!=", "value": "secret"},
        {
            "operator": "AND",
            "conditions": [
                {"field": "content", "operator": "!=", "value": "secret"},
                {"field": "topic", "operator": "==", "value": "ai"},
            ],
        },
    ],
)
def test_filter_chroma_cannot_apply_raises_instead_of_matching_everything(store_and_collection, filters):
    store, collection = store_and_collection

    with pytest.raises(ValueError, match="Chroma filters"):
        store.search_embeddings(query_embeddings=[[0.1, 0.2]], top_k=1, filters=filters)
    with pytest.raises(ValueError, match="Chroma filters"):
        store.delete_documents_by_filters(filters)
    assert not collection.delete.called


@pytest.mark.parametrize(
    "filters",
    [
        {
            "operator": "OR",
            "conditions": [
                {"field": "id", "operator": "!=", "value": "keep"},
                {"field": "x", "operator": "==", "value": -1},
            ],
        },
        {
            "operator": "OR",
            "conditions": [
                {"field": "id", "operator": "==", "value": "s"},
                {"field": "x", "operator": "==", "value": 2},
            ],
        },
        {
            "operator": "AND",
            "conditions": [
                {"field": "topic", "operator": "==", "value": "ai"},
                {
                    "operator": "OR",
                    "conditions": [
                        {"field": "content", "operator": "==", "value": "tea"},
                        {"field": "x", "operator": "==", "value": 2},
                    ],
                },
            ],
        },
        {"operator": "NOT", "conditions": [{"field": "metadata.id", "operator": "==", "value": "keep"}]},
    ],
)
def test_id_or_content_filter_inside_or_and_not_groups_raises(store_and_collection, filters):
    store, collection = store_and_collection

    with pytest.raises(ValueError, match="Chroma filters document IDs and content only"):
        store.filter_documents(filters)
    with pytest.raises(ValueError, match="Chroma filters document IDs and content only"):
        store.search_embeddings(query_embeddings=[[0.1, 0.2]], top_k=1, filters=filters)
    with pytest.raises(ValueError, match="Chroma filters document IDs and content only"):
        store.delete_documents_by_filters(filters)
    assert not collection.delete.called


def test_id_filter_in_a_nested_and_group_selects_document_ids(store_and_collection):
    store, collection = store_and_collection
    filters = {
        "operator": "AND",
        "conditions": [
            {
                "operator": "AND",
                "conditions": [
                    {"field": "id", "operator": "==", "value": "s"},
                    {"field": "x", "operator": "==", "value": 2},
                ],
            },
            {"operator": "OR", "conditions": [{"field": "y", "operator": "==", "value": v} for v in (1, 2)]},
        ],
    }

    store.delete_documents_by_filters(filters)

    assert collection.delete.call_args.kwargs == {
        "ids": ["s"],
        "where": {"$and": [{"x": {"$eq": 2}}, {"$or": [{"y": {"$eq": 1}}, {"y": {"$eq": 2}}]}]},
        "where_document": None,
    }


@pytest.mark.parametrize("operator", ["in", "contains_any"])
@pytest.mark.parametrize("combined", [False, True])
def test_metadata_membership_in_an_empty_list_matches_nothing(store_and_collection, operator, combined):
    store, collection = store_and_collection
    filters = {"field": "tok", "operator": operator, "value": []}
    if combined:
        filters = {"operator": "AND", "conditions": [filters, {"field": "topic", "operator": "==", "value": "ai"}]}

    assert store.filter_documents(filters) == []
    assert store.search_embeddings(query_embeddings=[[0.1, 0.2]], top_k=1, filters=filters) == [[]]
    store.delete_documents_by_filters(filters)

    assert not collection.get.called
    assert not collection.query.called
    assert not collection.delete.called


def test_write_documents_without_embeddings_raises_and_writes_nothing(store_and_collection):
    store, collection = store_and_collection
    documents = [Document(id="embedded", content="tea", embedding=[0.1, 0.2]), Document(id="plain", content="chess")]

    with pytest.raises(ValueError, match="plain"):
        store.write_documents(documents)

    collection.add.assert_not_called()
    collection.upsert.assert_not_called()


class StoredChromaCollection:
    """Keeps records the way a chromadb 1.x collection does.

    add keeps a record whose id already exists; upsert replaces its content and embedding and merges its metadata, where
    a None value removes the key; a call that names an id twice is rejected.
    """

    def __init__(self, records: dict[str, dict] | None = None):
        self.records = records or {}
        self.write_calls = 0

    def _write(self, ids, documents, embeddings, metadatas, replace: bool):
        if len(set(ids)) != len(ids):
            raise DuplicateIDError("Expected IDs to be unique")
        self.write_calls += 1
        for record_id, content, embedding, metadata in zip(ids, documents, embeddings, metadatas or [None] * len(ids)):
            if record_id in self.records and not replace:
                continue
            merged = {**self.records.get(record_id, {}).get("metadata", {}), **(metadata or {})}
            self.records[record_id] = {
                "content": content,
                "embedding": list(embedding),
                "metadata": {key: value for key, value in merged.items() if value is not None},
            }

    def add(self, ids, documents, embeddings, metadatas=None):
        self._write(ids, documents, embeddings, metadatas, replace=False)

    def upsert(self, ids, documents, embeddings, metadatas=None):
        self._write(ids, documents, embeddings, metadatas, replace=True)

    def get(self, ids, include):
        found = [record_id for record_id in ids if record_id in self.records]
        return {"ids": found, "metadatas": [self.records[record_id]["metadata"] or None for record_id in found]}


def _store_on(collection: StoredChromaCollection) -> ChromaVectorStore:
    client = MagicMock()
    client.get_collection.return_value = collection
    return ChromaVectorStore(client=client, index_name="docs")


def _collection_holding_a() -> StoredChromaCollection:
    return StoredChromaCollection(
        {"a": {"content": "old", "embedding": [1.0, 0.0], "metadata": {"topic": "cats", "year": 2020}}}
    )


NEW_A = Document(id="a", content="new", embedding=[0.0, 1.0], metadata={"topic": "updated"})
NEW_B = Document(id="b", content="b", embedding=[1.0, 1.0], metadata={"topic": "dogs"})


@pytest.mark.parametrize("policy", [None, DuplicatePolicy.OVERWRITE, DuplicatePolicy.NONE])
def test_write_documents_replaces_existing_documents(policy):
    collection = _collection_holding_a()
    store = _store_on(collection)

    written = store.write_documents([NEW_A]) if policy is None else store.write_documents([NEW_A], policy=policy)

    assert written == 1
    assert collection.records["a"] == {"content": "new", "embedding": [0.0, 1.0], "metadata": {"topic": "updated"}}


def test_write_documents_skips_existing_documents():
    collection = _collection_holding_a()
    store = _store_on(collection)

    written = store.write_documents([NEW_A, NEW_B], policy=DuplicatePolicy.SKIP)

    assert written == 1
    assert collection.records["a"]["content"] == "old"
    assert collection.records["b"]["content"] == "b"


def test_write_documents_fails_on_existing_documents_and_writes_nothing():
    collection = _collection_holding_a()
    store = _store_on(collection)

    with pytest.raises(VectorStoreDuplicateDocumentException, match="a"):
        store.write_documents([NEW_B, NEW_A], policy=DuplicatePolicy.FAIL)

    assert set(collection.records) == {"a"}


def test_write_documents_keeps_the_last_of_repeated_ids():
    collection = StoredChromaCollection()
    store = _store_on(collection)
    first = Document(id="x", content="first", embedding=[1.0, 0.0], metadata={"v": 1})
    second = Document(id="x", content="second", embedding=[0.0, 1.0], metadata={"v": 2})

    assert store.write_documents([first, second]) == 1
    assert collection.records["x"]["content"] == "second"


def test_write_documents_sends_documents_in_batches():
    collection = StoredChromaCollection()
    store = _store_on(collection)
    documents = [Document(id=str(number), content="text", embedding=[1.0, 0.0]) for number in range(250)]

    assert store.write_documents(documents) == 250
    assert len(collection.records) == 250
    assert collection.write_calls == 3


def test_single_condition_groups_inside_filters_are_accepted(store_and_collection):
    store, collection = store_and_collection
    tenant = {"field": "tenant", "operator": "==", "value": "acme"}
    sources = [{"field": "source", "operator": "==", "value": value} for value in ("a", "b")]

    store.search_embeddings(
        query_embeddings=[[0.1, 0.2]],
        top_k=1,
        filters={
            "operator": "AND",
            "conditions": [{"operator": "AND", "conditions": [tenant]}, {"operator": "OR", "conditions": sources}],
        },
    )

    assert collection.query.call_args.kwargs["where"] == {
        "$and": [{"tenant": {"$eq": "acme"}}, {"$or": [{"source": {"$eq": "a"}}, {"source": {"$eq": "b"}}]}]
    }


def test_content_filter_combined_with_other_filters_still_searches_the_document_text(store_and_collection):
    store, collection = store_and_collection

    store.search_embeddings(
        query_embeddings=[[0.1, 0.2]],
        top_k=1,
        filters=merge_filters({"tenant": "acme"}, {"content": "refund"}),
    )

    assert collection.query.call_args.kwargs["where"] == {"tenant": {"$eq": "acme"}}
    assert collection.query.call_args.kwargs["where_document"] == {"$contains": "refund"}


def test_content_filter_combined_with_filter_groups_still_searches_the_document_text(store_and_collection):
    store, collection = store_and_collection
    content = {"field": "content", "operator": "==", "value": "refund"}
    sources = {
        "operator": "OR",
        "conditions": [{"field": "source", "operator": "==", "value": s} for s in ("a", "b")],
    }

    store.search_embeddings(
        query_embeddings=[[0.1, 0.2]],
        top_k=1,
        filters=merge_filters({"tenant": "acme"}, {"operator": "AND", "conditions": [content, sources]}),
    )

    assert collection.query.call_args.kwargs["where"] == {
        "$and": [{"tenant": {"$eq": "acme"}}, {"$or": [{"source": {"$eq": "a"}}, {"source": {"$eq": "b"}}]}]
    }
    assert collection.query.call_args.kwargs["where_document"] == {"$contains": "refund"}


def test_field_value_filter_with_the_metadata_prefix_names_the_metadata_key(store_and_collection):
    store, collection = store_and_collection

    store.search_embeddings(query_embeddings=[[0.1, 0.2]], top_k=1, filters={"metadata.topic": "cats"})

    assert collection.query.call_args.kwargs["where"] == {"topic": "cats"}


@pytest.mark.parametrize("operator", ["in", "contains_any"])
def test_membership_filters_match_list_metadata_items(store_and_collection, operator):
    store, collection = store_and_collection

    store.filter_documents({"field": "tags", "operator": operator, "value": ["public", "team:a"]})

    # Tags are stored as a list, which `$in` alone never matches.
    assert collection.get.call_args.kwargs["where"] == _holds_any("tags", ["public", "team:a"])


def test_not_in_filter_excludes_list_metadata_holding_a_value(store_and_collection):
    store, collection = store_and_collection

    store.filter_documents({"field": "tags", "operator": "not in", "value": ["public"]})

    assert collection.get.call_args.kwargs["where"] == {
        "$and": [{"tags": {"$nin": ["public"]}}, {"tags": {"$not_contains": "public"}}]
    }


@pytest.mark.parametrize(
    ("filters", "expected_where"),
    [
        pytest.param(
            {"operator": "NOT", "conditions": [{"field": "metadata.topic", "operator": "==", "value": "cats"}]},
            {"topic": {"$ne": "cats"}},
            id="single-comparison",
        ),
        pytest.param(
            {
                "operator": "NOT",
                "conditions": [
                    {"field": "metadata.topic", "operator": "==", "value": "cats"},
                    {"field": "metadata.year", "operator": ">", "value": 2020},
                ],
            },
            {"$or": [{"topic": {"$ne": "cats"}}, {"year": {"$lte": 2020}}]},
            id="multiple-conditions-de-morgan",
        ),
        pytest.param(
            {
                "operator": "NOT",
                "conditions": [
                    {
                        "operator": "OR",
                        "conditions": [
                            {"field": "metadata.topic", "operator": "==", "value": "cats"},
                            {"field": "metadata.year", "operator": "<=", "value": 2020},
                        ],
                    }
                ],
            },
            {"$and": [{"topic": {"$ne": "cats"}}, {"year": {"$gt": 2020}}]},
            id="negated-or",
        ),
        pytest.param(
            {
                "operator": "NOT",
                "conditions": [
                    {
                        "operator": "NOT",
                        "conditions": [
                            {"field": "metadata.topic", "operator": "==", "value": "cats"},
                            {"field": "metadata.year", "operator": ">=", "value": 2020},
                        ],
                    }
                ],
            },
            {"$and": [{"topic": {"$eq": "cats"}}, {"year": {"$gte": 2020}}]},
            id="double-negation",
        ),
        pytest.param(
            {"operator": "NOT", "conditions": [{"field": "tags", "operator": "in", "value": ["public"]}]},
            {"$and": [{"tags": {"$nin": ["public"]}}, {"tags": {"$not_contains": "public"}}]},
            id="negated-in",
        ),
    ],
)
def test_not_logic_filter_translates_to_valid_chroma_where(store_and_collection, filters, expected_where):
    store, collection = store_and_collection
    collection.get.return_value = {"ids": [], "documents": [], "metadatas": []}

    store.filter_documents(filters)

    assert collection.get.call_args.kwargs["where"] == expected_where
