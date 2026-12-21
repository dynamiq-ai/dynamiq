import pytest

from dynamiq.storages.vector.exceptions import VectorStoreFilterException
from dynamiq.storages.vector.pinecone.filters import _contains_any, _normalize_filters


def test_contains_any_builds_filter():
    assert _contains_any("tags", ["ai", "ml"]) == {"tags": {"$in": ["ai", "ml"]}}


def test_contains_any_requires_list():
    with pytest.raises(VectorStoreFilterException, match="must be a list"):
        _contains_any("tags", "ai")


def test_contains_any_rejects_unsupported_types():
    with pytest.raises(VectorStoreFilterException, match="Unsupported type"):
        _contains_any("tags", [{"a": 1}])


def test_normalize_filters_with_contains_any():
    filters = {"field": "metadata.tags", "operator": "contains_any", "value": ["ai", "ml"]}
    assert _normalize_filters(filters) == {"tags": {"$in": ["ai", "ml"]}}


def test_normalize_filters_contains_any_inside_logical():
    filters = {
        "operator": "AND",
        "conditions": [
            {"field": "year", "operator": ">=", "value": 2020},
            {"field": "tags", "operator": "contains_any", "value": ["ai", "ml"]},
        ],
    }
    assert _normalize_filters(filters) == {"$and": [{"year": {"$gte": 2020}}, {"tags": {"$in": ["ai", "ml"]}}]}


def test_normalize_filters_supports_not_group():
    filters = {
        "operator": "NOT",
        "conditions": [
            {"field": "status", "operator": "==", "value": "x"},
            {"field": "lang", "operator": "==", "value": "en"},
        ],
    }
    assert _normalize_filters(filters) == {
        "$or": [{"status": {"$ne": "x"}}, {"lang": {"$ne": "en"}}],
    }


def test_normalize_filters_not_nested_inside_and():
    filters = {
        "operator": "AND",
        "conditions": [
            {"field": "file_id", "operator": "==", "value": "a"},
            {"operator": "NOT", "conditions": [{"field": "status", "operator": "==", "value": "x"}]},
        ],
    }
    assert _normalize_filters(filters) == {
        "$and": [{"file_id": {"$eq": "a"}}, {"$or": [{"status": {"$ne": "x"}}]}],
    }


def test_normalize_filters_not_with_nested_or_and_double_not():
    filters = {
        "operator": "NOT",
        "conditions": [
            {
                "operator": "OR",
                "conditions": [
                    {"field": "score", "operator": ">", "value": 5},
                    {"field": "tags", "operator": "contains_any", "value": ["ai"]},
                ],
            },
            {
                "operator": "NOT",
                "conditions": [{"field": "archived", "operator": "==", "value": True}],
            },
        ],
    }
    assert _normalize_filters(filters) == {
        "$or": [
            {"$and": [{"score": {"$lte": 5}}, {"tags": {"$nin": ["ai"]}}]},
            {"$and": [{"archived": {"$eq": True}}]},
        ],
    }


def test_normalize_filters_not_rejects_unknown_operator():
    filters = {
        "operator": "NOT",
        "conditions": [{"field": "status", "operator": "unknown", "value": "x"}],
    }
    with pytest.raises(VectorStoreFilterException, match="cannot be used inside a 'NOT' filter"):
        _normalize_filters(filters)
