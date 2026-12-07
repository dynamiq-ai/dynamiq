import pytest

from dynamiq.storages.vector.elasticsearch.filters import _normalize_filters
from dynamiq.storages.vector.exceptions import VectorStoreFilterException


def test_not_equal_string_negates_equal():
    equal = _normalize_filters({"field": "color", "operator": "==", "value": "red"})
    not_equal = _normalize_filters({"field": "color", "operator": "!=", "value": "red"})
    assert not_equal == {"must": [{"bool": {"must_not": equal["must"]}}]}


def test_not_equal_number():
    filters = {"field": "year", "operator": "!=", "value": 2020}
    assert _normalize_filters(filters) == {"must": [{"bool": {"must_not": [{"match": {"year": 2020}}]}}]}


def test_in_strings_uses_terms_on_keyword():
    filters = {"field": "color", "operator": "in", "value": ["red", "blue"]}
    assert _normalize_filters(filters) == {"must": [{"terms": {"color.keyword": ["red", "blue"]}}]}


def test_in_numbers_uses_terms():
    filters = {"field": "year", "operator": "in", "value": [2020, 2021]}
    assert _normalize_filters(filters) == {"must": [{"terms": {"year": [2020, 2021]}}]}


def test_not_in_wraps_terms_in_must_not():
    filters = {"field": "color", "operator": "not in", "value": ["red", "blue"]}
    assert _normalize_filters(filters) == {
        "must": [{"bool": {"must_not": [{"terms": {"color.keyword": ["red", "blue"]}}]}}]
    }


@pytest.mark.parametrize("operator", ["in", "not in"])
def test_in_and_not_in_require_list(operator):
    with pytest.raises(VectorStoreFilterException, match="must be a list"):
        _normalize_filters({"field": "color", "operator": operator, "value": "red"})


def test_not_equal_inside_logical_condition():
    filters = {
        "operator": "AND",
        "conditions": [
            {"field": "color", "operator": "!=", "value": "red"},
            {"field": "year", "operator": "in", "value": [2020]},
        ],
    }
    assert _normalize_filters(filters) == {
        "must": [
            {"bool": {"must_not": [{"match": {"color": "red"}}]}},
            {"terms": {"year": [2020]}},
        ]
    }


def test_and_of_logical_groups_keeps_every_group():
    def group(operator, *colors):
        return {"operator": operator, "conditions": [{"field": "color", "operator": "==", "value": c} for c in colors]}

    def match(color):
        return {"match": {"color": color}}

    filters = {
        "operator": "AND",
        "conditions": [group("OR", "a", "b"), group("OR", "c", "d"), group("AND", "e"), group("NOT", "f")],
    }
    assert _normalize_filters(filters) == {
        "must": [
            {"bool": {"should": [match("a"), match("b")]}},
            {"bool": {"should": [match("c"), match("d")]}},
            {"bool": {"must": [match("e")]}},
            {"bool": {"must_not": [match("f")]}},
        ]
    }
