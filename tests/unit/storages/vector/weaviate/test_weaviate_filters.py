from datetime import datetime, timezone

import pytest
from weaviate.collections.classes.filters import _FilterValue

from dynamiq.storages.vector.exceptions import VectorStoreFilterException
from dynamiq.storages.vector.weaviate.filters import (
    _contains_all,
    _contains_any,
    convert_filters,
    matches_whole_text_values,
)


def test_contains_any_builds_filter():
    result = _contains_any("tags", ["ai", "ml"])
    assert isinstance(result, _FilterValue)
    assert result.value == ["ai", "ml"]
    assert result.operator.value == "ContainsAny"


def test_contains_all_builds_filter():
    result = _contains_all("tags", ["ai", "ml"])
    assert isinstance(result, _FilterValue)
    assert result.value == ["ai", "ml"]
    assert result.operator.value == "ContainsAll"


@pytest.mark.parametrize("builder", [_contains_any, _contains_all])
def test_contains_operators_require_list(builder):
    with pytest.raises(VectorStoreFilterException, match="must be a list"):
        builder("tags", "ai")


@pytest.mark.parametrize("operator", ["contains_any", "contains_all"])
def test_convert_filters_with_contains_operators(operator):
    filters = {"field": "metadata.tags", "operator": operator, "value": ["ai", "ml"]}
    assert convert_filters(filters) is not None


def test_convert_filters_contains_any_inside_logical():
    filters = {
        "operator": "AND",
        "conditions": [
            {"field": "year", "operator": ">=", "value": 2020},
            {"field": "tags", "operator": "contains_all", "value": ["ai", "ml"]},
        ],
    }
    assert convert_filters(filters) is not None


@pytest.mark.parametrize("operator", ["contains_any", "contains_all"])
def test_not_wrapping_contains_raises_clear_error(operator):
    # `contains_*` have no invertible counterpart in Weaviate; a NOT around them must
    # raise a clear VectorStoreFilterException, not a KeyError.
    filters = {
        "operator": "NOT",
        "conditions": [
            {"field": "tags", "operator": operator, "value": ["ai", "ml"]},
        ],
    }
    with pytest.raises(VectorStoreFilterException, match="cannot be used inside a 'NOT' filter"):
        convert_filters(filters)


def _as_tree(result):
    # Weaviate's logical filter classes do not implement equality.
    if hasattr(result, "filters"):
        return type(result).__name__, [_as_tree(child) for child in result.filters]
    return result


A_EQUALS = {"field": "a", "operator": "==", "value": 1}
B_EQUALS = {"field": "b", "operator": "==", "value": 2}


@pytest.mark.parametrize(
    "filters, equivalent",
    [
        (
            {"operator": "NOT", "conditions": [{"operator": "NOT", "conditions": [A_EQUALS]}]},
            {"operator": "OR", "conditions": [{"operator": "AND", "conditions": [A_EQUALS]}]},
        ),
        (
            {
                "operator": "NOT",
                "conditions": [
                    {"operator": "AND", "conditions": [A_EQUALS, {"operator": "NOT", "conditions": [B_EQUALS]}]}
                ],
            },
            {
                "operator": "OR",
                "conditions": [
                    {
                        "operator": "OR",
                        "conditions": [
                            {"field": "a", "operator": "!=", "value": 1},
                            {"operator": "AND", "conditions": [B_EQUALS]},
                        ],
                    }
                ],
            },
        ),
    ],
)
def test_nested_not_is_negated(filters, equivalent):
    assert _as_tree(convert_filters(filters)) == _as_tree(convert_filters(equivalent))


_GROUP = {
    "title": "Q3 plan",
    "team": "eng-leads",
    "labels": ["team:eng-leads"],
    "year": 2024,
    "draft": False,
    "updated": datetime(2026, 3, 1, tzinfo=timezone.utc),
}


def _eq(field, value):
    return {"field": field, "operator": "==", "value": value}


@pytest.mark.parametrize(
    ("filters", "matches"),
    [
        (_eq("team", "eng-leads"), True),
        (_eq("team", "eng"), False),
        (_eq("metadata.team", "ENG-LEADS"), True),
        ({"field": "team", "operator": "in", "value": ["eng", "sales"]}, False),
        ({"field": "team", "operator": "!=", "value": "eng"}, True),
        ({"field": "team", "operator": "not in", "value": ["eng-leads"]}, False),
        ({"field": "labels", "operator": "contains_all", "value": ["team:eng"]}, False),
        ({"operator": "OR", "conditions": [_eq("team", "eng"), _eq("team", "eng-leads")]}, True),
        ({"operator": "AND", "conditions": [_eq("team", "eng-leads"), _eq("title", "Q3")]}, False),
        ({"operator": "NOT", "conditions": [_eq("team", "eng")]}, True),
        # Numbers, so that an OR of a text and a number comparison is decided too.
        (_eq("year", 2024), True),
        ({"field": "year", "operator": ">", "value": 2030}, False),
        (
            {"operator": "OR", "conditions": [_eq("team", "eng"), {"field": "year", "operator": ">", "value": 2030}]},
            False,
        ),
        ({"operator": "NOT", "conditions": [_eq("team", "eng-leads"), _eq("year", 2024)]}, False),
        ({"operator": "OR", "conditions": [_eq("team", "eng"), _eq("draft", True)]}, False),
        ({"field": "updated", "operator": ">=", "value": "2026-01-01T00:00:00Z"}, True),
        # Only the server knows these: the content, whose filters match words, and text ranges.
        (_eq("content", "plan"), True),
        ({"operator": "OR", "conditions": [_eq("team", "eng"), _eq("content", "plan")]}, True),
        ({"field": "title", "operator": ">", "value": "Z"}, True),
    ],
)
def test_matches_whole_text_values(filters, matches):
    properties = {**_GROUP, "content": "Q3 plan for the leads"}

    assert matches_whole_text_values(filters, properties, free_text_fields={"content"}) is matches


def test_text_of_a_case_sensitive_property_compares_with_case():
    not_upper = {"field": "_original_id", "operator": "!=", "value": "DOC-1"}

    assert matches_whole_text_values(not_upper, {"_original_id": "doc-1"}, case_sensitive_fields={"_original_id"})
    assert not matches_whole_text_values(not_upper, {"_original_id": "doc-1"})


def test_a_date_with_an_offset_compares_at_its_utc_time():
    converted = convert_filters({"field": "created_at", "operator": ">=", "value": "2024-01-01T10:00:00+02:00"})

    assert converted.value == "2024-01-01T08:00:00.000000Z"
