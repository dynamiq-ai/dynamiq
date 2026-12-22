import pytest

from dynamiq.storages.vector.elasticsearch.filters import _normalize_filters, _whole_strings
from dynamiq.storages.vector.exceptions import VectorStoreFilterException


def test_not_equal_string_negates_equal():
    equal = _normalize_filters({"field": "color", "operator": "==", "value": "red"})
    not_equal = _normalize_filters({"field": "color", "operator": "!=", "value": "red"})
    assert not_equal == {"must": [{"bool": {"must_not": equal["must"]}}]}


def test_not_equal_number():
    filters = {"field": "year", "operator": "!=", "value": 2020}
    assert _normalize_filters(filters) == {"must": [{"bool": {"must_not": [{"match": {"year": 2020}}]}}]}


def test_in_strings_compare_whole_values():
    filters = {"field": "color", "operator": "in", "value": ["red", "blue"]}
    assert _normalize_filters(filters) == {"must": [_whole_strings("color", ["red", "blue"])]}


def test_in_numbers_uses_terms():
    filters = {"field": "year", "operator": "in", "value": [2020, 2021]}
    assert _normalize_filters(filters) == {"must": [{"terms": {"year": [2020, 2021]}}]}


def test_not_in_wraps_terms_in_must_not():
    filters = {"field": "color", "operator": "not in", "value": ["red", "blue"]}
    assert _normalize_filters(filters) == {"must": [{"bool": {"must_not": [_whole_strings("color", ["red", "blue"])]}}]}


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


def test_metadata_string_equality_compares_whole_values():
    # On the analyzed field, "eng" would also match a team named "eng-leads".
    assert _normalize_filters({"field": "metadata.team", "operator": "==", "value": "eng"}) == {
        "must": [_whole_strings("metadata.team", ["eng"])]
    }
    assert _normalize_filters({"field": "metadata.team", "operator": "!=", "value": "eng"}) == {
        "must": [{"bool": {"must_not": [_whole_strings("metadata.team", ["eng"])]}}]
    }
    # The content keeps matching words.
    assert _normalize_filters({"field": "content", "operator": "==", "value": "eng"}) == {
        "must": [{"match": {"content": "eng"}}]
    }


def test_whole_strings_compare_a_field_without_a_keyword_sub_field_on_the_field_itself():
    # Fields mapped as keyword or date hold no `.keyword` value, and neither does text too long for the sub-field,
    # which compares by all its words.
    long_value = "word " * 60
    assert _whole_strings("metadata.note", ["2024-01-15", long_value]) == {
        "bool": {
            "should": [
                {"terms": {"metadata.note.keyword": ["2024-01-15", long_value]}},
                {
                    "bool": {
                        "should": [
                            {"terms": {"metadata.note": ["2024-01-15", long_value]}},
                            {"match": {"metadata.note": {"query": long_value, "operator": "and", "lenient": True}}},
                        ],
                        "must_not": [{"exists": {"field": "metadata.note.keyword"}}],
                        "minimum_should_match": 1,
                    }
                },
            ],
            "minimum_should_match": 1,
        }
    }


def _leaf_queries(query):
    if isinstance(query, list):
        return sum(_leaf_queries(item) for item in query)
    if isinstance(query, dict):
        if query.keys() & {"terms", "match", "exists"}:
            return 1
        return sum(_leaf_queries(value) for value in query.values())
    return 0


def test_whole_strings_have_as_many_clauses_for_any_number_of_strings():
    # The cluster rejects a query over its clause limit (1,024 by default on OpenSearch), such as a delete by
    # thousands of file ids, so the strings must not each add a clause.
    few = _whole_strings("metadata.file_id", [f"file-{i}" for i in range(3)])
    many = _whole_strings("metadata.file_id", [f"file-{i}" for i in range(5000)])
    assert _leaf_queries(many) == _leaf_queries(few) == 3


@pytest.mark.parametrize("operator", ["in", "contains_any"])
def test_in_strings_on_the_analyzed_content_never_match_single_words(operator):
    filters = {"field": "content", "operator": operator, "value": ["draft"]}

    # The content is analyzed text without a `.keyword` sub-field, where `terms` would match the word "draft".
    assert _normalize_filters(filters, top_level_fields=("content", "embedding")) == {
        "must": [{"terms": {"content.keyword": ["draft"]}}]
    }


def test_in_a_mixed_list_compares_strings_whole_and_other_values_as_they_are():
    filters = {"field": "metadata.code", "operator": "in", "value": ["a", 1]}

    assert _normalize_filters(filters) == {
        "must": [
            {
                "bool": {
                    "should": [_whole_strings("metadata.code", ["a"]), {"terms": {"metadata.code": [1]}}],
                    "minimum_should_match": 1,
                }
            }
        ]
    }


def test_not_with_multiple_conditions_negates_their_conjunction():
    filters = {
        "operator": "NOT",
        "conditions": [
            {"field": "color", "operator": "==", "value": "red"},
            {"field": "year", "operator": "==", "value": 2020},
        ],
    }

    assert _normalize_filters(filters) == {
        "must_not": [
            {
                "bool": {
                    "must": [
                        {"match": {"color": "red"}},
                        {"match": {"year": 2020}},
                    ]
                }
            }
        ]
    }


def test_not_with_multiple_conditions_inside_and():
    filters = {
        "operator": "AND",
        "conditions": [
            {
                "operator": "NOT",
                "conditions": [
                    {"field": "color", "operator": "==", "value": "red"},
                    {"field": "year", "operator": "==", "value": 2020},
                ],
            },
            {
                "operator": "AND",
                "conditions": [
                    {"field": "active", "operator": "==", "value": True},
                ],
            },
        ],
    }

    assert _normalize_filters(filters) == {
        "must": [
            {
                "bool": {
                    "must_not": [
                        {
                            "bool": {
                                "must": [
                                    {"match": {"color": "red"}},
                                    {"match": {"year": 2020}},
                                ]
                            }
                        }
                    ]
                }
            },
            {"bool": {"must": [{"match": {"active": True}}]}},
        ]
    }
