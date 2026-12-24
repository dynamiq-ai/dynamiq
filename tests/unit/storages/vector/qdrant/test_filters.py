import pytest
from qdrant_client import QdrantClient
from qdrant_client.http import models

from dynamiq.storages.vector.exceptions import VectorStoreFilterException as FilterError
from dynamiq.storages.vector.qdrant.filters import (
    _build_contains_any_condition,
    _build_eq_condition,
    _build_gt_condition,
    _build_gte_condition,
    _build_in_condition,
    _build_lt_condition,
    _build_lte_condition,
    _build_ne_condition,
    _build_nin_condition,
    _parse_comparison_operation,
    build_filters_for_repeated_operators,
    convert_filters_to_qdrant,
    is_iso_datetime_string,
)


def test_convert_filters_to_qdrant_with_none():
    assert convert_filters_to_qdrant(None) is None


def test_convert_filters_to_qdrant_with_models_filter():
    filter_term = models.Filter(
        must=[models.FieldCondition(key="metadata.field", match=models.MatchValue(value="test"))]
    )
    result = convert_filters_to_qdrant(filter_term)
    assert result.model_dump() == filter_term.model_dump()


def test_convert_filters_to_qdrant_with_empty_dict():
    assert convert_filters_to_qdrant({}) is None


def test_convert_filters_to_qdrant_with_logical_operators():
    filter_term = [
        {"operator": "AND", "conditions": [{"operator": "==", "field": "field1", "value": "value1"}]},
        {"operator": "OR", "conditions": [{"operator": "==", "field": "field2", "value": "value2"}]},
    ]
    result = convert_filters_to_qdrant(filter_term)
    assert isinstance(result, models.Filter)


def test_convert_filters_to_qdrant_with_comparison_operators():
    filter_term = {"operator": "==", "field": "field", "value": "value"}
    result = convert_filters_to_qdrant(filter_term)
    expected = models.Filter(must=[models.FieldCondition(key="metadata.field", match=models.MatchValue(value="value"))])
    assert result.model_dump() == expected.model_dump()


def test_convert_filters_to_qdrant_with_invalid_operator():
    filter_term = {"operator": "INVALID", "field": "field", "value": "value"}
    with pytest.raises(FilterError):
        convert_filters_to_qdrant(filter_term)


def test_build_filters_for_repeated_operators():
    must_clauses = [
        [models.Filter(must=[models.FieldCondition(key="metadata.field", match=models.MatchValue(value="test"))])]
    ]
    should_clauses = []
    must_not_clauses = []
    qdrant_filter = []
    result = build_filters_for_repeated_operators(must_clauses, should_clauses, must_not_clauses, qdrant_filter)
    assert isinstance(result, list)
    assert len(result) == 1
    assert isinstance(result[0], models.Filter)


def test_parse_comparison_operation():
    result = _parse_comparison_operation("==", "metadata.field", "value")
    expected = [models.FieldCondition(key="metadata.field", match=models.MatchValue(value="value"))]
    assert isinstance(result, list)
    assert result[0].model_dump() == expected[0].model_dump()


def test_build_eq_condition():
    result = _build_eq_condition("metadata.field", "value")
    expected = models.FieldCondition(key="metadata.field", match=models.MatchValue(value="value"))
    assert result.model_dump() == expected.model_dump()


def test_build_in_condition():
    result = _build_in_condition("metadata.field", ["value1", "value2"])
    expected = models.Filter(
        should=[
            models.FieldCondition(key="metadata.field", match=models.MatchValue(value="value1")),
            models.FieldCondition(key="metadata.field", match=models.MatchValue(value="value2")),
        ]
    )
    assert result.model_dump() == expected.model_dump()


def test_build_contains_any_condition():
    result = _build_contains_any_condition("metadata.tags", ["ai", "ml"])
    expected = models.FieldCondition(key="metadata.tags", match=models.MatchAny(any=["ai", "ml"]))
    assert result.model_dump() == expected.model_dump()


def test_build_contains_any_condition_non_list_raises():
    with pytest.raises(FilterError):
        _build_contains_any_condition("metadata.tags", "ai")


def test_convert_filters_to_qdrant_with_contains_any():
    filter_term = {"operator": "contains_any", "field": "tags", "value": ["ai", "ml"]}
    result = convert_filters_to_qdrant(filter_term)
    expected = models.Filter(must=[models.FieldCondition(key="metadata.tags", match=models.MatchAny(any=["ai", "ml"]))])
    assert result.model_dump() == expected.model_dump()


def test_build_ne_condition():
    result = _build_ne_condition("metadata.field", "value")
    expected = models.Filter(
        must_not=[models.FieldCondition(key="metadata.field", match=models.MatchValue(value="value"))]
    )
    assert result.model_dump() == expected.model_dump()


def test_build_nin_condition():
    result = _build_nin_condition("metadata.field", ["value1", "value2"])
    expected = models.Filter(
        must_not=[
            models.FieldCondition(
                key="metadata.field",
                match=models.MatchValue(value="value1"),
                range=None,
                geo_bounding_box=None,
                geo_radius=None,
                geo_polygon=None,
                values_count=None,
            ),
            models.FieldCondition(
                key="metadata.field",
                match=models.MatchValue(value="value2"),
                range=None,
                geo_bounding_box=None,
                geo_radius=None,
                geo_polygon=None,
                values_count=None,
            ),
        ],
        min_should=None,
        must=None,
        should=None,
    )
    assert result.model_dump() == expected.model_dump()


def test_build_lt_condition():
    result = _build_lt_condition("metadata.field", 10)
    expected = models.FieldCondition(key="metadata.field", range=models.Range(lt=10))
    assert result.model_dump() == expected.model_dump()


def test_build_lte_condition():
    result = _build_lte_condition("metadata.field", 10)
    expected = models.FieldCondition(key="metadata.field", range=models.Range(lte=10))
    assert result.model_dump() == expected.model_dump()


def test_build_gt_condition():
    result = _build_gt_condition("metadata.field", 10)
    expected = models.FieldCondition(key="metadata.field", range=models.Range(gt=10))
    assert result.model_dump() == expected.model_dump()


def test_build_gte_condition():
    result = _build_gte_condition("metadata.field", 10)
    expected = models.FieldCondition(key="metadata.field", range=models.Range(gte=10))
    assert result.model_dump() == expected.model_dump()


def test_is_datetime_string_with_valid_datetime():
    assert is_iso_datetime_string("2023-01-01T00:00:00")


def test_is_datetime_string_with_invalid_datetime():
    assert not is_iso_datetime_string("invalid-datetime")


def test_convert_filters_to_qdrant_with_two_not_clauses_at_one_level():
    filters = {
        "operator": "AND",
        "conditions": [
            {"operator": "NOT", "conditions": [{"field": "a", "operator": "==", "value": 1}]},
            {"operator": "NOT", "conditions": [{"field": "b", "operator": "==", "value": 2}]},
        ],
    }
    result = convert_filters_to_qdrant(filters)

    assert isinstance(result, models.Filter)
    excluded = sorted(key for f in result.must for cond in f.must_not for key in [cond.key])
    assert excluded == ["metadata.a", "metadata.b"]


def test_build_filters_for_repeated_not_operators():
    cond_a = models.FieldCondition(key="metadata.a", match=models.MatchValue(value=1))
    cond_b = models.FieldCondition(key="metadata.b", match=models.MatchValue(value=2))

    result = build_filters_for_repeated_operators([], [], [[cond_a], [cond_b]], [])

    assert [f.must_not for f in result] == [[cond_a], [cond_b]]


def _not(field):
    return {"operator": "NOT", "conditions": [{"field": field, "operator": "==", "value": 1}]}


def _eq(field, value):
    return {"field": field, "operator": "==", "value": value}


def _cond(field):
    return models.FieldCondition(key=f"metadata.{field}", match=models.MatchValue(value=1))


def test_convert_filters_to_qdrant_with_three_not_clauses_at_one_level():
    result = convert_filters_to_qdrant({"operator": "AND", "conditions": [_not("a"), _not("b"), _not("c")]})

    assert result == models.Filter(
        must=[
            models.Filter(must_not=[_cond("a")]),
            models.Filter(must_not=[_cond("b")]),
            models.Filter(must_not=[_cond("c")]),
        ]
    )


def test_convert_filters_to_qdrant_with_repeated_not_and_comparison():
    filters = {"operator": "AND", "conditions": [_not("a"), _not("b"), {"field": "x", "operator": "==", "value": 1}]}

    result = convert_filters_to_qdrant(filters)

    assert result == models.Filter(
        must=[models.Filter(must_not=[_cond("a")]), models.Filter(must_not=[_cond("b")]), _cond("x")]
    )


def test_convert_filters_to_qdrant_with_repeated_not_at_top_level():
    result = convert_filters_to_qdrant([_not("a"), _not("b")])

    assert result == models.Filter(must=[models.Filter(must_not=[_cond("a")]), models.Filter(must_not=[_cond("b")])])


def test_convert_filters_to_qdrant_keeps_every_top_level_comparison():
    filters = [{"field": "a", "operator": "!=", "value": 1}, {"field": "b", "operator": "==", "value": 1}]

    result = convert_filters_to_qdrant(filters)

    assert result.must[1] == _cond("b")
    assert result.must[0].must_not[0].key == "metadata.a"


@pytest.mark.parametrize(
    ("filters", "expected"),
    [
        ({"field": "topic", "operator": "in", "value": []}, 0),
        ({"field": "topic", "operator": "not in", "value": []}, 3),
        ({"topic": []}, 0),
    ],
    ids=["in-nothing", "not-in-nothing", "pair-with-empty-list"],
)
def test_empty_value_list_matches_no_point_for_in_and_every_point_for_not_in(filters, expected):
    # Qdrant reads an empty "should" as no constraint, so a delete by such a filter would empty the collection.
    client = QdrantClient(":memory:")
    client.create_collection("docs", vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE))
    client.upsert(
        "docs",
        [models.PointStruct(id=i, vector=[0.1, 0.2], payload={"topic": t}) for i, t in enumerate(["a", "b", "c"])],
    )

    assert client.count("docs", count_filter=convert_filters_to_qdrant(filters), exact=True).count == expected


@pytest.mark.parametrize(
    ("filters", "expected"),
    [
        ({"operator": "NOT", "conditions": [_eq("team", "eng"), _eq("year", 2024)]}, [1, 2, 3]),
        (
            {
                "operator": "AND",
                "conditions": [
                    {"operator": "NOT", "conditions": [_eq("team", "eng"), _eq("year", 2024)]},
                    {"operator": "NOT", "conditions": [_eq("team", "ops"), _eq("year", 2023)]},
                ],
            },
            [1, 2],
        ),
    ],
    ids=["single-not", "repeated-not"],
)
def test_not_with_several_conditions_excludes_only_points_matching_all_of_them(filters, expected):
    client = QdrantClient(":memory:")
    client.create_collection("docs", vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE))
    rows = [("eng", 2024), ("eng", 2023), ("ops", 2024), ("ops", 2023)]
    client.upsert(
        "docs",
        [
            models.PointStruct(id=i, vector=[0.1, 0.2], payload={"metadata": {"team": team, "year": year}})
            for i, (team, year) in enumerate(rows)
        ],
    )

    points, _ = client.scroll("docs", scroll_filter=convert_filters_to_qdrant(filters))

    assert sorted(point.id for point in points) == expected
