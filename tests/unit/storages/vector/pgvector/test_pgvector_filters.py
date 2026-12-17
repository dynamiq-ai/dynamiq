import pytest

from dynamiq.storages.vector.exceptions import VectorStoreFilterException
from dynamiq.storages.vector.pgvector.filters import _contains_any, _convert_filters_to_query

EXPECTED_QUERY = (
    "EXISTS (SELECT 1 FROM jsonb_array_elements_text("
    "CASE WHEN jsonb_typeof(metadata->%s) = 'array' THEN metadata->%s ELSE '[]'::jsonb END"
    ") AS elem WHERE elem = ANY(%s::text[]))"
)


def test_contains_any_builds_jsonb_membership_query():
    query, params = _contains_any("metadata.tags", ["ai", "ml"])
    assert query == EXPECTED_QUERY
    assert params == ["tags", "tags", ["ai", "ml"]]


def test_contains_any_coerces_values_to_text_for_numeric_arrays():
    _, params = _contains_any("metadata.codes", [1, 2])
    assert params == ["codes", "codes", ["1", "2"]]


def test_contains_any_requires_list():
    with pytest.raises(VectorStoreFilterException, match="must be a list"):
        _contains_any("metadata.tags", "ai")


def test_contains_any_rejects_non_metadata_field():
    # Only metadata list keys are supported; anything else fails loudly (and keeps the SQL
    # a static, injection-free string).
    with pytest.raises(VectorStoreFilterException, match="only supported on metadata list fields"):
        _contains_any("content", ["ai"])


def test_convert_filters_to_query_with_contains_any():
    filters = {"field": "tags", "operator": "contains_any", "value": ["ai", "ml"]}
    where_clause, params = _convert_filters_to_query(filters)
    assert "jsonb_array_elements_text" in where_clause.as_string(None)
    assert params == ("tags", "tags", ["ai", "ml"])


def test_convert_filters_to_query_not_in_is_parenthesized_inside_and():
    filters = {
        "operator": "AND",
        "conditions": [
            {"field": "file_id", "operator": "==", "value": "a"},
            {"field": "status", "operator": "not in", "value": ["x"]},
        ],
    }
    where_clause, params = _convert_filters_to_query(filters)
    assert "AND ((metadata->>'status')::text IS NULL OR (metadata->>'status')::text != ALL(%s::text[]))" in (
        where_clause.as_string(None)
    )
    assert params == ("a", ["x"])


@pytest.mark.parametrize(
    "operator, value, expected",
    [
        ("in", [1, 2], "THEN metadata->>'page' END)::numeric = ANY(%s::numeric[])"),
        ("in", [1.5, 2.5], "THEN metadata->>'page' END)::numeric = ANY(%s::numeric[])"),
        ("in", ["a", "b"], "(metadata->>'page')::text = ANY(%s::text[])"),
        ("not in", [1, 2], "THEN metadata->>'page' END)::numeric != ALL(%s::numeric[])"),
        ("in", [True], "(metadata->>'page')::bool = ANY(%s::bool[])"),
        ("in", [], "metadata->>'page' = ANY(%s::text[])"),
    ],
)
def test_in_operators_cast_array_to_field_type(operator, value, expected):
    query, params = _convert_filters_to_query({"field": "metadata.page", "operator": operator, "value": value})
    assert expected in repr(query)
    assert params == (value,)


def test_in_operator_top_level_field_keeps_text_array():
    query, params = _convert_filters_to_query({"field": "id", "operator": "in", "value": [1, 2]})
    assert "%s::text[]" in repr(query)
    assert params == ([1, 2],)


@pytest.mark.parametrize(
    "key, expected",
    [
        ("category", "(metadata->>'category')::text = %s"),
        ("x' OR '1'='1", "(metadata->>'x'' OR ''1''=''1')::text = %s"),
        (
            "x')::text='' OR 1=1 UNION SELECT usename||':'||passwd,NULL,NULL,NULL FROM pg_shadow--",
            "(metadata->>'x'')::text='''' OR 1=1 UNION SELECT usename||'':''||passwd,NULL,NULL,NULL "
            "FROM pg_shadow--')::text = %s",
        ),
        ("a\\'b", "(metadata->>E'a\\\\''b')::text = %s"),
        ("a%sb", "(metadata->>'a%%sb')::text = %s"),
    ],
)
def test_metadata_key_is_quoted_as_sql_literal(key, expected):
    for field in (f"metadata.{key}", key):
        query, params = _convert_filters_to_query({"field": field, "operator": "==", "value": "v"})
        assert query.as_string(None) == f" WHERE {expected}"
        assert params == ("v",)


@pytest.mark.parametrize("field", ["foo.bar", "x.y' OR '1'='1", "content.x"])
def test_unknown_dotted_field_is_rejected(field):
    with pytest.raises(VectorStoreFilterException, match="Unknown filter field"):
        _convert_filters_to_query({"field": field, "operator": "==", "value": "v"})


def test_non_string_field_is_rejected():
    with pytest.raises(VectorStoreFilterException, match="must be a string"):
        _convert_filters_to_query({"field": 1, "operator": "==", "value": "v"})


def test_convert_filters_to_query_supports_not_group():
    filters = {
        "operator": "NOT",
        "conditions": [
            {"field": "status", "operator": "==", "value": "x"},
            {"field": "lang", "operator": "==", "value": "en"},
        ],
    }
    where_clause, params = _convert_filters_to_query(filters)
    assert (
        where_clause.as_string(None)
        == " WHERE (((metadata->>'status')::text = %s AND (metadata->>'lang')::text = %s) IS NOT TRUE)"
    )
    assert params == ("x", "en")


def test_convert_filters_to_query_not_nested_inside_and():
    filters = {
        "operator": "AND",
        "conditions": [
            {"field": "file_id", "operator": "==", "value": "a"},
            {"operator": "NOT", "conditions": [{"field": "status", "operator": "==", "value": "x"}]},
        ],
    }
    where_clause, params = _convert_filters_to_query(filters)
    assert where_clause.as_string(None) == (
        " WHERE ((metadata->>'file_id')::text = %s AND (((metadata->>'status')::text = %s) IS NOT TRUE))"
    )
    assert params == ("a", "x")


@pytest.mark.parametrize("operator", ["==", "!=", ">", ">=", "<", "<="])
def test_numeric_filter_compares_stored_numbers_the_same_for_int_and_float_values(operator):
    int_query, int_params = _convert_filters_to_query({"field": "rating", "operator": operator, "value": 3})
    float_query, float_params = _convert_filters_to_query({"field": "rating", "operator": operator, "value": 3.0})

    # A cast to the value's Python type would fail the whole query on a stored 4.5 when the value is the int 3.
    assert int_query.as_string(None) == float_query.as_string(None)
    assert "::numeric" in int_query.as_string(None)
    assert (int_params, float_params) == ((3,), (3.0,))


def test_numeric_filter_casts_only_stored_values_that_hold_a_number():
    query, _ = _convert_filters_to_query({"field": "rating", "operator": ">", "value": 3})

    # A stored bool or word compares as NULL instead of failing the whole query on the cast.
    assert query.as_string(None) == (
        " WHERE (CASE WHEN (metadata->>'rating') ~ "
        "'^[[:space:]]*[-+]?([0-9]+[.]?[0-9]*|[.][0-9]+)([eE][-+]?[0-9]+)?[[:space:]]*$' "
        "THEN metadata->>'rating' END)::numeric > %s"
    )
