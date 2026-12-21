from datetime import datetime
from typing import Any, Literal

from psycopg.sql import SQL
from psycopg.sql import Literal as SQLLiteral
from psycopg.types.json import Jsonb

from dynamiq.storages.vector.exceptions import VectorStoreFilterException
from dynamiq.storages.vector.utils import normalize_filters

NO_VALUE = "no_value"
DEFAULT_TOP_LEVEL_FIELDS = frozenset({"id", "content", "embedding", "metadata"})

PYTHON_TO_PGVECTOR_DATA_TYPE = {
    str: "text",
    int: "numeric",
    float: "numeric",
    bool: "bool",
}
# The text of a JSON number, or of a string holding one, which a cast to numeric accepts.
NUMERIC_TEXT_PATTERN = "^[[:space:]]*[-+]?([0-9]+[.]?[0-9]*|[.][0-9]+)([eE][-+]?[0-9]+)?[[:space:]]*$"


def _convert_filters_to_query(
    filters: dict[str, Any],
    operator: Literal["WHERE", "AND"] = "WHERE",
    top_level_fields: set[str] | None = None,
) -> tuple[SQL, tuple]:
    """
    Convert filters from dict format to an SQL query and a tuple of params to query pgvector.

    Args:
        filters (dict[str, Any]): The filters to convert.
        operator (Literal["WHERE", "AND"], optional): The logical operator to use. Defaults to "WHERE".
        top_level_fields (set[str] | None, optional): Fields stored as table columns instead of metadata.

    Returns:
        tuple[SQL, tuple]: The SQL query and a tuple of params to query pgvector.
    """
    if not isinstance(filters, dict):
        msg = "Filters must be a dictionary"
        raise VectorStoreFilterException(msg)

    filters = normalize_filters(filters)
    if not filters:
        msg = "No filters provided"
        raise VectorStoreFilterException(msg)

    filters = _qualify_metadata_fields(filters, top_level_fields or DEFAULT_TOP_LEVEL_FIELDS)

    if "field" in filters:
        query, values = _parse_comparison_condition(filters)
    else:
        query, values = _parse_logical_condition(filters)

    where_clause = SQL(f" {operator} ") + SQL(query)
    params = tuple(value for value in values if value != NO_VALUE)

    return where_clause, params


def _qualify_metadata_fields(filters: dict[str, Any], top_level_fields: set[str] | frozenset[str]) -> dict[str, Any]:
    """Qualify backend-agnostic metadata filter fields for PGVector's JSONB metadata column."""
    if "field" in filters:
        condition = filters.copy()
        field = condition["field"]
        if not isinstance(field, str):
            msg = f"Filter field must be a string, got {type(field)}"
            raise VectorStoreFilterException(msg)
        if field in top_level_fields or field.startswith("metadata."):
            return condition
        if "." in field:
            # Anything that is neither a known column nor a metadata key would be inlined into the SQL as-is.
            msg = f"Unknown filter field '{field}'. Use a top-level field or 'metadata.<key>'"
            raise VectorStoreFilterException(msg)
        condition["field"] = f"metadata.{field}"
        return condition

    if "conditions" not in filters:
        return filters

    condition = filters.copy()
    condition["conditions"] = [_qualify_metadata_fields(c, top_level_fields) for c in filters["conditions"]]
    return condition


def _parse_logical_condition(condition: dict[str, Any]) -> tuple[str, list[Any]]:
    """
    Parses a logical condition in the filter.

    Args:
        condition (dict[str, Any]): The logical condition to be parsed.

    Returns:
        dict[str, Any]: Parsed logical condition.

    Raises:
        VectorStoreFilterException: If the condition is not properly formatted or has an unknown
        operator.
    """
    if "operator" not in condition:
        msg = f"'operator' key missing in {condition}"
        raise VectorStoreFilterException(msg)
    if "conditions" not in condition:
        msg = f"'conditions' key missing in {condition}"
        raise VectorStoreFilterException(msg)

    operator = condition["operator"]
    if operator not in LOGICAL_OPERATORS:
        msg = f"unknown logical operator '{operator}'."
        raise VectorStoreFilterException(msg)

    query_parts, values = [], []
    for c in condition["conditions"]:
        if "field" in c:
            query, vals = _parse_comparison_condition(c)
        else:
            query, vals = _parse_logical_condition(c)

        query_parts.append(query)
        values.append(vals)

    values = [item for sublist in values for item in sublist] if isinstance(values[0], list) else values

    if operator == "AND":
        sql_query = f"({' AND '.join(query_parts)})"
    elif operator == "OR":
        sql_query = f"({' OR '.join(query_parts)})"
    elif operator == "NOT":
        # IS NOT TRUE, not NOT: a row whose field is missing makes the group NULL, and NOT NULL would drop it, unlike
        # `!=` and `not in` here, which keep such rows.
        sql_query = f"(({' AND '.join(query_parts)}) IS NOT TRUE)"
    else:
        msg = f"Unknown logical operator '{operator}'"
        raise VectorStoreFilterException(msg)

    return sql_query, values


def _parse_comparison_condition(condition: dict[str, Any]) -> tuple[str, list[Any]]:
    """
    Parses a comparison condition in the filter.

    Args:
        condition (dict[str, Any]): The comparison condition to be parsed.

    Returns:
        dict[str, Any]: Parsed comparison condition.

    Raises:
        VectorStoreFilterException: If the condition is not properly formatted.
    """

    if "field" not in condition:
        # 'field' key is only found in comparison dictionaries.
        # We assume this is a logic dictionary since it's not present.
        return _parse_logical_condition(condition)

    field: str = condition["field"]
    if "operator" not in condition:
        msg = f"'operator' key missing in {condition}"
        raise VectorStoreFilterException(msg)
    if "value" not in condition:
        msg = f"'value' key missing in {condition}"
        raise VectorStoreFilterException(msg)

    operator: str = condition["operator"]
    if operator not in COMPARISON_OPERATORS:
        msg = f"Unknown comparison operator '{operator}'. Valid operators are: {list(COMPARISON_OPERATORS.keys())}"
        raise VectorStoreFilterException(msg)

    value: Any = condition["value"]

    if operator == "contains_any":
        # `contains_any` operates on the raw JSONB array, so it must bypass the
        # scalar `->>` casting applied to the other comparison operators. It also
        # returns its own params list (the JSONB key + the value array), so unlike the
        # other operators it is returned as-is instead of being wrapped in a list.
        return _contains_any(field, value)

    if field.startswith("metadata."):
        field = _parse_metadata_fields_in_metadata(field, value)

    field, value = COMPARISON_OPERATORS[operator](field, value)
    return field, [value]


def _parse_metadata_fields_in_metadata(field: str, value: Any) -> str:
    """
    Parses metadata fields by using the ->> operator to access keys in the metadata JSONB field
    and casting them to the correct type: text, bool, or numeric for both int and float values.

    Args:
        field (str): The field name.
        value (Any): The value to determine the type for casting.

    Returns:
        str: The modified field with the correct type casting.
    """

    field_name = field.split(".", 1)[-1]

    # The key is user-controlled: quote it as a SQL string literal, and escape `%` so psycopg
    # does not read it as a parameter placeholder.
    key_literal = SQLLiteral(field_name).as_string(None).strip().replace("%", "%%")
    field = f"metadata->>{key_literal}"

    type_value = None
    if isinstance(value, list) and value:
        type_value = PYTHON_TO_PGVECTOR_DATA_TYPE.get(type(value[0]))
    else:
        type_value = PYTHON_TO_PGVECTOR_DATA_TYPE.get(type(value))

    if type_value == "numeric":
        # An int value and a float value compare alike against stored ints and floats, and a stored value that is no
        # number, such as a bool or a word, compares as NULL rather than failing the whole query on the cast.
        field = f"(CASE WHEN ({field}) ~ '{NUMERIC_TEXT_PATTERN}' THEN {field} END)::numeric"
    elif type_value:
        field = f"({field})::{type_value}"

    return field


def _validate_equality_value(value: Any) -> None:
    """
    Validate value type for equality operators.

    Args:
        value (Any): Value to be validated.

    Raises:
        VectorStoreFilterException: If the value type is not supported.
    """
    supported_types = (str, int, float, bool)
    if not isinstance(value, supported_types):
        msg = f"Unsupported type for comparison: {type(value)}. " f"Types supported by PGVector are: {supported_types}"
        raise VectorStoreFilterException(msg)


def _validate_list_value(field: str, value: Any, operator: str) -> None:
    """
    Validate list values for 'in' and 'not in' operators.

    Args:
        field (str): Field name.
        value (Any): Value to be validated.
        operator (str): Comparison operator.

    Raises:
        VectorStoreFilterException: If the value is not a list or contains unsupported types.
    """
    if not isinstance(value, list):
        msg = f"{field}'s value must be a list when using '{operator}' comparator in PGVector"
        raise VectorStoreFilterException(msg)

    supported_types = (int, float, str)
    for v in value:
        if not isinstance(v, supported_types):
            msg = (
                f"Unsupported type for '{operator}' comparison: {type(v)}. "
                f"Types supported by PGVector are: {supported_types}"
            )
            raise VectorStoreFilterException(msg)


def _validate_comparison_value(value: Any) -> None:
    """
    Common validation for comparison operators.

    Args:
        value (Any): Value to be validated.

    Raises:
        VectorStoreFilterException: If the value is of an unsupported type.
    """
    if isinstance(value, str):
        try:
            datetime.fromisoformat(value)
        except (ValueError, TypeError) as exc:
            msg = "Can't compare strings using operators '>', '>=', '<', '<='. "
            raise VectorStoreFilterException(msg) from exc
    if isinstance(value, (list, Jsonb)):
        msg = f"Filter value can't be of type {type(value)} using operators '>', '>=', '<', '<='"
        raise VectorStoreFilterException(msg)


def _comparison_operator(field: str, value: Any, operator: str) -> tuple[str, Any]:
    """
    Generic comparison operator function.

    Args:
        field (str): Field name.
        value (Any): Value to compare against.
        operator (str): Comparison operator.

    Returns:
        tuple[str, Any]: The query string and the value to be used in the query.
    """
    _validate_comparison_value(value)
    return f"{field} {operator} %s", value


def _equal(field: str, value: Any) -> tuple[str, Any]:
    """
    Creates a `==` comparison filter.

    Args:
        field (str): The field to compare.
        value (Any): The value to compare against.

    Returns:
        tuple[str, list]: A `==` comparison SQL query and params to use in the query.

    Raises:
        VectorStoreFilterException: If the value type is not supported.
    """
    if value is None:
        return f"{field} IS NULL", NO_VALUE
    _validate_equality_value(value)
    return f"{field} = %s", value


def _not_equal(field: str, value: Any) -> tuple[str, Any]:
    """
    Creates a `!=` comparison filter.

    Args:
        field (str): The field to compare.
        value (Any): The value to compare against.

    Returns:
        tuple[str, list]: A `!=` comparison SQL query and params to use in the query.

    Raises:
        VectorStoreFilterException: If the value type is not supported.
    """
    _validate_equality_value(value)
    return f"{field} IS DISTINCT FROM %s", value


def _greater_than(field: str, value: Any) -> tuple[str, Any]:
    """
    Creates a `>` comparison filter.

    Args:
        field (str): The field to compare.
        value (Any): The value to compare against.

    Returns:
        tuple[str, list]: A `>` comparison SQL query and params to use in the query.

    Raises:
        VectorStoreFilterException: If the value type is not supported.
    """
    return _comparison_operator(field, value, ">")


def _greater_than_equal(field: str, value: Any) -> tuple[str, Any]:
    """
    Creates a `>=` comparison filter.

    Args:
        field (str): The field to compare.
        value (Any): The value to compare against.

    Returns:
        tuple[str, list]: A `>=` comparison SQL query and params to use in the query.

    Raises:
        VectorStoreFilterException: If the value type is not supported.
    """
    return _comparison_operator(field, value, ">=")


def _less_than(field: str, value: Any) -> tuple[str, Any]:
    """
    Creates a `<` comparison filter.

    Args:
        field (str): The field to compare.
        value (Any): The value to compare against.

    Returns:
        tuple[str, list]: A `<` comparison SQL query and params to use in the query.

    Raises:
        VectorStoreFilterException: If the value type is not supported.
    """
    return _comparison_operator(field, value, "<")


def _less_than_equal(field: str, value: Any) -> tuple[str, Any]:
    """
    Creates a `<=` comparison filter.

    Args:
        field (str): The field to compare.
        value (Any): The value to compare against.

    Returns:
        tuple[str, list]: A `<=` comparison SQL query and params to use in the query.

    Raises:
        VectorStoreFilterException: If the value type is not supported.
    """
    return _comparison_operator(field, value, "<=")


def _array_type(field: str, value: list) -> str:
    """
    Returns the SQL type the `in` / `not in` array must be cast to so it matches the (possibly cast) field.

    Args:
        field (str): The field to compare, already cast by `_parse_metadata_fields_in_metadata` if needed.
        value (list): The list of values to compare against.

    Returns:
        str: The type name of the array elements.
    """
    type_value = PYTHON_TO_PGVECTOR_DATA_TYPE.get(type(value[0])) if value else None
    return type_value if type_value and field.endswith(f")::{type_value}") else "text"


def _not_in(field: str, value: Any) -> tuple[str, list]:
    """
    Creates a `not in` comparison filter.

    Args:
        field (str): The field to compare.
        value (Any): The list of values to compare against.

    Returns:
        tuple[str, list]: A `not in` comparison SQL query and params to use in the query.

    Raises:
        VectorStoreFilterException: If the value is not a list or contains unsupported types.
    """
    _validate_list_value(field, value, "not in")
    return f"({field} IS NULL OR {field} != ALL(%s::{_array_type(field, value)}[]))", value


def _in(field: str, value: Any) -> tuple[str, list]:
    """
    Creates a `in` comparison filter.

    Args:
        field (str): The field to compare.
        value (Any): The list of values to compare against.

    Returns:
        tuple[str, list]: A `in` comparison SQL query and params to use in the query.

    Raises:
        VectorStoreFilterException: If the value is not a list or contains unsupported types.
    """
    _validate_list_value(field, value, "in")
    return f"{field} = ANY(%s::{_array_type(field, value)}[])", value


def _contains_any(field: str, value: Any) -> tuple[str, list]:
    """
    Creates a `contains_any` (union) comparison filter.

    Args:
        field (str): The field to compare (already qualified, e.g. ``metadata.tags``).
        value (Any): The list of values to compare against.

    Returns:
        tuple[str, list]: A `contains_any` comparison SQL query and params to use in the query.

    Raises:
        VectorStoreFilterException: If the value is not a list or contains unsupported types.
    """
    _validate_list_value(field, value, "contains_any")

    text_values = [str(v) for v in value]

    if not field.startswith("metadata."):
        msg = f"'contains_any' is only supported on metadata list fields, got '{field}'"
        raise VectorStoreFilterException(msg)

    field_name = field.split(".", 1)[1]
    query = (
        "EXISTS (SELECT 1 FROM jsonb_array_elements_text("
        "CASE WHEN jsonb_typeof(metadata->%s) = 'array' THEN metadata->%s ELSE '[]'::jsonb END"
        ") AS elem WHERE elem = ANY(%s::text[]))"
    )
    return query, [field_name, field_name, text_values]


LOGICAL_OPERATORS = ["AND", "OR", "NOT"]

COMPARISON_OPERATORS = {
    "==": _equal,
    "!=": _not_equal,
    ">": _greater_than,
    ">=": _greater_than_equal,
    "<": _less_than,
    "<=": _less_than_equal,
    "in": _in,
    "not in": _not_in,
    "contains_any": _contains_any,
}
