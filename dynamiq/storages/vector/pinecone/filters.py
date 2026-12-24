from typing import Any

from dynamiq.storages.vector.exceptions import VectorStoreFilterException
from dynamiq.storages.vector.utils import normalize_filters


def _normalize_filters(filters: dict[str, Any]) -> dict[str, Any] | None:
    """
    Converts filters to Pinecone compatible filters.

    Args:
        filters (dict[str, Any]): The filters to be normalized.

    Returns:
        dict[str, Any] | None: Normalized filters compatible with Pinecone, or None when they constrain nothing.

    Raises:
        VectorStoreFilterException: If filters are not in the correct format.

    Reference:
        https://docs.pinecone.io/docs/metadata-filtering
    """
    if not isinstance(filters, dict):
        msg = "Filters must be a dictionary"
        raise VectorStoreFilterException(msg)

    filters = normalize_filters(filters)
    if filters is None:
        return None
    if "field" in filters:
        return _parse_comparison_condition(filters)
    return _parse_logical_condition(filters)


def _parse_logical_condition(condition: dict[str, Any]) -> dict[str, Any]:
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
    if operator == "NOT":
        inverted_condition = _invert_condition({**condition, "operator": "AND"})
        return _parse_logical_condition(inverted_condition)

    if operator in LOGICAL_OPERATORS:
        conditions = [_parse_comparison_condition(c) for c in condition["conditions"]]
        return {LOGICAL_OPERATORS[operator]: conditions}

    msg = f"Unknown logical operator '{operator}'"
    raise VectorStoreFilterException(msg)


def _invert_condition(filters: dict[str, Any]) -> dict[str, Any]:
    """
    Inverts a filter condition using De Morgan's laws so that ``NOT`` groups can be
    expressed with Pinecone's supported ``$and`` / ``$or`` and comparison operators.

    Args:
        filters (dict[str, Any]): The filter condition to invert.

    Returns:
        dict[str, Any]: The inverted filter condition.

    Raises:
        VectorStoreFilterException: If an operator cannot be inverted.
    """
    inverted_condition = filters.copy()
    if "operator" not in filters:
        return inverted_condition
    operator = filters["operator"]
    if operator not in OPERATOR_INVERSE:
        msg = (
            f"Operator '{operator}' cannot be used inside a 'NOT' filter for Pinecone. "
            f"Invertible operators are: {sorted(OPERATOR_INVERSE)}"
        )
        raise VectorStoreFilterException(msg)
    inverted_condition["operator"] = OPERATOR_INVERSE[operator]
    # NOT means "not all of", so negating it gives back the AND of its untouched conditions.
    if "conditions" in filters and operator != "NOT":
        inverted_condition["conditions"] = [_invert_condition(c) for c in filters["conditions"]]
    return inverted_condition


def _parse_comparison_condition(condition: dict[str, Any]) -> dict[str, Any]:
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
    if field.startswith("metadata."):
        # PineconeVectorStore flattens metadata into the record, so the prefix is accepted and dropped.
        field = field.replace("metadata.", "")

    value: Any = condition["value"]

    if operator not in COMPARISON_OPERATORS:
        msg = f"Unknown comparison operator '{operator}'. Pinecone supports: {sorted(COMPARISON_OPERATORS)}"
        raise VectorStoreFilterException(msg)
    return COMPARISON_OPERATORS[operator](field, value)


def _equal(field: str, value: Any) -> dict[str, Any]:
    """
    Creates an equality comparison filter.

    Args:
        field (str): The field to compare.
        value (Any): The value to compare against.

    Returns:
        dict[str, Any]: An equality comparison filter.

    Raises:
        VectorStoreFilterException: If the value type is not supported.
    """
    supported_types = (str, int, float, bool)
    if not isinstance(value, supported_types):
        msg = (
            f"Unsupported type for 'equal' comparison: {type(value)}. "
            f"Types supported by Pinecone are: {supported_types}"
        )
        raise VectorStoreFilterException(msg)

    return {field: {"$eq": value}}


def _not_equal(field: str, value: Any) -> dict[str, Any]:
    """
    Creates a not equal comparison filter.

    Args:
        field (str): The field to compare.
        value (Any): The value to compare against.

    Returns:
        dict[str, Any]: A not equal comparison filter.

    Raises:
        VectorStoreFilterException: If the value type is not supported.
    """
    supported_types = (str, int, float, bool)
    if not isinstance(value, supported_types):
        msg = (
            f"Unsupported type for 'not equal' comparison: {type(value)}. "
            f"Types supported by Pinecone are: {supported_types}"
        )
        raise VectorStoreFilterException(msg)

    return {field: {"$ne": value}}


def _greater_than(field: str, value: Any) -> dict[str, Any]:
    """
    Creates a greater than comparison filter.

    Args:
        field (str): The field to compare.
        value (Any): The value to compare against.

    Returns:
        dict[str, Any]: A greater than comparison filter.

    Raises:
        VectorStoreFilterException: If the value type is not supported.
    """
    supported_types = (int, float)
    if not isinstance(value, supported_types):
        msg = (
            f"Unsupported type for 'greater than' comparison: {type(value)}. "
            f"Types supported by Pinecone are: {supported_types}"
        )
        raise VectorStoreFilterException(msg)

    return {field: {"$gt": value}}


def _greater_than_equal(field: str, value: Any) -> dict[str, Any]:
    """
    Creates a greater than or equal comparison filter.

    Args:
        field (str): The field to compare.
        value (Any): The value to compare against.

    Returns:
        dict[str, Any]: A greater than or equal comparison filter.

    Raises:
        VectorStoreFilterException: If the value type is not supported.
    """
    supported_types = (int, float)
    if not isinstance(value, supported_types):
        msg = (
            f"Unsupported type for 'greater than equal' comparison: {type(value)}. "
            f"Types supported by Pinecone are: {supported_types}"
        )
        raise VectorStoreFilterException(msg)

    return {field: {"$gte": value}}


def _less_than(field: str, value: Any) -> dict[str, Any]:
    """
    Creates a less than comparison filter.

    Args:
        field (str): The field to compare.
        value (Any): The value to compare against.

    Returns:
        dict[str, Any]: A less than comparison filter.

    Raises:
        VectorStoreFilterException: If the value type is not supported.
    """
    supported_types = (int, float)
    if not isinstance(value, supported_types):
        msg = (
            f"Unsupported type for 'less than' comparison: {type(value)}. "
            f"Types supported by Pinecone are: {supported_types}"
        )
        raise VectorStoreFilterException(msg)

    return {field: {"$lt": value}}


def _less_than_equal(field: str, value: Any) -> dict[str, Any]:
    """
    Creates a less than or equal comparison filter.

    Args:
        field (str): The field to compare.
        value (Any): The value to compare against.

    Returns:
        dict[str, Any]: A less than or equal comparison filter.

    Raises:
        VectorStoreFilterException: If the value type is not supported.
    """
    supported_types = (int, float)
    if not isinstance(value, supported_types):
        msg = (
            f"Unsupported type for 'less than equal' comparison: {type(value)}. "
            f"Types supported by Pinecone are: {supported_types}"
        )
        raise VectorStoreFilterException(msg)

    return {field: {"$lte": value}}


def _not_in(field: str, value: Any) -> dict[str, Any]:
    """
    Creates a not in comparison filter.

    Args:
        field (str): The field to compare.
        value (Any): The list of values to compare against.

    Returns:
        dict[str, Any]: A not in comparison filter.

    Raises:
        VectorStoreFilterException: If the value is not a list or contains unsupported types.
    """
    if not isinstance(value, list):
        msg = (
            f"{field}'s value must be a list when using 'not in' comparator in Pinecone"
        )
        raise VectorStoreFilterException(msg)

    supported_types = (int, float, str)
    for v in value:
        if not isinstance(v, supported_types):
            msg = (
                f"Unsupported type for 'not in' comparison: {type(v)}. "
                f"Types supported by Pinecone are: {supported_types}"
            )
            raise VectorStoreFilterException(msg)

    return {field: {"$nin": value}}


def _in(field: str, value: Any) -> dict[str, Any]:
    """
    Creates an in comparison filter.

    Args:
        field (str): The field to compare.
        value (Any): The list of values to compare against.

    Returns:
        dict[str, Any]: An in comparison filter.

    Raises:
        VectorStoreFilterException: If the value is not a list or contains unsupported types.
    """
    if not isinstance(value, list):
        msg = f"{field}'s value must be a list when using 'in' comparator in Pinecone"
        raise VectorStoreFilterException(msg)

    supported_types = (int, float, str)
    for v in value:
        if not isinstance(v, supported_types):
            msg = (
                f"Unsupported type for 'in' comparison: {type(v)}. "
                f"Types supported by Pinecone are: {supported_types}"
            )
            raise VectorStoreFilterException(msg)

    return {field: {"$in": value}}


def _contains_any(field: str, value: Any) -> dict[str, Any]:
    """
    Creates a 'contains any' (union) comparison filter.

    Matches vectors whose list-valued metadata ``field`` shares at least one element
    with ``value``. Pinecone's ``$in`` operator matches when a list metadata field
    contains any of the given values.

    Args:
        field (str): The field to compare.
        value (Any): The list of values to compare against.

    Returns:
        dict[str, Any]: A 'contains any' comparison filter.

    Raises:
        VectorStoreFilterException: If the value is not a list or contains unsupported types.
    """
    if not isinstance(value, list):
        msg = f"{field}'s value must be a list when using 'contains_any' comparator in Pinecone"
        raise VectorStoreFilterException(msg)

    supported_types = (int, float, str)
    for v in value:
        if not isinstance(v, supported_types):
            msg = (
                f"Unsupported type for 'contains_any' comparison: {type(v)}. "
                f"Types supported by Pinecone are: {supported_types}"
            )
            raise VectorStoreFilterException(msg)

    return {field: {"$in": value}}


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

LOGICAL_OPERATORS = {"AND": "$and", "OR": "$or"}

OPERATOR_INVERSE = {
    "==": "!=",
    "!=": "==",
    ">": "<=",
    ">=": "<",
    "<": ">=",
    "<=": ">",
    "in": "not in",
    "not in": "in",
    "contains_any": "not in",
    "AND": "OR",
    "OR": "AND",
    "NOT": "AND",
}
