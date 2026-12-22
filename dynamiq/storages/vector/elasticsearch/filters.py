from collections.abc import Collection
from typing import Any

from dynamiq.storages.vector.exceptions import VectorStoreFilterException
from dynamiq.storages.vector.utils import normalize_filters, qualify_metadata_fields

# The longest value the `.keyword` sub-field of dynamic mapping holds.
KEYWORD_IGNORE_ABOVE = 256
DOCUMENT_ID_FIELD = "_id"


def _normalize_filters(
    filters: dict[str, Any], top_level_fields: Collection[str] | None = None
) -> dict[str, Any] | None:
    """
    Converts filters to Elasticsearch compatible filters.

    Args:
        filters (dict[str, Any]): The filters to be normalized.
        top_level_fields (Collection[str] | None): The fields a document holds beside `metadata`. When given, every
            other field but the document id, `_id`, is read as a metadata key, so `file_id` compares
            `metadata.file_id`.

    Returns:
        dict[str, Any] | None: Normalized filters compatible with Elasticsearch, or None when they constrain nothing.

    Raises:
        VectorStoreFilterException: If filters are not in the correct format.

    Reference:
        https://www.elastic.co/guide/en/elasticsearch/reference/current/query-dsl-bool-query.html
    """
    if not isinstance(filters, dict):
        msg = "Filters must be a dictionary"
        raise VectorStoreFilterException(msg)

    filters = normalize_filters(filters)
    if filters is None:
        return None
    if top_level_fields is not None:
        filters = qualify_metadata_fields(filters, (*top_level_fields, DOCUMENT_ID_FIELD))
    if "field" in filters:
        return {LOGICAL_OPERATORS["AND"]: [_parse_comparison_condition(filters)]}
    return _parse_logical_condition(filters)


def _is_all_comparison(conditions: list[dict[str, Any]]) -> bool:
    """
    Checks if all conditions in the list are comparison conditions.

    Args:
        conditions (list[dict[str, Any]]): A list of conditions.

    Returns:
        bool: True if all conditions are comparison conditions; otherwise, False.
    """
    for condition in conditions:
        if "field" not in condition:
            return False
    return True


def _is_all_logical(conditions: list[dict[str, Any]]) -> bool:
    """
    Checks if all conditions in the list are logical conditions.

    Args:
        conditions (list[dict[str, Any]]): A list of conditions.

    Returns:
        bool: True if all conditions are logical conditions; otherwise, False.
    """
    for condition in conditions:
        if "conditions" not in condition:
            return False
    return True


def _parse_logical_condition(condition: dict[str, Any], initial: bool = True) -> dict[str, Any]:
    """
    Parses a logical condition in the filter.

    Args:
        condition (dict[str, Any]): The logical condition to be parsed.
        initial (bool, optional): A flag indicating if the condition is at the initial parsing level. Defaults to True.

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
    conditions = condition["conditions"]

    if operator == "AND":
        if _is_all_logical(conditions):
            if initial:
                # Each group stays its own `bool` clause: merging their keys would drop or loosen conditions.
                return {"must": [{"bool": _parse_logical_condition(c, initial=False)} for c in conditions]}
            else:
                msg = f"Logical conditions are only allowed at levels 0 and 1: {condition}"
                raise VectorStoreFilterException(msg)

        if not _is_all_comparison(conditions):
            msg = f"A conditions must be either logical or comparison, not both at the same level: {condition}"
            raise VectorStoreFilterException(msg)

    conditions = [_parse_comparison_condition(c) for c in conditions]

    if operator == "NOT" and len(conditions) > 1:
        # `must_not: [A, B]` excludes documents matching A or B (NOR); wrap in `must` to negate A AND B.
        return {"must_not": [{"bool": {"must": conditions}}]}

    if operator in LOGICAL_OPERATORS:
        return {LOGICAL_OPERATORS[operator]: conditions}

    msg = f"Unknown logical operator '{operator}'"
    raise VectorStoreFilterException(msg)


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
        msg = f"'field' key missing in {condition}"
        raise VectorStoreFilterException(msg)
    if "operator" not in condition:
        msg = f"'operator' key missing in {condition}"
        raise VectorStoreFilterException(msg)
    if "value" not in condition:
        msg = f"'value' key missing in {condition}"
        raise VectorStoreFilterException(msg)

    field: str = condition["field"]
    operator: str = condition["operator"]
    value: Any = condition["value"]

    if operator not in COMPARISON_OPERATORS:
        msg = f"Unknown comparison operator '{operator}'"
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
            f"Types supported by Elasticsearch are: {supported_types}"
        )
        raise VectorStoreFilterException(msg)

    if isinstance(value, str) and field.startswith("metadata."):
        return _whole_strings(field, [value])

    return {"match": {field: value}}


def _whole_strings(field: str, values: list[str]) -> dict[str, Any]:
    """
    Creates a filter for a field holding one of the strings whole, however the field is mapped.

    Dynamic mapping indexes a string as analyzed text with an exact `.keyword` sub-field, and a query on the text would
    also find values that only share words with the string, such as "eng-leads" for "eng", so the sub-field is
    compared. A field mapped as keyword or date has no such sub-field and is compared itself. A text value too long
    for the sub-field to hold compares by all its words. The query has the same number of clauses for any number of
    strings, so long lists stay under the cluster's clause limit.

    Args:
        field (str): The field to compare.
        values (list[str]): The strings to compare against.

    Returns:
        dict[str, Any]: A filter matching documents whose field holds one of the strings.
    """
    keyword = f"{field}.keyword"
    # Top-level fields, such as the content, are analyzed text without the sub-field, on which `terms` would match
    # single words, so they compare the sub-field only and match nothing.
    if not field.startswith("metadata.") and field != DOCUMENT_ID_FIELD:
        return {"terms": {keyword: values}}
    on_field = [{"terms": {field: values}}]
    on_field += [
        {"match": {field: {"query": value, "operator": "and", "lenient": True}}}
        for value in values
        if len(value) > KEYWORD_IGNORE_ABOVE
    ]
    return {
        "bool": {
            "should": [
                {"terms": {keyword: values}},
                {
                    "bool": {
                        "should": on_field,
                        "must_not": [{"exists": {"field": keyword}}],
                        "minimum_should_match": 1,
                    }
                },
            ],
            "minimum_should_match": 1,
        }
    }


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
            f"Types supported by Elasticsearch are: {supported_types}"
        )
        raise VectorStoreFilterException(msg)

    return {"range": {field: {"gt": value}}}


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
            f"Types supported by Elasticsearch are: {supported_types}"
        )
        raise VectorStoreFilterException(msg)

    return {"range": {field: {"gte": value}}}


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
            f"Types supported by Elasticsearch are: {supported_types}"
        )
        raise VectorStoreFilterException(msg)

    return {"range": {field: {"lt": value}}}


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
            f"Types supported by Elasticsearch are: {supported_types}"
        )
        raise VectorStoreFilterException(msg)

    return {"range": {field: {"lte": value}}}


def _contains_any(field: str, value: Any) -> dict[str, Any]:
    """
    Creates a 'contains any' (union) comparison filter.

    Args:
        field (str): The field to compare.
        value (Any): The list of values to compare against.

    Returns:
        dict[str, Any]: A 'contains any' comparison filter.

    Raises:
        VectorStoreFilterException: If the value is not a list.
    """
    if not isinstance(value, list):
        msg = f"{field}'s value must be a list when using 'contains_any' comparator in Elasticsearch"
        raise VectorStoreFilterException(msg)

    return _any_of(field, value)


def _not_equal(field: str, value: Any) -> dict[str, Any]:
    """
    Creates a not-equal comparison filter (the negation of ``_equal``).

    ``!=`` matches exactly the documents that ``==`` does not, so no document matches both.

    Args:
        field (str): The field to compare.
        value (Any): The value to compare against.

    Returns:
        dict[str, Any]: A ``bool``/``must_not`` filter wrapping the equality match.

    Raises:
        VectorStoreFilterException: If the value type is not supported.
    """
    return {"bool": {"must_not": [_equal(field, value)]}}


def _in(field: str, value: Any) -> dict[str, Any]:
    """
    Creates an 'in' comparison filter using Elasticsearch's ``terms`` query.

    Args:
        field (str): The field to compare.
        value (Any): The list of values to compare against.

    Returns:
        dict[str, Any]: An 'in' comparison filter.

    Raises:
        VectorStoreFilterException: If the value is not a list.
    """
    if not isinstance(value, list):
        msg = f"{field}'s value must be a list when using 'in' or 'not in' comparators in Elasticsearch"
        raise VectorStoreFilterException(msg)

    return _any_of(field, value)


def _any_of(field: str, values: list[Any]) -> dict[str, Any]:
    """
    Creates a filter for a field holding one of the values, comparing strings whole and other values as they are.

    Args:
        field (str): The field to compare.
        values (list[Any]): The values to compare against.

    Returns:
        dict[str, Any]: A filter matching documents whose field holds one of the values.
    """
    strings = [v for v in values if isinstance(v, str)]
    others = [v for v in values if not isinstance(v, str)]
    if not strings:
        return {"terms": {field: values}}
    if not others:
        return _whole_strings(field, strings)
    return {"bool": {"should": [_whole_strings(field, strings), {"terms": {field: others}}], "minimum_should_match": 1}}


def _not_in(field: str, value: Any) -> dict[str, Any]:
    """
    Creates a 'not in' comparison filter (the negation of ``_in``).

    Args:
        field (str): The field to compare.
        value (Any): The list of values to compare against.

    Returns:
        dict[str, Any]: A ``bool``/``must_not`` filter wrapping the ``terms`` query.

    Raises:
        VectorStoreFilterException: If the value is not a list.
    """
    return {"bool": {"must_not": [_in(field, value)]}}


COMPARISON_OPERATORS = {
    "==": _equal,
    "!=": _not_equal,
    "in": _in,
    "not in": _not_in,
    ">": _greater_than,
    ">=": _greater_than_equal,
    "<": _less_than,
    "<=": _less_than_equal,
    "contains_any": _contains_any,
}

LOGICAL_OPERATORS = {"AND": "must", "OR": "should", "NOT": "must_not"}
