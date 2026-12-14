from collections.abc import Collection
from datetime import datetime, timezone
from operator import ge, gt, le, lt
from typing import Any

from dateutil import parser
from weaviate.collections.classes.filters import Filter, FilterReturn

from dynamiq.storages.vector.exceptions import VectorStoreFilterException
from dynamiq.storages.vector.utils import normalize_filters


def convert_filters(filters: dict[str, Any]) -> FilterReturn | None:
    """
    Convert filters from dynamiq format to Weaviate format.

    Args:
        filters (dict[str, Any]): Filters in dynamiq format.

    Returns:
        FilterReturn | None: Filters in Weaviate format, or None when they constrain nothing.

    Raises:
        VectorStoreFilterException: If filters are not a dictionary or none are given.
    """
    if not isinstance(filters, dict):
        msg = "Filters must be a dictionary"
        raise VectorStoreFilterException(msg)
    if not filters:
        msg = "No filters provided"
        raise VectorStoreFilterException(msg)

    filters = normalize_filters(filters)
    if filters is None:
        return None

    if "field" in filters:
        return Filter.all_of([_parse_comparison_condition(filters)])
    return _parse_logical_condition(filters)


OPERATOR_INVERSE = {
    "==": "!=",
    "!=": "==",
    ">": "<=",
    ">=": "<",
    "<": ">=",
    "<=": ">",
    "in": "not in",
    "not in": "in",
    "AND": "OR",
    "OR": "AND",
    "NOT": "AND",
}


_MEMBERSHIP_OPERATORS = frozenset({"==", "!=", "in", "not in", "contains_any", "contains_all"})
_RANGE_OPERATORS = {">": gt, ">=": ge, "<": lt, "<=": le}


def matches_whole_text_values(
    filters: dict[str, Any] | None,
    properties: dict[str, Any],
    free_text_fields: Collection[str] = (),
    case_sensitive_fields: Collection[str] = (),
) -> bool:
    """
    Whether an object the server matched to the filters still matches them when text values compare whole.

    Weaviate compares text by the tokens its tokenization splits it into. On a property tokenized into words, as are
    the properties Weaviate creates on the first write, a filter for "team:eng" also matches "team:eng-leads", and one
    for "public" matches "team:public-relations". Here the
    filters are evaluated on the object's values, with text compared whole and ignoring case as word tokenization
    does, so that an OR of a text comparison and another comparison is decided too. Comparisons on
    `free_text_fields`, where matching words is intended, and comparisons this check cannot evaluate are left to the
    server.

    Args:
        filters (dict[str, Any] | None): Filters in dynamiq format.
        properties (dict[str, Any]): The object's properties.
        free_text_fields (Collection[str]): Properties whose text filters match words, such as the content.
        case_sensitive_fields (Collection[str]): Properties whose tokenization keeps case, as field and whitespace
            tokenization do, so their text compares with case.

    Returns:
        bool: False when the object's values cannot satisfy the filters.
    """
    normalized = normalize_filters(filters) if filters else None
    return normalized is None or _evaluate(normalized, properties, free_text_fields, case_sensitive_fields) is not False


def filter_fields(filters: dict[str, Any]) -> set[str]:
    """Return the properties that filters in dynamiq format compare."""
    normalized = normalize_filters(filters)
    if normalized is None:
        return set()
    if "conditions" in normalized:
        return set().union(*(filter_fields(condition) for condition in normalized["conditions"]))
    return {normalized["field"].replace("metadata.", "")}


def _evaluate(
    condition: dict[str, Any],
    properties: dict[str, Any],
    free_text_fields: Collection[str],
    case_sensitive_fields: Collection[str] = (),
) -> bool | None:
    """True or False when the object's values decide the condition, None when only the server's result can."""
    if "conditions" in condition:
        results = [_evaluate(c, properties, free_text_fields, case_sensitive_fields) for c in condition["conditions"]]
        if condition["operator"] == "OR":
            if True in results:
                return True
            return False if all(result is False for result in results) else None
        # NOT negates the AND of its conditions.
        all_of = False if False in results else (True if all(result is True for result in results) else None)
        if condition["operator"] == "NOT":
            return None if all_of is None else not all_of
        return all_of

    field = condition["field"].replace("metadata.", "")
    if field in free_text_fields:
        return None
    stored = properties.get(field)
    stored_values = stored if isinstance(stored, list) else ([] if stored is None else [stored])
    value = condition["value"]
    values = value if isinstance(value, list) else [value]
    comparable = _comparable_values(values, stored_values, casefold=field not in case_sensitive_fields)
    if comparable is None:
        return None
    wanted, held = comparable

    operator_name = condition["operator"]
    if operator_name in _RANGE_OPERATORS:
        # Ranges over text or over arrays keep the server's result.
        if len(wanted) != 1 or isinstance(stored, list) or isinstance(wanted[0], str):
            return None
        return bool(held) and _RANGE_OPERATORS[operator_name](held[0], wanted[0])
    if operator_name not in _MEMBERSHIP_OPERATORS or not wanted:
        return None
    found = [v in held for v in wanted]
    if operator_name == "contains_all":
        return all(found)
    if operator_name in ("!=", "not in"):
        return not any(found)
    return any(found)


def _comparable_values(
    values: list[Any], stored_values: list[Any], casefold: bool = True
) -> tuple[list[Any], list[Any]] | None:
    """The filter's and the object's values in a form that compares as Weaviate compares them, or None."""
    if all(isinstance(v, str) for v in values) and all(isinstance(s, str) for s in stored_values):
        if not casefold:
            return values, stored_values
        return [v.casefold() for v in values], [s.casefold() for s in stored_values]
    if all(isinstance(v, bool) for v in values) and all(isinstance(s, bool) for s in stored_values):
        return values, stored_values
    if all(_is_number(v) for v in values) and all(_is_number(s) for s in stored_values):
        return values, stored_values
    holds_dates = stored_values and all(isinstance(s, datetime) for s in stored_values)
    if holds_dates and all(isinstance(v, str) for v in values):
        try:
            return [_as_utc(parser.isoparse(v)) for v in values], [_as_utc(s) for s in stored_values]
        except ValueError:
            return None
    return None


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _as_utc(value: datetime) -> datetime:
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value


def _invert_condition(filters: dict[str, Any]) -> dict[str, Any]:
    """
    Invert condition recursively. Weaviate doesn't support NOT filters so we need to invert them.

    Args:
        filters (dict[str, Any]): The filter condition to invert.

    Returns:
        dict[str, Any]: The inverted filter condition.
    """
    inverted_condition = filters.copy()
    if "operator" not in filters:
        return inverted_condition
    operator = filters["operator"]
    if operator not in OPERATOR_INVERSE:
        # 'contains_any' / 'contains_all' have no single-operator negation in Weaviate
        # ("contains none" is not a native operator), so a NOT wrapping them cannot be
        # inverted. Fail with a clear message instead of a KeyError.
        msg = (
            f"Operator '{operator}' cannot be used inside a 'NOT' filter for Weaviate. "
            f"Invertible operators are: {sorted(OPERATOR_INVERSE)}"
        )
        raise VectorStoreFilterException(msg)
    inverted_condition["operator"] = OPERATOR_INVERSE[operator]
    # NOT means "not all of", so negating it gives back the AND of its untouched conditions.
    if "conditions" in filters and operator != "NOT":
        inverted_condition["conditions"] = []
        for condition in filters["conditions"]:
            inverted_condition["conditions"].append(_invert_condition(condition))

    return inverted_condition


LOGICAL_OPERATORS = {
    "AND": Filter.all_of,
    "OR": Filter.any_of,
}


def _parse_logical_condition(condition: dict[str, Any]) -> FilterReturn:
    """
    Parse logical conditions in the filter.

    Args:
        condition (dict[str, Any]): The logical condition to parse.

    Returns:
        FilterReturn: The parsed logical condition.

    Raises:
        VectorStoreFilterException: If the operator or conditions are missing or unknown.
    """
    if "operator" not in condition:
        msg = f"'operator' key missing in {condition}"
        raise VectorStoreFilterException(msg)
    if "conditions" not in condition:
        msg = f"'conditions' key missing in {condition}"
        raise VectorStoreFilterException(msg)

    operator = condition["operator"]
    if operator in ["AND", "OR"]:
        operands = []
        for c in condition["conditions"]:
            if "field" not in c:
                operands.append(_parse_logical_condition(c))
            else:
                operands.append(_parse_comparison_condition(c))
        return LOGICAL_OPERATORS[operator](operands)
    elif operator == "NOT":
        inverted_conditions = _invert_condition({**condition, "operator": "AND"})
        return _parse_logical_condition(inverted_conditions)
    else:
        msg = f"Unknown logical operator '{operator}'"
        raise VectorStoreFilterException(msg)


def _handle_date(value: Any) -> str:
    """
    Handle date values by converting them to ISO format if possible.

    Args:
        value (Any): The value to handle.

    Returns:
        str: The handled value.
    """
    if isinstance(value, str):
        try:
            parsed = parser.isoparse(value)
        except ValueError:
            return value
        # The "Z" written below claims UTC, so a time with an offset is first moved to UTC.
        if parsed.tzinfo is not None:
            parsed = parsed.astimezone(timezone.utc)
        return parsed.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    return value


def _equal(field: str, value: Any) -> FilterReturn:
    """
    Create an equality filter.

    Args:
        field (str): The field to filter on.
        value (Any): The value to compare against.

    Returns:
        FilterReturn: The equality filter.
    """
    if value is None:
        return Filter.by_property(field).is_none(True)
    return Filter.by_property(field).equal(_handle_date(value))


def _not_equal(field: str, value: Any) -> FilterReturn:
    """
    Create a not equal filter.

    Args:
        field (str): The field to filter on.
        value (Any): The value to compare against.

    Returns:
        FilterReturn: The not equal filter.
    """
    if value is None:
        return Filter.by_property(field).is_none(False)

    return Filter.by_property(field).not_equal(
        _handle_date(value)
    ) | Filter.by_property(field).is_none(True)


def _greater_than(field: str, value: Any) -> FilterReturn:
    """
    Create a greater than filter.

    Args:
        field (str): The field to filter on.
        value (Any): The value to compare against.

    Returns:
        FilterReturn: The greater than filter.

    Raises:
        VectorStoreFilterException: If the value is incompatible with the greater than operation.
    """
    if value is None:
        return _match_no_document(field)
    if isinstance(value, str):
        try:
            parser.isoparse(value)
        except (ValueError, TypeError) as exc:
            msg = (
                "Can't compare strings using operators '>', '>=', '<', '<='. "
                "Strings are only comparable if they are ISO formatted dates."
            )
            raise VectorStoreFilterException(msg) from exc
    return Filter.by_property(field).greater_than(_handle_date(value))


def _greater_than_equal(field: str, value: Any) -> FilterReturn:
    """
    Create a greater than or equal filter.

    Args:
        field (str): The field to filter on.
        value (Any): The value to compare against.

    Returns:
        FilterReturn: The greater than or equal filter.

    Raises:
        VectorStoreFilterException: If the value is incompatible with the greater than or equal operation.
    """
    if value is None:
        return _match_no_document(field)
    if isinstance(value, str):
        try:
            parser.isoparse(value)
        except (ValueError, TypeError) as exc:
            msg = (
                "Can't compare strings using operators '>', '>=', '<', '<='. "
                "Strings are only comparable if they are ISO formatted dates."
            )
            raise VectorStoreFilterException(msg) from exc
    return Filter.by_property(field).greater_or_equal(_handle_date(value))


def _less_than(field: str, value: Any) -> FilterReturn:
    """
    Create a less than filter.

    Args:
        field (str): The field to filter on.
        value (Any): The value to compare against.

    Returns:
        FilterReturn: The less than filter.

    Raises:
        VectorStoreFilterException: If the value is incompatible with the less than operation.
    """
    if value is None:
        return _match_no_document(field)
    if isinstance(value, str):
        try:
            parser.isoparse(value)
        except (ValueError, TypeError) as exc:
            msg = (
                "Can't compare strings using operators '>', '>=', '<', '<='. "
                "Strings are only comparable if they are ISO formatted dates."
            )
            raise VectorStoreFilterException(msg) from exc
    return Filter.by_property(field).less_than(_handle_date(value))


def _less_than_equal(field: str, value: Any) -> FilterReturn:
    """
    Create a less than or equal filter.

    Args:
        field (str): The field to filter on.
        value (Any): The value to compare against.

    Returns:
        FilterReturn: The less than or equal filter.

    Raises:
        VectorStoreFilterException: If the value is incompatible with the less than or equal operation.
    """
    if value is None:
        return _match_no_document(field)
    if isinstance(value, str):
        try:
            parser.isoparse(value)
        except (ValueError, TypeError) as exc:
            msg = (
                "Can't compare strings using operators '>', '>=', '<', '<='. "
                "Strings are only comparable if they are ISO formatted dates."
            )
            raise VectorStoreFilterException(msg) from exc
    return Filter.by_property(field).less_or_equal(_handle_date(value))


def _in(field: str, value: Any) -> FilterReturn:
    """
    Create an 'in' filter.

    Args:
        field (str): The field to filter on.
        value (Any): The value to compare against.

    Returns:
        FilterReturn: The 'in' filter.

    Raises:
        VectorStoreFilterException: If the value is not a list.
    """
    if not isinstance(value, list):
        msg = f"{field}'s value must be a list when using 'in' or 'not in' comparators"
        raise VectorStoreFilterException(msg)

    return Filter.by_property(field).contains_any(value)


def _not_in(field: str, value: Any) -> FilterReturn:
    """
    Create a 'not in' filter.

    Args:
        field (str): The field to filter on.
        value (Any): The value to compare against.

    Returns:
        FilterReturn: The 'not in' filter.

    Raises:
        VectorStoreFilterException: If the value is not a list.
    """
    if not isinstance(value, list):
        msg = f"{field}'s value must be a list when using 'in' or 'not in' comparators"
        raise VectorStoreFilterException(msg)
    operands = [Filter.by_property(field).not_equal(v) for v in value]
    return Filter.all_of(operands)


def _contains_any(field: str, value: Any) -> FilterReturn:
    """
    Create a 'contains any' (union) filter.

    Matches documents whose ``field`` contains at least one of the given values.
    See https://docs.weaviate.io/weaviate/search/filters#containsany-filter

    Args:
        field (str): The field to filter on.
        value (Any): The list of values to compare against.

    Returns:
        FilterReturn: The 'contains any' filter.

    Raises:
        VectorStoreFilterException: If the value is not a list.
    """
    if not isinstance(value, list):
        msg = f"{field}'s value must be a list when using 'contains_any' or 'contains_all' comparators"
        raise VectorStoreFilterException(msg)

    return Filter.by_property(field).contains_any(value)


def _contains_all(field: str, value: Any) -> FilterReturn:
    """
    Create a 'contains all' (intersection) filter.

    Matches documents whose ``field`` contains every one of the given values.
    See https://docs.weaviate.io/weaviate/search/filters#containsall-filter

    Args:
        field (str): The field to filter on.
        value (Any): The list of values to compare against.

    Returns:
        FilterReturn: The 'contains all' filter.

    Raises:
        VectorStoreFilterException: If the value is not a list.
    """
    if not isinstance(value, list):
        msg = f"{field}'s value must be a list when using 'contains_any' or 'contains_all' comparators"
        raise VectorStoreFilterException(msg)

    return Filter.by_property(field).contains_all(value)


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
    "contains_all": _contains_all,
}


def _parse_comparison_condition(condition: dict[str, Any]) -> FilterReturn:
    """
    Parse comparison conditions in the filter.

    Args:
        condition (dict[str, Any]): The comparison condition to parse.

    Returns:
        FilterReturn: The parsed comparison condition.

    Raises:
        VectorStoreFilterException: If the operator or value is missing in the condition.
    """
    field: str = condition["field"]

    if field.startswith("metadata."):
        # Documents are flattened because Weaviate does not support filtering on nested properties yet:
        # https://github.com/weaviate/weaviate/issues/3694
        field = field.replace("metadata.", "")

    if "operator" not in condition:
        msg = f"'operator' key missing in {condition}"
        raise VectorStoreFilterException(msg)
    if "value" not in condition:
        msg = f"'value' key missing in {condition}"
        raise VectorStoreFilterException(msg)
    operator: str = condition["operator"]
    value: Any = condition["value"]

    if operator not in COMPARISON_OPERATORS:
        msg = f"Unknown comparison operator '{operator}'. Weaviate supports: {sorted(COMPARISON_OPERATORS)}"
        raise VectorStoreFilterException(msg)
    return COMPARISON_OPERATORS[operator](field, value)


def _match_no_document(field: str) -> FilterReturn:
    """
    Returns a filter that will match no Document.

    This is used to keep the behavior consistent between different Document Stores.

    Args:
        field (str): The field to create the filter on.

    Returns:
        FilterReturn: A filter that matches no Document.
    """
    operands = [Filter.by_property(field).is_none(val) for val in [False, True]]
    return Filter.all_of(operands)
