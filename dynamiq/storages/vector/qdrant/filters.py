from datetime import datetime

from qdrant_client.http import models

from dynamiq.storages.vector.exceptions import VectorStoreFilterException as FilterError
from dynamiq.storages.vector.utils import normalize_filters

COMPARISON_OPERATORS = {"==", "!=", ">", ">=", "<", "<=", "in", "not in", "contains_any"}
LOGICAL_OPERATORS = {"AND", "OR", "NOT"}


def convert_filters_to_qdrant(
    filter_term: list[dict] | dict | models.Filter | None = None, is_parent_call: bool = True
) -> models.Filter | list[models.Filter] | list[models.Condition] | None:
    """Converts Dynamiq filters to the format used by Qdrant.

    Args:
        filter_term: The Dynamiq filter to be converted to Qdrant.
        is_parent_call: Indicates if this is the top-level call to the function. If True, the function
            returns a single models.Filter object; if False, it may return a list of filters or
            conditions for further processing.

    Returns:
        A single Qdrant Filter in the parent call or a list of such Filters in recursive calls.

    Raises:
        FilterError: If the invalid filter criteria is provided or if an unknown operator is
            encountered.
    """

    if isinstance(filter_term, models.Filter):
        return filter_term
    if not filter_term:
        return None
    if is_parent_call and isinstance(filter_term, dict):
        filter_term = normalize_filters(filter_term)
        if filter_term is None:
            return None

    # Clause groups of each logical operator on this level, one group per occurrence of the operator
    clause_groups: dict[str, list[list[models.Filter]]] = {"AND": [], "OR": [], "NOT": []}
    conditions, qdrant_filter = [], []

    if isinstance(filter_term, dict):
        filter_term = [filter_term]

    for item in filter_term:
        operator = item.get("operator")

        if operator is None:
            msg = "Operator not found in filters"
            raise FilterError(msg)

        if operator in LOGICAL_OPERATORS and "conditions" not in item:
            msg = f"'conditions' not found for '{operator}'"
            raise FilterError(msg)

        if operator in LOGICAL_OPERATORS:
            current_filter = convert_filters_to_qdrant(item.get("conditions", []), is_parent_call=False) or []
            # Qdrant excludes a point that matches any "must_not" entry, so NOT of several conditions is one entry.
            if operator == "NOT" and len(current_filter) > 1:
                current_filter = [models.Filter(must=current_filter)]
            clause_groups[operator].append(current_filter)

        elif operator in COMPARISON_OPERATORS:
            field = item.get("field")
            if not field.startswith("metadata."):
                field = f"metadata.{field}"
            value = item.get("value")
            if field is None or value is None:
                msg = f"'field' or 'value' not found for '{operator}'"
                raise FilterError(msg)

            parsed_conditions = _parse_comparison_operation(comparison_operation=operator, key=field, value=value)

            for condition in parsed_conditions:
                if isinstance(condition, models.Filter):
                    qdrant_filter.append(condition)
                else:
                    conditions.append(condition)

        else:
            msg = f"Unknown operator {operator} used in filters"
            raise FilterError(msg)

    # If a logical operator is repeated on this level, keep its clause groups in separate filters
    if any(len(groups) > 1 for groups in clause_groups.values()):
        qdrant_filter = build_filters_for_repeated_operators(
            clause_groups["AND"], clause_groups["OR"], clause_groups["NOT"], qdrant_filter
        )

    elif any(clause_groups.values()):
        qdrant_filter.append(
            models.Filter(
                must=sum(clause_groups["AND"], []) or None,
                should=sum(clause_groups["OR"], []) or None,
                must_not=sum(clause_groups["NOT"], []) or None,
            )
        )

    if is_parent_call:
        if len(qdrant_filter) == 1 and not conditions:
            return qdrant_filter[0]
        return models.Filter(must=qdrant_filter + conditions or None)

    elif conditions:
        qdrant_filter.extend(conditions)

    return qdrant_filter


def build_filters_for_repeated_operators(
    must_clauses: list[list[models.Filter]],
    should_clauses: list[list[models.Filter]],
    must_not_clauses: list[list[models.Filter]],
    qdrant_filter: list[models.Filter],
) -> list[models.Filter]:
    """
    Creates a separate Filter for each clause group of a logical operator, so that the groups of a
    repeated operator are not merged. The caller combines the Filters with AND.

    Args:
        must_clauses: The must clause groups, one per AND operator.
        should_clauses: The should clause groups, one per OR operator.
        must_not_clauses: The must_not clause groups, one per NOT operator.
        qdrant_filter: A list where the generated Filter objects will be appended. This list will be
            modified in-place.

    Returns:
        The modified `qdrant_filter` list with appended generated Filter objects.
    """
    for group in must_clauses:
        qdrant_filter.append(models.Filter(must=group or None))
    for group in should_clauses:
        qdrant_filter.append(models.Filter(should=group or None))
    for group in must_not_clauses:
        qdrant_filter.append(models.Filter(must_not=group or None))

    return qdrant_filter


def _parse_comparison_operation(
    comparison_operation: str, key: str, value: dict | list | str | float
) -> list[models.Condition]:
    conditions: list[models.Condition] = []

    condition_builder_mapping = {
        "==": _build_eq_condition,
        "in": _build_in_condition,
        "!=": _build_ne_condition,
        "not in": _build_nin_condition,
        ">": _build_gt_condition,
        ">=": _build_gte_condition,
        "<": _build_lt_condition,
        "<=": _build_lte_condition,
        "contains_any": _build_contains_any_condition,
    }

    condition_builder = condition_builder_mapping.get(comparison_operation)

    if condition_builder is None:
        msg = f"Unknown operator {comparison_operation} used in filters"
        raise ValueError(msg)

    conditions.append(condition_builder(key, value))

    return conditions


# Comparisons match whole values with MatchValue. MatchText matches words of the stored text, so a file id such as
# "report-2024" would also match "report-2024-v2" and "2024 report".
def _build_eq_condition(key: str, value: models.ValueVariants) -> models.Condition:
    return models.FieldCondition(key=key, match=models.MatchValue(value=value))


def _build_in_condition(key: str, value: list[models.ValueVariants]) -> models.Condition:
    if not isinstance(value, list):
        msg = f"Value {value} is not a list"
        raise FilterError(msg)
    if not value:
        # Qdrant reads an empty "should" as no constraint, which would match every point.
        return models.HasIdCondition(has_id=[])
    return models.Filter(should=[models.FieldCondition(key=key, match=models.MatchValue(value=item)) for item in value])


def _build_contains_any_condition(key: str, value: list[models.ValueVariants]) -> models.Condition:
    """Match points whose array field shares at least one element with ``value`` (union)."""
    if not isinstance(value, list):
        msg = f"Value {value} is not a list"
        raise FilterError(msg)
    return models.FieldCondition(key=key, match=models.MatchAny(any=value))


def _build_ne_condition(key: str, value: models.ValueVariants) -> models.Condition:
    return models.Filter(must_not=[models.FieldCondition(key=key, match=models.MatchValue(value=value))])


def _build_nin_condition(key: str, value: list[models.ValueVariants]) -> models.Condition:
    if not isinstance(value, list):
        msg = f"Value {value} is not a list"
        raise FilterError(msg)
    return models.Filter(
        must_not=[models.FieldCondition(key=key, match=models.MatchValue(value=item)) for item in value]
    )


def _build_lt_condition(key: str, value: str | float | int) -> models.Condition:
    if isinstance(value, str) and is_iso_datetime_string(value):
        return models.FieldCondition(key=key, range=models.DatetimeRange(lt=value))

    if isinstance(value, (int, float)):
        return models.FieldCondition(key=key, range=models.Range(lt=value))

    msg = f"Value {value} is not an int or float or datetime string"
    raise FilterError(msg)


def _build_lte_condition(key: str, value: str | float | int) -> models.Condition:
    if isinstance(value, str) and is_iso_datetime_string(value):
        return models.FieldCondition(key=key, range=models.DatetimeRange(lte=value))

    if isinstance(value, (int, float)):
        return models.FieldCondition(key=key, range=models.Range(lte=value))

    msg = f"Value {value} is not an int or float or datetime string"
    raise FilterError(msg)


def _build_gt_condition(key: str, value: str | float | int) -> models.Condition:
    if isinstance(value, str) and is_iso_datetime_string(value):
        return models.FieldCondition(key=key, range=models.DatetimeRange(gt=value))

    if isinstance(value, (int, float)):
        return models.FieldCondition(key=key, range=models.Range(gt=value))

    msg = f"Value {value} is not an int or float or datetime string"
    raise FilterError(msg)


def _build_gte_condition(key: str, value: str | float | int) -> models.Condition:
    if isinstance(value, str) and is_iso_datetime_string(value):
        return models.FieldCondition(key=key, range=models.DatetimeRange(gte=value))

    if isinstance(value, (int, float)):
        return models.FieldCondition(key=key, range=models.Range(gte=value))

    msg = f"Value {value} is not an int or float or datetime string"
    raise FilterError(msg)


def is_iso_datetime_string(value: str) -> bool:
    try:
        datetime.fromisoformat(value)
        return True
    except ValueError:
        return False
