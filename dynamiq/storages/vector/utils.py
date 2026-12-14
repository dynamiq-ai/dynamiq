from collections.abc import Collection
from typing import TYPE_CHECKING, Any

from dynamiq.storages.vector.exceptions import VectorStoreFilterException

if TYPE_CHECKING:
    from dynamiq.types import Document


# How many ids of documents without an embedding an error names.
MISSING_EMBEDDING_IDS_SHOWN = 10

DEFAULT_SEARCHABLE_TEXT_METADATA_FIELDS: tuple[str, ...] = (
    "filename",
    "file_name",
    "file_path",
    "title",
    "dynamiq_item_source_provider_title",
    "sheet_name",
    "section",
    "source",
    "url",
)


def normalize_filters(filters: dict[str, Any] | None) -> dict[str, Any] | None:
    """
    Normalize metadata filters to Dynamiq's structured filter format.

    Comparisons keep their shape. Simple key-value filters such as {"file_type": "ticket"} become an AND group of
    equality conditions, or a single comparison when one pair sits inside a group. An AND group without conditions,
    a `not in` an empty list and a NOT of an `in` or `contains_any` an empty list constrain nothing, so they are left
    out of the group that holds them, and an OR group with such an alternative constrains nothing either.

    Returns:
        dict[str, Any] | None: The structured filters, or None when they constrain nothing.

    Raises:
        VectorStoreFilterException: If a comparison or group is incomplete, the filters use a store's native syntax,
            or an OR or NOT group has nothing to constrain.
    """
    if not filters:
        return None
    return _normalize_condition(filters, nested=False)


def _normalize_condition(condition: Any, nested: bool) -> dict[str, Any] | None:
    """Normalize one comparison, group or set of key-value pairs; None means it constrains nothing."""
    if not isinstance(condition, dict):
        raise VectorStoreFilterException(f"Filter condition {condition!r} must be a dictionary.")
    if "operator" in condition and "conditions" in condition:
        return _normalize_group(condition)
    if {"field", "operator", "value"}.issubset(condition):
        # No value is one of no values, so this comparison constrains nothing.
        return None if condition["operator"] == "not in" and _is_empty_list(condition["value"]) else condition
    if {"field", "operator", "conditions"} & condition.keys():
        raise VectorStoreFilterException(
            f"Filters {condition} are incomplete: a comparison needs field, operator and value, and a group needs "
            "operator and conditions."
        )
    if _is_native_syntax(condition):
        raise VectorStoreFilterException(
            f"Filters {condition} are not Dynamiq filters: write them as "
            '{"field": value} pairs or {"operator": ..., "conditions": [...]} groups.'
        )
    if not condition:
        return None

    conditions = [
        {"field": field, "operator": "in" if isinstance(value, list) else "==", "value": value}
        for field, value in condition.items()
    ]
    # Inside a group a single pair stays a comparison, since Elasticsearch and OpenSearch nest groups only two deep.
    if nested and len(conditions) == 1:
        return conditions[0]
    return {"operator": "AND", "conditions": conditions}


def _normalize_group(group: dict[str, Any]) -> dict[str, Any] | None:
    """Normalize a group's conditions, leaving out those that constrain nothing; None means the group does neither."""
    conditions = group["conditions"]
    if not isinstance(conditions, list):
        raise VectorStoreFilterException(f"The conditions of filter group {group} must be a list.")
    normalized = [_normalize_condition(condition, nested=True) for condition in conditions]
    kept = [condition for condition in normalized if condition is not None]
    some_constrain_nothing = len(kept) < len(normalized)

    operator = str(group["operator"]).upper()
    if operator == "NOT" and kept and not some_constrain_nothing:
        # Negating a comparison no document matches, such as `in` an empty list, selects every document.
        match_nothing = [condition for condition in kept if _matches_nothing(condition)]
        if len(match_nothing) == len(kept):
            return None
        if match_nothing:
            raise VectorStoreFilterException(
                f"Filter group {group} negates a condition that matches nothing beside others; "
                "write the NOT without it."
            )
    if operator == "AND" and not kept:
        return None
    if operator == "OR":
        if not normalized:
            raise VectorStoreFilterException(f"Filter group {group} has no conditions: an OR group matches nothing.")
        if some_constrain_nothing:
            return None
    if operator == "NOT" and (not kept or some_constrain_nothing):
        raise VectorStoreFilterException(
            f"Filter group {group} negates a condition that constrains nothing, so it matches nothing."
        )
    return group if kept == conditions else {**group, "conditions": kept}


def _is_empty_list(value: Any) -> bool:
    """Whether a comparison value is a list or tuple without items."""
    return isinstance(value, (list, tuple)) and not value


def _matches_nothing(condition: dict[str, Any]) -> bool:
    """Whether a normalized condition is a comparison no document matches, a membership in an empty list."""
    return condition.get("operator") in ("in", "contains_any") and _is_empty_list(condition.get("value"))


def normalize_deletion_filters(filters: dict[str, Any] | None) -> dict[str, Any]:
    """
    Normalize filters that select documents to delete, refusing any that would select every document.

    Raises:
        VectorStoreFilterException: If no filters are given or they constrain nothing, such as an AND group without
            conditions. Delete every document with `delete_documents(delete_all=True)` instead.
    """
    normalized = normalize_filters(filters)
    if normalized is None:
        raise VectorStoreFilterException(
            f"Filters {filters!r} select every document, so nothing was deleted. "
            "Use delete_documents(delete_all=True) to delete all documents."
        )
    return normalized


def _is_native_syntax(filters: dict[str, Any]) -> bool:
    """Whether filters that are not a Dynamiq group or comparison use a store's syntax, as {"year": {"$gte": 2020}}."""
    return any(key.startswith("$") or isinstance(value, dict) for key, value in filters.items())


def _as_filter_group(filters: dict[str, Any]) -> dict[str, Any]:
    """Normalize filters for merge_filters, wrapping a single comparison in an AND group."""
    is_structured = ("operator" in filters and "conditions" in filters) or {"field", "operator", "value"}.issubset(
        filters
    )
    # A store's native syntax, such as {"tenant": {"$eq": "acme"}}, would be misread as equality conditions.
    if not is_structured and _is_native_syntax(filters):
        raise ValueError(
            f"Cannot combine filters {filters} with other filters: write them as Dynamiq filters, either "
            '{"field": value} pairs or {"operator": ..., "conditions": [...]} groups.'
        )
    normalized = normalize_filters(filters)
    if normalized is None:
        return {"operator": "AND", "conditions": []}
    if "conditions" not in normalized:
        return {"operator": "AND", "conditions": [normalized]}
    return normalized


def qualify_metadata_fields(filters: dict[str, Any], top_level_fields: Collection[str]) -> dict[str, Any]:
    """
    Name each compared field that is not a top-level field as a metadata key, `metadata.<field>`.

    Stores that keep a document's metadata in a `metadata` object then take bare metadata keys, as other stores do.

    Args:
        filters (dict[str, Any]): Normalized filters, as `normalize_filters` returns them.
        top_level_fields (Collection[str]): The fields stored beside `metadata`, such as the content.

    Returns:
        dict[str, Any]: The filters with every other field under `metadata.`.
    """
    if "conditions" in filters:
        return {**filters, "conditions": [qualify_metadata_fields(c, top_level_fields) for c in filters["conditions"]]}
    field = filters["field"]
    if field in top_level_fields or str(field).startswith("metadata."):
        return filters
    return {**filters, "field": f"metadata.{field}"}


def merge_filters(configured: dict[str, Any] | None, requested: dict[str, Any] | None) -> dict[str, Any] | None:
    """
    Combine a node's configured filters with filters requested at run time, so that both apply.

    Requested filters only narrow the configured ones, so a scope such as a tenant filter set on the node
    cannot be dropped by a caller. Either side alone is returned unchanged. Otherwise both are normalized and
    joined in one AND group: an AND group contributes its conditions, any other group itself. When the result
    would hold both comparisons and groups, each comparison becomes a group of its own, because Elasticsearch
    and OpenSearch accept only one kind of condition per level and groups only on the first two levels.

    Raises:
        ValueError: If both are set and one is in a store's native syntax rather than Dynamiq's.
    """
    if not configured:
        return requested or None
    if not requested:
        return configured

    conditions = [*_and_conditions(_as_filter_group(configured)), *_and_conditions(_as_filter_group(requested))]
    if not conditions:
        return None
    if any("conditions" in condition for condition in conditions):
        conditions = [
            condition if "conditions" in condition else {"operator": "AND", "conditions": [condition]}
            for condition in conditions
        ]
    return {"operator": "AND", "conditions": conditions}


def _and_conditions(group: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the conditions an AND group holds, or any other group as the only condition."""
    return group["conditions"] if str(group["operator"]).upper() == "AND" else [group]


def create_file_id_filter(file_id: str) -> dict:
    """
    Create filters for vector store query based on file_id.

    Args:
        file_id (str): The file ID to filter by.

    Returns:
        dict: The filter conditions.
    """
    return {
        "operator": "AND",
        "conditions": [
            {"field": "file_id", "operator": "==", "value": file_id},
        ],
    }


def create_file_ids_filter(file_ids: list[str]) -> dict:
    """
    Create filters for vector store query based on multiple file_ids.

    Args:
        file_ids (list[str]): The list of file IDs to filter by.

    Returns:
        dict: The filter conditions.
    """
    return {
        "operator": "AND",
        "conditions": [
            {"field": "file_id", "operator": "in", "value": file_ids},
        ],
    }


def create_pgvector_file_id_filter(file_id: str) -> dict:
    """
    Create filters for pgvector query based on file_id.

    Args:
        file_id (str): The file ID to filter by.

    Returns:
        dict: The filter conditions for pgvector.
    """
    return {"field": "metadata.file_id", "operator": "==", "value": file_id}


def create_pgvector_file_ids_filter(file_ids: list[str]) -> dict:
    """
    Create filters for pgvector query based on multiple file_ids.

    Args:
        file_ids (list[str]): The list of file IDs to filter by.

    Returns:
        dict: The filter conditions for pgvector.
    """
    return {"field": "metadata.file_id", "operator": "in", "value": file_ids}


def raise_for_documents_without_embedding(documents: list["Document"]) -> None:
    """
    Raise if a document has no embedding, which a vector store would keep but never find by vector.

    Args:
        documents (list[Document]): The documents to write.

    Raises:
        ValueError: If any document has no embedding. The message names the first of them.
    """
    missing = [str(document.id) for document in documents if not document.embedding]
    if not missing:
        return
    named = ", ".join(missing[:MISSING_EMBEDDING_IDS_SHOWN])
    if len(missing) > MISSING_EMBEDDING_IDS_SHOWN:
        named += f" and {len(missing) - MISSING_EMBEDDING_IDS_SHOWN} more"
    raise ValueError(f"{len(missing)} document(s) have no embedding: {named}. Embed the documents before writing them.")
