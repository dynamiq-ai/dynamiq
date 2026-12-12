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
    Normalize simple metadata filters to Dynamiq's structured filter format.

    Structured filters are passed through unchanged. Simple key-value filters
    such as {"file_type": "ticket"} become an AND group of equality conditions.
    """
    if not filters:
        return None

    if "operator" in filters and "conditions" in filters:
        return filters
    if {"field", "operator", "value"}.issubset(filters):
        return filters
    if _is_native_syntax(filters):
        raise VectorStoreFilterException(
            f"Filters {filters} are not Dynamiq filters: write them as "
            '{"field": value} pairs or {"operator": ..., "conditions": [...]} groups.'
        )

    conditions = []
    for field, value in filters.items():
        operator = "in" if isinstance(value, list) else "=="
        conditions.append({"field": field, "operator": operator, "value": value})

    return {"operator": "AND", "conditions": conditions}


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
    if "conditions" not in normalized:
        return {"operator": "AND", "conditions": [normalized]}
    return normalized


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
    if any("conditions" in condition for condition in conditions):
        conditions = [
            condition if "conditions" in condition else {"operator": "AND", "conditions": [condition]}
            for condition in conditions
        ]
    return {"operator": "AND", "conditions": conditions}


def _and_conditions(group: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the conditions an AND group holds, or any other group as the only condition."""
    return group["conditions"] if group["operator"] == "AND" else [group]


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
