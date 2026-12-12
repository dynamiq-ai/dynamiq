import pytest

from dynamiq.storages.vector.utils import (
    DEFAULT_SEARCHABLE_TEXT_METADATA_FIELDS,
    create_file_id_filter,
    create_file_ids_filter,
    create_pgvector_file_id_filter,
    create_pgvector_file_ids_filter,
    merge_filters,
    normalize_filters,
)


def test_create_file_id_filter():
    result = create_file_id_filter("file1")
    assert result["operator"] == "AND"
    assert len(result["conditions"]) == 1
    assert result["conditions"][0]["field"] == "file_id"
    assert result["conditions"][0]["operator"] == "=="
    assert result["conditions"][0]["value"] == "file1"


def test_create_file_ids_filter_empty():
    result = create_file_ids_filter([])
    assert result["operator"] == "AND"
    assert len(result["conditions"]) == 1
    assert result["conditions"][0]["field"] == "file_id"
    assert result["conditions"][0]["operator"] == "in"
    assert result["conditions"][0]["value"] == []


def test_create_file_ids_filter_single():
    result = create_file_ids_filter(["file1"])
    assert result["conditions"][0]["value"] == ["file1"]


def test_create_file_ids_filter_multiple():
    result = create_file_ids_filter(["file1", "file2", "file3"])
    assert result["conditions"][0]["value"] == ["file1", "file2", "file3"]


def test_create_pgvector_file_id_filter():
    """Test pgvector-specific file_id filter creation."""
    result = create_pgvector_file_id_filter("file1")
    assert result["field"] == "metadata.file_id"
    assert result["operator"] == "=="
    assert result["value"] == "file1"


def test_create_pgvector_file_ids_filter_empty():
    """Test pgvector-specific file_ids filter creation with empty list."""
    result = create_pgvector_file_ids_filter([])
    assert result["field"] == "metadata.file_id"
    assert result["operator"] == "in"
    assert result["value"] == []


def test_create_pgvector_file_ids_filter_single():
    """Test pgvector-specific file_ids filter creation with single item."""
    result = create_pgvector_file_ids_filter(["file1"])
    assert result["field"] == "metadata.file_id"
    assert result["operator"] == "in"
    assert result["value"] == ["file1"]


def test_create_pgvector_file_ids_filter_multiple():
    """Test pgvector-specific file_ids filter creation with multiple items."""
    result = create_pgvector_file_ids_filter(["file1", "file2", "file3"])
    assert result["field"] == "metadata.file_id"
    assert result["operator"] == "in"
    assert result["value"] == ["file1", "file2", "file3"]


def test_normalize_filters_converts_simple_metadata_dict():
    result = normalize_filters({"file_type": "ticket", "tags": ["bug", "vip"]})

    assert result == {
        "operator": "AND",
        "conditions": [
            {"field": "file_type", "operator": "==", "value": "ticket"},
            {"field": "tags", "operator": "in", "value": ["bug", "vip"]},
        ],
    }


def test_normalize_filters_preserves_structured_filter():
    filters = {
        "operator": "AND",
        "conditions": [
            {"field": "file_type", "operator": "in", "value": ["ticket"]},
        ],
    }

    assert normalize_filters(filters) is filters


def test_default_searchable_text_metadata_fields():
    assert DEFAULT_SEARCHABLE_TEXT_METADATA_FIELDS == (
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


def _eq(field, value):
    return {"field": field, "operator": "==", "value": value}


def test_merge_filters_keeps_either_side_alone_unchanged():
    native = {"tenant": {"$eq": "acme"}}
    assert merge_filters(native, None) is native
    assert merge_filters({}, native) is native
    assert merge_filters(None, {}) is None


def test_merge_filters_ands_simple_filters_into_one_group():
    assert merge_filters({"tenant": "acme"}, {"source": ["a", "b"]}) == {
        "operator": "AND",
        "conditions": [_eq("tenant", "acme"), {"field": "source", "operator": "in", "value": ["a", "b"]}],
    }


def test_merge_filters_keeps_the_configured_condition_on_a_shared_field():
    merged = merge_filters({"tenant": "acme"}, {"tenant": "other"})

    assert merged == {"operator": "AND", "conditions": [_eq("tenant", "acme"), _eq("tenant", "other")]}


def test_merge_filters_flattens_and_groups_and_single_conditions():
    configured = {"operator": "AND", "conditions": [_eq("tenant", "acme"), _eq("lang", "en")]}

    assert merge_filters(configured, _eq("source", "wiki")) == {
        "operator": "AND",
        "conditions": [_eq("tenant", "acme"), _eq("lang", "en"), _eq("source", "wiki")],
    }


def test_merge_filters_nests_other_groups():
    requested = {"operator": "OR", "conditions": [_eq("source", "a"), _eq("source", "b")]}

    assert merge_filters({"tenant": "acme"}, requested) == {
        "operator": "AND",
        "conditions": [{"operator": "AND", "conditions": [_eq("tenant", "acme")]}, requested],
    }


@pytest.mark.parametrize(
    "native",
    [{"tenant": {"$eq": "acme"}}, {"$and": [{"a": 1}, {"b": 2}]}],
    ids=["operator-value", "operator-key"],
)
def test_merge_filters_rejects_a_filter_it_cannot_combine(native):
    with pytest.raises(ValueError, match="combine"):
        merge_filters(native, {"source": "a"})
    with pytest.raises(ValueError, match="combine"):
        merge_filters({"source": "a"}, native)
