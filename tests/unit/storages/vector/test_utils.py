import pytest

from dynamiq.storages.vector.elasticsearch.filters import _normalize_filters as elasticsearch_filters
from dynamiq.storages.vector.exceptions import VectorStoreFilterException
from dynamiq.storages.vector.milvus.filter import Filter as MilvusFilter
from dynamiq.storages.vector.opensearch.filters import _normalize_filters as opensearch_filters
from dynamiq.storages.vector.pinecone.filters import _normalize_filters as pinecone_filters
from dynamiq.storages.vector.qdrant.filters import convert_filters_to_qdrant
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


@pytest.mark.parametrize("filters", [{"year": {"$gte": 2020}}, {"$and": [{"year": 2020}]}])
def test_normalize_filters_rejects_a_stores_native_syntax(filters):
    # Read as {"field": value} pairs, these would silently filter on equality with a dict.
    with pytest.raises(VectorStoreFilterException, match="Dynamiq filters"):
        normalize_filters(filters)


@pytest.mark.parametrize(
    "convert",
    [
        convert_filters_to_qdrant,
        pinecone_filters,
        elasticsearch_filters,
        opensearch_filters,
        lambda filters: MilvusFilter(filters).build_filter_expression(),
    ],
    ids=["qdrant", "pinecone", "elasticsearch", "opensearch", "milvus"],
)
def test_field_value_filters_convert_like_their_structured_form(convert):
    structured = {
        "operator": "AND",
        "conditions": [_eq("file_type", "report"), {"field": "tags", "operator": "in", "value": ["q3", "q4"]}],
    }

    assert convert({"file_type": "report", "tags": ["q3", "q4"]}) == convert(structured)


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


_SOURCE_A_OR_B = {"operator": "OR", "conditions": [_eq("source", "a"), _eq("source", "b")]}
_LANG_EN_OR_DE = {"operator": "OR", "conditions": [_eq("lang", "en"), _eq("lang", "de")]}


def test_merge_filters_keeps_comparisons_and_groups_on_separate_levels():
    requested = {"operator": "AND", "conditions": [_SOURCE_A_OR_B, _LANG_EN_OR_DE]}

    assert merge_filters({"project": "p"}, requested) == {
        "operator": "AND",
        "conditions": [{"operator": "AND", "conditions": [_eq("project", "p")]}, _SOURCE_A_OR_B, _LANG_EN_OR_DE],
    }


@pytest.mark.parametrize("convert", [elasticsearch_filters, opensearch_filters], ids=["elasticsearch", "opensearch"])
@pytest.mark.parametrize(
    ("configured", "requested"),
    [
        ({"project": "p"}, {"operator": "AND", "conditions": [_SOURCE_A_OR_B, _LANG_EN_OR_DE]}),
        ({"operator": "AND", "conditions": [_SOURCE_A_OR_B, _LANG_EN_OR_DE]}, {"project": "p"}),
        ({"operator": "AND", "conditions": [_SOURCE_A_OR_B]}, {"operator": "AND", "conditions": [_LANG_EN_OR_DE]}),
        ({"operator": "AND", "conditions": [_SOURCE_A_OR_B, _LANG_EN_OR_DE]}, _SOURCE_A_OR_B),
        ({"project": "p"}, _SOURCE_A_OR_B),
        ({"project": "p"}, {"lang": "en"}),
    ],
    ids=["field-and-groups", "groups-and-field", "groups-and-groups", "groups-and-or", "field-and-or", "fields"],
)
def test_merged_filters_convert_for_a_store_that_converts_each_side(convert, configured, requested):
    convert(normalize_filters(configured))
    convert(normalize_filters(requested))

    convert(merge_filters(configured, requested))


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
