"""Elasticsearch and OpenSearch keep metadata in a `metadata` object; filters name its keys bare or in full."""

import json
from unittest.mock import MagicMock

import pytest

from dynamiq.storages.vector import ElasticsearchVectorStore, OpenSearchVectorStore

STORES = [
    pytest.param(ElasticsearchVectorStore, id="elasticsearch"),
    pytest.param(OpenSearchVectorStore, id="opensearch"),
]


@pytest.mark.parametrize("store_cls", STORES)
def test_bare_metadata_keys_filter_the_metadata_object(store_cls):
    client = MagicMock()
    client.search.return_value = {"hits": {"hits": []}}
    store = store_cls(client=client, index_name="docs")
    filters = {
        "operator": "AND",
        "conditions": [{"file_id": "abc"}, {"field": "content", "operator": "==", "value": "q3"}],
    }

    store._embedding_retrieval([0.1, 0.2], filters=filters)

    query = json.dumps(client.search.call_args.kwargs)
    # An agent passes {"file_id": ...}: the key is read from the metadata object, and the content stays top-level.
    assert '"metadata.file_id.keyword"' in query
    assert '"file_id.keyword"' not in query
    assert '"metadata.content"' not in query


@pytest.mark.parametrize("store_cls", STORES)
def test_deletes_by_bare_metadata_keys_filter_the_metadata_object(store_cls):
    client = MagicMock()
    store = store_cls(client=client, index_name="docs")

    store.delete_documents_by_filters({"field": "tenant", "operator": "==", "value": "acme"})

    query = json.dumps(client.delete_by_query.call_args.kwargs)
    assert '"metadata.tenant.keyword"' in query
    assert '"tenant.keyword"' not in query


@pytest.mark.parametrize("store_cls", STORES)
def test_filters_on_the_document_id_stay_top_level(store_cls):
    client = MagicMock()
    client.search.return_value = {"hits": {"hits": []}}
    store = store_cls(client=client, index_name="docs")

    store._embedding_retrieval([0.1, 0.2], filters={"field": "_id", "operator": "in", "value": ["a", "b"]})
    store.delete_documents_by_filters({"field": "_id", "operator": "in", "value": ["a", "b"]})

    for query in (json.dumps(client.search.call_args.kwargs), json.dumps(client.delete_by_query.call_args.kwargs)):
        assert '{"terms": {"_id": ["a", "b"]}}' in query
        assert "metadata._id" not in query
