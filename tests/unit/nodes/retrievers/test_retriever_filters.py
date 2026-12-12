from unittest.mock import MagicMock

import pytest

from dynamiq.nodes.retrievers import (
    ChromaDocumentRetriever,
    ElasticsearchDocumentRetriever,
    MilvusDocumentRetriever,
    OpenSearchDocumentRetriever,
    PGVectorDocumentRetriever,
    PineconeDocumentRetriever,
    QdrantDocumentRetriever,
    TurbopufferDocumentRetriever,
    WeaviateDocumentRetriever,
)
from dynamiq.runnables import RunnableStatus
from dynamiq.storages.vector import (
    ChromaVectorStore,
    ElasticsearchVectorStore,
    MilvusVectorStore,
    OpenSearchVectorStore,
    PGVectorStore,
    PineconeVectorStore,
    QdrantVectorStore,
    WeaviateVectorStore,
)
from dynamiq.storages.vector.turbopuffer import TurbopufferVectorStore

RETRIEVERS = [
    pytest.param(*entry, id=entry[0].__name__)
    for entry in (
        (ChromaDocumentRetriever, ChromaVectorStore, "embedding"),
        (ElasticsearchDocumentRetriever, ElasticsearchVectorStore, "query_embedding"),
        (MilvusDocumentRetriever, MilvusVectorStore, "embedding"),
        (OpenSearchDocumentRetriever, OpenSearchVectorStore, "query_embedding"),
        (PGVectorDocumentRetriever, PGVectorStore, "embedding"),
        (PineconeDocumentRetriever, PineconeVectorStore, "embedding"),
        (QdrantDocumentRetriever, QdrantVectorStore, "embedding"),
        (TurbopufferDocumentRetriever, TurbopufferVectorStore, "embedding"),
        (WeaviateDocumentRetriever, WeaviateVectorStore, "embedding"),
    )
]
TENANT = {"field": "tenant", "operator": "==", "value": "acme"}
SOURCE = {"field": "source", "operator": "==", "value": "wiki"}


def _filters_reaching_the_store(node_cls, store_cls, embedding_key, configured, requested):
    store = MagicMock(spec=store_cls)
    store.client = MagicMock()
    node = node_cls(vector_store=store, filters=configured)
    node.document_retriever = MagicMock()
    node.document_retriever.run.return_value = {"documents": []}

    result = node.run(input_data={embedding_key: [0.1, 0.2], "filters": requested})

    assert result.status == RunnableStatus.SUCCESS
    return node.document_retriever.run.call_args.kwargs["filters"]


@pytest.mark.parametrize("node_cls, store_cls, embedding_key", RETRIEVERS)
def test_requested_filters_narrow_the_configured_filters(node_cls, store_cls, embedding_key):
    filters = _filters_reaching_the_store(node_cls, store_cls, embedding_key, {"tenant": "acme"}, {"source": "wiki"})

    assert filters == {"operator": "AND", "conditions": [TENANT, SOURCE]}


@pytest.mark.parametrize("node_cls, store_cls, embedding_key", RETRIEVERS)
def test_requested_filters_alone_apply_unchanged(node_cls, store_cls, embedding_key):
    filters = _filters_reaching_the_store(node_cls, store_cls, embedding_key, None, {"source": "wiki"})

    assert filters == {"source": "wiki"}
