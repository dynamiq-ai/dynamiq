from unittest.mock import AsyncMock, patch

import pytest
from litellm.types.utils import EmbeddingResponse, Usage

from dynamiq import Workflow, connections
from dynamiq.components.embedders.base import BaseEmbedder
from dynamiq.flows import Flow
from dynamiq.nodes.embedders import OpenAIDocumentEmbedder
from dynamiq.runnables import RunnableStatus
from dynamiq.types import Document


def _response(model, inputs, dimensions):
    response = EmbeddingResponse()
    response["data"] = [{"embedding": [1.0] * (dimensions or 1536)} for _ in inputs]
    response["model"] = model
    response["usage"] = Usage(prompt_tokens=1, completion_tokens=0, total_tokens=1)
    return response


def _embedding(*args, model, input, dimensions=None, **kwargs):
    return _response(model, input, dimensions)


def _embedder(**kwargs) -> OpenAIDocumentEmbedder:
    return OpenAIDocumentEmbedder(connection=connections.OpenAI(api_key="key"), **kwargs)


def test_embedders_fed_the_same_documents_each_return_their_own_vectors():
    small, large = _embedder(dimensions=256), _embedder()
    documents = [Document(content="hello world")]

    with patch.object(BaseEmbedder, "_embedding", side_effect=_embedding):
        result = Workflow(flow=Flow(nodes=[small, large])).run(input_data={"documents": documents})

    assert result.status == RunnableStatus.SUCCESS
    assert len(result.output[small.id]["output"]["documents"][0]["embedding"]) == 256
    assert len(result.output[large.id]["output"]["documents"][0]["embedding"]) == 1536
    assert documents[0].embedding is None


@pytest.mark.asyncio
async def test_async_embedding_leaves_the_input_documents_unchanged():
    embedder = _embedder(dimensions=8)
    embedder.document_embedder._aembedding = AsyncMock(side_effect=_embedding)
    documents = [Document(content="hello world", embedding=[0.5])]

    result = await embedder.run_async(input_data={"documents": documents})

    assert result.status == RunnableStatus.SUCCESS
    assert result.output["documents"][0].embedding == [1.0] * 8
    assert documents[0].embedding == [0.5]


def test_embedded_documents_do_not_share_metadata_with_the_input_documents():
    embedder = _embedder(dimensions=8)
    documents = [Document(content="hello world", metadata={"source": "a.txt"}), Document(content="no metadata")]

    with patch.object(BaseEmbedder, "_embedding", side_effect=_embedding):
        result = embedder.run(input_data={"documents": documents})
    result.output["documents"][0].metadata["chunk"] = 1

    assert result.status == RunnableStatus.SUCCESS
    assert documents[0].metadata == {"source": "a.txt"}
    assert result.output["documents"][1].metadata is None


@pytest.mark.asyncio
async def test_async_embedded_documents_do_not_share_metadata_with_the_input_documents():
    embedder = _embedder(dimensions=8)
    embedder.document_embedder._aembedding = AsyncMock(side_effect=_embedding)
    documents = [Document(content="hello world", metadata={"source": "a.txt"})]

    result = await embedder.run_async(input_data={"documents": documents})
    result.output["documents"][0].metadata["chunk"] = 1

    assert documents[0].metadata == {"source": "a.txt"}
