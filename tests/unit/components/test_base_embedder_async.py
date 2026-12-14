import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import AsyncMock, MagicMock

import pytest
from litellm.types.utils import EmbeddingResponse, Usage
from pydantic import PrivateAttr

from dynamiq.components.embedders.openai import OpenAIEmbedder
from dynamiq.connections import OpenAI as OpenAIConnection
from dynamiq.types import Document


def _make_embedding_response(model: str, embedding: list[float]) -> EmbeddingResponse:
    response = EmbeddingResponse()
    response["data"] = [{"embedding": embedding}]
    response["model"] = model
    response["usage"] = Usage(prompt_tokens=1, completion_tokens=0, total_tokens=1)
    return response


def _make_openai_embedder() -> OpenAIEmbedder:
    return OpenAIEmbedder(
        connection=OpenAIConnection(api_key="test-key"),
        model="text-embedding-3-small",
    )


class TestBaseEmbedderAembeddingBound:
    def test_aembedding_is_bound(self):
        """BaseEmbedder should expose _aembedding after __init__."""
        embedder = _make_openai_embedder()
        assert embedder._aembedding is not None
        assert callable(embedder._aembedding)


class TestEmbedTextAsync:
    @pytest.mark.asyncio
    async def test_embed_text_async_calls_aembedding_with_single_input(self):
        embedder = _make_openai_embedder()
        embedder._aembedding = AsyncMock(
            return_value=_make_embedding_response(
                model="text-embedding-3-small", embedding=[0.1, 0.2, 0.3]
            )
        )

        result = await embedder.embed_text_async("hello world")

        embedder._aembedding.assert_awaited_once()
        call_kwargs = embedder._aembedding.await_args.kwargs
        assert call_kwargs["model"] == "text-embedding-3-small"
        assert call_kwargs["input"] == ["hello world"]
        assert result["embedding"] == [0.1, 0.2, 0.3]
        assert result["meta"]["model"] == "text-embedding-3-small"

    @pytest.mark.asyncio
    async def test_embed_text_async_rejects_non_string(self):
        embedder = _make_openai_embedder()
        with pytest.raises(TypeError, match="TextEmbedder expects a string"):
            await embedder.embed_text_async(["not", "a", "string"])

    @pytest.mark.asyncio
    async def test_embed_text_async_raises_on_invalid_embedding(self):
        embedder = _make_openai_embedder()
        embedder._aembedding = AsyncMock(
            return_value=_make_embedding_response(
                model="text-embedding-3-small", embedding=[]
            )
        )
        with pytest.raises(ValueError, match="Invalid embedding"):
            await embedder.embed_text_async("hello")


class TestEmbedTextsBatchAsync:
    @pytest.mark.asyncio
    async def test_batch_async_splits_inputs_by_batch_size(self):
        embedder = _make_openai_embedder()
        embedder.batch_size = 2

        async def fake_aembedding(model, input, **kwargs):
            response = EmbeddingResponse()
            response["data"] = [{"embedding": [float(i)]} for i in range(len(input))]
            response["model"] = model
            response["usage"] = Usage(
                prompt_tokens=len(input),
                completion_tokens=0,
                total_tokens=len(input),
            )
            return response

        embedder._aembedding = AsyncMock(side_effect=fake_aembedding)

        texts = ["a", "b", "c", "d", "e"]
        embeddings, meta = await embedder._embed_texts_batch_async(
            texts_to_embed=texts, batch_size=2
        )

        # 5 texts, batch_size=2 → 3 calls.
        assert embedder._aembedding.await_count == 3
        assert len(embeddings) == 5
        assert meta["model"] == "text-embedding-3-small"
        assert meta["usage"]["total_tokens"] == 5


class TestEmbedDocumentsAsync:
    @pytest.mark.asyncio
    async def test_embed_documents_async_populates_embeddings(self):
        from dynamiq.types import Document

        embedder = _make_openai_embedder()

        async def fake_aembedding(model, input, **kwargs):
            response = EmbeddingResponse()
            response["data"] = [{"embedding": [float(i)]} for i in range(len(input))]
            response["model"] = model
            response["usage"] = Usage(
                prompt_tokens=len(input),
                completion_tokens=0,
                total_tokens=len(input),
            )
            return response

        embedder._aembedding = AsyncMock(side_effect=fake_aembedding)

        docs = [Document(content="one"), Document(content="two")]
        result = await embedder.embed_documents_async(docs)

        assert [doc.embedding for doc in result["documents"]] == [[0.0], [1.0]]
        assert [doc.embedding for doc in docs] == [None, None]
        assert result["meta"]["model"] == "text-embedding-3-small"

    @pytest.mark.asyncio
    async def test_embed_documents_async_empty_returns_early(self):
        embedder = _make_openai_embedder()
        embedder._aembedding = AsyncMock()

        result = await embedder.embed_documents_async([])

        assert result == {"documents": [], "meta": {}}
        embedder._aembedding.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_embed_documents_async_rejects_non_list(self):
        embedder = _make_openai_embedder()
        with pytest.raises(TypeError, match="DocumentEmbedder expects a list"):
            await embedder.embed_documents_async("not a list")


class TestEmbedderInputIntegrity:
    def test_document_embedding_applies_metadata_prefix_and_suffix(self):
        from dynamiq.types import Document

        embedder = _make_openai_embedder()
        embedder.meta_fields_to_embed = ["title"]
        embedder.prefix = "[content] "
        embedder.suffix = " [/content]"
        embedder._embedding = MagicMock(
            return_value=_make_embedding_response(
                model="text-embedding-3-small",
                embedding=[0.1, 0.2],
            )
        )

        embedder.embed_documents([Document(content="Body", metadata={"title": "Article"})])

        assert embedder._embedding.call_args.kwargs["input"] == ["Article\n[content] Body [/content]"]

    def test_document_embedding_rejects_response_count_mismatch_before_mutation(self):
        from dynamiq.types import Document

        embedder = _make_openai_embedder()
        embedder._embedding = MagicMock(
            return_value=_make_embedding_response(
                model="text-embedding-3-small",
                embedding=[0.1],
            )
        )
        documents = [Document(content="one"), Document(content="two", embedding=[9.9])]

        with pytest.raises(ValueError, match="returned 1 embeddings for 2 inputs"):
            embedder.embed_documents(documents)

        assert documents[0].embedding is None
        assert documents[1].embedding == [9.9]

    def test_document_embedding_validates_every_document_type(self):
        from dynamiq.types import Document

        embedder = _make_openai_embedder()

        with pytest.raises(TypeError, match="DocumentEmbedder expects a list"):
            embedder.embed_documents([Document(content="valid"), "invalid"])

    def test_text_embedding_rejects_whitespace_only_input(self):
        embedder = _make_openai_embedder()

        with pytest.raises(ValueError, match="non-empty text"):
            embedder.embed_text("   \n")


class TestHuggingFaceAsyncOverrides:
    @pytest.mark.asyncio
    async def test_hf_embed_text_async_sends_single_input_not_list(self):
        from dynamiq.components.embedders.huggingface import HuggingFaceEmbedder
        from dynamiq.connections import HuggingFace as HuggingFaceConnection

        embedder = HuggingFaceEmbedder(
            connection=HuggingFaceConnection(api_key="hf-test"),
        )
        embedder._aembedding = AsyncMock(
            return_value=_make_embedding_response(
                model=embedder.model, embedding=[0.1, 0.2]
            )
        )

        result = await embedder.embed_text_async("hello")

        call_kwargs = embedder._aembedding.await_args.kwargs
        assert call_kwargs["input"] == "hello"
        assert "api_base" in call_kwargs
        assert result["embedding"] == [0.1, 0.2]

    @pytest.mark.asyncio
    async def test_hf_batch_async_iterates_one_by_one(self):
        from dynamiq.components.embedders.huggingface import HuggingFaceEmbedder
        from dynamiq.connections import HuggingFace as HuggingFaceConnection

        embedder = HuggingFaceEmbedder(
            connection=HuggingFaceConnection(api_key="hf-test"),
        )

        async def fake_aembedding(model, input, **kwargs):
            response = EmbeddingResponse()
            response["data"] = [{"embedding": [0.0]}]
            response["model"] = model
            response["usage"] = Usage(
                prompt_tokens=1,
                completion_tokens=0,
                total_tokens=1,
            )
            return response

        embedder._aembedding = AsyncMock(side_effect=fake_aembedding)

        texts = ["a", "b", "c"]
        embeddings, meta = await embedder._embed_texts_batch_async(
            texts_to_embed=texts, batch_size=2
        )

        # Non-batched API → one call per text.
        assert embedder._aembedding.await_count == 3
        for call in embedder._aembedding.await_args_list:
            assert isinstance(call.kwargs["input"], str)
        assert len(embeddings) == 3
        assert meta["usage"]["total_tokens"] == 3


class TestMockAembeddingExecutorFixture:
    @pytest.mark.asyncio
    async def test_fixture_patches_aembedding(self, mock_aembedding_executor):
        embedder = _make_openai_embedder()
        result = await embedder.embed_text_async("hello")

        mock_aembedding_executor.assert_awaited_once()
        assert "embedding" in result


class TestClientOnlyEmbedParams:
    def test_embed_params_returns_client_without_connection(self):
        client = MagicMock()
        embedder = OpenAIEmbedder(client=client)

        assert embedder.embed_params == {"client": client}

    def test_embed_params_async_works_without_connection(self):
        embedder = OpenAIEmbedder(client=MagicMock())

        assert embedder.embed_params_async == {}

    def test_embed_params_keeps_dimensions_with_client(self):
        client = MagicMock()
        embedder = OpenAIEmbedder(client=client, dimensions=256)

        assert embedder.embed_params == {"client": client, "dimensions": 256}

    def test_embed_params_async_merges_connection_with_client(self):
        embedder = OpenAIEmbedder(client=MagicMock(), connection=OpenAIConnection(api_key="x"), dimensions=8)

        params = embedder.embed_params_async
        assert "client" not in params
        assert params["api_key"] == "x"
        assert params["dimensions"] == 8


class TokenizingThreadsEmbedder(OpenAIEmbedder):
    _tokenizing_threads: list[int] = PrivateAttr(default_factory=list)

    def _apply_text_truncation(self, text: str) -> str:
        self._tokenizing_threads.append(threading.get_ident())
        return super()._apply_text_truncation(text)


@pytest.mark.asyncio
async def test_async_embedding_tokenizes_long_text_off_the_event_loop():
    embedder = TokenizingThreadsEmbedder(
        connection=OpenAIConnection(api_key="test-key"), model="text-embedding-3-small"
    )
    embedder._aembedding = AsyncMock(
        return_value=_make_embedding_response(model="text-embedding-3-small", embedding=[0.1, 0.2])
    )

    await embedder.embed_text_async("word " * 5000)
    await embedder.embed_documents_async([Document(content="word " * 5000)])

    assert len(embedder._tokenizing_threads) == 2
    assert threading.get_ident() not in embedder._tokenizing_threads


@pytest.mark.asyncio
async def test_async_embedding_of_short_texts_does_not_wait_for_a_busy_thread_pool():
    embedder = _make_openai_embedder()
    embedder._aembedding = AsyncMock(
        return_value=_make_embedding_response(model="text-embedding-3-small", embedding=[0.1, 0.2])
    )
    # Synchronous nodes run in the loop's default thread pool; here its only thread is busy.
    loop = asyncio.get_running_loop()
    loop.set_default_executor(executor := ThreadPoolExecutor(max_workers=1))
    release = threading.Event()
    busy = loop.run_in_executor(None, release.wait)
    try:
        text = await asyncio.wait_for(embedder.embed_text_async("a short query"), timeout=2)
        documents = await asyncio.wait_for(embedder.embed_documents_async([Document(content="a short chunk")]), 2)
    finally:
        release.set()
        await busy
        executor.shutdown()

    assert text["embedding"] == [0.1, 0.2]
    assert documents["documents"][0].embedding == [0.1, 0.2]
