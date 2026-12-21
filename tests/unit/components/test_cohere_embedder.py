"""Cohere embeddings through LiteLLM's own request and response handling, with the Cohere API stubbed."""

import json

import httpx
from litellm.llms.custom_httpx.http_handler import HTTPHandler

from dynamiq.components.embedders.cohere import CohereEmbedder
from dynamiq.connections import Cohere as CohereConnection
from dynamiq.types import Document


def _cohere(request: httpx.Request) -> httpx.Response:
    texts = json.loads(request.content)["texts"]
    return httpx.Response(200, json={"id": "e1", "texts": texts, "embeddings": {"float": [[0.1, 0.2] for _ in texts]}})


def test_documents_that_spell_a_special_token_are_embedded(monkeypatch):
    monkeypatch.setenv("COHERE_API_KEY", "test")
    embedder = CohereEmbedder(
        connection=CohereConnection(api_key="test"),
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(_cohere))),
        input_type="search_document",
    )

    # LiteLLM counts the input's tokens once Cohere has answered; text such as "<|endoftext|>" makes tiktoken raise.
    result = embedder.embed_documents([Document(content="Prompts end with <|endoftext|>."), Document(content="Plain.")])

    assert [document.embedding for document in result["documents"]] == [[0.1, 0.2], [0.1, 0.2]]
