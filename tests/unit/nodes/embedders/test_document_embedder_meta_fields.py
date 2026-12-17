from unittest.mock import patch

import pytest
from litellm.types.utils import EmbeddingResponse, Usage

from dynamiq import Workflow, connections
from dynamiq.components.embedders.base import BaseEmbedder
from dynamiq.flows import Flow
from dynamiq.nodes.embedders import (
    BedrockDocumentEmbedder,
    CohereDocumentEmbedder,
    GeminiDocumentEmbedder,
    HuggingFaceDocumentEmbedder,
    MistralDocumentEmbedder,
    OllamaDocumentEmbedder,
    OpenAIDocumentEmbedder,
    VertexAIDocumentEmbedder,
    WatsonXDocumentEmbedder,
)
from dynamiq.runnables import RunnableStatus
from dynamiq.types import Document

VERTEX_CONNECTION = {
    "project_id": "project",
    "private_key_id": "key-id",
    "private_key": "key",
    "client_email": "client@example.com",
    "client_id": "client",
    "auth_uri": "https://auth.example.com",
    "token_uri": "https://token.example.com",
    "auth_provider_x509_cert_url": "https://cert.example.com",
    "client_x509_cert_url": "https://client-cert.example.com",
    "universe_domain": "example.com",
    "vertex_project_id": "project",
    "vertex_project_location": "us-central1",
}
EMBEDDERS = [
    pytest.param(node_cls, connection, id=node_cls.__name__)
    for node_cls, connection in (
        (OpenAIDocumentEmbedder, lambda: connections.OpenAI(api_key="key")),
        (CohereDocumentEmbedder, lambda: connections.Cohere(api_key="key")),
        (GeminiDocumentEmbedder, lambda: connections.Gemini(api_key="key")),
        (VertexAIDocumentEmbedder, lambda: connections.VertexAI(**VERTEX_CONNECTION)),
        (
            BedrockDocumentEmbedder,
            lambda: connections.AWS(access_key_id="id", secret_access_key="secret", region="us-east-1"),
        ),
        (MistralDocumentEmbedder, lambda: connections.Mistral(api_key="key")),
        (HuggingFaceDocumentEmbedder, lambda: connections.HuggingFace(api_key="key")),
        (OllamaDocumentEmbedder, lambda: connections.Ollama()),
        (
            WatsonXDocumentEmbedder,
            lambda: connections.WatsonX(api_key="key", project_id="project", url="https://example.com/"),
        ),
    )
]


def _texts_sent(embedder, documents) -> list[str]:
    sent: list[str] = []

    def embedding(*args, model, input, **kwargs):
        inputs = [input] if isinstance(input, str) else list(input)
        sent.extend(inputs)
        response = EmbeddingResponse()
        response["data"] = [{"embedding": [0.1]} for _ in inputs]
        response["model"] = model
        response["usage"] = Usage(prompt_tokens=1, completion_tokens=0, total_tokens=1)
        return response

    with patch.object(BaseEmbedder, "_embedding", side_effect=embedding):
        result = embedder.run(input_data={"documents": documents})

    assert result.status == RunnableStatus.SUCCESS, result.error
    return sent


@pytest.mark.parametrize("node_cls, connection", EMBEDDERS)
def test_metadata_fields_are_embedded_with_the_content(node_cls, connection):
    embedder = node_cls(connection=connection(), meta_fields_to_embed=["title", "section"], embedding_separator=" | ")
    documents = [Document(content="body", metadata={"title": "Guide", "section": "Setup"})]

    assert _texts_sent(embedder, documents) == ["Guide | Setup | body"]


def test_missing_and_empty_metadata_values_are_skipped():
    embedder = OpenAIDocumentEmbedder(
        connection=connections.OpenAI(api_key="key"),
        meta_fields_to_embed=["title", "section", "author", "tags", "page"],
    )
    documents = [
        Document(content="body", metadata={"title": "Guide", "section": " ", "author": None, "tags": [], "page": 0})
    ]

    assert _texts_sent(embedder, documents) == ["Guide\n0\nbody"]


def test_metadata_fields_survive_a_yaml_round_trip(tmp_path):
    embedder = OpenAIDocumentEmbedder(
        id="embedder",
        connection=connections.OpenAI(api_key="key"),
        meta_fields_to_embed=["title"],
        embedding_separator=" | ",
    )
    Workflow(id="workflow", flow=Flow(id="flow", nodes=[embedder])).to_yaml_file(str(tmp_path / "first.yaml"))

    loaded = Workflow.from_yaml_file(str(tmp_path / "first.yaml"), init_components=True)
    loaded.to_yaml_file(str(tmp_path / "second.yaml"))
    reloaded = Workflow.from_yaml_file(str(tmp_path / "second.yaml"), init_components=True)

    [node] = reloaded.flow.nodes
    assert (node.meta_fields_to_embed, node.embedding_separator) == (["title"], " | ")
    assert _texts_sent(node, [Document(content="body", metadata={"title": "Guide"})]) == ["Guide | body"]
