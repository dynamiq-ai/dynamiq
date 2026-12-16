from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import ValidationError

from dynamiq import Workflow
from dynamiq.connections import Dynamiq
from dynamiq.flows import Flow
from dynamiq.nodes.agents.exceptions import ToolExecutionException
from dynamiq.nodes.knowledgebases.knowledgebase_vector import (
    DynamiqKnowledgebaseVectorSearch,
    DynamiqKnowledgebaseVectorSearchInputSchema,
)
from dynamiq.runnables import RunnableConfig
from dynamiq.types import Document
from dynamiq.utils.user_agent import USER_AGENT


@pytest.fixture
def connection():
    return Dynamiq(url="https://api.example.ai/", api_key="secret-token")


@pytest.fixture
def retriever(connection):
    node = DynamiqKnowledgebaseVectorSearch(connection=connection, knowledgebase_id="kb-123", limit=5)
    node.client = MagicMock()  # bypass  real connection initialization
    return node


def _mock_response(payload, status_code=200):
    response = MagicMock()
    response.status_code = status_code
    response.json.return_value = payload
    response.text = str(payload)
    return response


def test_type_resolves_to_module_path(retriever):
    assert retriever.type == "dynamiq.nodes.knowledgebases.DynamiqKnowledgebaseVectorSearch"


def test_query_is_required():
    with pytest.raises(ValidationError):
        DynamiqKnowledgebaseVectorSearchInputSchema()


def test_user_is_hidden_from_agent_tool_schema():
    from dynamiq.nodes.agents.components.schema_generator import generate_function_calling_schemas

    tool_name = "dynamiq-knowledgebase-vector-search"
    tool = MagicMock()
    tool.name = tool_name
    tool.description = "test"
    tool.input_schema = DynamiqKnowledgebaseVectorSearchInputSchema
    tool.resolved_input_schema = DynamiqKnowledgebaseVectorSearchInputSchema

    schema = next(
        s
        for s in generate_function_calling_schemas(
            tools=[tool], delegation_allowed=False, sanitize_tool_name=lambda name: name
        )
        if s["function"]["name"] == tool_name
    )
    properties = schema["function"]["parameters"]["properties"]

    assert "user" not in properties
    assert "query" in properties


def test_build_url(retriever):
    assert retriever._build_url() == "https://api.example.ai/v1/knowledgebases/kb-123/vector-search"


def test_execute_builds_request_and_parses_documents(retriever):
    payload = {
        "data": [
            # `embedding` is an internal field and must be filtered out of the formatted content.
            {"id": "1", "content": "Doc one", "metadata": {"title": "A", "embedding": [0.1, 0.2]}, "score": 0.9},
            {"id": "2", "content": "Doc two", "metadata": {"title": "B"}, "score": 0.7},
        ],
    }
    retriever.client.request.return_value = _mock_response(payload)

    input_data = DynamiqKnowledgebaseVectorSearchInputSchema(query="hello", filters={"k": "v"}, limit=3)
    result = retriever.execute(input_data, RunnableConfig(callbacks=[]))

    _, kwargs = retriever.client.request.call_args
    assert kwargs["method"] == "POST"
    assert kwargs["url"] == "https://api.example.ai/v1/knowledgebases/kb-123/vector-search"
    assert kwargs["headers"] == {"Authorization": "Bearer secret-token", "User-Agent": USER_AGENT}
    assert kwargs["json"] == {"query": "hello", "limit": 3, "filters": {"k": "v"}, "alpha": 0.5}

    assert all(isinstance(doc, Document) for doc in result["documents"])
    assert [doc.content for doc in result["documents"]] == ["Doc one", "Doc two"]
    assert result["documents"][0].score == 0.9
    assert result["content"] == (
        "--- Retrieved Source 1 ---\n"
        "Metadata:\nScore: 0.9\nTitle: A\n\n"
        "Content:\nDoc one\n"
        "--- End Source 1 ---\n\n"
        "--- Retrieved Source 2 ---\n"
        "Metadata:\nScore: 0.7\nTitle: B\n\n"
        "Content:\nDoc two\n"
        "--- End Source 2 ---"
    )


def test_metadata_fields_none_emits_all_metadata(retriever):
    retriever.metadata_fields = None
    payload = {"data": [{"content": "doc", "metadata": {"title": "A", "embedding": [0.1]}, "score": 0.5}]}
    retriever.client.request.return_value = _mock_response(payload)

    result = retriever.execute(DynamiqKnowledgebaseVectorSearchInputSchema(query="q"), RunnableConfig(callbacks=[]))

    assert "embedding: [0.1]" in result["content"]
    assert "Title: A" in result["content"]


def test_default_fields_label_source_provider_metadata(retriever):
    metadata = {
        "dynamiq_item_source_provider_title": "Onboarding guide",
        "dynamiq_item_source_provider_url": "https://acme.atlassian.net/wiki/spaces/HR/pages/1",
        "dynamiq_item_source_provider_modified_at": "2026-11-02T10:00:00Z",
        "h1": "Onboarding",
        "h2": "First week",
        "dynamiq_item_id": "item-1",
        "dynamiq_acl": ["user:1"],
    }
    payload = {"data": [{"content": "Meet your buddy.", "metadata": metadata, "score": 0.8}]}
    retriever.client.request.return_value = _mock_response(payload)

    result = retriever.execute(DynamiqKnowledgebaseVectorSearchInputSchema(query="q"), RunnableConfig(callbacks=[]))

    assert result["content"] == (
        "--- Retrieved Source 1 ---\n"
        "Metadata:\nScore: 0.8\n"
        "Title: Onboarding guide\n"
        "URL: https://acme.atlassian.net/wiki/spaces/HR/pages/1\n"
        "Modified: 2026-11-02T10:00:00Z\n"
        "Section: Onboarding > First week\n\n"
        "Content:\nMeet your buddy.\n"
        "--- End Source 1 ---"
    )


def test_equal_title_and_provider_title_are_shown_once(retriever):
    metadata = {
        "title": "Guide",
        "dynamiq_item_source_provider_title": "Guide",
        "dynamiq_item_source_provider_name": "Guide",
        "url": "https://x/1",
        "dynamiq_item_source_provider_url": "https://x/1",
    }
    payload = {"data": [{"content": "c", "metadata": metadata}]}
    retriever.client.request.return_value = _mock_response(payload)

    result = retriever.execute(DynamiqKnowledgebaseVectorSearchInputSchema(query="q"), RunnableConfig(callbacks=[]))

    assert "Metadata:\nTitle: Guide\nURL: https://x/1\n\n" in result["content"]


def test_explicit_metadata_fields_keep_custom_keys(retriever):
    # A saved workflow with its own allowlist: custom keys are shown as is, and `title` picks up
    # the provider title when the chunk has none.
    retriever.metadata_fields = ["title", "department"]
    metadata = {
        "dynamiq_item_source_provider_title": "Guide",
        "dynamiq_item_source_provider_url": "https://x/1",
        "department": "HR",
        "h1": "Intro",
    }
    payload = {"data": [{"content": "c", "metadata": metadata}]}
    retriever.client.request.return_value = _mock_response(payload)

    result = retriever.execute(DynamiqKnowledgebaseVectorSearchInputSchema(query="q"), RunnableConfig(callbacks=[]))

    assert "Metadata:\nTitle: Guide\ndepartment: HR\n\n" in result["content"]


def test_execute_uses_node_defaults_for_limit(retriever):
    retriever.client.request.return_value = _mock_response({"data": []})

    retriever.execute(DynamiqKnowledgebaseVectorSearchInputSchema(query="q"), RunnableConfig(callbacks=[]))

    _, kwargs = retriever.client.request.call_args
    assert kwargs["json"] == {"query": "q", "limit": 5, "alpha": 0.5}  # node-level limit default, no empty filters


def test_execute_uses_node_default_user(retriever):
    retriever.user = "node-user"
    retriever.client.request.return_value = _mock_response({"data": []})

    retriever.execute(DynamiqKnowledgebaseVectorSearchInputSchema(query="q"), RunnableConfig(callbacks=[]))

    _, kwargs = retriever.client.request.call_args
    assert kwargs["json"]["user"] == "node-user"


def test_execute_input_user_overrides_node_default(retriever):
    retriever.user = "node-user"
    retriever.client.request.return_value = _mock_response({"data": []})

    retriever.execute(
        DynamiqKnowledgebaseVectorSearchInputSchema(query="q", user="input-user"),
        RunnableConfig(callbacks=[]),
    )

    _, kwargs = retriever.client.request.call_args
    assert kwargs["json"]["user"] == "input-user"


def test_execute_handles_empty_data(retriever):
    retriever.client.request.return_value = _mock_response({"data": []})

    result = retriever.execute(
        DynamiqKnowledgebaseVectorSearchInputSchema(query="q"), RunnableConfig(callbacks=[])
    )
    assert result["documents"] == []
    assert result["content"] == ""


def test_execute_raises_on_error_status(retriever):
    retriever.client.request.return_value = _mock_response({"error": "forbidden"}, status_code=403)

    with pytest.raises(ToolExecutionException):
        retriever.execute(DynamiqKnowledgebaseVectorSearchInputSchema(query="q"), RunnableConfig(callbacks=[]))


def test_execute_raises_recoverable_on_invalid_json(retriever):
    response = MagicMock()
    response.status_code = 200
    response.json.side_effect = ValueError("invalid json")
    retriever.client.request.return_value = response

    with pytest.raises(ToolExecutionException):
        retriever.execute(DynamiqKnowledgebaseVectorSearchInputSchema(query="q"), RunnableConfig(callbacks=[]))


@pytest.mark.asyncio
async def test_execute_async_builds_request_and_parses_documents(retriever):
    payload = {"data": [{"id": "1", "content": "Doc"}]}
    async_client = MagicMock()
    async_client.request = AsyncMock(return_value=_mock_response(payload))

    with patch.object(
        DynamiqKnowledgebaseVectorSearch, "get_async_client", AsyncMock(return_value=async_client)
    ):
        result = await retriever.execute_async(
            DynamiqKnowledgebaseVectorSearchInputSchema(query="hi"), RunnableConfig(callbacks=[])
        )

    _, kwargs = async_client.request.call_args
    assert kwargs["url"] == "https://api.example.ai/v1/knowledgebases/kb-123/vector-search"
    assert result["documents"][0].content == "Doc"


def test_yaml_roundtrip(tmp_path):
    connection = Dynamiq(id="dynamiq-conn", url="https://api.example.ai/", api_key="secret-token")
    node = DynamiqKnowledgebaseVectorSearch(
        id="kb-node",
        connection=connection,
        knowledgebase_id="kb-123",
        limit=7,
        metadata_fields=["title", "url"],
    )
    workflow = Workflow(id="kb-workflow", flow=Flow(id="kb-flow", nodes=[node]))

    yaml_path = tmp_path / "kb_workflow.yaml"
    workflow.to_yaml_file(yaml_path)

    loaded = Workflow.from_yaml_file(str(yaml_path), init_components=True)
    loaded_node = loaded.flow.nodes[0]
    assert isinstance(loaded_node, DynamiqKnowledgebaseVectorSearch)
    assert loaded_node.client is not None  # init_components built the HTTP client

    roundtrip_path = tmp_path / "kb_workflow_roundtrip.yaml"
    loaded.to_yaml_file(roundtrip_path)
    roundtrip_node = Workflow.from_yaml_file(str(roundtrip_path), init_components=True).flow.nodes[0]

    assert roundtrip_node.knowledgebase_id == "kb-123"
    assert roundtrip_node.limit == 7
    assert roundtrip_node.metadata_fields == ["title", "url"]
    assert roundtrip_node.connection.id == "dynamiq-conn"
    assert roundtrip_node.connection.url == "https://api.example.ai/"

    # The deserialized node still executes end-to-end with the config it was loaded with.
    roundtrip_node.client = MagicMock()
    roundtrip_node.client.request.return_value = _mock_response(
        {"data": [{"content": "hit", "metadata": {"title": "T"}}]}
    )

    result = roundtrip_node.execute(
        DynamiqKnowledgebaseVectorSearchInputSchema(query="q"), RunnableConfig(callbacks=[])
    )

    _, kwargs = roundtrip_node.client.request.call_args
    assert kwargs["url"] == "https://api.example.ai/v1/knowledgebases/kb-123/vector-search"
    assert kwargs["json"] == {"query": "q", "limit": 7, "alpha": 0.5}  # node-level limit survived the roundtrip
    assert [doc.content for doc in result["documents"]] == ["hit"]


def test_input_filters_narrow_the_configured_filters_instead_of_replacing_them(connection):
    node = DynamiqKnowledgebaseVectorSearch(
        connection=connection, knowledgebase_id="kb-123", filters={"department": "hr"}
    )
    node.client = MagicMock()
    node.client.request.return_value = _mock_response({"data": []})

    node.execute(
        DynamiqKnowledgebaseVectorSearchInputSchema(query="q", filters={"department": "sales"}),
        RunnableConfig(callbacks=[]),
    )

    assert node.client.request.call_args.kwargs["json"]["filters"] == {
        "operator": "AND",
        "conditions": [
            {"field": "department", "operator": "==", "value": "hr"},
            {"field": "department", "operator": "==", "value": "sales"},
        ],
    }


def test_input_filters_that_cannot_be_combined_are_a_recoverable_error(connection):
    node = DynamiqKnowledgebaseVectorSearch(
        connection=connection, knowledgebase_id="kb-123", filters={"department": "hr"}
    )
    node.client = MagicMock()

    with pytest.raises(ToolExecutionException, match="Invalid filters") as error:
        node.execute(
            DynamiqKnowledgebaseVectorSearchInputSchema(query="q", filters={"department": {"$ne": "hr"}}),
            RunnableConfig(callbacks=[]),
        )

    assert error.value.recoverable
    assert not node.client.request.called
