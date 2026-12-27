"""Unit tests for JinaSearchTool response formatting and null-field handling."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from dynamiq import connections
from dynamiq.nodes.tools.jina import JinaSearchTool


def _mock_response(json_payload):
    resp = MagicMock()
    resp.status_code = 200
    resp.json = MagicMock(return_value=json_payload)
    resp.raise_for_status = MagicMock()
    return resp


def test_jina_search_handles_null_data_agent_optimized():
    node = JinaSearchTool(
        connection=connections.Jina(api_key="k"), is_optimized_for_agents=True
    )
    mock_client = MagicMock()
    mock_client.request = MagicMock(return_value=_mock_response({"data": None}))

    with patch.object(node, "client", mock_client):
        result = node.execute(node.input_schema(query="test query"))

    assert "No results were returned by the tool." in result["content"]


def test_jina_search_handles_null_data_raw():
    node = JinaSearchTool(
        connection=connections.Jina(api_key="k"), is_optimized_for_agents=False
    )
    mock_client = MagicMock()
    mock_client.request = MagicMock(return_value=_mock_response({"data": None}))

    with patch.object(node, "client", mock_client):
        result = node.execute(node.input_schema(query="test query"))

    content = result["content"]
    assert content["result"] == ""
    assert content["sources_with_url"] == []
    assert content["images"] == {}


def test_jina_search_handles_null_images():
    node = JinaSearchTool(
        connection=connections.Jina(api_key="k"), is_optimized_for_agents=False
    )
    payload = {
        "data": [{"title": "Example", "url": "https://example.com", "images": None}]
    }
    mock_client = MagicMock()
    mock_client.request = MagicMock(return_value=_mock_response(payload))

    with patch.object(node, "client", mock_client):
        result = node.execute(node.input_schema(query="test query"))

    content = result["content"]
    assert content["images"] == {}
    assert content["sources_with_url"] == ["[Example](https://example.com)"]


@pytest.mark.asyncio
async def test_jina_search_execute_async_handles_null_data():
    node = JinaSearchTool(
        connection=connections.Jina(api_key="k"), is_optimized_for_agents=False
    )
    mock_client = MagicMock()
    mock_client.request = AsyncMock(return_value=_mock_response({"data": None}))

    with patch.object(
        JinaSearchTool, "get_async_client", AsyncMock(return_value=mock_client)
    ):
        result = await node.execute_async(node.input_schema(query="test query"))

    content = result["content"]
    assert content["result"] == ""
    assert content["sources_with_url"] == []
    assert content["images"] == {}
