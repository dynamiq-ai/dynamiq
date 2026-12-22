import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from dynamiq import connections
from dynamiq.nodes.tools.scale_serp import ScaleSerpTool
from dynamiq.nodes.tools.zenrows import ZenRowsTool


def _non_json_error_response(status_code: int = 502, text: str = "<html>502 Bad Gateway</html>") -> MagicMock:
    response = MagicMock()
    response.status_code = status_code
    response.text = text
    response.json.side_effect = json.JSONDecodeError("Expecting value", text, 0)
    return response


@pytest.mark.asyncio
async def test_zenrows_handles_non_json_error_response():
    node = ZenRowsTool(connection=connections.ZenRows(api_key="k"))
    mock_client = MagicMock()
    mock_client.request = AsyncMock(return_value=_non_json_error_response(502, "<html>502 Bad Gateway</html>"))

    with patch.object(ZenRowsTool, "get_async_client", AsyncMock(return_value=mock_client)):
        result = await node.run_async(input_data={"url": "https://example.com"})

    assert result.status.value == "failure"
    assert "HTTP 502" in result.error.message
    assert "502 Bad Gateway" in result.error.message


@pytest.mark.asyncio
async def test_scale_serp_handles_non_json_error_response():
    node = ScaleSerpTool(connection=connections.ScaleSerp(api_key="k"))
    mock_client = MagicMock()
    mock_client.request = AsyncMock(return_value=_non_json_error_response(503, "Service Unavailable"))

    with patch.object(ScaleSerpTool, "get_async_client", AsyncMock(return_value=mock_client)):
        result = await node.run_async(input_data={"query": "dynamiq"})

    assert result.status.value == "failure"
    assert "HTTP 503" in result.error.message
    assert "Service Unavailable" in result.error.message


def test_zenrows_sync_handles_non_dict_json_error_response():
    node = ZenRowsTool(connection=connections.ZenRows(api_key="k"))
    response = MagicMock()
    response.status_code = 429
    response.text = '["rate limited"]'
    response.json.return_value = ["rate limited"]
    with patch.object(node.client, "request", return_value=response):
        result = node.run(input_data={"url": "https://example.com"})

    assert result.status.value == "failure"
    assert "HTTP 429" in result.error.message
    assert "rate limited" in result.error.message


def test_scale_serp_sync_handles_non_dict_json_error_response():
    node = ScaleSerpTool(connection=connections.ScaleSerp(api_key="k"))
    response = MagicMock()
    response.status_code = 500
    response.text = '"internal error"'
    response.json.return_value = "internal error"
    with patch.object(node.client, "request", return_value=response):
        result = node.run(input_data={"query": "dynamiq"})

    assert result.status.value == "failure"
    assert "HTTP 500" in result.error.message
    assert "internal error" in result.error.message


def test_zenrows_redacts_api_key_in_error_response():
    secret = "zenrows-secret-key-123"
    node = ZenRowsTool(connection=connections.ZenRows(api_key=secret))
    response = _non_json_error_response(502, f"Bad Gateway for https://api.zenrows.com/v1/?apikey={secret}")
    with patch.object(node.client, "request", return_value=response):
        result = node.run(input_data={"url": "https://example.com"})

    assert result.status.value == "failure"
    assert "HTTP 502" in result.error.message
    assert secret not in result.error.message
    assert "***" in result.error.message


def test_scale_serp_redacts_api_key_in_error_response():
    secret = "scaleserp-secret-key-456"
    node = ScaleSerpTool(connection=connections.ScaleSerp(api_key=secret))
    response = _non_json_error_response(502, f"Bad Gateway for https://api.scaleserp.com/search?api_key={secret}")
    with patch.object(node.client, "request", return_value=response):
        result = node.run(input_data={"query": "dynamiq"})

    assert result.status.value == "failure"
    assert "HTTP 502" in result.error.message
    assert secret not in result.error.message
    assert "***" in result.error.message
