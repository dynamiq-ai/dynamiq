from unittest.mock import MagicMock

import pytest

from dynamiq.connections.connections import PipedreamOAuth2
from dynamiq.nodes.agents.exceptions import ToolExecutionException
from dynamiq.nodes.tools.pipedream import RECOVERABLE_CODES, Pipedream


def _mock_response(status_code=200, json_payload=None, text="ok"):
    resp = MagicMock()
    resp.status_code = status_code
    resp.text = text
    resp.json = MagicMock(return_value=json_payload if json_payload is not None else {})
    return resp


def _build_node():
    connection = PipedreamOAuth2(access_token="t", project_id="p")
    return Pipedream(
        connection=connection,
        external_user_id="u",
        action_id="a",
        input_props={},
        configurable_props={},
    )


@pytest.mark.parametrize("debug_status", RECOVERABLE_CODES)
def test_check_response_status_debug_recoverable(debug_status):
    node = _build_node()
    response = _mock_response(
        status_code=200,
        json_payload={"exports": {"debug": {"status": debug_status, "data": "bad request"}}},
    )

    with pytest.raises(ToolExecutionException) as exc_info:
        node._check_response_status(response)

    assert exc_info.value.recoverable is True
    assert str(debug_status) in str(exc_info.value)


@pytest.mark.parametrize("debug_status", [500, 502])
def test_check_response_status_debug_non_recoverable(debug_status):
    node = _build_node()
    response = _mock_response(
        status_code=200,
        json_payload={"exports": {"debug": {"status": debug_status, "data": "server error"}}},
    )

    with pytest.raises(ToolExecutionException) as exc_info:
        node._check_response_status(response)

    assert exc_info.value.recoverable is False


def test_check_response_status_debug_success():
    node = _build_node()
    response = _mock_response(
        status_code=200,
        json_payload={"exports": {"debug": {"status": 200, "data": "ok"}}},
    )

    node._check_response_status(response)
