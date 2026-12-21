from unittest.mock import MagicMock

import pytest

from dynamiq.connections import OpenAI as OpenAIConnection
from dynamiq.nodes.llms._openai_sdk import _Assembly
from dynamiq.nodes.llms.base import LLMContentFilteredError
from dynamiq.nodes.llms.openai import OpenAI
from dynamiq.runnables import RunnableConfig


def _mock_response(content, refusal=None, finish_reason="stop", tool_calls=None):
    """Minimal completion response stand-in for _handle_completion_response."""
    choice = MagicMock()
    choice.message.content = content
    choice.message.refusal = refusal
    choice.message.tool_calls = tool_calls
    choice.finish_reason = finish_reason
    response = MagicMock()
    response.choices = [choice]
    response.model_extra = {}
    usage = MagicMock()
    usage.prompt_tokens = 10
    usage.completion_tokens = 5
    usage.total_tokens = 15
    usage.prompt_tokens_details = None
    usage.cache_read_input_tokens = usage.cache_creation_input_tokens = None
    response.usage = usage
    return response


@pytest.fixture
def llm():
    return OpenAI(
        name="openai",
        model="gpt-4o",
        connection=OpenAIConnection(api_key="test-key"),
    )


def test_refusal_returned_when_content_is_none(llm):
    result = llm._handle_completion_response(
        _mock_response(None, refusal="I cannot assist with that request."),
        config=RunnableConfig(callbacks=[]),
    )

    assert result == {"content": "I cannot assist with that request."}


def test_refusal_returned_when_content_is_empty(llm):
    result = llm._handle_completion_response(
        _mock_response("", refusal="I cannot assist with that request."),
        config=RunnableConfig(callbacks=[]),
    )

    assert result == {"content": "I cannot assist with that request."}


def test_content_takes_precedence_over_refusal(llm):
    result = llm._handle_completion_response(
        _mock_response("Actual answer", refusal="Ignored refusal"),
        config=RunnableConfig(callbacks=[]),
    )

    assert result == {"content": "Actual answer"}


def test_none_content_without_refusal_stays_none(llm):
    result = llm._handle_completion_response(
        _mock_response(None, refusal=None),
        config=RunnableConfig(callbacks=[]),
    )

    assert result == {"content": None}


@pytest.mark.parametrize("content", [None, ""])
def test_blocked_reply_with_refusal_still_raises(llm, content):
    with pytest.raises(LLMContentFilteredError):
        llm._handle_completion_response(
            _mock_response(content, refusal="Blocked by the provider.", finish_reason="content_filter"),
            config=RunnableConfig(callbacks=[]),
        )


def test_streamed_refusal_from_openai_sdk_accumulator_is_preserved(llm):
    acc = _Assembly()
    acc.add(
        {
            "id": "chatcmpl-1",
            "created": 1700000000,
            "model": "gpt-4o",
            "system_fingerprint": None,
            "usage": None,
            "choices": [{"index": 0, "delta": {"role": "assistant", "refusal": "I cannot "}, "finish_reason": None}],
        }
    )
    acc.add(
        {
            "id": "chatcmpl-1",
            "created": 1700000000,
            "model": "gpt-4o",
            "system_fingerprint": None,
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            "choices": [{"index": 0, "delta": {"refusal": "help with that."}, "finish_reason": "stop"}],
        }
    )
    response = acc.response(messages=[{"role": "user", "content": "hi"}], model="gpt-4o")

    result = llm._handle_completion_response(response, config=RunnableConfig(callbacks=[]))

    assert result == {"content": "I cannot help with that."}
