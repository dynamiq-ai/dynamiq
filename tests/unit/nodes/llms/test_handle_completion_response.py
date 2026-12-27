from unittest.mock import MagicMock

import pytest

from dynamiq.connections import OpenAI as OpenAIConnection
from dynamiq.nodes.llms.openai import OpenAI
from dynamiq.runnables import RunnableConfig


def _mock_tool_call(name: str, arguments):
    tc = MagicMock()
    tc.model_dump.return_value = {
        "id": "call_1",
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }
    return tc


_UNSET = object()


def _mock_response(content="ok", tool_calls=None, choices=_UNSET):
    response = MagicMock()
    if choices is not _UNSET:
        response.choices = choices
    else:
        choice = MagicMock()
        choice.message.content = content
        choice.message.refusal = None
        choice.message.tool_calls = tool_calls
        choice.finish_reason = "stop"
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


def test_tool_call_arguments_dict_not_reparsed(llm):
    tc = _mock_tool_call("get_weather", {"city": "Paris"})
    result = llm._handle_completion_response(
        _mock_response(content=None, tool_calls=[tc]),
        config=RunnableConfig(callbacks=[]),
    )

    assert result["tool_calls"][0]["function"]["arguments"] == {"city": "Paris"}


def test_tool_call_arguments_none_does_not_raise_typeerror(llm):
    tc = _mock_tool_call("ping", None)
    result = llm._handle_completion_response(
        _mock_response(content=None, tool_calls=[tc]),
        config=RunnableConfig(callbacks=[]),
    )

    assert result["tool_calls"][0]["function"]["arguments"] is None


def test_tool_call_arguments_valid_json_string_parsed(llm):
    tc = _mock_tool_call("get_weather", '{"city": "Paris"}')
    result = llm._handle_completion_response(
        _mock_response(content=None, tool_calls=[tc]),
        config=RunnableConfig(callbacks=[]),
    )

    assert result["tool_calls"][0]["function"]["arguments"] == {"city": "Paris"}


def test_tool_call_arguments_invalid_json_string_preserved(llm):
    tc = _mock_tool_call("get_weather", "{not-json")
    result = llm._handle_completion_response(
        _mock_response(content=None, tool_calls=[tc]),
        config=RunnableConfig(callbacks=[]),
    )

    assert result["tool_calls"][0]["function"]["arguments"] == "{not-json"


@pytest.mark.parametrize("choices", [[], None])
def test_empty_choices_raises_value_error(llm, choices):
    with pytest.raises(ValueError, match="no choices"):
        llm._handle_completion_response(
            _mock_response(choices=choices),
            config=RunnableConfig(callbacks=[]),
        )
