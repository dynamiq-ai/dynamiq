"""Unit tests for InferenceModeStrategy and reasoning_details parity across all modes."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from dynamiq.connections import OpenAI as OpenAIConnection
from dynamiq.nodes.agents import Agent
from dynamiq.nodes.agents.components.inference_modes import get_inference_strategy
from dynamiq.nodes.llms import OpenAI
from dynamiq.nodes.types import InferenceMode
from dynamiq.prompts import MessageRole, Prompt


def _make_agent(mode: InferenceMode, model: str = "gpt-4o", **kwargs) -> Agent:
    return Agent(
        id=f"strat-{mode.value}",
        name="strat-agent",
        llm=OpenAI(connection=OpenAIConnection(api_key="test-key"), model=model),
        role="helper",
        tools=[],
        inference_mode=mode,
        **kwargs,
    )


@pytest.mark.parametrize("mode", list(InferenceMode))
def test_strategy_exposes_prompt_blocks_and_guidance(mode):
    strategy = get_inference_strategy(mode)
    assert strategy.mode == mode
    for has_tools in (False, True):
        blocks = strategy.prompt_blocks(model=None, has_tools=has_tools)
        assert {"instructions", "tools", "output_format"} <= set(blocks)
        assert blocks["instructions"]
        assert blocks["output_format"]
    assert strategy.action_parsing_guidance()
    assert strategy.delegation_instructions()


def test_strategy_capability_flags_and_stop_sequences():
    fc = get_inference_strategy(InferenceMode.FUNCTION_CALLING)
    so = get_inference_strategy(InferenceMode.STRUCTURED_OUTPUT)
    default = get_inference_strategy(InferenceMode.DEFAULT)
    xml = get_inference_strategy(InferenceMode.XML)

    assert fc.uses_native_parallel_calls is True
    assert fc.uses_tool_schemas_in_prompt is False
    assert fc.max_tool_name_length == 64
    assert fc.stop_sequences == ()
    assert fc.is_truncated_reply("") is True

    assert so.uses_native_parallel_calls is False
    assert so.uses_tool_schemas_in_prompt is True
    assert so.stop_sequences == ()
    assert so.is_truncated_reply("{") is False

    assert default.stop_sequences == ("Observation: ", "\nObservation:")
    assert default.is_truncated_reply("Action: x") is False

    assert "\nObservation:" in xml.stop_sequences
    assert xml.is_truncated_reply("<action>search</action>") is True
    assert xml.is_truncated_reply("<action>search</action><action_input>{}</action_input>") is False


@pytest.mark.parametrize(
    "mode",
    [
        InferenceMode.DEFAULT,
        InferenceMode.XML,
        InferenceMode.STRUCTURED_OUTPUT,
        InferenceMode.FUNCTION_CALLING,
    ],
)
def test_reasoning_details_preserved_in_all_modes(mode):
    details = [{"type": "thinking", "text": "step by step"}]
    agent = _make_agent(mode)
    agent._prompt = Prompt(messages=[])

    if mode == InferenceMode.FUNCTION_CALLING:
        llm_result = SimpleNamespace(output={"content": "plain reply", "reasoning_details": details})
        agent._append_assistant_message(llm_result, "plain reply")
    else:
        llm_result = SimpleNamespace(output={"content": "Thought: ok", "reasoning_details": details})
        agent._append_assistant_message(llm_result, "Thought: ok")

    assert len(agent._prompt.messages) == 1
    assert agent._prompt.messages[0].role == MessageRole.ASSISTANT
    assert agent._prompt.messages[0].reasoning_details == details


def test_validate_for_agent_auto_switches_and_bedrock_downgrade():
    default_with_rf = _make_agent(InferenceMode.DEFAULT, response_format={"type": "object", "properties": {}})
    assert default_with_rf.inference_mode == InferenceMode.STRUCTURED_OUTPUT

    xml_with_rf = _make_agent(InferenceMode.XML, response_format={"type": "object", "properties": {}})
    assert xml_with_rf.inference_mode == InferenceMode.STRUCTURED_OUTPUT

    bedrock_stub = SimpleNamespace(
        inference_mode=InferenceMode.STRUCTURED_OUTPUT,
        response_format=None,
        tools=[MagicMock()],
        llm=SimpleNamespace(model="bedrock/anthropic.claude-sonnet", is_response_schema_supported=True),
    )
    assert get_inference_strategy(InferenceMode.STRUCTURED_OUTPUT).validate_for_agent(bedrock_stub) == InferenceMode.XML
