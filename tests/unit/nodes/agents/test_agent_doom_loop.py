"""Regression tests for repeated identical failing tool calls (doom-loop detection)."""

from typing import ClassVar, Literal

import pytest
from pydantic import BaseModel, Field

from dynamiq.connections import OpenAI as OpenAIConnection
from dynamiq.nodes import Behavior, Node, NodeGroup
from dynamiq.nodes.agents import Agent
from dynamiq.nodes.agents.exceptions import MaxLoopsExceededException, ToolExecutionException
from dynamiq.nodes.llms import OpenAI
from dynamiq.nodes.types import InferenceMode
from dynamiq.prompts import Message, MessageRole
from dynamiq.runnables import RunnableResult, RunnableStatus


class DummyArgs(BaseModel):
    query: str = Field(..., description="Query string.")


class AlwaysFailingTool(Node):
    group: Literal[NodeGroup.TOOLS] = NodeGroup.TOOLS
    name: str = "failing-tool"
    description: str = "Always fails like Qwen4 'str' object has no attribute 'items'."
    input_schema: ClassVar[type[DummyArgs]] = DummyArgs
    call_count: int = 0

    def execute(self, input_data: DummyArgs, config=None, **kwargs):
        self.call_count += 1
        raise ToolExecutionException("'str' object has no attribute 'items'", recoverable=True)


def _make_agent(tool: Node, behaviour: Behavior = Behavior.RAISE, max_loops: int = 10) -> Agent:
    return Agent(
        id="doom-agent",
        name="doom-agent",
        llm=OpenAI(connection=OpenAIConnection(api_key="test-key"), model="gpt-4o", temperature=0),
        role="helper",
        tools=[tool],
        inference_mode=InferenceMode.FUNCTION_CALLING,
        max_loops=max_loops,
        behaviour_on_max_loops=behaviour,
    )


def _tc_output(query: str = "same", idx: int = 0) -> RunnableResult:
    return RunnableResult(
        status=RunnableStatus.SUCCESS,
        input={},
        output={
            "content": "",
            "tool_calls": [
                {
                    "id": f"call_{idx}",
                    "type": "function",
                    "function": {
                        "name": "failing-tool",
                        "arguments": f'{{"thought": "try", "query": "{query}"}}',
                    },
                }
            ],
        },
    )


def test_doom_loop_nudges_and_raises_on_four_consecutive_identical_failures(mocker):
    tool = AlwaysFailingTool()
    agent = _make_agent(tool, behaviour=Behavior.RAISE, max_loops=10)
    calls = {"n": 0}
    seen_observations: list[str] = []

    def fake_run_llm(messages, config=None, **kwargs):
        for m in messages:
            if m.role == MessageRole.TOOL:
                seen_observations.append(str(m.content))
        idx = calls["n"]
        calls["n"] += 1
        return _tc_output("same", idx)

    mocker.patch.object(agent, "_run_llm", side_effect=fake_run_llm)

    with pytest.raises(MaxLoopsExceededException, match="doom loop"):
        agent._run_agent(input_message=Message(role=MessageRole.USER, content="go"))

    assert tool.call_count == 4
    assert any("Loop guard:" in obs for obs in seen_observations)


def test_doom_loop_returns_fallback_and_resets_across_runs(mocker):
    tool = AlwaysFailingTool()
    agent = _make_agent(tool, behaviour=Behavior.RETURN, max_loops=10)
    calls = {"n": 0}

    def fake_run_llm(messages, config=None, **kwargs):
        idx = calls["n"]
        calls["n"] += 1
        if idx >= 4:
            return RunnableResult(
                status=RunnableStatus.SUCCESS, input={}, output={"content": "<answer>Stopped cleanly</answer>"}
            )
        return _tc_output("same", idx)

    mocker.patch.object(agent, "_run_llm", side_effect=fake_run_llm)

    ans = agent._run_agent(input_message=Message(role=MessageRole.USER, content="go"))
    assert ans == "Stopped cleanly"
    assert agent._doom_loop_triggered is True

    agent.reset_run_state()
    assert agent._doom_loop_triggered is False
    assert agent._recent_tool_fingerprints == []


def test_doom_loop_ignores_failures_with_different_arguments(mocker):
    tool = AlwaysFailingTool()
    agent = _make_agent(tool, behaviour=Behavior.RAISE, max_loops=6)
    calls = {"n": 0}
    seen_observations: list[str] = []

    def fake_run_llm(messages, config=None, **kwargs):
        seen_observations.extend(str(m.content) for m in messages if m.role == MessageRole.TOOL)
        idx = calls["n"]
        calls["n"] += 1
        return _tc_output(f"attempt-{idx}", idx)

    mocker.patch.object(agent, "_run_llm", side_effect=fake_run_llm)

    with pytest.raises(MaxLoopsExceededException, match="maximum loop limit"):
        agent._run_agent(input_message=Message(role=MessageRole.USER, content="go"))

    assert tool.call_count == 6
    assert not any("Loop guard:" in obs for obs in seen_observations)
