"""Unit tests for run-level token and USD cost budgets on Agent."""

import pytest

from dynamiq.connections import OpenAI as OpenAIConnection
from dynamiq.nodes import Behavior
from dynamiq.nodes.agents import Agent
from dynamiq.nodes.agents.exceptions import MaxLoopsExceededException
from dynamiq.nodes.llms import OpenAI
from dynamiq.nodes.types import InferenceMode
from dynamiq.prompts import Message, MessageRole
from dynamiq.runnables import RunnableResult, RunnableStatus
from dynamiq.workflow import Workflow


def _make_agent(**kwargs) -> Agent:
    return Agent(
        id="budget-agent",
        name="budget-agent",
        llm=OpenAI(connection=OpenAIConnection(api_key="test-key"), model="gpt-4o", temperature=0),
        role="helper",
        tools=[],
        inference_mode=InferenceMode.DEFAULT,
        max_loops=10,
        **kwargs,
    )


def test_token_budget_raises_when_exceeded(mocker):
    agent = _make_agent(max_total_tokens=100, behaviour_on_max_loops=Behavior.RAISE)
    calls = {"n": 0}

    def fake_llm_run(**kwargs):
        calls["n"] += 1
        for cb in kwargs["config"].callbacks:
            cb.on_node_execute_run({}, usage_data={"total_tokens": 120, "total_tokens_cost_usd": 0.01})
        # Return an unparseable action so the loop attempts a second iteration.
        return RunnableResult(status=RunnableStatus.SUCCESS, input={}, output={"content": "Thinking without format"})

    mocker.patch.object(agent.llm, "run", side_effect=fake_llm_run)

    with pytest.raises(MaxLoopsExceededException, match="max_total_tokens"):
        agent._run_agent(Message(role=MessageRole.USER, content="hi"))

    assert calls["n"] == 1


def test_cost_budget_returns_fallback_when_exceeded(mocker):
    agent = _make_agent(max_cost_usd=0.05, behaviour_on_max_loops=Behavior.RETURN)
    calls = {"n": 0}

    def fake_llm_run(**kwargs):
        calls["n"] += 1
        for cb in kwargs["config"].callbacks:
            cb.on_node_execute_run({}, usage_data={"total_tokens": 50, "total_tokens_cost_usd": 0.08})
        if calls["n"] == 1:
            return RunnableResult(
                status=RunnableStatus.SUCCESS, input={}, output={"content": "Thinking without format"}
            )
        return RunnableResult(
            status=RunnableStatus.SUCCESS, input={}, output={"content": "<answer>Budget wrap-up</answer>"}
        )

    mocker.patch.object(agent.llm, "run", side_effect=fake_llm_run)

    out = agent._run_agent(Message(role=MessageRole.USER, content="hi"))
    assert out == "Budget wrap-up"


def test_budget_fields_survive_yaml_round_trip(tmp_path):
    agent = _make_agent(max_total_tokens=5000, max_cost_usd=0.25)
    wf = Workflow()
    wf.flow.add_nodes(agent)
    yaml_path = tmp_path / "budget_agent.yaml"
    wf.to_yaml_file(str(yaml_path))

    loaded = Workflow.from_yaml_file(str(yaml_path), init_components=True)
    loaded_agent = next(n for n in loaded.flow.nodes if n.id == "budget-agent")
    assert loaded_agent.max_total_tokens == 5000
    assert loaded_agent.max_cost_usd == pytest.approx(0.25)
