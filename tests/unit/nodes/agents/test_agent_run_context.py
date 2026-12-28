"""Unit tests for AgentRunContext isolation and GraphOrchestrator initial-context snapshot."""

from dynamiq.connections import OpenAI as OpenAIConnection
from dynamiq.nodes.agents import Agent
from dynamiq.nodes.agents.orchestrators.graph import GraphOrchestrator
from dynamiq.nodes.agents.orchestrators.graph_manager import GraphAgentManager
from dynamiq.nodes.agents.orchestrators.graph_state import GraphState
from dynamiq.nodes.agents.run_context import AgentRunContext
from dynamiq.nodes.llms import OpenAI
from dynamiq.runnables import RunnableResult, RunnableStatus


def _make_agent() -> Agent:
    return Agent(
        id="ctx-agent",
        name="ctx-agent",
        llm=OpenAI(connection=OpenAIConnection(api_key="test-key"), model="gpt-4o"),
        role="helper",
        tools=[],
    )


def test_agent_run_context_is_isolated_across_clones():
    original = _make_agent()
    cloned = original.clone()

    assert original._run_ctx is not cloned._run_ctx

    original._run_artifacts["a1"] = {"id": "a1"}
    original._blocked_tool_run_ids.add("t1")
    original._run_total_tokens = 250
    original._run_total_cost_usd = 0.05
    original._doom_loop_triggered = True
    original._recent_tool_fingerprints.append(("search", "abc", False, "boom"))
    original._offered_names_cache = (("k",), ["search"])

    assert cloned._run_artifacts == {}
    assert cloned._blocked_tool_run_ids == set()
    assert cloned._run_total_tokens == 0
    assert cloned._run_total_cost_usd == 0.0
    assert cloned._doom_loop_triggered is False
    assert cloned._recent_tool_fingerprints == []
    assert cloned._offered_names_cache is None


def test_reset_run_state_clears_fresh_and_preserves_resumed_fields():
    agent = _make_agent()
    agent._run_artifacts["art-1"] = {"id": "art-1"}
    agent._restored_hook_state = {"hooks": {"k": {"calls": 1}}}
    agent._pending_fc_tool_call_ids = ["call_1"]
    agent._blocked_tool_run_ids.add("run_1")
    agent._run_total_tokens = 500
    agent._doom_loop_triggered = True
    agent._cached_tool_tokens = (("k",), 42)

    agent._is_resumed = True
    agent.reset_run_state()
    assert agent._run_artifacts == {"art-1": {"id": "art-1"}}
    assert agent._restored_hook_state == {"hooks": {"k": {"calls": 1}}}
    assert agent._pending_fc_tool_call_ids == ["call_1"]
    assert agent._blocked_tool_run_ids == set()
    assert agent._run_total_tokens == 0
    assert agent._doom_loop_triggered is False
    assert agent._cached_tool_tokens is None

    agent._is_resumed = False
    agent.reset_run_state()
    assert agent._run_artifacts == {}
    assert agent._restored_hook_state is None
    assert agent._pending_fc_tool_call_ids == []


def test_run_context_budget_and_doom_loop_helpers():
    ctx = AgentRunContext()
    res = RunnableResult(
        status=RunnableStatus.SUCCESS,
        input={},
        output={"usage_data": {"prompt_tokens": 60, "completion_tokens": 40, "total_tokens_cost_usd": 0.02}},
    )
    ctx.record_llm_usage(res)
    assert ctx.total_tokens == 100
    assert ctx.total_cost_usd == 0.02
    assert "max_total_tokens" in ctx.check_budgets("a", "id", 100, None)
    assert "max_cost_usd" in ctx.check_budgets("a", "id", None, 0.01)

    assert ctx.record_tool_fingerprint("calc", {"x": 1}, False, "err") is None
    assert "Loop guard:" in ctx.record_tool_fingerprint("calc", {"x": 1}, False, "err")
    assert "Loop guard:" in ctx.record_tool_fingerprint("calc", {"x": 1}, False, "err")
    assert ctx.doom_loop_triggered is False
    assert "Stopping tool execution" in ctx.record_tool_fingerprint("calc", {"x": 1}, False, "err")
    assert ctx.doom_loop_triggered is True


def test_graph_orchestrator_restores_initial_context_between_runs():
    llm = OpenAI(connection=OpenAIConnection(api_key="test-key"), model="gpt-4o")
    orch = GraphOrchestrator(
        manager=GraphAgentManager(llm=llm),
        context={"tenant": "acme", "nested": {"k": "v"}},
        states=[GraphState(id="step_1")],
    )
    orch.context["run1_only"] = "leaked"
    orch.context["nested"]["k"] = "mutated"

    orch.reset_run_state()
    assert orch.context == {"tenant": "acme", "nested": {"k": "v"}}
