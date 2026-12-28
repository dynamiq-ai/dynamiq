"""Check the model request following a partially failed batch of native tool calls."""

import pytest
from agentprobe.testing import probe, script

from dynamiq import connections
from dynamiq.nodes.agents import Agent
from dynamiq.nodes.llms import OpenAI
from dynamiq.nodes.tools.python import Python
from dynamiq.nodes.types import InferenceMode
from dynamiq.runnables import RunnableStatus


@pytest.mark.integration
def test_parallel_tool_failure_preserves_both_results(monkeypatch):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    tools = [
        Python(
            name="Lookup",
            description="Look up an order.",
            code='def run(input_data):\n    return "shipped"',
            is_parallel_execution_allowed=True,
        ),
        Python(
            name="Delivery",
            description="Look up a delivery date.",
            code='def run(input_data):\n    raise ValueError("delivery unavailable")',
            is_parallel_execution_allowed=True,
        ),
    ]
    with probe() as p:
        model = p.model(
            script.tool_calls(
                script.tool_call("Lookup", {}, id="order"),
                script.tool_call("Delivery", {}, id="date"),
            ),
            script.tool_call("provide_final_answer", {"thought": "Order found", "answer": "Shipped, date unknown."}),
        )
        with model.serve() as server:
            agent = Agent(
                name="Support",
                role="Check orders",
                llm=OpenAI(
                    model="gpt-4o-mini",
                    connection=connections.OpenAI(url=server.base_url, api_key=server.api_key),
                ),
                tools=tools,
                parallel_tool_calls_enabled=True,
                inference_mode=InferenceMode.FUNCTION_CALLING,
                max_loops=4,
            )
            result = agent.run(input_data={"input": "When will order 42 arrive?"})

        assert result.status == RunnableStatus.SUCCESS
        assert result.output["content"] == "Shipped, date unknown."
        assert len(model.calls) == 2
        messages = [m for m in model.calls[1].messages if m["role"] == "tool"]
        assert len(messages) == 2
        results = {m["tool_call_id"]: m["content"] for m in messages}
        assert results["order"] == "shipped"
        assert "[tool_error]" in results["date"]
        assert "delivery unavailable" in results["date"]
