"""A run that pauses inside a batch of tool calls: the calls that finished must not run again when it goes on."""

import threading
from typing import Any
from unittest.mock import patch

import pytest

from dynamiq import flows
from dynamiq.checkpoints.backends.filesystem import FileSystem
from dynamiq.checkpoints.config import CheckpointConfig
from dynamiq.nodes.agents import Agent
from dynamiq.nodes.agents.exceptions import ToolExecutionException
from dynamiq.nodes.agents.hooks import CallLimitHook, ToolPolicyHook
from dynamiq.nodes.tools.agent_tool import SubAgentTool
from dynamiq.nodes.types import InferenceMode
from dynamiq.runnables import RunnableConfig, RunnableStatus
from dynamiq.types.streaming import InputStreamingTimeoutError, StreamingConfig, StreamingMode
from tests.helpers.agent_hooks import TOOL_CALLS, SearchTool, build_agent, final_step, parallel_step, scripted_stateless

FLOW_ID = "batch-flow"


class Shell(SearchTool):
    """Does something that must not be done twice."""

    name: str = "shell"


class FailingShell(Shell):
    def execute(self, input_data, config: RunnableConfig | None = None, **kwargs) -> dict[str, Any]:
        super().execute(input_data, config, **kwargs)
        raise ToolExecutionException("exit code 1", recoverable=True)


class SlowShell(Shell):
    """Ends only once the run has saved its pause."""

    def execute(self, input_data, config: RunnableConfig | None = None, **kwargs) -> dict[str, Any]:
        assert PAUSED.wait(timeout=10)
        return super().execute(input_data, config, **kwargs)


class AskPerson(SearchTool):
    """Pauses the run until there is an answer, as a tool does that waits on the input stream."""

    name: str = "ask"

    def execute(self, input_data, config: RunnableConfig | None = None, **kwargs) -> dict[str, Any]:
        TOOL_CALLS.append((self.name, input_data.model_dump()))
        if answer := ANSWERS.get(input_data.query):
            return {"content": answer}
        config.checkpoint.context.save_on_input_timeout(self.id)
        PAUSED.set()
        raise InputStreamingTimeoutError(node_id=self.id, timeout=1)


ANSWERS: dict[str, str] = {}
PAUSED = threading.Event()


@pytest.fixture(autouse=True)
def _fresh():
    TOOL_CALLS.clear()
    ANSWERS.clear()
    PAUSED.clear()


@pytest.fixture
def run(tmp_path):
    """Runs one batch, and goes on from the last checkpoint when there is one, each time with a flow built anew."""
    backend = FileSystem(base_path=str(tmp_path))

    def _run(tools, *calls, **agent_kwargs):
        agent = build_agent(tools=tools, **agent_kwargs)
        checkpoint = CheckpointConfig(
            enabled=True,
            backend=backend,
            checkpoint_after_node_enabled=False,
            checkpoint_mid_agent_loop_enabled=False,
            checkpoint_on_failure_enabled=False,
        )
        flow = flows.Flow(id=FLOW_ID, nodes=[agent], checkpoint=checkpoint)
        saved = backend.get_latest_by_flow(FLOW_ID)
        steps = [parallel_step(*calls), *[final_step("done")] * len(calls)]
        with scripted_stateless(InferenceMode.FUNCTION_CALLING, steps, [agent]) as prompts:
            result = flow.run_sync(input_data={"input": "go"}, resume_from=saved.id if saved else None)
        return result, prompts

    return _run


def ran() -> list[str]:
    return [name for name, _ in TOOL_CALLS]


def tool_replies(prompts) -> list[str]:
    return [str(message.content) for message in prompts[-1] if message.role.value == "tool"]


def test_a_finished_call_is_not_run_again(run):
    calls = [("shell", {"query": "deploy"}), ("ask", {"query": "color?"})]
    result, _ = run([Shell(), AskPerson()], *calls)
    assert result.status == RunnableStatus.FAILURE

    ANSWERS["color?"] = "blue"
    result, prompts = run([Shell(), AskPerson()], *calls)

    assert result.status == RunnableStatus.SUCCESS
    assert ran() == ["shell", "ask", "ask"]
    assert tool_replies(prompts) == ["results for deploy", "blue"]


def test_answers_are_kept_over_several_pauses(run):
    calls = [("ask", {"query": "color?"}), ("shell", {"query": "deploy"}), ("ask", {"query": "size?"})]
    run([Shell(), AskPerson()], *calls)
    ANSWERS["color?"] = "blue"
    run([Shell(), AskPerson()], *calls)
    ANSWERS.update({"color?": "asked again", "size?": "big"})

    result, prompts = run([Shell(), AskPerson()], *calls)

    assert result.status == RunnableStatus.SUCCESS
    assert ran() == ["ask", "ask", "shell", "ask", "ask"]
    assert tool_replies(prompts) == ["blue", "results for deploy", "big"]


def test_a_call_that_finishes_after_the_pause_is_not_run_again(run):
    calls = [("shell", {"query": "deploy"}), ("ask", {"query": "color?"})]

    def tools():
        return [SlowShell(is_parallel_execution_allowed=True), AskPerson(is_parallel_execution_allowed=True)]

    result, _ = run(tools(), *calls, parallel_tool_calls_enabled=True)
    assert result.status == RunnableStatus.FAILURE
    assert sorted(ran()) == ["ask", "shell"]

    ANSWERS["color?"] = "blue"
    result, prompts = run(tools(), *calls, parallel_tool_calls_enabled=True)

    assert result.status == RunnableStatus.SUCCESS
    assert sorted(ran()) == ["ask", "ask", "shell"]
    assert tool_replies(prompts) == ["results for deploy", "blue"]


@pytest.mark.parametrize("parallel", [False, True])
def test_a_call_limit_counts_a_paused_call_once(run, parallel):
    calls = [("shell", {"query": "deploy"}), ("ask", {"query": "color?"})]

    def run_batch():
        return run(
            [Shell(is_parallel_execution_allowed=True), AskPerson(is_parallel_execution_allowed=True)],
            *calls,
            hooks=[CallLimitHook(tools=["shell"], max_per_run=1), CallLimitHook(tools=["ask"], max_per_run=1)],
            parallel_tool_calls_enabled=parallel,
        )

    run_batch()
    ANSWERS["color?"] = "blue"

    result, prompts = run_batch()

    assert result.status == RunnableStatus.SUCCESS
    assert sorted(ran()) == ["ask", "ask", "shell"]
    assert tool_replies(prompts) == ["results for deploy", "blue"]


def test_a_failed_or_blocked_call_keeps_its_result(run):
    calls = [("shell", {"query": "deploy"}), ("search", {"query": "x"}), ("ask", {"query": "color?"})]

    def tools():
        return [FailingShell(), SearchTool(), AskPerson()]

    def hooks():
        return [ToolPolicyHook(tools=["search"], allow_if={"user_id": "nobody"}, message="not allowed")]

    run(tools(), *calls, hooks=hooks())
    ANSWERS["color?"] = "blue"

    result, prompts = run(tools(), *calls, hooks=hooks())

    assert result.status == RunnableStatus.SUCCESS
    assert ran() == ["shell", "ask", "ask"]
    failed, blocked, answer = tool_replies(prompts)
    assert "exit code 1" in failed
    assert "not allowed" in blocked
    assert answer == "blue"


def test_every_call_of_the_batch_ends_in_the_stream_of_the_resumed_run(run):
    calls = [("shell", {"query": "deploy"}), ("search", {"query": "x"}), ("ask", {"query": "color?"})]
    ends = []

    def record(self, content, source, step, config=None, **kwargs):
        if step == "tool" and content["name"] != "run-parallel":
            ends.append((content["name"], content["status"], content["result"], content["output"]))
        return content

    def run_batch():
        with patch.object(Agent, "stream_content", record):
            run(
                [FailingShell(), SearchTool(), AskPerson()],
                *calls,
                hooks=[ToolPolicyHook(name="policy", tools=["search"], allow_if={"user_id": "nobody"})],
                streaming=StreamingConfig(enabled=True, mode=StreamingMode.ALL),
            )

    run_batch()
    first_run, ends[:] = list(ends), []
    ANSWERS["color?"] = "blue"
    run_batch()

    assert [(name, status) for name, status, *_ in first_run] == [("shell", "failure"), ("search", "skip")]
    assert first_run[1][3] == {"blocked": True, "blocked_by": "policy"}
    assert ends == [*first_run, ("ask", "success", "blue", {})]


def test_a_finished_sub_agent_does_not_use_up_its_calls_twice(run):
    calls = [("researcher", {"input": "q"}), ("ask", {"query": "color?"})]

    def tools():
        researcher = build_agent(id="researcher", name="researcher", tools=[])
        return [SubAgentTool(name="researcher", description="Researches.", agent=researcher, max_calls=1), AskPerson()]

    run(tools(), *calls)
    ANSWERS["color?"] = "blue"

    result, prompts = run(tools(), *calls)

    assert result.status == RunnableStatus.SUCCESS
    assert ran() == ["ask", "ask"]
    assert tool_replies(prompts)[1] == "blue"
