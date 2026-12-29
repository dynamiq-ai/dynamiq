"""A run that pauses inside a batch of tool calls: the calls that finished must not run again when it goes on."""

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
from dynamiq.types.feedback import ApprovalConfig, ApprovalInputData, FeedbackMethod
from dynamiq.types.streaming import InputStreamingTimeoutError, StreamingConfig, StreamingMode
from tests.helpers.agent_hooks import (
    TOOL_CALLS,
    SearchTool,
    build_agent,
    final_step,
    make_llm,
    parallel_step,
    scripted_stateless,
    tool_step,
)

FLOW_ID = "batch-flow"


class Shell(SearchTool):
    """Does something that must not be done twice."""

    name: str = "shell"


class FailingShell(Shell):
    def execute(self, input_data, config: RunnableConfig | None = None, **kwargs) -> dict[str, Any]:
        super().execute(input_data, config, **kwargs)
        raise ToolExecutionException("exit code 1", recoverable=True)


class AskPerson(SearchTool):
    """Pauses the run until there is an answer, as a tool does that waits on the input stream."""

    name: str = "ask"

    def execute(self, input_data, config: RunnableConfig | None = None, **kwargs) -> dict[str, Any]:
        TOOL_CALLS.append((self.name, input_data.model_dump()))
        if answer := ANSWERS.get(input_data.query):
            return {"content": answer}
        config.checkpoint.context.save_on_input_timeout(self.id)
        raise InputStreamingTimeoutError(node_id=self.id, timeout=1)


class Researcher(Agent):
    def execute(self, input_data, config: RunnableConfig | None = None, **kwargs) -> dict[str, Any]:
        TOOL_CALLS.append((self.name, {}))
        return {"content": "findings"}


ANSWERS: dict[str, str] = {}


@pytest.fixture(autouse=True)
def _fresh():
    TOOL_CALLS.clear()
    ANSWERS.clear()


@pytest.fixture
def run(tmp_path):
    """Runs one batch, and goes on from the last checkpoint when there is one, each time with a flow built anew.

    The model makes the call ``then`` after the batch, if there is one.
    """
    backend = FileSystem(base_path=str(tmp_path))

    def _run(tools, *calls, then=None, **agent_kwargs):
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
        steps = [parallel_step(*calls)] * len(calls) + ([then] if then else []) + [final_step("done")]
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


def test_a_call_limit_counts_every_call_once(run):
    calls = [("shell", {"query": "deploy"}), ("ask", {"query": "color?"})]

    def run_batch():
        hooks = [CallLimitHook(tools=[name], max_per_run=1) for name in ("shell", "ask")]
        return run([Shell(), AskPerson()], *calls, hooks=hooks)

    run_batch()
    ANSWERS["color?"] = "blue"

    result, prompts = run_batch()

    assert result.status == RunnableStatus.SUCCESS
    assert ran() == ["shell", "ask", "ask"]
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


def test_a_finished_call_is_not_streamed_again(run):
    calls = [("shell", {"query": "deploy"}), ("search", {"query": "x"}), ("ask", {"query": "color?"})]
    ends = []

    def record(self, content, source, step, config=None, **kwargs):
        if step == "tool":
            ends.append((content["name"], content["status"], content["result"]))
        return content

    def run_batch():
        with patch.object(Agent, "stream_content", record):
            run(
                [FailingShell(), SearchTool(), AskPerson()],
                *calls,
                hooks=[ToolPolicyHook(tools=["search"], allow_if={"user_id": "nobody"})],
                streaming=StreamingConfig(enabled=True, mode=StreamingMode.ALL),
            )

    run_batch()
    assert [(name, status) for name, status, _ in ends] == [("shell", "failure"), ("search", "skip")]
    ends.clear()
    ANSWERS["color?"] = "blue"

    run_batch()

    answer, batch = ends
    assert answer == ("ask", "success", "blue")
    assert batch[0] == "run-parallel"
    assert [(call["name"], call["status"]) for call in batch[2]] == [
        ("shell", "failure"),
        ("search", "skip"),
        ("ask", "success"),
    ]


def test_an_approval_is_for_one_call(run):
    calls = [("shell", {"query": "first"}), ("ask", {"query": "color?"})]
    asked = []

    def approve(self, message, input_data, *args, **kwargs):
        asked.append(input_data["query"])
        return ApprovalInputData(feedback="", is_approved=True)

    def run_batch():
        approval = ApprovalConfig(enabled=True, feedback_method=FeedbackMethod.STREAM)
        with patch.object(Shell, "send_streaming_approval_message", approve):
            return run(
                [FailingShell(id="shell", approval=approval), AskPerson()],
                *calls,
                then=tool_step("shell", query="second"),
            )

    run_batch()
    ANSWERS["color?"] = "blue"

    result, _ = run_batch()

    assert result.status == RunnableStatus.SUCCESS
    assert ran() == ["shell", "ask", "ask", "shell"]
    assert asked == ["first", "second"]


def test_a_sub_agent_keeps_its_call_limit(run):
    calls = [("researcher", {"input": "q"}), ("ask", {"query": "color?"})]

    def run_batch():
        researcher = SubAgentTool(
            id="researcher-tool",
            name="researcher",
            description="Researches.",
            agent=Researcher(id="researcher", name="researcher", llm=make_llm()),
            max_calls=1,
        )
        return run([researcher, AskPerson()], *calls, then=tool_step("researcher", input="more"))

    run_batch()
    ANSWERS["color?"] = "blue"

    result, prompts = run_batch()

    assert result.status == RunnableStatus.SUCCESS
    assert ran() == ["researcher", "ask", "ask"]
    findings, answer, refusal = tool_replies(prompts)
    assert findings == "findings"
    assert answer == "blue"
    assert "limit exceeded" in refusal
