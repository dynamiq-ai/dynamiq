"""Context compaction inside a running agent."""

import json
from unittest.mock import MagicMock, patch

import pytest

from dynamiq.nodes.agents.prompts.react.instructions import HISTORY_SUMMARIZATION_PROMPT_REPLACE
from dynamiq.nodes.agents.utils import SummarizationConfig
from dynamiq.nodes.tools.context_manager import MERGE_SUMMARIES_PROMPT, ContextManagerTool
from dynamiq.nodes.types import InferenceMode
from dynamiq.prompts import Message, MessageRole
from dynamiq.runnables import RunnableResult, RunnableStatus
from dynamiq.runnables.base import RunnableResultError
from dynamiq.types.streaming import InputStreamingTimeoutError
from tests.helpers.agent_hooks import SearchTool, build_agent, encode, final_step, make_llm, parallel_step, tool_step


def run_function_calling(steps, max_preserved_tokens: int):
    """Run a natively built FUNCTION_CALLING agent; return the result and every agent request's messages."""
    agent = build_agent(
        tools=[SearchTool()],
        inference_mode=InferenceMode.FUNCTION_CALLING,
        summarization_config=SummarizationConfig(enabled=True, max_preserved_tokens=max_preserved_tokens),
    )
    requests: list[list] = []

    def run(**kwargs):
        result = MagicMock(spec=RunnableResult)
        result.status = RunnableStatus.SUCCESS
        if not kwargs.get("tools"):  # the summarizer, which is sent no tool schemas
            result.output = {"content": "SUMMARY: searched for x."}
            return result
        requests.append(list(kwargs["prompt"].messages))
        index = len(requests) - 1
        result.output = encode(InferenceMode.FUNCTION_CALLING, steps[min(index, len(steps) - 1)], index)
        return result

    with patch.object(agent.llm, "run", side_effect=run):
        result = agent.run(input_data={"input": "hello"})
    return result, requests


def orphan_tool_replies(messages) -> list[str]:
    """Tool replies whose call no earlier assistant message carries: the provider would reject them."""
    announced: set[str] = set()
    orphans: list[str] = []
    for message in messages:
        if message.role == MessageRole.ASSISTANT:
            announced.update(call["id"] for call in message.tool_calls or [])
        elif message.role == MessageRole.TOOL and message.tool_call_id not in announced:
            orphans.append(message.tool_call_id)
    return orphans


@pytest.mark.parametrize(
    "compaction_step",
    [
        tool_step("context-manager", notes="order 42"),
        parallel_step(("search", {"query": "y"}), ("context-manager", {"notes": "order 42"})),
    ],
    ids=["alone", "in-a-batch"],
)
def test_a_model_called_compaction_keeps_the_call_its_result_answers(compaction_step):
    # With nothing preserved, the message carrying the call itself was summarized away and its replies,
    # among them the notice that the batched search did not run, were dropped before the next request.
    steps = [tool_step("search", query="x"), compaction_step, final_step("done")]

    result, requests = run_function_calling(steps, max_preserved_tokens=0)

    assert result.status == RunnableStatus.SUCCESS
    after_compaction = requests[2]
    assert orphan_tool_replies(after_compaction) == []
    replies = [message.content for message in after_compaction if message.role == MessageRole.TOOL]
    # The compaction call reports the summary; a batched call that did not run says so under its own id.
    assert replies and all("summarized" in reply or "NOT executed" in reply for reply in replies)
    assert any("summarized" in reply for reply in replies)


def test_a_compaction_call_the_tool_rejects_goes_back_to_the_model_with_the_history_intact():
    # "notes" must be a string. The model can correct the call; dropping the history instead loses what it found.
    steps = [tool_step("search", query="x"), tool_step("context-manager", notes=["order 42"]), final_step("done")]

    result, requests = run_function_calling(steps, max_preserved_tokens=0)

    assert result.status == RunnableStatus.SUCCESS
    replies = [str(message.content) for message in requests[2] if message.role == MessageRole.TOOL]
    assert len(replies) == 2
    assert "no summary could be generated" not in replies[1] and "notes" in replies[1]


def test_an_unanswered_approval_on_compaction_pauses_the_run_instead_of_dropping_history():
    # The timeout is also a ValueError, but it is what stops the run with a resumable checkpoint: the summary
    # fallback must not take it for a failed summarizer and drop the messages without the approval.
    timeout = InputStreamingTimeoutError(node_id="context-manager", timeout=1)
    failed = RunnableResult(status=RunnableStatus.FAILURE, error=RunnableResultError.from_exception(timeout))
    steps = [tool_step("search", query="x"), tool_step("context-manager", notes="order 42"), final_step("done")]

    with patch.object(ContextManagerTool, "run", return_value=failed):
        result, requests = run_function_calling(steps, max_preserved_tokens=0)

    assert result.status == RunnableStatus.FAILURE
    assert result.error.type is InputStreamingTimeoutError
    assert len(requests) == 2


def run_with_summarizer(mode, steps, summary: str, context_window: int | None = None, **summarization):
    """Run with compaction enabled; return the result, the agent's requests and how often the summarizer ran."""
    agent = build_agent(
        tools=[SearchTool(result="order line item shipped " * 300)],
        inference_mode=mode,
        summarization_config=SummarizationConfig(enabled=True, **summarization),
    )
    requests: list[list] = []
    summaries = {"calls": 0}

    def run(**kwargs):
        result = MagicMock(spec=RunnableResult)
        result.status = RunnableStatus.SUCCESS
        last = str(getattr(kwargs["prompt"].messages[-1], "content", ""))
        if last in (HISTORY_SUMMARIZATION_PROMPT_REPLACE, MERGE_SUMMARIES_PROMPT):
            summaries["calls"] += 1
            result.output = {"content": summary}
            return result
        requests.append(list(kwargs["prompt"].messages))
        index = len(requests) - 1
        result.output = encode(mode, steps[min(index, len(steps) - 1)], index)
        return result

    window = context_window or agent.llm.get_token_limit()
    with (
        patch.object(agent.llm, "run", side_effect=run),
        patch.object(agent.llm, "get_token_limit", return_value=window),
    ):
        result = agent.run(input_data={"input": "Find the order total."})
    return result, requests, summaries["calls"]


@pytest.mark.parametrize("mode", [InferenceMode.FUNCTION_CALLING, InferenceMode.XML])
def test_a_summarizer_that_returns_nothing_falls_back_to_dropping_old_messages(mode):
    # Reasoning models and safety filters can return an empty summary; that must not end the run.
    steps = [tool_step("search", query="a"), tool_step("search", query="b"), final_step("done")]

    result, requests, summary_calls = run_with_summarizer(
        mode, steps, summary="", max_token_context_length=3000, max_preserved_tokens=0
    )

    assert result.status == RunnableStatus.SUCCESS
    assert summary_calls >= 3
    after = "\n".join(str(message.content) for message in requests[-1])
    assert "no summary could be generated" in after
    assert "Find the order total." in after


def test_old_history_is_still_summarized_when_the_system_prompt_alone_exceeds_the_limit():
    # No summary can get under a limit the fixed prompt already exceeds, but the history must stay bounded:
    # what exceeds max_preserved_tokens is summarized, and the whole history is not summarized every loop.
    steps = [
        tool_step("search", query="a"),
        tool_step("search", query="b"),
        tool_step("search", query="c"),
        final_step("done"),
    ]

    result, requests, summary_calls = run_with_summarizer(
        InferenceMode.FUNCTION_CALLING,
        steps,
        summary="SUMMARY",
        max_token_context_length=50,
        max_preserved_tokens=2000,
    )

    assert result.status == RunnableStatus.SUCCESS
    assert 1 <= summary_calls < len(requests) - 1
    assert "SUMMARY" in "\n".join(str(message.content) for message in requests[-1])
    kept_results = [message for message in requests[-1] if "order line item shipped" in str(message.content)]
    assert len(kept_results) < 3


@pytest.mark.parametrize("context_window, summarized", [(None, False), (3000, True)], ids=["fits", "too-big"])
def test_history_within_max_preserved_tokens_is_summarized_only_when_the_request_exceeds_the_window(
    context_window, summarized
):
    # The system prompt alone exceeds the summarization limit and the history fits max_preserved_tokens, so
    # there is nothing beyond it to summarize. That must not let a request grow past the model's context window.
    steps = [tool_step("search", query="a"), tool_step("search", query="b"), tool_step("search", query="c")]
    steps.append(final_step("done"))

    result, requests, summary_calls = run_with_summarizer(
        InferenceMode.FUNCTION_CALLING,
        steps,
        summary="SUMMARY",
        context_window=context_window,
        max_token_context_length=50,
        max_preserved_tokens=100_000,
    )

    assert result.status == RunnableStatus.SUCCESS
    assert (summary_calls > 0) is summarized
    kept_results = [message for message in requests[-1] if "order line item shipped" in str(message.content)]
    assert len(kept_results) == (1 if summarized else 3)


def test_a_compaction_batched_with_a_final_answer_keeps_the_call_its_replies_answer():
    steps = [
        tool_step("search", query="x"),
        parallel_step(("context-manager", {"notes": "order 42"}), ("provide_final_answer", {"answer": "early"})),
        final_step("done"),
    ]

    result, requests = run_function_calling(steps, max_preserved_tokens=0)

    assert result.status == RunnableStatus.SUCCESS
    assert orphan_tool_replies(requests[2]) == []


def summarizer_input(messages: list[Message], token_limit: int | None = None) -> str:
    """The text the context manager gives its LLM to summarize ``messages``, in its first summary call."""
    llm = make_llm()
    if token_limit is not None:
        llm.get_token_limit = MagicMock(return_value=token_limit)
    sent: list[str] = []

    def run(**kwargs):
        sent.append("\n".join(str(message.content) for message in kwargs["prompt"].messages))
        result = MagicMock(spec=RunnableResult)
        result.status = RunnableStatus.SUCCESS
        result.output = {"content": "summary"}
        return result

    with patch.object(llm, "run", side_effect=run):
        result = ContextManagerTool(llm=llm).run(input_data={"messages": messages})

    assert result.status == RunnableStatus.SUCCESS
    return sent[0]


def test_the_summarizer_gets_the_agents_actions_without_its_thoughts():
    # Claude 5-family models refuse (stop reason `refusal`) to summarize a transcript that carries the agent's step
    # explanations; on long histories every retry was refused, so compaction dropped the history unsummarized.
    def call(arguments: dict, name: str = "search") -> list[dict]:
        return [{"id": "call_1", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}]

    parallel_calls = {
        "thought": "FC THOUGHT",
        "tools": [
            {"name": "search", "input": {"query": "fees"}, "thought": "NESTED THOUGHT"},
            {"name": "search", "input": {"query": "limits"}, "thought": "NESTED THOUGHT"},
        ],
    }
    messages = [
        Message(role=MessageRole.USER, content="Find the refund window."),
        Message(role=MessageRole.ASSISTANT, content="", tool_calls=call({"thought": "FC THOUGHT", "query": "policy"})),
        Message(role=MessageRole.TOOL, content="Refunds are accepted within 30 days.", tool_call_id="call_1"),
        Message(role=MessageRole.ASSISTANT, content="", tool_calls=call(parallel_calls, name="run-parallel")),
        Message(
            role=MessageRole.ASSISTANT,
            content="Checking the exchange policy next.\n<output>\n  <thought>PREAMBLE THOUGHT</thought>\n"
            '  <action>search</action>\n  <action_input>{"query": "store credit"}</action_input>\n</output>',
        ),
        Message(
            role=MessageRole.ASSISTANT,
            content='Thought: TEXT THOUGHT\nAction: search\nAction Input: {"query": "warranty"}',
        ),
        Message(
            role=MessageRole.ASSISTANT,
            content="<output><thought>XML THOUGHT</thought><action>search</action>"
            '<action_input>{"query": "returns"}</action_input></output>',
        ),
        Message(
            role=MessageRole.ASSISTANT,
            content=json.dumps({"thought": "JSON THOUGHT", "action": "search", "action_input": {"query": "exchange"}}),
        ),
        Message(
            role=MessageRole.ASSISTANT, content='Thought: INLINE THOUGHT. Action: search Action Input: {"q": "inline"}'
        ),
        Message(role=MessageRole.ASSISTANT, content=json.dumps({"thought": "kept data", "note": "not a reply"})),
        Message(
            role=MessageRole.ASSISTANT, content="Thought: LAST THOUGHT\nOutput Files: /tmp/refunds.csv\nAnswer: Done."
        ),
    ]
    sent = summarizer_input(messages)

    assert "THOUGHT" not in sent
    kept_values = ("policy", "30 days.", "fees", "limits", "store credit", "warranty", "returns", "exchange", "inline")
    for kept in (*kept_values, "kept data", "/tmp/refunds.csv"):
        assert kept in sent


def test_a_structured_output_reply_cut_to_fit_the_summarizer_still_loses_its_thought():
    reply = {"thought": "CUT THOUGHT", "action": "search", "action_input": {"query": "loyalty points " * 400}}
    sent = summarizer_input([Message(role=MessageRole.ASSISTANT, content=json.dumps(reply))], token_limit=1000)

    assert "[... truncated due to context limit ...]" in sent
    assert "CUT THOUGHT" not in sent
    assert '"action": "search"' in sent
    assert "loyalty points" in sent


def test_the_summarizer_keeps_reply_content_that_only_looks_like_a_thought():
    messages = [
        Message(role=MessageRole.USER, content="How do I mark the model's notes in the template?"),
        Message(
            role=MessageRole.ASSISTANT,
            content="Thought: Explaining the format.\nAnswer: Wrap each note in <thought>short note</thought> tags.",
        ),
        Message(
            role=MessageRole.ASSISTANT,
            content="<output><thought>Explaining the tags.</thought>"
            "<answer>Use <thought>tags</thought> in the template.</answer></output>",
        ),
        # A final answer in the caller's response format, which has fields of these names.
        Message(
            role=MessageRole.ASSISTANT,
            content=json.dumps({"action": "buy", "thought": "momentum is strong", "ticker": "ACME"}),
        ),
    ]
    sent = summarizer_input(messages)

    assert "Wrap each note in <thought>short note</thought> tags." in sent
    assert "Use <thought>tags</thought> in the template." in sent
    assert "momentum is strong" in sent
    assert "Explaining" not in sent
