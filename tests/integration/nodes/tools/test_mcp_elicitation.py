"""An MCP server that asks the person before it acts (form elicitation, MCP 2026-07-28), as Google Workspace's do.

The server sits behind the MCP SDK's own streamable HTTP transport, so every test sees the requests as sent.
"""

import asyncio
import contextlib
import json
import threading
import time
from dataclasses import dataclass, field
from queue import Queue

import httpx
import pytest
from mcp.client.streamable_http import streamablehttp_client

from dynamiq import Workflow
from dynamiq.callbacks import BaseCallbackHandler
from dynamiq.checkpoints import CheckpointConfig, CheckpointStatus
from dynamiq.checkpoints.backends.filesystem import FileSystem
from dynamiq.connections import MCPStreamableHTTP
from dynamiq.connections.connections import merge_mcp_http_headers
from dynamiq.flows import Flow
from dynamiq.nodes.agents import Agent
from dynamiq.nodes.agents.exceptions import ToolExecutionException
from dynamiq.nodes.agents.hooks.core import HookContext, current_hook_ctx, current_tool_call_id
from dynamiq.nodes.node import ErrorHandling, share_input_queues
from dynamiq.nodes.operators import Map, SubWorkflow
from dynamiq.nodes.tools.human_feedback import (
    Answer,
    HFStreamingInputEventMessage,
    HFStreamingInputEventMessageData,
    HumanFeedbackTool,
)
from dynamiq.nodes.tools.mcp import MCPElicitationEventMessage, MCPServer, MCPTool, mcp_header_value, read_form_fields
from dynamiq.nodes.types import InferenceMode
from dynamiq.runnables import RunnableConfig, RunnableStatus
from dynamiq.runnables.base import NodeRunnableConfig
from dynamiq.types.feedback import ApprovalConfig, FeedbackMethod
from dynamiq.types.mocking import MockPolicy, RunMockConfig
from dynamiq.types.streaming import InputStreamingTimeoutError, StreamingConfig, StreamingMode
from tests.helpers.agent_hooks import build_agent, final_step, parallel_step, scripted, scripted_stateless, tool_step

URL = "https://calendarmcp.example.com/mcp/v1"
STATE = '{"elicitationId":"e-1","requestBinding":"b-1"}'
MESSAGE = "**Architecture Review**  \nTue, Oct 20 · 10:00 - 10:30 AM PDT  \nYou, dana@example.com"
TITLE = "Allow Company OS to use create_event for these recipients?"
VALUES = ["ALLOW_ONCE", "ALLOW_AUDIENCE_ALWAYS", "ALLOW_TOOL_ALWAYS", "DENY_ONCE"]
LABELS = ["Allow once", "Always allow for these recipients", "Always allow this tool", "Don't allow"]
DECLINED = "Action canceled. The user declined the confirmation request."
NO_CAPABILITY = (
    "Action could not be completed. This action requires user confirmation, which this client does not support."
)
ARGUMENTS = {"summary": "Architecture Review", "attendees": ["dana@example.com"]}
ALLOWED_ONCE = {"action": "accept", "content": {"approval_choice": "ALLOW_ONCE"}}
SUMMARIES = ["Architecture Review", "Budget Review", "Hiring Review"]


def approval_form(**field_schema) -> dict:
    """An approval as Google's servers ask it, with the field's schema replaced by ``field_schema`` when given."""
    schema = field_schema or {"type": "string", "title": TITLE, "enum": VALUES, "enumNames": LABELS}
    return {
        "method": "elicitation/create",
        "params": {
            "mode": "form",
            "message": MESSAGE,
            "requestedSchema": {
                "type": "object",
                "required": ["approval_choice"],
                "properties": {"approval_choice": schema},
            },
        },
    }


@dataclass
class Call:
    method: str
    headers: httpx.Headers
    params: dict
    id: int | str


@dataclass
class WorkspaceServer:
    """Answers as Google Workspace's MCP servers do: stateless, a call that needs approval first asks for it (or is
    refused when it does not declare form elicitation), and the result comes for the same call sent again."""

    approval: dict = field(default_factory=approval_form)
    keeps_asking: bool = False
    # The status a server older than 2026-07-28 turns away a call that opens no session with, when it is one.
    wants_session: int | None = None
    script: list[dict] = field(default_factory=list)
    calls: list[Call] = field(default_factory=list)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE":
            return httpx.Response(200)
        body = json.loads(request.content)
        if "id" not in body:
            return httpx.Response(202)
        params = body.get("params") or {}
        self.calls.append(Call(body["method"], request.headers, params, body["id"]))
        if self.wants_session and body["method"] == "tools/call":
            if "mcp-session-id" not in request.headers:
                return httpx.Response(self.wants_session, json={"jsonrpc": "2.0", "id": "server-error"})
            return self.reply(body, result={"content": [{"type": "text", "text": "Event created"}], "isError": False})
        if body["method"] == "initialize":
            if self.wants_session:
                return httpx.Response(
                    200,
                    headers={"mcp-session-id": "s-1"},
                    json=self.reply(
                        body,
                        result={
                            "protocolVersion": "2025-06-18",
                            "capabilities": {"tools": {}},
                            "serverInfo": {"name": "SessionServer", "version": "1"},
                        },
                    ).json(),
                )
            return self.reply(
                body,
                result={
                    "protocolVersion": "2025-11-25",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "StatelessServer", "version": "1"},
                },
            )
        if body["method"] == "tools/list":
            schema = {"type": "object", "properties": {"summary": {"type": "string"}}}
            return self.reply(body, result={"tools": [{"name": "create_event", "inputSchema": schema}]})
        capabilities = (params.get("_meta") or {}).get("io.modelcontextprotocol/clientCapabilities") or {}
        if "elicitation" not in capabilities:
            return self.reply(body, error={"code": -32021, "message": NO_CAPABILITY})
        if self.script:
            return self.reply(body, result=self.script.pop(0))
        if "inputResponses" not in params or self.keeps_asking:
            return self.reply(
                body,
                result={
                    "resultType": "input_required",
                    "inputRequests": {"approval_choice": self.approval},
                    "requestState": STATE,
                },
            )
        answer = params["inputResponses"]["approval_choice"]
        allowed = (
            params.get("requestState") == STATE
            and answer.get("action") == "accept"
            and answer["content"]["approval_choice"].startswith("ALLOW_")
        )
        text = "Event created: Architecture Review" if allowed else DECLINED
        return self.reply(
            body, result={"resultType": "complete", "content": [{"type": "text", "text": text}], "isError": not allowed}
        )

    @staticmethod
    def reply(body: dict, result: dict | None = None, error: dict | None = None) -> httpx.Response:
        message = {"jsonrpc": "2.0", "id": body["id"], **({"error": error} if error else {"result": result})}
        return httpx.Response(200, json=message)

    def tool_calls(self) -> list[Call]:
        return [call for call in self.calls if call.method == "tools/call"]


@pytest.fixture
def workspace(monkeypatch) -> WorkspaceServer:
    server = WorkspaceServer()

    def connect(connection, headers=None):
        def client(headers=None, timeout=None, auth=None):
            return httpx.AsyncClient(transport=httpx.MockTransport(server), headers=headers, timeout=timeout, auth=auth)

        return streamablehttp_client(
            url=connection.url,
            headers=merge_mcp_http_headers(connection.headers, headers),
            httpx_client_factory=client,
        )

    monkeypatch.setattr(MCPStreamableHTTP, "connect", connect)
    return server


@dataclass
class Person:
    """Answers what they are shown on the input queue of the node that shows it, with each of ``picks`` in turn: a
    label, several labels (a list), or words of their own (``"words:..."``). Without picks they say nothing."""

    queue: Queue
    picks: list
    shown: list[MCPElicitationEventMessage] = field(default_factory=list)

    def see(self, event) -> None:
        if not isinstance(event, MCPElicitationEventMessage):
            return
        self.shown.append(event)
        (question,) = event.data.questions
        for pick in self.picks:
            answer = (
                Answer(question_id=question.id, custom_text=pick[len("words:") :])
                if isinstance(pick, str) and pick.startswith("words:")
                else Answer(question_id=question.id, selected=pick if isinstance(pick, list) else [pick])
            )
            self.reply(answer)

    def reply(self, *answers: Answer) -> None:
        message = HFStreamingInputEventMessage(
            event="streaming", data=HFStreamingInputEventMessageData(answers=list(answers))
        )
        self.queue.put(message.model_dump_json())


@dataclass
class Client:
    """Answers each question with ``pick`` through the queue registered for the id it was asked under, as a client and
    the server routing its reply do: a question asked under an id nobody registered is never answered. ``hold`` keeps
    each question open a while, so questions asked at the same time overlap, counted in ``most_open``."""

    queues: dict[str, Queue]
    pick: str = "Allow once"
    hold: float = 0.0
    asked_ids: list[str] = field(default_factory=list)
    most_open: int = 0
    _open: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def see(self, event) -> None:
        if not isinstance(event, MCPElicitationEventMessage):
            return
        with self._lock:
            self.asked_ids.append(event.entity_id)
            self._open += 1
            self.most_open = max(self.most_open, self._open)
        time.sleep(self.hold)
        if queue := self.queues.get(event.entity_id):
            (question,) = event.data.questions
            Person(queue, []).reply(Answer(question_id=question.id, selected=[self.pick]))
        with self._lock:
            self._open -= 1


class StartedTools(BaseCallbackHandler):
    """The ids the run's MCP tools started under."""

    def __init__(self):
        self.ids: list[str] = []

    def on_node_start(self, serialized, input_data, **kwargs):
        if serialized.get("name") == "create_event":
            self.ids.append(serialized["id"])


def asking_tool() -> MCPTool:
    schema = {
        "type": "object",
        "properties": {"summary": {"type": "string"}, "attendees": {"type": "array", "items": {"type": "string"}}},
        "required": ["summary"],
    }
    return MCPTool(
        name="create_event",
        description="Creates a calendar event.",
        json_input_schema=schema,
        connection=MCPStreamableHTTP(url=URL),
        elicitation_enabled=True,
        client_name="Company OS",
        is_optimized_for_agents=True,
    )


def listening(monkeypatch, node_type: type, person: Person | Client) -> None:
    """The person sees what ``node_type`` streams, as the run's client would show it."""
    original = node_type.run_on_node_execute_stream

    def stream(node, callbacks, chunk=None, **kwargs):
        person.see(kwargs.get("event"))
        return original(node, callbacks, chunk, **kwargs)

    monkeypatch.setattr(node_type, "run_on_node_execute_stream", stream)


def input_streaming(queue: Queue, timeout: float = 5) -> StreamingConfig:
    return StreamingConfig(enabled=True, input_queue=queue, timeout=timeout, input_queue_poll_interval=0.05)


def input_stream(node_id: str, queue: Queue, timeout: float = 5) -> RunnableConfig:
    """A run whose client registered ``queue`` as the input stream of the node ``node_id``."""
    streaming = input_streaming(queue, timeout)
    return RunnableConfig(callbacks=[], nodes_override={node_id: NodeRunnableConfig(streaming=streaming)})


def own_stream(tool: MCPTool, queue: Queue, timeout: float = 5) -> RunnableConfig:
    """A run in which the tool takes input on its own stream, as outside an agent."""
    return input_stream(tool.id, queue, timeout)


def stream_of(node, queue: Queue, registered: bool) -> RunnableConfig:
    """A run in which ``node`` takes input on ``queue``: registered by the run's client for the node's id, or set on
    the node's own ``streaming``."""
    if registered:
        return input_stream(node.id, queue)
    node.streaming = input_streaming(queue)
    return RunnableConfig(callbacks=[])


STREAM_PLACES = pytest.mark.parametrize("registered", [True, False], ids=["registered_for_its_id", "on_the_node"])


def answers_taken(workspace: WorkspaceServer) -> dict[str, dict]:
    """The answer the server took with each call it was sent again, by the call's summary."""
    return {
        call.params["arguments"]["summary"]: call.params["inputResponses"]["approval_choice"]
        for call in workspace.tool_calls()
        if "inputResponses" in call.params
    }


def test_the_person_approves_on_the_agents_stream_and_the_same_call_runs_with_their_choice(
    workspace, monkeypatch, caplog
):
    queue = Queue()
    person = Person(queue, ["Always allow this tool"])
    listening(monkeypatch, Agent, person)
    agent = build_agent(
        tools=[asking_tool()],
        streaming=StreamingConfig(enabled=True, mode=StreamingMode.FINAL, input_queue=queue, timeout=5),
    )

    steps = [tool_step("create_event", **ARGUMENTS), final_step("Booked.")]
    with scripted(agent, InferenceMode.STRUCTURED_OUTPUT, steps) as recorder:
        result = agent.run(input_data={"input": "Book the architecture review with Dana."})

    assert result.status == RunnableStatus.SUCCESS
    (event,) = person.shown
    assert any(event.data.request_id in message and "accept" in message for message in caplog.messages)
    assert "ALLOW_TOOL_ALWAYS" not in caplog.text
    assert event.entity_id == "agent"
    assert (event.source.type, event.source.name) == ("dynamiq.nodes.tools.MCPTool", "create_event")
    assert event.data.prompt == MESSAGE
    (question,) = event.data.questions
    assert question.question == TITLE
    assert [option.label for option in question.options] == LABELS
    assert question.allow_custom_answer is False
    assert event.data.elicitation.server.host == "calendarmcp.example.com"
    assert [choice.value for choice in event.data.elicitation.choices[question.id]] == VALUES

    first, second = workspace.tool_calls()
    assert first.params["name"] == second.params["name"] == "create_event"
    assert first.params["arguments"] == second.params["arguments"] == ARGUMENTS
    assert "requestState" not in first.params and "inputResponses" not in first.params
    assert second.params["requestState"] == STATE
    assert second.params["inputResponses"] == {
        "approval_choice": {"action": "accept", "content": {"approval_choice": "ALLOW_TOOL_ALWAYS"}}
    }
    for call in (first, second):
        assert call.headers["mcp-protocol-version"] == "2026-07-28"
        assert call.headers["mcp-method"] == "tools/call" and call.headers["mcp-name"] == "create_event"
        assert call.params["_meta"]["io.modelcontextprotocol/protocolVersion"] == "2026-07-28"
        assert call.params["_meta"]["io.modelcontextprotocol/clientCapabilities"] == {"elicitation": {"form": {}}}
        assert call.params["_meta"]["io.modelcontextprotocol/clientInfo"]["name"] == "Company OS"
    assert [call.method for call in workspace.calls] == ["tools/call", "tools/call"]  # no handshake
    assert first.id != second.id  # a retry is a request of its own
    assert "Event created: Architecture Review" in recorder.sent_text(1)


def test_an_answer_given_twice_approves_one_call_only(workspace, monkeypatch):
    queue = Queue()
    person = Person(queue, [])

    def answer_the_first_twice_and_refuse_the_second(event):
        if not isinstance(event, MCPElicitationEventMessage):
            return
        person.shown.append(event)
        (question,) = event.data.questions
        if len(person.shown) == 1:
            # A double click, or an answer delivered again: two copies of one "Allow once".
            person.reply(Answer(question_id=question.id, selected=["Allow once"]))
            person.reply(Answer(question_id=question.id, selected=["Allow once"]))
        else:
            person.reply(Answer(question_id=question.id, selected=["Don't allow"]))

    person.see = answer_the_first_twice_and_refuse_the_second
    listening(monkeypatch, Agent, person)
    agent = build_agent(
        tools=[asking_tool()],
        streaming=StreamingConfig(enabled=True, mode=StreamingMode.FINAL, input_queue=queue, timeout=5),
    )

    steps = [tool_step("create_event", **ARGUMENTS), tool_step("create_event", **ARGUMENTS), final_step("Done.")]
    with scripted(agent, InferenceMode.STRUCTURED_OUTPUT, steps):
        agent.run(input_data={"input": "Book the architecture review with Dana, twice."})

    assert len(person.shown) == 2
    retries = [call.params["inputResponses"] for call in workspace.tool_calls() if "inputResponses" in call.params]
    assert retries == [
        {"approval_choice": {"action": "accept", "content": {"approval_choice": "ALLOW_ONCE"}}},
        {"approval_choice": {"action": "accept", "content": {"approval_choice": "DENY_ONCE"}}},
    ]


def test_an_answer_read_by_another_calls_wait_reaches_its_own_call(workspace, monkeypatch):
    tool = asking_tool()
    queue = Queue()
    person = Person(queue, [])
    listening(monkeypatch, MCPTool, person)
    run = HookContext()  # one run, whose calls take turns asking on its input stream

    def call(call_id: str, summary: str, timeout: float) -> threading.Thread:
        def execute():
            current_hook_ctx.set(run)
            current_tool_call_id.set(call_id)
            with contextlib.suppress(ToolExecutionException, InputStreamingTimeoutError):
                asyncio.run(
                    tool.execute_async(tool.input_schema(summary=summary), config=own_stream(tool, queue, timeout))
                )

        thread = threading.Thread(target=execute)
        thread.start()
        return thread

    # Before a pause: call B asks, and nobody answers in time.
    call("call-b", "Budget Review", timeout=0.2).join()
    (asked_b,) = person.shown
    (question_b,) = asked_b.data.questions

    # After the resume the answer to B waits on the stream. Call A asks first, and B's answer reaches the stream
    # before A's own does.
    original_see = person.see

    def answer_b_then_a(event):
        original_see(event)
        if isinstance(event, MCPElicitationEventMessage) and event.data.questions[0].id != question_b.id:
            person.reply(Answer(question_id=question_b.id, selected=["Allow once"]))
            person.reply(Answer(question_id=event.data.questions[0].id, selected=["Don't allow"]))

    person.see = answer_b_then_a
    call_a = call("call-a", "Architecture Review", timeout=5)
    deadline = time.monotonic() + 5
    while len(person.shown) < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    call_b = call("call-b", "Budget Review", timeout=5)
    call_a.join(10)
    call_b.join(10)

    answered = {
        call.params["arguments"]["summary"]: call.params["inputResponses"]["approval_choice"]
        for call in workspace.tool_calls()
        if "inputResponses" in call.params
    }
    assert answered == {
        "Architecture Review": {"action": "accept", "content": {"approval_choice": "DENY_ONCE"}},
        "Budget Review": {"action": "accept", "content": {"approval_choice": "ALLOW_ONCE"}},
    }


@pytest.mark.parametrize(
    "other_reply",
    [
        ("approval", {"is_approved": True, "request_id": "approval-1", "feedback": ""}),
        ("streaming", {"content": "use the staging calendar"}),
        ("streaming", {"answers": [{"question_id": "0", "selected": ["Staging"]}]}),
    ],
    ids=["a hook approval", "a feedback reply", "a feedback tool's answers to its questions"],
)
def test_another_calls_reply_on_the_stream_neither_cancels_the_form_nor_is_lost(workspace, monkeypatch, other_reply):
    tool = asking_tool()
    queue = Queue()
    # After a resume the reply to another call (an approval, or a human feedback tool's words) waits on the stream.
    event, data = other_reply
    other = json.dumps({"event": event, "entity_id": "other-call", "data": data})
    queue.put(other)
    person = Person(queue, ["Allow once"])
    listening(monkeypatch, MCPTool, person)

    asyncio.run(tool.execute_async(tool.input_schema(summary="Architecture Review"), config=own_stream(tool, queue)))

    assert answers_taken(workspace) == {"Architecture Review": ALLOWED_ONCE}
    # Put back on the stream, as it came, for the call it answers.
    assert json.loads(queue.get_nowait()) == json.loads(other)
    assert queue.empty()


def test_a_form_answer_read_by_an_approval_wait_is_put_back_on_the_stream():
    node = asking_tool()
    queue = Queue()
    # After a resume a form's answer waits on the stream ahead of the approval's.
    form_answer = HFStreamingInputEventMessage(
        event="streaming",
        data=HFStreamingInputEventMessageData(answers=[Answer(question_id=f"{'a' * 16}:choice", selected=["Yes"])]),
    ).model_dump_json()
    queue.put(form_answer)
    queue.put(json.dumps({"event": "approval", "data": {"is_approved": True, "request_id": "approval-1"}}))

    approval = node.send_streaming_approval_message(
        "Run it?", {}, ApprovalConfig(enabled=True), config=own_stream(node, queue), request_id="approval-1"
    )

    assert approval.is_approved is True
    assert json.loads(queue.get_nowait()) == json.loads(form_answer)
    assert queue.empty()


def test_a_form_answer_read_by_a_human_feedback_wait_is_put_back_on_the_stream():
    feedback = HumanFeedbackTool(input_method=FeedbackMethod.STREAM)
    queue = Queue()
    # After a resume a form's answer waits on the stream ahead of the person's reply to the feedback tool.
    form_answer = HFStreamingInputEventMessage(
        event="streaming",
        data=HFStreamingInputEventMessageData(answers=[Answer(question_id=f"{'a' * 16}:choice", selected=["Yes"])]),
    ).model_dump_json()
    queue.put(form_answer)
    queue.put(json.dumps({"event": "streaming", "data": {"content": "Go ahead"}}))

    content, answers = feedback.input_method_streaming("Proceed?", config=own_stream(feedback, queue))

    assert (content, answers) == ("Go ahead", None)
    assert json.loads(queue.get_nowait()) == json.loads(form_answer)
    assert queue.empty()


def wait_until(condition, timeout: float = 5) -> None:
    deadline = time.monotonic() + timeout
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.01)


@pytest.mark.parametrize("b_answered", [True, False], ids=["b is answered", "b's wait runs out"])
def test_an_answer_read_while_a_maps_item_waits_its_turn_reaches_it_without_asking_again(
    workspace, monkeypatch, b_answered
):
    tool = asking_tool()
    queue = Queue()
    person = Person(queue, [])
    listening(monkeypatch, MCPTool, person)

    def call(call_id: str, summary: str, timeout: float) -> threading.Thread:
        # A Map's item: no agent orders its questions, and the items take turns on the queue they share.
        def execute():
            current_tool_call_id.set(call_id)
            with contextlib.suppress(ToolExecutionException, InputStreamingTimeoutError):
                asyncio.run(
                    tool.execute_async(tool.input_schema(summary=summary), config=own_stream(tool, queue, timeout))
                )

        thread = threading.Thread(target=execute)
        thread.start()
        return thread

    # Before a pause: item A asks, and nobody answers in time.
    with share_input_queues([tool], own_stream(tool, queue)):
        call("call-a", "Architecture Review", timeout=0.2).join()
    (asked_a,) = person.shown
    (question_a,) = asked_a.data.questions

    # After the resume item B takes the queue first, and A waits for its turn. The answer to A comes only then, and B
    # reads it off the stream; B's own answer comes later, or never.
    with share_input_queues([tool], own_stream(tool, queue)):
        call_b = call("call-b", "Budget Review", timeout=5 if b_answered else 1)
        wait_until(lambda: len(person.shown) == 2)
        (question_b,) = person.shown[1].data.questions
        call_a = call("call-a", "Architecture Review", timeout=5)
        time.sleep(0.3)  # A waits for its turn
        person.reply(Answer(question_id=question_a.id, selected=["Allow once"]))
        if b_answered:
            time.sleep(0.3)
            person.reply(Answer(question_id=question_b.id, selected=["Don't allow"]))
        call_a.join(10)
        call_b.join(10)

    # A was asked once, before the pause: it took the answer B read for it instead of asking the person again.
    assert [event.data.questions[0].id for event in person.shown].count(question_a.id) == 1
    assert answers_taken(workspace)["Architecture Review"] == ALLOWED_ONCE
    if b_answered:
        assert answers_taken(workspace)["Budget Review"] == {
            "action": "accept",
            "content": {"approval_choice": "DENY_ONCE"},
        }


@pytest.mark.parametrize("picks", [["Don't allow"], []], ids=["the person refuses", "nobody answers"])
def test_a_node_retry_never_asks_the_person_again(workspace, monkeypatch, picks):
    tool = asking_tool()
    tool.error_handling = ErrorHandling(max_retries=2, retry_interval_seconds=0)
    queue = Queue()
    person = Person(queue, picks)
    listening(monkeypatch, MCPTool, person)

    result = tool.run(input_data={"summary": "Architecture Review"}, config=own_stream(tool, queue, timeout=0.2))

    assert result.status == RunnableStatus.FAILURE
    assert len(person.shown) == 1


def test_a_call_whose_node_timed_out_does_not_act_on_a_late_answer(workspace, monkeypatch):
    tool = asking_tool()
    tool.error_handling = ErrorHandling(timeout_seconds=0.3)
    queue = Queue()
    person = Person(queue, [])
    listening(monkeypatch, MCPTool, person)

    result = tool.run(input_data={"summary": "Architecture Review"}, config=own_stream(tool, queue, timeout=5))
    assert result.status == RunnableStatus.FAILURE
    (event,) = person.shown
    (question,) = event.data.questions
    person.reply(Answer(question_id=question.id, selected=["Allow once"]))
    deadline = time.monotonic() + 5
    while not queue.empty() and time.monotonic() < deadline:
        time.sleep(0.05)
    time.sleep(0.5)

    assert queue.empty()  # the lingering call took the answer
    assert ["inputResponses" in call.params for call in workspace.tool_calls()] == [False]


@pytest.mark.asyncio
async def test_identical_forms_in_one_round_take_separate_answers(workspace, monkeypatch):
    workspace.script = [
        {"resultType": "input_required", "inputRequests": {"first": approval_form(), "second": approval_form()}},
        {"resultType": "complete", "content": [{"type": "text", "text": "Done"}]},
    ]
    tool = asking_tool()
    person = Person(Queue(), [])
    listening(monkeypatch, MCPTool, person)
    see = person.see

    def answer(event):
        if isinstance(event, MCPElicitationEventMessage):
            # The first reply arrives twice. The second form must wait for its own answer.
            person.picks = ["Allow once", "Allow once"] if not person.shown else ["Don't allow"]
        see(event)

    monkeypatch.setattr(person, "see", answer)
    await tool.execute_async(tool.input_schema(**ARGUMENTS), config=own_stream(tool, person.queue))

    first, second = person.shown
    assert first.data.request_id != second.data.request_id
    assert first.data.questions[0].id != second.data.questions[0].id
    assert workspace.tool_calls()[-1].params["inputResponses"] == {
        "first": ALLOWED_ONCE,
        "second": {"action": "accept", "content": {"approval_choice": "DENY_ONCE"}},
    }


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
def test_the_callers_request_key_does_not_replace_the_servers_key(workspace, monkeypatch, use_async):
    tool = asking_tool()
    person = Person(Queue(), ["Allow once"])
    listening(monkeypatch, MCPTool, person)
    data = tool.input_schema(**ARGUMENTS)
    config = own_stream(tool, person.queue)
    if use_async:
        asyncio.run(tool.execute_async(data, config, request_key="caller"))
    else:
        tool.execute(data, config, request_key="caller")

    assert workspace.tool_calls()[-1].params["inputResponses"] == {"approval_choice": ALLOWED_ONCE}


def run_booking(
    tmp_path, person, use_async, resume_from=None, action="create_event", config=None, text="Book the review."
):
    """Build a fresh agent and flow on every attempt so only the checkpoint survives a pause."""
    tool = asking_tool()
    tool.name = action
    agent = build_agent(tools=[tool], streaming=input_streaming(person.queue, timeout=0.2))
    checkpoint = CheckpointConfig(enabled=True, backend=FileSystem(base_path=str(tmp_path)))
    flow = Flow(id="booking", nodes=[agent], checkpoint=checkpoint)
    steps = [final_step("Booked.")] if resume_from else [tool_step("create_event", **ARGUMENTS)]
    with scripted(agent, InferenceMode.STRUCTURED_OUTPUT, steps):
        data = {"input": text}
        if use_async:
            return asyncio.run(flow.run_async(input_data=data, config=config, resume_from=resume_from))
        return flow.run_sync(input_data=data, config=config, resume_from=resume_from)


def ask_forms(*keys):
    return {"resultType": "input_required", "inputRequests": {key: approval_form() for key in keys}}


def pause_at_second_form(tmp_path, monkeypatch, use_async):
    person = Person(Queue(), ["Allow once"])
    listening(monkeypatch, Agent, person)
    see = person.see

    def answer_once(event):
        see(event)
        if person.shown:
            person.picks = []

    with monkeypatch.context() as patch:
        patch.setattr(person, "see", answer_once)
        first = run_booking(tmp_path, person, use_async)
    assert first.status == RunnableStatus.FAILURE
    _, outstanding = person.shown
    saved = FileSystem(base_path=str(tmp_path)).get_latest_by_flow("booking")
    assert saved.status == CheckpointStatus.PENDING_INPUT
    person.queue = Queue()
    return person, outstanding, saved


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("order", ["original", "reversed", "two rounds"])
def test_resume_only_needs_the_outstanding_form(workspace, monkeypatch, tmp_path, use_async, order):
    # The second round can use the same key and schema for a new question.
    rounds = [ask_forms("a"), ask_forms("a")] if order == "two rounds" else [ask_forms("a", "b")]
    workspace.script = rounds.copy()
    person, outstanding, saved = pause_at_second_form(tmp_path, monkeypatch, use_async)

    workspace.script = [ask_forms("b", "a")] if order == "reversed" else rounds
    workspace.script.append({"resultType": "complete", "content": [{"type": "text", "text": "Done"}]})
    person.reply(Answer(question_id=outstanding.data.questions[0].id, selected=["Don't allow"]))
    resumed = run_booking(tmp_path, person, use_async, saved.id)

    assert resumed.status == RunnableStatus.SUCCESS
    completed = FileSystem(base_path=str(tmp_path)).get_latest_by_flow("booking")
    assert not completed.node_states["agent"].internal_state["iteration"]["iteration_data"].get("pending_mcp_answers")
    assert [event.data.request_id for event in person.shown[2:]] == [outstanding.data.request_id]
    denied = {"action": "accept", "content": {"approval_choice": "DENY_ONCE"}}
    calls = workspace.tool_calls()
    if order == "two rounds":
        assert calls[-2].params["inputResponses"] == {"a": ALLOWED_ONCE}
        assert calls[-1].params["inputResponses"] == {"a": denied}
    else:
        assert calls[-1].params["inputResponses"] == {"a": ALLOWED_ONCE, "b": denied}


def deny_both_forms(workspace, tmp_path, person, use_async, checkpoint_id):
    person.picks = ["Don't allow"]
    person.queue = Queue()
    person.shown.clear()
    workspace.script = [ask_forms("a", "b"), {"resultType": "complete", "content": [{"type": "text", "text": "Done"}]}]
    resumed = run_booking(tmp_path, person, use_async, checkpoint_id)
    assert resumed.status == RunnableStatus.SUCCESS
    assert len(person.shown) == 2
    denied = {"action": "accept", "content": {"approval_choice": "DENY_ONCE"}}
    assert workspace.tool_calls()[-1].params["inputResponses"] == {"a": denied, "b": denied}


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("status", [CheckpointStatus.CANCELED, CheckpointStatus.FAILED])
def test_terminal_checkpoint_forgets_the_first_answer(workspace, monkeypatch, tmp_path, use_async, status):
    workspace.script = [ask_forms("a", "b")]
    person, outstanding, saved = pause_at_second_form(tmp_path, monkeypatch, use_async)
    config = RunnableConfig(
        checkpoint=CheckpointConfig(checkpoint_on_start_enabled=False, checkpoint_after_node_enabled=False)
    )
    if status == CheckpointStatus.CANCELED:
        workspace.script = [ask_forms("a", "b")]

        def cancel(event):
            if isinstance(event, MCPElicitationEventMessage):
                person.shown.append(event)
                config.cancellation.token.cancel()

        with monkeypatch.context() as patch:
            patch.setattr(person, "see", cancel)
            result = run_booking(tmp_path, person, use_async, saved.id, config=config)
        assert result.status == RunnableStatus.CANCELED
        assert [event.data.request_id for event in person.shown[2:]] == [outstanding.data.request_id]
    else:
        # Invalid agent input fails the resumed run before it replaces the paused node's snapshot.
        result = run_booking(tmp_path, person, use_async, saved.id, config=config, text=123)
        assert result.status == RunnableStatus.FAILURE

    final = FileSystem(base_path=str(tmp_path)).get_latest_by_flow("booking")
    assert final.status == status
    assert final.id != saved.id
    deny_both_forms(workspace, tmp_path, person, use_async, final.id)
    # Check the saved bytes too, since reading an old snapshot discards its answers.
    snapshots = (json.loads(path.read_bytes()) for path in tmp_path.rglob("*.json"))
    stored = next(snapshot for snapshot in snapshots if snapshot["id"] == final.id)
    assert not stored["node_states"]["agent"]["internal_state"]["iteration"]["iteration_data"].get(
        "pending_mcp_answers"
    )


@pytest.mark.parametrize(
    "status", [CheckpointStatus.CANCELED, CheckpointStatus.FAILED, CheckpointStatus.COMPLETED, CheckpointStatus.ACTIVE]
)
def test_an_older_snapshot_can_only_reuse_answers_if_paused(workspace, monkeypatch, tmp_path, status):
    workspace.script = [ask_forms("a", "b")]
    person, _, saved = pause_at_second_form(tmp_path, monkeypatch, use_async=False)
    saved.status = status
    backend = FileSystem(base_path=str(tmp_path))
    backend.save(saved)
    deny_both_forms(workspace, tmp_path, person, False, saved.id)
    loaded = backend.load(saved.id)
    assert not loaded.node_states["agent"].internal_state["iteration"]["iteration_data"].get("pending_mcp_answers")


@pytest.mark.parametrize("change", ["key", "message", "schema", "arguments", "action", "call", "old checkpoint"])
def test_resume_asks_again_without_a_matching_answer(workspace, monkeypatch, tmp_path, change):
    workspace.script = [ask_forms("a", "b")]
    person, _, saved = pause_at_second_form(tmp_path, monkeypatch, use_async=False)
    iteration = saved.node_states["agent"].internal_state["iteration"]["iteration_data"]
    request = ask_forms("new" if change == "key" else "a")
    if change == "message":
        request["inputRequests"]["a"]["params"]["message"] = "Another event"
    elif change == "schema":
        request["inputRequests"]["a"]["params"]["requestedSchema"]["title"] = "Another form"
    elif change == "arguments":
        iteration["pending_action_input"]["summary"] = "Another event"
    elif change == "action":
        iteration["pending_action"] = "update_event"
    elif change == "call":
        iteration["pending_tool_run_id"] = "another-call"
    elif change == "old checkpoint":
        iteration.pop("pending_mcp_answers")
    workspace.script = [request, {"resultType": "complete", "content": [{"type": "text", "text": "Done"}]}]
    person.picks = ["Don't allow"]
    resumed = run_booking(tmp_path, person, use_async=False, resume_from=saved, action=iteration["pending_action"])

    assert resumed.status == RunnableStatus.SUCCESS
    original, _, repeated = person.shown
    assert (repeated.data.request_id == original.data.request_id) == (change == "old checkpoint")
    (answer,) = workspace.tool_calls()[-1].params["inputResponses"].values()
    assert answer == {"action": "accept", "content": {"approval_choice": "DENY_ONCE"}}


@pytest.mark.asyncio
async def test_a_round_without_input_requests_is_sent_again_at_once_and_state_goes_back_only_when_given(
    workspace, monkeypatch
):
    workspace.script = [
        {"resultType": "input_required", "requestState": "S0"},
        {"resultType": "input_required", "inputRequests": {"approval_choice": approval_form()}},
        {"resultType": "complete", "content": [{"type": "text", "text": "Event created: Architecture Review"}]},
    ]
    tool = asking_tool()
    queue = Queue()
    person = Person(queue, ["Allow once"])
    listening(monkeypatch, MCPTool, person)

    output = await tool.execute_async(tool.input_schema(summary="Architecture Review"), config=own_stream(tool, queue))

    assert output["content"] == "Event created: Architecture Review"
    assert len(person.shown) == 1
    first, second, third = (call.params for call in workspace.tool_calls())
    assert "requestState" not in first and "inputResponses" not in first
    assert second["requestState"] == "S0" and "inputResponses" not in second
    assert "requestState" not in third
    assert third["inputResponses"] == {
        "approval_choice": {"action": "accept", "content": {"approval_choice": "ALLOW_ONCE"}}
    }


@pytest.mark.asyncio
async def test_a_server_that_asks_for_more_than_a_form_is_refused_before_anyone_is_asked(workspace, monkeypatch):
    sampling = {"method": "sampling/createMessage", "params": {"messages": [], "maxTokens": 10}}
    workspace.script = [
        {
            "resultType": "input_required",
            "inputRequests": {"approval_choice": approval_form(), "summary": sampling},
            "requestState": STATE,
        }
    ]
    tool = asking_tool()
    queue = Queue()
    person = Person(queue, ["Allow once"])
    listening(monkeypatch, MCPTool, person)

    with pytest.raises(ToolExecutionException, match="sampling/createMessage"):
        await tool.execute_async(tool.input_schema(summary="Architecture Review"), config=own_stream(tool, queue))

    assert person.shown == []
    assert len(workspace.tool_calls()) == 1


@pytest.mark.asyncio
async def test_every_choice_the_server_offers_is_shown_however_many(workspace, monkeypatch):
    values = ["ALLOW_ONCE", "ALLOW_AUDIENCE_ALWAYS", "ALLOW_RESOURCE_ALWAYS", "ALLOW_TOOL_ALWAYS", "DENY_ONCE"]
    labels = ["Allow once", "Always allow for these recipients", "Always allow for this event", "Always allow", "No"]
    workspace.approval = approval_form(type="string", title=TITLE, enum=values, enumNames=labels)
    tool = asking_tool()
    queue = Queue()
    person = Person(queue, ["Always allow for this event"])
    listening(monkeypatch, MCPTool, person)

    await tool.execute_async(tool.input_schema(summary="Architecture Review"), config=own_stream(tool, queue))

    (event,) = person.shown
    assert [option.label for option in event.data.questions[0].options] == labels
    assert workspace.tool_calls()[-1].params["inputResponses"] == {
        "approval_choice": {"action": "accept", "content": {"approval_choice": "ALLOW_RESOURCE_ALWAYS"}}
    }


def test_the_model_cannot_turn_the_question_off(workspace, monkeypatch):
    queue = Queue()
    person = Person(queue, ["Allow once"])
    listening(monkeypatch, Agent, person)
    agent = build_agent(
        tools=[asking_tool()],
        streaming=StreamingConfig(enabled=True, mode=StreamingMode.FINAL, input_queue=queue, timeout=5),
    )

    steps = [tool_step("create_event", **ARGUMENTS, mcp_elicitation_enabled=False), final_step("Booked.")]
    with scripted(agent, InferenceMode.STRUCTURED_OUTPUT, steps):
        agent.run(input_data={"input": "Book the architecture review with Dana."})

    assert len(person.shown) == 1
    assert workspace.tool_calls()[0].params["arguments"] == ARGUMENTS


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("create_event", "create_event"),
        ("search files", "search files"),
        ("créer", "=?base64?Y3LDqWVy?="),
        (" padded ", "=?base64?IHBhZGRlZCA=?="),
        ("line1\nline2", "=?base64?bGluZTEKbGluZTI=?="),
        ("=?base64?literal?=", "=?base64?PT9iYXNlNjQ/bGl0ZXJhbD89?="),
    ],
    ids=["plain", "inner space", "non-ASCII", "edge spaces", "control character", "looks encoded"],
)
def test_a_header_value_goes_as_it_is_only_when_plain_ascii(value, expected):
    assert mcp_header_value(value) == expected


@pytest.mark.parametrize(
    "picks",
    [["words:yes, go ahead"], ["Allow"], [["Allow once", "Always allow this tool"]], [[]]],
    ids=["own words", "a label not offered", "two labels", "no label"],
)
@pytest.mark.asyncio
async def test_anything_but_one_offered_label_cancels_and_the_model_reads_the_servers_refusal(
    workspace, monkeypatch, picks
):
    tool = asking_tool()
    queue = Queue()
    person = Person(queue, picks)
    listening(monkeypatch, MCPTool, person)

    with pytest.raises(ToolExecutionException, match=DECLINED):
        await tool.execute_async(tool.input_schema(summary="Architecture Review"), config=own_stream(tool, queue))

    assert len(person.shown) == 1
    assert workspace.tool_calls()[-1].params["inputResponses"] == {"approval_choice": {"action": "cancel"}}


@pytest.mark.asyncio
async def test_an_answer_to_another_request_is_ignored(workspace, monkeypatch):
    tool = asking_tool()
    queue = Queue()
    person = Person(queue, [])
    listening(monkeypatch, MCPTool, person)
    original_see = person.see

    def see_after_a_late_answer(event):
        if isinstance(event, MCPElicitationEventMessage):
            person.reply(Answer(question_id="an-earlier-request:approval_choice", selected=["Allow once"]))
            (question,) = event.data.questions
            person.reply(Answer(question_id=question.id, selected=["Don't allow"]))
        original_see(event)

    person.see = see_after_a_late_answer

    with pytest.raises(ToolExecutionException, match=DECLINED):
        await tool.execute_async(tool.input_schema(summary="Architecture Review"), config=own_stream(tool, queue))

    assert workspace.tool_calls()[-1].params["inputResponses"] == {
        "approval_choice": {"action": "accept", "content": {"approval_choice": "DENY_ONCE"}}
    }


@pytest.mark.asyncio
async def test_a_wait_nobody_answers_escapes_as_the_timeout_that_pauses_the_run(workspace, monkeypatch):
    tool = asking_tool()
    queue = Queue()
    person = Person(queue, [])
    listening(monkeypatch, MCPTool, person)

    with pytest.raises(InputStreamingTimeoutError):
        await tool.execute_async(
            tool.input_schema(summary="Architecture Review"), config=own_stream(tool, queue, timeout=0.2)
        )

    assert len(person.shown) == 1
    assert len(workspace.tool_calls()) == 1  # nothing was approved, so nothing ran


@pytest.mark.asyncio
async def test_a_server_that_keeps_asking_is_given_up_after_three_answers(workspace, monkeypatch):
    workspace.keeps_asking = True
    tool = asking_tool()
    queue = Queue()
    person = Person(queue, ["Allow once"])
    listening(monkeypatch, MCPTool, person)

    with pytest.raises(ToolExecutionException, match="kept asking"):
        await tool.execute_async(tool.input_schema(summary="Architecture Review"), config=own_stream(tool, queue))

    assert len(person.shown) == 3
    assert len(workspace.tool_calls()) == 4


@pytest.mark.parametrize(
    "turned_off",
    [True, False],
    ids=["turned off for the run", "no input stream to ask on"],
)
@pytest.mark.asyncio
async def test_a_call_that_asks_nobody_goes_out_as_before_and_reads_the_servers_refusal(
    workspace, monkeypatch, turned_off
):
    tool = asking_tool()
    queue = Queue()
    person = Person(queue, ["Allow once"])
    listening(monkeypatch, MCPTool, person)
    input_data = (
        tool.input_schema(summary="Architecture Review", mcp_elicitation_enabled=False)
        if turned_off
        else tool.input_schema(summary="Architecture Review")
    )
    config = own_stream(tool, queue) if turned_off else RunnableConfig(callbacks=[])

    with pytest.raises(ToolExecutionException, match="requires user confirmation"):
        await tool.execute_async(input_data, config=config)

    assert person.shown == []
    assert [call.method for call in workspace.calls] == ["initialize", "tools/call"]
    assert workspace.tool_calls()[0].params["arguments"] == {"summary": "Architecture Review"}


@pytest.mark.parametrize("status", [400, 404])
@pytest.mark.asyncio
async def test_a_server_that_wants_a_session_is_called_as_before_without_asking(workspace, monkeypatch, status):
    workspace.wants_session = status
    tool = asking_tool()
    queue = Queue()
    person = Person(queue, ["Allow once"])
    listening(monkeypatch, MCPTool, person)

    result = await tool.execute_async(tool.input_schema(summary="Architecture Review"), config=own_stream(tool, queue))

    assert result["content"] == "Event created"
    assert person.shown == []
    assert [call.method for call in workspace.tool_calls()] == ["tools/call", "tools/call"]
    assert "mcp-session-id" in workspace.tool_calls()[1].headers


@pytest.mark.parametrize(
    "approval",
    [
        {"method": "elicitation/create", "params": {"mode": "url", "url": "https://x.example.com", "message": "Go"}},
        approval_form(type="string", title="Why?"),
        approval_form(type="string", title=TITLE, enum=["ALLOW_ONCE", "DENY_ONCE"], enumNames=["OK", "OK"]),
    ],
    ids=["url mode", "a text field", "two choices with one label"],
)
@pytest.mark.asyncio
async def test_what_is_not_a_choice_among_labels_is_declined_without_asking(workspace, monkeypatch, approval):
    workspace.approval = approval
    tool = asking_tool()
    queue = Queue()
    person = Person(queue, ["Allow once"])
    listening(monkeypatch, MCPTool, person)

    with pytest.raises(ToolExecutionException, match=DECLINED):
        await tool.execute_async(tool.input_schema(summary="Architecture Review"), config=own_stream(tool, queue))

    assert person.shown == []
    assert workspace.tool_calls()[-1].params["inputResponses"] == {"approval_choice": {"action": "decline"}}


@pytest.mark.parametrize(
    ("schema", "expected"),
    [
        (
            {"type": "string", "enum": ["ALLOW_ONCE", "DENY_ONCE"], "enumNames": ["Allow once", "Don't allow"]},
            [("ALLOW_ONCE", "Allow once"), ("DENY_ONCE", "Don't allow")],
        ),
        (
            {"type": "string", "oneOf": [{"const": "#f00", "title": "Red"}, {"const": "#00f", "title": "Blue"}]},
            [("#f00", "Red"), ("#00f", "Blue")],
        ),
        ({"type": "string", "enum": ["Red", "Blue"]}, [("Red", "Red"), ("Blue", "Blue")]),
        ({"type": "string", "enum": ["a", "b"], "enumNames": ["Only one"]}, [("a", "a"), ("b", "b")]),
        ({"type": "string", "title": "Name"}, None),
        ({"type": "boolean"}, None),
        ({"type": "array", "items": {"type": "string", "enum": ["a", "b"]}}, None),
        ({"type": "integer", "enum": [1, 2]}, None),
    ],
    ids=["enum names", "one of", "enum alone", "enum names that do not match", "text", "boolean", "several", "number"],
)
def test_a_forms_field_is_a_choice_only_among_labelled_text_values(schema, expected):
    fields = read_form_fields({"type": "object", "properties": {"choice": schema}})

    choices = None if fields is None else [(choice.value, choice.label) for choice in fields[0].choices]
    assert choices == expected


def test_tools_a_server_lists_take_its_settings_and_tell_it_the_clients_name(workspace):
    server = MCPServer(connection=MCPStreamableHTTP(url=URL), elicitation_enabled=True, client_name="Company OS")

    tools = server.get_mcp_tools()

    assert [(tool.name, tool.elicitation_enabled, tool.client_name) for tool in tools] == [
        ("create_event", True, "Company OS")
    ]
    assert workspace.calls[0].method == "initialize"
    assert workspace.calls[0].params["clientInfo"]["name"] == "Company OS"


def test_the_settings_survive_a_yaml_round_trip(tmp_path):
    server = MCPServer(
        id="google-calendar",
        name="google-calendar",
        connection=MCPStreamableHTTP(id="calendar", url=URL),
        discover_per_run=True,
        elicitation_enabled=True,
        client_name="Company OS",
    )
    agent = build_agent(tools=[server])
    path = tmp_path / "workflow.yaml"
    Workflow(id="workflow", flow=Flow(id="flow", nodes=[agent])).to_yaml_file(path)

    loaded = Workflow.from_yaml_file(str(path), init_components=True)

    (loaded_server,) = loaded.flow.nodes[0]._mcp_servers
    assert (loaded_server.elicitation_enabled, loaded_server.client_name) == (True, "Company OS")


def map_over(node, items: list[dict], config: RunnableConfig, max_workers: int = 1) -> list:
    """The outputs of a Map over ``node``, one item at a time unless ``max_workers`` says otherwise."""
    result = Workflow(flow=Flow(nodes=[Map(id="map", node=node, max_workers=max_workers)])).run(
        input_data={"input": items}, config=config
    )
    return result.output["map"]["output"]["output"]


@STREAM_PLACES
def test_a_map_over_an_asking_tool_asks_under_its_id_so_each_answer_reaches_its_item(
    workspace, monkeypatch, registered
):
    tool = asking_tool()
    queue = Queue()
    client = Client({tool.id: queue})
    listening(monkeypatch, MCPTool, client)

    outputs = map_over(tool, [{"summary": summary} for summary in SUMMARIES[:2]], stream_of(tool, queue, registered))

    # Each item's copy asked under the id its stream is the tool's by. A copy renamed for its item asked under an id
    # nobody registered, and the person's answer never reached it.
    assert client.asked_ids == [tool.id, tool.id]
    assert answers_taken(workspace) == {summary: ALLOWED_ONCE for summary in SUMMARIES[:2]}
    assert [output["content"] for output in outputs] == ["Event created: Architecture Review"] * 2


def test_the_items_of_a_parallel_map_over_an_asking_tool_ask_one_at_a_time(workspace, monkeypatch):
    tool = asking_tool()
    queue = Queue()
    client = Client({tool.id: queue}, hold=0.1)
    listening(monkeypatch, MCPTool, client)

    map_over(tool, [{"summary": summary} for summary in SUMMARIES], input_stream(tool.id, queue), max_workers=3)

    # The items read one queue, and nothing outside an agent orders their questions: each item asks once the question
    # before it has its answer, so none reads another's.
    assert client.most_open == 1
    assert answers_taken(workspace) == {summary: ALLOWED_ONCE for summary in SUMMARIES}


@STREAM_PLACES
def test_a_map_over_a_server_runs_its_tool_in_the_servers_place_one_item_at_a_time(workspace, monkeypatch, registered):
    server = MCPServer(id="calendar", connection=MCPStreamableHTTP(url=URL), elicitation_enabled=True)
    queue = Queue()
    client = Client({"calendar": queue}, hold=0.1)
    listening(monkeypatch, MCPTool, client)
    config = stream_of(server, queue, registered)

    outputs = map_over(server, [{"summary": summary} for summary in SUMMARIES[:2]], config, max_workers=2)

    # The server is the node its caller gives the stream: its tool is listed only as the Map runs, under an id of its
    # own. The tool runs under the server's id and on its stream, so each item asks under the server's id, in turn.
    assert client.asked_ids == ["calendar", "calendar"]
    assert client.most_open == 1
    assert answers_taken(workspace) == {summary: ALLOWED_ONCE for summary in SUMMARIES[:2]}
    assert all("Event created: Architecture Review" in str(output) for output in outputs)


def test_a_map_whose_items_turn_asking_on_asks_under_the_tools_id_one_item_at_a_time(workspace, monkeypatch):
    tool = asking_tool()
    tool.elicitation_enabled = False
    queue = Queue()
    client = Client({tool.id: queue}, hold=0.1)
    listening(monkeypatch, MCPTool, client)
    items = [{"summary": summary, "mcp_elicitation_enabled": True} for summary in SUMMARIES]

    map_over(tool, items, input_stream(tool.id, queue), max_workers=3)

    # The tool is set not to ask, and the items turn asking on for this run, so its copies ask as a tool set to ask.
    assert client.asked_ids == [tool.id] * 3
    assert client.most_open == 1
    assert answers_taken(workspace) == {summary: ALLOWED_ONCE for summary in SUMMARIES}


def test_a_map_over_a_server_runs_for_real_a_tool_excluded_from_mocks_by_the_id_it_was_listed_under(workspace):
    server = MCPServer(id="calendar", connection=MCPStreamableHTTP(url=URL))
    (listed,) = server.get_mcp_tools()
    config = RunnableConfig(callbacks=[], mock=RunMockConfig(policy=MockPolicy.ALL, exclude_ids={listed.id}))

    map_over(server, [{"summary": summary} for summary in SUMMARIES[:2]], config)

    # The tool runs under the server's id, and still answers to the id it was listed under.
    assert len(workspace.tool_calls()) == 2


@pytest.mark.parametrize("in_sub_workflow", [False, True], ids=["direct", "in_sub_workflow"])
def test_an_agent_whose_mcp_tool_asks_in_a_map_asks_under_its_registered_id(workspace, monkeypatch, in_sub_workflow):
    agent = build_agent(tools=[asking_tool()])
    node = SubWorkflow(id="sub", flow=Flow(id="inner", nodes=[agent])) if in_sub_workflow else agent
    queue = Queue()
    client = Client({"agent": queue})
    listening(monkeypatch, Agent, client)
    steps = [tool_step("create_event", **ARGUMENTS), final_step("Booked.")]

    with scripted_stateless(InferenceMode.STRUCTURED_OUTPUT, steps, agents=[agent]):
        outputs = map_over(
            node, [{"input": "Book it."}, {"input": "Book it again."}], input_stream("agent", queue), max_workers=2
        )

    # The agent has no hook that asks, yet its tool asks on the agent's stream, under the agent's id. Renamed for its
    # item, the agent asked under an id nobody registered, or, inside a sub-workflow, found no stream to ask on.
    assert client.asked_ids == ["agent", "agent"]
    taken = [call.params["inputResponses"] for call in workspace.tool_calls() if "inputResponses" in call.params]
    assert taken == [{"approval_choice": ALLOWED_ONCE}] * 2
    assert all("Booked." in str(output) for output in outputs)


def test_an_agent_in_a_map_whose_items_turn_its_tools_asking_on_asks_under_its_id(workspace, monkeypatch):
    tool = asking_tool()
    tool.elicitation_enabled = False
    agent = build_agent(tools=[tool])
    queue = Queue()
    client = Client({"agent": queue})
    listening(monkeypatch, Agent, client)
    steps = [tool_step("create_event", **ARGUMENTS), final_step("Booked.")]
    turned_on = {"global": {"mcp_elicitation_enabled": True}}
    items = [{"input": "Book it.", "tool_params": turned_on}, {"input": "Book it again.", "tool_params": turned_on}]

    with scripted_stateless(InferenceMode.STRUCTURED_OUTPUT, steps, agents=[agent]):
        map_over(agent, items, input_stream("agent", queue), max_workers=2)

    # The items' tool_params turn asking on for the agent's tool, which is set not to ask.
    assert client.asked_ids == ["agent", "agent"]
    taken = [call.params["inputResponses"] for call in workspace.tool_calls() if "inputResponses" in call.params]
    assert taken == [{"approval_choice": ALLOWED_ONCE}] * 2


@STREAM_PLACES
def test_parallel_calls_to_a_tool_asking_on_its_own_stream_ask_under_its_id_one_at_a_time(
    workspace, monkeypatch, registered
):
    tool = asking_tool()
    tool.is_parallel_execution_allowed = True
    agent = build_agent(tools=[tool], parallel_tool_calls_enabled=True)
    queue = Queue()
    client = Client({tool.id: queue}, hold=0.1)
    listening(monkeypatch, MCPTool, client)
    calls = [("create_event", {"summary": summary}) for summary in SUMMARIES[:2]]
    steps = [parallel_step(*calls), final_step("Booked.")]

    with scripted(agent, InferenceMode.FUNCTION_CALLING, steps):
        result = agent.run(input_data={"input": "Book both reviews."}, config=stream_of(tool, queue, registered))

    # Each call runs a copy of the tool. A copy renamed for its call asked under an id nobody registered, and the
    # person's answer never reached it.
    assert result.status == RunnableStatus.SUCCESS
    assert client.asked_ids == [tool.id, tool.id]
    assert client.most_open == 1
    assert answers_taken(workspace) == {summary: ALLOWED_ONCE for summary in SUMMARIES[:2]}


def test_a_map_over_a_tool_that_asks_nobody_runs_each_item_under_an_id_of_its_own(workspace):
    tool = asking_tool()
    tool.elicitation_enabled = False
    started = StartedTools()

    map_over(tool, [{"summary": summary} for summary in SUMMARIES[:2]], RunnableConfig(callbacks=[started]))

    # Nothing waits for a reply, so each copy is renamed as before, keeping the items apart in tracing and streaming.
    assert len(set(started.ids)) == 2
    assert tool.id not in started.ids
