from unittest.mock import MagicMock

import pytest

from dynamiq.callbacks.streaming import (
    AgentStreamingParserCallback,
    InferenceMode,
    StreamingState,
)
from dynamiq.types.streaming import StreamingMode


def _make_callback():
    agent = MagicMock()
    agent.streaming.enabled = True
    agent.streaming.mode = StreamingMode.ALL
    agent.streaming.min_chunk_chars = 0
    agent.inference_mode.name = InferenceMode.STRUCTURED_OUTPUT.value
    agent.name = "test-agent"
    agent._streaming_tool_run_id = None
    agent._streaming_tool_run_ids = []
    agent.tool_by_names = {}
    agent.sanitize_tool_name = lambda name: name
    return AgentStreamingParserCallback(agent=agent, config=None, loop_num=1)


@pytest.mark.parametrize(
    "buf, expected_state, answer_started, tool_input_started, action_name",
    [
        pytest.param(
            '{"action": "finish", "action_input": "Hello',
            StreamingState.ANSWER,
            True,
            False,
            None,
            id="finish",
        ),
        pytest.param(
            '{"action": "search", "action_input": "query',
            StreamingState.TOOL_INPUT,
            False,
            True,
            "search",
            id="non_finish",
        ),
        pytest.param(
            '{"thought": "I should search',
            StreamingState.REASONING,
            False,
            False,
            None,
            id="thought_only",
        ),
    ],
)
def test_process_json_mode_structured_output(
    buf, expected_state, answer_started, tool_input_started, action_name
):
    cb = _make_callback()
    cb._buffer = buf
    cb._process_structured_output_mode(final_answer_only=False)

    assert cb._current_state == expected_state
    assert cb._answer_started is answer_started
    assert cb._tool_input_started is tool_input_started
    assert cb._current_action_name == action_name


def _make_fc_callback(tool_input_started=False, answer_started=False, action_name=None):
    agent = MagicMock()
    agent.streaming.enabled = True
    agent.streaming.mode = StreamingMode.ALL
    agent.streaming.min_chunk_chars = 0
    agent.inference_mode.name = InferenceMode.FUNCTION_CALLING.value
    agent.name = "test-agent"
    agent._streaming_tool_run_id = "test-run-id"
    agent._streaming_tool_run_ids = []
    agent.tool_by_names = {}
    agent.sanitize_tool_name = lambda name: name
    cb = AgentStreamingParserCallback(agent=agent, config=None, loop_num=1)
    cb._tool_input_started = tool_input_started
    cb._answer_started = answer_started
    cb._current_action_name = action_name
    return cb


@pytest.mark.parametrize(
    "buf, tool_input_started, answer_started, action_name, expected_state, expected_fc_object",
    [
        pytest.param(
            '{"answer": "Here is the result',
            False,
            True,
            None,
            StreamingState.ANSWER,
            False,
            id="final_answer",
        ),
        pytest.param(
            '{"thought": "I need to search',
            False,
            False,
            None,
            StreamingState.REASONING,
            False,
            id="thought_only",
        ),
    ],
)
def test_process_json_mode_function_calling(
    buf, tool_input_started, answer_started, action_name, expected_state, expected_fc_object
):
    """ANSWER path (provide_final_answer) still routes through ``_process_json_mode``.
    Real FC tool calls go through the inline extractor and don't touch this method.
    """
    cb = _make_fc_callback(
        tool_input_started=tool_input_started,
        answer_started=answer_started,
        action_name=action_name,
    )
    cb._buffer = buf
    cb._process_json_mode(final_answer_only=False)

    assert cb._current_state == expected_state
    assert cb._fc_object_tool_input is expected_fc_object


def _make_fc_chunk(index=0, function_name=None, arguments=""):
    """Build a minimal LLM streaming chunk for function calling mode."""
    tc = {"index": index, "type": "function", "function": {}}
    if function_name:
        tc["function"]["name"] = function_name
    if arguments:
        tc["function"]["arguments"] = arguments
    return {"choices": [{"delta": {"tool_calls": [tc]}}]}


def test_fc_object_answer_streams_when_response_format_is_object():
    """When response_format maps `answer` to an object schema, the FC parser should
    detect the brace-delimited value, set `_fc_object_answer`, and emit chunks."""
    cb = _make_fc_callback(answer_started=True)
    cb._buffer = '{"answer": {"foo": "bar"}}'

    cb._process_json_mode(final_answer_only=False)

    assert cb._fc_object_answer is True
    assert cb._fc_object_tool_input is False
    assert cb._state_has_emitted[StreamingState.ANSWER] is True
    cb.agent.stream_content.assert_called()
    streamed_content = "".join(
        call.kwargs.get("content", "") if isinstance(call.kwargs.get("content"), str) else ""
        for call in cb.agent.stream_content.call_args_list
        if call.kwargs.get("step") == StreamingState.ANSWER
    )
    assert streamed_content == '{"foo": "bar"}'


def test_xml_stream_stops_after_first_output_block():
    """A second fabricated <output> block (reasoning models run past the stripped </output> stop)
    must not stream: the live events and accumulated_content cover only the first block."""
    agent = MagicMock()
    agent.streaming.enabled = True
    agent.streaming.mode = StreamingMode.ALL
    agent.streaming.min_chunk_chars = 0
    agent.streaming.stream_tool_input = None
    agent.inference_mode.name = InferenceMode.XML.value
    agent.name = "test-agent"
    agent._streaming_tool_run_id = None
    agent._streaming_tool_run_ids = []
    agent.tool_by_names = {}
    agent.sanitize_tool_name = lambda name: name
    agent.llm = MagicMock()
    agent.llm.id = "llm-1"
    cb = AgentStreamingParserCallback(agent=agent, config=None, loop_num=1)
    serialized = {"group": "llms", "id": "llm-1"}

    block1 = (
        "<output>\n<thought>FIRST_BLOCK thought</thought>\n"
        "<action>StringLengthTool</action>\n"
        '<action_input>{"text":"abc"}</action_input>\n</output>'
    )
    block2 = "\n<output>\n<thought>SECOND_BLOCK</thought>\n<answer>fabricated</answer>\n</output>"
    full = block1 + block2

    for start in range(0, len(full), 7):  # small chunks exercise the cross-chunk latch
        cb.on_node_execute_stream(serialized, {"content": full[start : start + 7]})

    assert cb._xml_turn_complete is True
    assert cb.accumulated_content == block1
    streamed = "".join(
        (
            str(c.kwargs.get("content", "").get("thought", ""))
            if isinstance(c.kwargs.get("content"), dict)
            else str(c.kwargs.get("content", ""))
        )
        for c in cb.agent.stream_content.call_args_list
    )
    assert "SECOND_BLOCK" not in streamed
    assert "fabricated" not in streamed


def test_parallel_tool_calls_get_unique_ids():
    """Each parallel tool call must receive a distinct tool_run_id during streaming."""
    agent = MagicMock()
    agent.streaming.enabled = True
    agent.streaming.mode = StreamingMode.ALL
    agent.streaming.min_chunk_chars = 0
    agent.inference_mode.name = InferenceMode.FUNCTION_CALLING.value
    agent.name = "test-agent"
    agent._streaming_tool_run_id = None
    agent._streaming_tool_run_ids = []
    agent.tool_by_names = {}
    agent.sanitize_tool_name = lambda name: name
    agent.llm = MagicMock()
    agent.llm.id = "llm-1"

    cb = AgentStreamingParserCallback(agent=agent, config=None, loop_num=1)
    serialized = {"group": "llms", "id": "llm-1"}

    cb.on_node_execute_stream(serialized, _make_fc_chunk(index=0, function_name="exa_search"))
    cb.on_node_execute_stream(serialized, _make_fc_chunk(index=0, arguments='{"query":"hello"}'))
    id_tool_0 = agent._streaming_tool_run_id

    cb.on_node_execute_stream(serialized, _make_fc_chunk(index=1, function_name="tavily_search"))
    cb.on_node_execute_stream(serialized, _make_fc_chunk(index=1, arguments='{"query":"world"}'))
    id_tool_1 = agent._streaming_tool_run_id

    assert id_tool_0 is not None
    assert id_tool_1 is not None
    assert id_tool_0 != id_tool_1

    assert agent._streaming_tool_run_ids == [id_tool_0, id_tool_1]


def test_parallel_tool_calls_in_one_chunk_all_get_ids():
    """Two tool calls delivered in the same chunk must both be tracked, not only the first."""
    agent = MagicMock()
    agent.streaming.enabled = True
    agent.streaming.mode = StreamingMode.ALL
    agent.streaming.min_chunk_chars = 0
    agent.inference_mode.name = InferenceMode.FUNCTION_CALLING.value
    agent.name = "test-agent"
    agent._streaming_tool_run_id = None
    agent._streaming_tool_run_ids = []
    agent.tool_by_names = {}
    agent.sanitize_tool_name = lambda name: name
    agent.llm = MagicMock()
    agent.llm.id = "llm-1"

    cb = AgentStreamingParserCallback(agent=agent, config=None, loop_num=1)
    serialized = {"group": "llms", "id": "llm-1"}

    chunk = {
        "choices": [
            {
                "delta": {
                    "tool_calls": [
                        {"index": 0, "type": "function", "function": {"name": "exa_search", "arguments": ""}},
                        {"index": 1, "type": "function", "function": {"name": "tavily_search", "arguments": ""}},
                    ]
                }
            }
        ]
    }
    cb.on_node_execute_stream(serialized, chunk)

    assert len(agent._streaming_tool_run_ids) == 2
    assert agent._streaming_tool_run_ids[0] != agent._streaming_tool_run_ids[1]
    assert cb._current_action_name == "tavily_search"


def test_parallel_tool_calls_sharing_one_index_are_parsed_apart():
    """Some OpenAI-compatible servers repeat one index for every parallel call; the call id tells them apart."""
    cb = _make_fc_callback()
    cb.agent.streaming.mode = StreamingMode.ALL
    cb.agent.streaming.fc_wait_for_first_key = False
    cb.agent.streaming.stream_tool_input = None
    cb.agent._streaming_tool_run_ids = []
    cb.agent.tool_by_names = {}
    cb.agent.sanitize_tool_name = lambda name: name
    serialized = {"group": "llms", "id": cb.agent.llm.id}

    for call_id, name, arguments in (
        ("call_1", "exa_search", '{"query":"hello"}'),
        ("call_2", "tavily_search", '{"query":"world"}'),
    ):
        chunk = _make_fc_chunk(index=0, function_name=name, arguments=arguments)
        chunk["choices"][0]["delta"]["tool_calls"][0]["id"] = call_id
        cb.on_node_execute_stream(serialized, chunk)

    events = [(c.kwargs["step"], c.kwargs["content"]) for c in cb.agent.stream_content.call_args_list]
    starts = [content for step, content in events if step == StreamingState.TOOL_INPUT_START]
    assert [start["action"] for start in starts] == ["exa_search", "tavily_search"]
    for start, expected in zip(starts, ('{"query":"hello"}', '{"query":"world"}')):
        streamed = "".join(
            content["action_input"]
            for step, content in events
            if step == StreamingState.TOOL_INPUT and content["tool_run_id"] == start["tool_run_id"]
        )
        assert streamed == expected


@pytest.mark.parametrize(
    "stream_tool_input, action_name, should_stream",
    [
        pytest.param(None, "search", True, id="none_allows_all"),
        pytest.param(["search"], "search", True, id="in_allowlist"),
        pytest.param(["search"], "calculator", False, id="not_in_allowlist"),
        pytest.param([], "search", False, id="empty_list_blocks_all"),
    ],
)
def test_stream_tool_input_allowlist(stream_tool_input, action_name, should_stream):
    """stream_tool_input allowlist controls which tools get TOOL_INPUT events."""
    cb = _make_callback()
    cb.agent.streaming.stream_tool_input = stream_tool_input
    cb._current_action_name = action_name
    cb.agent._streaming_tool_run_id = "test-run-id"

    cb._emit("some input content", step=StreamingState.TOOL_INPUT)

    if should_stream:
        # Two calls: tool_input_start event + tool_input delta
        assert cb.agent.stream_content.call_count == 2
    else:
        cb.agent.stream_content.assert_not_called()


def test_stream_tool_input_allowlist_covers_a_tool_the_model_knows_by_another_name():
    """Two MCP servers have a `search` tool, so the model is offered `github_search`; the allowlist names the tool."""
    cb = _make_callback()
    tool = MagicMock(type="dynamiq.nodes.tools.MCPTool", action_type=None, id="mcp-search")
    tool.name = "search"
    cb.agent.tool_by_names = {"github_search": tool}
    cb.agent.streaming.stream_tool_input = ["search"]
    cb._current_action_name = "github_search"
    cb.agent._streaming_tool_run_id = "test-run-id"

    cb._emit("some input content", step=StreamingState.TOOL_INPUT)

    assert cb.agent.stream_content.call_count == 2
