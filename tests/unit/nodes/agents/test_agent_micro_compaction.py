"""Unit tests for cheap micro-compaction before LLM summarization."""

from dynamiq.connections import OpenAI as OpenAIConnection
from dynamiq.nodes.agents import Agent
from dynamiq.nodes.agents.agent import SummarizationConfig
from dynamiq.nodes.llms import OpenAI
from dynamiq.prompts import Message, MessageRole, Prompt


def test_micro_compaction_stubs_old_tool_outputs_only():
    agent = Agent(
        id="mc-agent",
        name="mc-agent",
        llm=OpenAI(connection=OpenAIConnection(api_key="test-key"), model="gpt-4o", temperature=0),
        role="helper",
        tools=[],
        summarization_config=SummarizationConfig(enabled=True, max_preserved_tokens=50, max_token_context_length=200),
    )
    big_old = "HEAD_" + ("x" * 3000) + "_TAIL"
    big_recent = "RECENT_" + ("y" * 200)
    agent._prompt = Prompt(
        messages=[
            Message(role=MessageRole.SYSTEM, content="sys", static=True),
            Message(role=MessageRole.USER, content="original question", static=True),
            Message(
                role=MessageRole.ASSISTANT,
                content="calling old tool",
                tool_calls=[{"id": "c1", "type": "function", "function": {"name": "s", "arguments": "{}"}}],
                static=True,
            ),
            Message(role=MessageRole.TOOL, content=big_old, tool_call_id="c1", static=True),
            Message(role=MessageRole.ASSISTANT, content="recent reply", static=True),
            Message(role=MessageRole.USER, content=f"Observation: {big_recent}", static=True),
        ]
    )
    agent._history_offset = 1

    compacted = agent._micro_compact_history(max_tool_chars=2000)
    assert compacted == 1
    assert agent._prompt.messages[1].content == "original question"
    assert "chars omitted from older tool output" in agent._prompt.messages[3].content
    assert agent._prompt.messages[3].content.startswith("HEAD_")
    assert agent._prompt.messages[3].content.endswith("_TAIL")
    assert big_recent in agent._prompt.messages[5].content
