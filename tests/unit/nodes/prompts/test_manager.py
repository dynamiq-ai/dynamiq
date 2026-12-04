import json

import pytest

from dynamiq.connections import OpenAI as OpenAIConnection
from dynamiq.nodes.agents import Agent
from dynamiq.nodes.agents.orchestrators.graph_manager import GraphAgentManager
from dynamiq.nodes.agents.prompts import get_registry, register_model_prompts
from dynamiq.nodes.agents.prompts.manager import AgentPromptManager
from dynamiq.nodes.agents.prompts.orchestrators.graph import (
    PROMPT_TEMPLATE_GRAPH_ASSIGN,
    PROMPT_TEMPLATE_GRAPH_HANDLE_INPUT,
    PROMPT_TEMPLATE_GRAPH_PLAN,
)
from dynamiq.nodes.agents.prompts.react import REACT_BLOCK_AUTONOMY
from dynamiq.nodes.agents.prompts.react.instructions import HISTORY_SUMMARIZATION_PROMPT_REPLACE
from dynamiq.nodes.agents.prompts.secondary_instructions import DELEGATION_INSTRUCTIONS, DELEGATION_INSTRUCTIONS_XML
from dynamiq.nodes.agents.utils import SummarizationConfig
from dynamiq.nodes.llms import OpenAI
from dynamiq.nodes.tools.context_manager import MERGE_SUMMARIES_PROMPT
from dynamiq.nodes.tools.python import Python
from dynamiq.nodes.types import InferenceMode
from dynamiq.runnables import RunnableStatus
from tests.helpers.agent_hooks import SearchTool, build_agent, final_step, run_scripted, tool_step

# Claude 5-family models refuse to reply (stop reason "refusal") to requests that ask for their reasoning, such as a
# "reasoning" field or a scratchpad: see Anthropic's "Refusals and fallback" guide. Two earlier wordings of the
# thought, "your first-person reasoning" and "a first-person note on what you are doing", each set it off.
REASONING_CUES = (
    "reasoning",
    "thinking",
    "chain of thought",
    "step by step",
    "scratchpad",
    "first-person",
    "first person",
    '"the user..."',
)


@pytest.fixture
def test_llm():
    """Provides a reusable LLM instance for testing."""
    connection = OpenAIConnection(api_key="api-key")

    return OpenAI(
        connection=connection,
        model="gpt-5.1",
        max_tokens=100,
        temperature=0,
    )


@pytest.fixture
def agent_tool(test_llm):
    return Agent(name="Researcher", llm=test_llm, role="You research a topic and report what you find.", tools=[])


def test_variables_refreshed_on_reset():
    """Test that prompt variables are refreshed on reset."""
    manager = AgentPromptManager()
    manager._prompt_variables["block1"] = "Content1"

    manager.reset()

    assert "block1" not in manager._prompt_variables


@pytest.mark.parametrize(
    "inference_mode,delegation_text",
    [
        pytest.param(InferenceMode.DEFAULT, DELEGATION_INSTRUCTIONS, id="DEFAULT"),
        pytest.param(InferenceMode.XML, DELEGATION_INSTRUCTIONS_XML, id="XML"),
        pytest.param(InferenceMode.FUNCTION_CALLING, DELEGATION_INSTRUCTIONS, id="FUNCTION_CALLING"),
        pytest.param(InferenceMode.STRUCTURED_OUTPUT, DELEGATION_INSTRUCTIONS, id="STRUCTURED_OUTPUT"),
    ],
)
def test_the_prompt_explains_delegate_final_only_when_an_agent_tool_can_take_it(
    test_llm, agent_tool, inference_mode, delegation_text
):
    python_tool = Python(code="def run(input_data): return input_data")

    def build(tools, delegation_allowed=True):
        return Agent(
            name="TestAgent",
            llm=test_llm,
            tools=tools,
            inference_mode=inference_mode,
            delegation_allowed=delegation_allowed,
        )

    assert delegation_text in build([python_tool, agent_tool]).system_prompt_manager.generate_prompt()
    # Only an agent tool's input takes the field, so naming it otherwise asks for input the tool schemas reject.
    assert "delegate_final" not in build([python_tool]).system_prompt_manager.generate_prompt()
    prompt_without_delegation = build([python_tool, agent_tool], delegation_allowed=False)
    assert "delegate_final" not in prompt_without_delegation.system_prompt_manager.generate_prompt()


@pytest.mark.parametrize("inference_mode", list(InferenceMode))
def test_the_prompt_asks_to_work_past_failed_tool_calls_only_when_the_agent_has_tools(test_llm, inference_mode):
    def prompt(tools):
        agent = Agent(name="TestAgent", llm=test_llm, tools=tools, inference_mode=inference_mode)
        return agent.system_prompt_manager.generate_prompt()

    assert REACT_BLOCK_AUTONOMY.strip() in prompt([Python(code="def run(input_data): return input_data")])
    assert "Working Autonomously" not in prompt([])


@pytest.mark.parametrize("setup", ["tools", "no-tools", "compaction", "parallel"])
@pytest.mark.parametrize("inference_mode", list(InferenceMode))
def test_nothing_sent_to_the_model_asks_for_its_reasoning(inference_mode, setup):
    tools = [] if setup == "no-tools" else [SearchTool()]
    steps = [final_step("done")] if setup == "no-tools" else [tool_step("search", query="q"), final_step("done")]
    agent = build_agent(
        tools=tools,
        summarization_config=SummarizationConfig(enabled=setup == "compaction"),
        parallel_tool_calls_enabled=setup == "parallel",
    )

    result, recorder = run_scripted(agent, inference_mode, steps)

    assert result.status == RunnableStatus.SUCCESS
    sent = f"{recorder.sent_text()} {json.dumps(recorder.schemas, default=str)}"
    if setup == "compaction":
        sent += f" {HISTORY_SUMMARIZATION_PROMPT_REPLACE} {MERGE_SUMMARIES_PROMPT}"
    assert [cue for cue in REASONING_CUES if cue in sent.lower()] == []


def test_function_calls_carry_a_label_of_what_they_do_not_why_they_are_made():
    """Fable 5.2 refused most follow-up requests of a tool loop with long tool results while each earlier call
    explained why it was made; with labels of what each call does it answered them."""
    agent = build_agent(tools=[SearchTool()])

    result, recorder = run_scripted(
        agent, InferenceMode.FUNCTION_CALLING, [tool_step("search", query="q"), final_step("done")]
    )

    assert result.status == RunnableStatus.SUCCESS
    thoughts = {
        tool["function"]["parameters"]["properties"]["thought"]["description"]
        for schemas in recorder.schemas
        for tool in schemas["tools"]
    }
    assert len(thoughts) == 2  # one for tool calls, one for the final answer
    assert [thought for thought in thoughts if "why" in thought.lower() or "explain" in thought.lower()] == []


@pytest.mark.parametrize("inference_mode", list(InferenceMode))
def test_the_prompt_refers_to_a_persona_only_when_the_agent_has_one(test_llm, inference_mode):
    python_tool = Python(code="def run(input_data): return input_data")

    def prompt(**kwargs):
        agent = Agent(name="TestAgent", llm=test_llm, tools=[python_tool], inference_mode=inference_mode, **kwargs)
        return agent.system_prompt_manager.generate_prompt()

    assert "PERSONA" not in prompt()
    assert "Answer in French." in prompt(role="Answer in French.").split("# AGENT PERSONA", 1)[1]


@pytest.mark.parametrize("inference_mode", list(InferenceMode))
def test_a_prompt_registered_for_a_model_replaces_the_default_for_that_model_only(
    test_llm, monkeypatch, inference_mode
):
    monkeypatch.setattr(get_registry(), "_registry", {})
    custom = "Custom instructions for {{ tools_name }}."
    register_model_prompts(
        model_name="gpt-5.1",
        prompts={
            "REACT_BLOCK_INSTRUCTIONS_SINGLE": custom,
            "REACT_BLOCK_XML_INSTRUCTIONS_SINGLE": custom,
            "REACT_BLOCK_INSTRUCTIONS_FUNCTION_CALLING": custom,
            "REACT_BLOCK_INSTRUCTIONS_STRUCTURED_OUTPUT": custom,
            # An empty block drops the section for this model.
            "REACT_BLOCK_AUTONOMY": "",
        },
    )
    python_tool = Python(code="def run(input_data): return input_data")
    other_llm = OpenAI(connection=OpenAIConnection(api_key="api-key"), model="gpt-4.1", max_tokens=100)

    def prompt(llm):
        agent = Agent(name="TestAgent", llm=llm, tools=[python_tool], inference_mode=inference_mode)
        return agent.system_prompt_manager.generate_prompt()

    assert "Custom instructions for" in prompt(test_llm)
    assert "Working Autonomously" not in prompt(test_llm)
    assert "Custom instructions for" not in prompt(other_llm)
    assert "Working Autonomously" in prompt(other_llm)


def test_graph_manager_prompt_blocks_setup(test_llm):
    """Test that GraphManager properly sets up orchestrator-specific prompt blocks."""

    graph_manager = GraphAgentManager(
        name="TestGraphManager",
        id="test_graph_manager",
        llm=test_llm,
    )

    assert graph_manager.system_prompt_manager is not None
    assert isinstance(graph_manager.system_prompt_manager, AgentPromptManager)

    assert graph_manager.system_prompt_manager._prompt_blocks
    assert graph_manager.system_prompt_manager._prompt_blocks["plan"] == PROMPT_TEMPLATE_GRAPH_PLAN
    assert graph_manager.system_prompt_manager._prompt_blocks["assign"] == PROMPT_TEMPLATE_GRAPH_ASSIGN
    assert graph_manager.system_prompt_manager._prompt_blocks["handle_input"] == PROMPT_TEMPLATE_GRAPH_HANDLE_INPUT


def test_file_tools_persist_across_resets(test_llm):
    """Test that dynamically added file tools persist in tool_description after reset.

    This is a regression test for a bug where:
    1. File tools are added to self.tools (permanent)
    2. tool_description variable is updated
    3. reset() restores variables from _initial_variables
    4. tool_description loses the file tools
    5. Subsequent runs have outdated tool description
    """
    from io import BytesIO

    from dynamiq.runnables import RunnableConfig

    agent = Agent(
        name="TestAgent",
        id="test_agent",
        llm=test_llm,
        role="You are a helpful assistant.",
        tools=[],
    )

    initial_tool_count = len(agent.tools)
    initial_tool_description = agent.tool_description
    assert "file-read" not in initial_tool_description
    assert "file-search" not in initial_tool_description

    dummy_file = BytesIO(b"test content")
    dummy_file.name = "test.txt"
    dummy_file.seek(0)

    # First run with files - triggers file tool addition
    input_data_with_files = {
        "input": "Analyze this file",
        "files": [dummy_file],
    }

    try:
        agent.run(input_data=input_data_with_files, config=RunnableConfig())
    except Exception:
        # Execution may fail due to API calls, but tool addition happens before that
        pass

    assert len(agent.tools) > initial_tool_count
    updated_tool_description = agent.tool_description
    assert "file-read" in updated_tool_description or "file" in updated_tool_description.lower()

    assert agent.system_prompt_manager._initial_variables["tool_description"] == updated_tool_description

    # Simulates end of run
    agent.reset_run_state()

    after_reset_tool_description = agent.system_prompt_manager._prompt_variables["tool_description"]
    assert after_reset_tool_description == updated_tool_description
    assert "FileReadTool" in after_reset_tool_description or "file" in after_reset_tool_description.lower()

    # Second run without files - should still have correct tool description
    input_data_no_files = {
        "input": "Do something else",
    }

    try:
        agent.run(input_data=input_data_no_files, config=RunnableConfig())
    except Exception:
        pass

    final_tool_description = agent.system_prompt_manager._prompt_variables["tool_description"]
    assert final_tool_description == updated_tool_description
    assert "FileReadTool" in final_tool_description or "file" in final_tool_description.lower()


def test_agent_serialization_excludes_system_prompt_manager(test_llm):
    """Test that system_prompt_manager is excluded from serialization.

    system_prompt_manager is a runtime state container that should not be serialized.
    It should be excluded from to_dict() output to comply with the project rule:
    'Non-serializable field in to_dict(): Runtime objects must be excluded from to_dict()'.
    """
    agent = Agent(
        name="TestAgent",
        id="test_agent",
        llm=test_llm,
        role="You are a helpful assistant.",
        tools=[],
    )

    assert agent.system_prompt_manager is not None
    assert isinstance(agent.system_prompt_manager, AgentPromptManager)

    agent_dict = agent.to_dict()

    assert "system_prompt_manager" not in agent_dict

    assert "system_prompt_manager" in agent.to_dict_exclude_params


def test_instructions_field(test_llm, agent_tool):
    """Test that instructions render in prompt, coexist with other operational instructions, and handle Jinja syntax."""
    agent = Agent(
        name="TestAgent",
        llm=test_llm,
        instructions="Custom user instruction.",
        tools=[agent_tool],
        delegation_allowed=True,
    )

    ops_block = agent.system_prompt_manager._prompt_blocks.get("operational_instructions", "")
    assert "Custom user instruction." in ops_block
    assert "delegate_final" in ops_block

    prompt = agent.system_prompt_manager.generate_prompt()
    assert "Custom user instruction." in prompt

    agent2 = Agent(name="TestAgent2", llm=test_llm, instructions="Use {{ user_name }}.", tools=[])
    prompt2 = agent2.system_prompt_manager.generate_prompt()
    assert "{{ user_name }}" in prompt2
