"""Strategy abstraction unifying per-mode agent behavior.

Centralizes prompt block selection, delegation rules, schema generation, stop sequences,
model-output preprocessing, assistant message recording (including ``reasoning_details``
replay across every mode), reply parsing dispatch, truncation checks, and recovery guidance.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import Any

from dynamiq.nodes.agents.components import parser, schema_generator
from dynamiq.nodes.agents.prompts.react import (
    REACT_BLOCK_INSTRUCTIONS_FUNCTION_CALLING,
    REACT_BLOCK_INSTRUCTIONS_NO_TOOLS,
    REACT_BLOCK_INSTRUCTIONS_SINGLE,
    REACT_BLOCK_INSTRUCTIONS_STRUCTURED_OUTPUT,
    REACT_BLOCK_OUTPUT_FORMAT,
    REACT_BLOCK_OUTPUT_FORMAT_FUNCTION_CALLING,
    REACT_BLOCK_TOOLS,
    REACT_BLOCK_TOOLS_BRIEF,
    REACT_BLOCK_XML_INSTRUCTIONS_NO_TOOLS,
    REACT_BLOCK_XML_INSTRUCTIONS_SINGLE,
)
from dynamiq.nodes.agents.prompts.react.instructions import (
    REACT_BLOCK_INSTRUCTIONS_STRUCTURED_OUTPUT_NO_TOOLS,
    REACT_BLOCK_OUTPUT_FORMAT_STRUCTURED_OUTPUT,
)
from dynamiq.nodes.agents.prompts.registry import get_prompt_constant
from dynamiq.nodes.agents.prompts.secondary_instructions import (
    DELEGATION_INSTRUCTIONS,
    DELEGATION_INSTRUCTIONS_XML,
)
from dynamiq.nodes.types import InferenceMode
from dynamiq.prompts import Message, MessageRole
from dynamiq.utils.logger import logger

MAX_FC_TOOL_NAME_LENGTH = 64


class InferenceModeStrategy(ABC):
    """Stateless strategy describing one ``InferenceMode``."""

    mode: InferenceMode
    uses_native_parallel_calls: bool = False
    uses_tool_schemas_in_prompt: bool = True
    max_tool_name_length: int | None = None
    stop_sequences: tuple[str, ...] = ()

    @abstractmethod
    def prompt_blocks(self, model: str | None, has_tools: bool) -> dict[str, str]:
        """Return ``instructions``, ``tools``, and ``output_format`` prompt blocks."""

    def delegation_instructions(self) -> str:
        """Return the delegation instructions block for this mode."""
        return DELEGATION_INSTRUCTIONS

    def validate_for_agent(self, agent: Any) -> InferenceMode:
        """Validate (and where safe, auto-correct) ``agent.inference_mode`` for its LLM/config."""
        if agent.response_format is not None and self.mode in (
            InferenceMode.DEFAULT,
            InferenceMode.XML,
        ):
            return InferenceMode.STRUCTURED_OUTPUT
        return self.mode

    def build_schemas(
        self,
        tools: list[Any],
        delegation_allowed: bool,
        sanitize_tool_name: Callable[[str], str],
        response_format: dict | None = None,
        offered_names: Sequence[str] | None = None,
        default_tools: Any = None,
        default_response_format: Any = None,
    ) -> tuple[Any, Any]:
        """Return ``(fc_tools, response_format)`` for this mode."""
        return default_tools, default_response_format

    def preprocess_output(self, agent: Any, llm_generated_output: str) -> str:
        """Normalize or trim raw LLM text before recording and parsing."""
        return llm_generated_output

    def append_assistant_message(self, agent: Any, llm_result: Any, llm_generated_output: str) -> None:
        """Append the assistant reply to ``agent._prompt.messages``, preserving ``reasoning_details``."""
        if llm_generated_output:
            agent._prompt.messages.append(
                Message(
                    role=MessageRole.ASSISTANT,
                    content=llm_generated_output,
                    reasoning_details=llm_result.output.get("reasoning_details"),
                    static=True,
                )
            )

    @abstractmethod
    def parse_reply(
        self,
        agent: Any,
        llm_result: Any,
        llm_generated_output: str,
        loop_num: int,
        config: Any = None,
        **kwargs,
    ) -> tuple[str | None, str | None, Any]:
        """Dispatch reply parsing to the agent's handler method."""

    def is_truncated_reply(self, llm_generated_output: str) -> bool:
        """Whether a reply stopped with ``finish_reason == 'length'`` must be rejected as incomplete."""
        return False

    @abstractmethod
    def action_parsing_guidance(self) -> str:
        """Mode-specific recovery guidance appended after ``ActionParsingException``."""


class DefaultModeStrategy(InferenceModeStrategy):
    mode = InferenceMode.DEFAULT
    stop_sequences = ("Observation: ", "\nObservation:")

    def prompt_blocks(self, model: str | None, has_tools: bool) -> dict[str, str]:
        instructions = (
            get_prompt_constant(model, "REACT_BLOCK_INSTRUCTIONS_SINGLE", REACT_BLOCK_INSTRUCTIONS_SINGLE)
            if has_tools
            else get_prompt_constant(model, "REACT_BLOCK_INSTRUCTIONS_NO_TOOLS", REACT_BLOCK_INSTRUCTIONS_NO_TOOLS)
        )
        tools = get_prompt_constant(model, "REACT_BLOCK_TOOLS", REACT_BLOCK_TOOLS) if has_tools else ""
        output_format = get_prompt_constant(model, "REACT_BLOCK_OUTPUT_FORMAT", REACT_BLOCK_OUTPUT_FORMAT)
        return {"instructions": instructions, "tools": tools, "output_format": output_format}

    def preprocess_output(self, agent: Any, llm_generated_output: str) -> str:
        if not llm_generated_output:
            return llm_generated_output
        normalized = parser.normalize_default_labels(llm_generated_output, agent._is_tool_action)
        cut = parser.cut_default_reply_at_observation(normalized, agent._is_tool_action)
        if cut != normalized:
            logger.warning(
                f"Agent {agent.name} - {agent.id}: model wrote its own Observation after the action; "
                "keeping only the action."
            )
            return cut
        return normalized

    def parse_reply(self, agent, llm_result, llm_generated_output, loop_num, config=None, **kwargs):
        return agent._handle_default_mode(llm_generated_output, loop_num)

    def action_parsing_guidance(self) -> str:
        return "Provide 'Thought:' and either 'Action:' with a JSON 'Action Input:' or a final 'Answer:' section."


class XmlModeStrategy(InferenceModeStrategy):
    mode = InferenceMode.XML
    stop_sequences = ("\nObservation:", "Observation:", "</output>\n<", "</output><")

    def prompt_blocks(self, model: str | None, has_tools: bool) -> dict[str, str]:
        instructions = (
            get_prompt_constant(model, "REACT_BLOCK_XML_INSTRUCTIONS_SINGLE", REACT_BLOCK_XML_INSTRUCTIONS_SINGLE)
            if has_tools
            else get_prompt_constant(
                model, "REACT_BLOCK_XML_INSTRUCTIONS_NO_TOOLS", REACT_BLOCK_XML_INSTRUCTIONS_NO_TOOLS
            )
        )
        tools = get_prompt_constant(model, "REACT_BLOCK_TOOLS", REACT_BLOCK_TOOLS) if has_tools else ""
        output_format = get_prompt_constant(model, "REACT_BLOCK_OUTPUT_FORMAT", REACT_BLOCK_OUTPUT_FORMAT)
        return {"instructions": instructions, "tools": tools, "output_format": output_format}

    def delegation_instructions(self) -> str:
        return DELEGATION_INSTRUCTIONS_XML

    def preprocess_output(self, agent: Any, llm_generated_output: str) -> str:
        if not llm_generated_output:
            return llm_generated_output
        first_block = agent._first_output_block(llm_generated_output)
        if first_block != llm_generated_output:
            logger.warning(
                f"Agent {agent.name} - {agent.id}: model emitted more than one <output> block; "
                "keeping only the first block and dropping the rest."
            )
            llm_generated_output = first_block
        without_answer = agent._drop_answer_after_xml_action(llm_generated_output)
        if without_answer != llm_generated_output:
            logger.warning(
                f"Agent {agent.name} - {agent.id}: model wrote an <answer> after its <action>; running the action."
            )
            return without_answer
        return llm_generated_output

    def parse_reply(self, agent, llm_result, llm_generated_output, loop_num, config=None, **kwargs):
        return agent._handle_xml_mode(llm_generated_output, loop_num, config, **kwargs)

    def is_truncated_reply(self, llm_generated_output: str) -> bool:
        return "</action_input>" not in (llm_generated_output or "").lower()

    def action_parsing_guidance(self) -> str:
        return (
            "Ensure the reply contains <thought> along with either <action>/<action_input> or a final <answer> tag."
        )


class FunctionCallingModeStrategy(InferenceModeStrategy):
    mode = InferenceMode.FUNCTION_CALLING
    uses_native_parallel_calls = True
    uses_tool_schemas_in_prompt = False
    max_tool_name_length = MAX_FC_TOOL_NAME_LENGTH
    stop_sequences = ()

    def prompt_blocks(self, model: str | None, has_tools: bool) -> dict[str, str]:
        instructions = get_prompt_constant(
            model, "REACT_BLOCK_INSTRUCTIONS_FUNCTION_CALLING", REACT_BLOCK_INSTRUCTIONS_FUNCTION_CALLING
        )
        tools = get_prompt_constant(model, "REACT_BLOCK_TOOLS_BRIEF", REACT_BLOCK_TOOLS_BRIEF) if has_tools else ""
        output_format = get_prompt_constant(
            model,
            "REACT_BLOCK_OUTPUT_FORMAT_FUNCTION_CALLING",
            REACT_BLOCK_OUTPUT_FORMAT_FUNCTION_CALLING,
        )
        return {"instructions": instructions, "tools": tools, "output_format": output_format}

    def validate_for_agent(self, agent: Any) -> InferenceMode:
        if not agent.llm.is_function_calling_supported:
            raise ValueError(
                f"Model {agent.llm.model} does not support function calling. "
                "Try inference_mode=InferenceMode.XML or InferenceMode.DEFAULT."
            )
        return self.mode

    def build_schemas(
        self,
        tools: list[Any],
        delegation_allowed: bool,
        sanitize_tool_name: Callable[[str], str],
        response_format: dict | None = None,
        offered_names: Sequence[str] | None = None,
        default_tools: Any = None,
        default_response_format: Any = None,
    ) -> tuple[Any, Any]:
        fc_tools = schema_generator.generate_function_calling_schemas(
            tools,
            delegation_allowed,
            sanitize_tool_name,
            response_format=response_format,
            offered_names=offered_names,
        )
        return fc_tools, default_response_format

    def append_assistant_message(self, agent: Any, llm_result: Any, llm_generated_output: str) -> None:
        agent._append_fc_assistant_message(llm_result, llm_generated_output)

    def parse_reply(self, agent, llm_result, llm_generated_output, loop_num, config=None, **kwargs):
        return agent._handle_function_calling_mode(llm_result, loop_num)

    def is_truncated_reply(self, llm_generated_output: str) -> bool:
        return True

    def action_parsing_guidance(self) -> str:
        return (
            "You MUST respond by calling a function — never plain text. "
            "Call a tool with 'thought' and the tool's parameters as its arguments, "
            "or call 'provide_final_answer' with 'thought' and 'answer' to finish. "
            "If your last reply was the final answer, send it through 'provide_final_answer'."
        )


class StructuredOutputModeStrategy(InferenceModeStrategy):
    mode = InferenceMode.STRUCTURED_OUTPUT
    stop_sequences = ()

    def prompt_blocks(self, model: str | None, has_tools: bool) -> dict[str, str]:
        instructions = (
            get_prompt_constant(
                model, "REACT_BLOCK_INSTRUCTIONS_STRUCTURED_OUTPUT", REACT_BLOCK_INSTRUCTIONS_STRUCTURED_OUTPUT
            )
            if has_tools
            else get_prompt_constant(
                model,
                "REACT_BLOCK_INSTRUCTIONS_STRUCTURED_OUTPUT_NO_TOOLS",
                REACT_BLOCK_INSTRUCTIONS_STRUCTURED_OUTPUT_NO_TOOLS,
            )
        )
        tools = get_prompt_constant(model, "REACT_BLOCK_TOOLS", REACT_BLOCK_TOOLS) if has_tools else ""
        output_format = get_prompt_constant(
            model,
            "REACT_BLOCK_OUTPUT_FORMAT_STRUCTURED_OUTPUT",
            REACT_BLOCK_OUTPUT_FORMAT_STRUCTURED_OUTPUT,
        )
        return {"instructions": instructions, "tools": tools, "output_format": output_format}

    def validate_for_agent(self, agent: Any) -> InferenceMode:
        model = agent.llm.model
        if agent.tools and "bedrock/" in model:
            fallback = InferenceMode.XML
            logger.warning(
                "Agent: STRUCTURED_OUTPUT + tools is not safe on Bedrock model '%s' "
                "(LiteLLM emulates response_format via a forced json_tool_call that "
                "providers reject when other tools are present). Auto-downgrading to %s.",
                model,
                fallback.value,
            )
            return fallback
        if not agent.llm.is_response_schema_supported:
            logger.warning(
                "Agent: model '%s' may not fully support json_schema "
                "structured output. Proceeding anyway; if it fails at runtime, switch "
                "to inference_mode=InferenceMode.FUNCTION_CALLING or InferenceMode.XML.",
                model,
            )
        return self.mode

    def build_schemas(
        self,
        tools: list[Any],
        delegation_allowed: bool,
        sanitize_tool_name: Callable[[str], str],
        response_format: dict | None = None,
        offered_names: Sequence[str] | None = None,
        default_tools: Any = None,
        default_response_format: Any = None,
    ) -> tuple[Any, Any]:
        so_schema = schema_generator.generate_structured_output_schemas(
            tools, sanitize_tool_name, delegation_allowed, offered_names=offered_names
        )
        return default_tools, so_schema

    def parse_reply(self, agent, llm_result, llm_generated_output, loop_num, config=None, **kwargs):
        return agent._handle_structured_output_mode(llm_generated_output, loop_num)

    def action_parsing_guidance(self) -> str:
        return (
            "Return a single JSON object with 'thought', 'action', 'action_input' "
            "(a JSON-encoded object string for tool calls), and 'output_files'."
        )


_STRATEGIES: dict[InferenceMode, InferenceModeStrategy] = {
    InferenceMode.DEFAULT: DefaultModeStrategy(),
    InferenceMode.XML: XmlModeStrategy(),
    InferenceMode.FUNCTION_CALLING: FunctionCallingModeStrategy(),
    InferenceMode.STRUCTURED_OUTPUT: StructuredOutputModeStrategy(),
}


def get_inference_strategy(mode: InferenceMode) -> InferenceModeStrategy:
    """Return the singleton ``InferenceModeStrategy`` for ``mode``."""
    return _STRATEGIES[mode]
