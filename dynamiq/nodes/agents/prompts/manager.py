"""Helper functions and managers for model-specific prompts."""

import json
import re
import textwrap
from typing import Any

from pydantic import BaseModel, Field

from dynamiq.checkpoints.types import utc_now
from dynamiq.nodes.agents.prompts.react import (
    REACT_BLOCK_AUTONOMY,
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
    REACT_MAX_LOOPS_PROMPT,
)
from dynamiq.nodes.agents.prompts.react.instructions import (
    REACT_BLOCK_INSTRUCTIONS_STRUCTURED_OUTPUT_NO_TOOLS,
    REACT_BLOCK_OUTPUT_FORMAT_STRUCTURED_OUTPUT,
)
from dynamiq.nodes.agents.prompts.registry import get_prompt_constant
from dynamiq.nodes.agents.prompts.secondary_instructions import (
    ARTIFACTS_INSTRUCTIONS_TEMPLATE,
    CONTEXT_MANAGER_INSTRUCTIONS,
    DELEGATION_INSTRUCTIONS,
    DELEGATION_INSTRUCTIONS_XML,
    MEMORY_STORE_INSTRUCTIONS_TEMPLATE,
    MEMORY_STORE_READONLY_INSTRUCTIONS_TEMPLATE,
    PERSISTENT_NOTES_INSTRUCTIONS_TEMPLATE,
    REACT_BLOCK_MULTI_TOOL_PLANNING,
    SANDBOX_INSTRUCTIONS_TEMPLATE,
    SANDBOX_OUTPUT_FILES_RULE,
    SANDBOX_OUTPUT_FILES_RULE_WITH_ARTIFACTS,
    SANDBOX_VS_MEMORY_STORE_TEMPLATE,
    SUB_AGENT_INSTRUCTIONS,
    TODO_TOOLS_INSTRUCTIONS,
)
from dynamiq.nodes.agents.prompts.templates import AGENT_PROMPT_TEMPLATE
from dynamiq.nodes.types import InferenceMode
from dynamiq.storages.memory.base import render_namespaces
from dynamiq.utils.jinja import compile_template
from dynamiq.utils.logger import logger


def _build_memory_store_instructions(config: "ReactPromptConfig") -> str:
    """Render the memory protocol.

    One tool in every configuration, so unlike the previous design there is no tool-name branch —
    only whether the memory accepts writes.
    """
    template = (
        MEMORY_STORE_INSTRUCTIONS_TEMPLATE
        if config.memory_store_writable
        else MEMORY_STORE_READONLY_INSTRUCTIONS_TEMPLATE
    )
    block = template.format(tool=config.memory_store_tool_name)

    # Several memories, or one the caller bothered to describe: say what each holds, or the model
    # has no way to choose between them.
    listing = render_namespaces(config.memory_store_namespaces)
    if listing:
        # Descriptions are caller-supplied and the block is rendered through Jinja, so a
        # `{{ ... }}` would be blanked and a `{% ... %}` would raise. Same guard role and
        # user instructions already get, applied to the descriptions only -- the wording
        # around them is ours.
        if ("{% raw %}" not in listing) and ("{% endraw %}" not in listing):
            listing = f"{{% raw %}}{listing}{{% endraw %}}"
        block += f"\n\nYour memories, each holding something different:\n{listing}"
        if len(config.memory_store_namespaces) > 1:
            block += "\nPut each fact in the one it belongs to. When two disagree, the later one wins."
    return block


class ReactPromptConfig(BaseModel):
    """Configuration for building a ReAct agent prompt."""

    inference_mode: InferenceMode
    has_tools: bool
    parallel_tool_calls_enabled: bool = False
    delegation_allowed: bool = False
    context_compaction_enabled: bool = False
    notes_file_path: str | None = None
    todo_management_enabled: bool = False
    memory_store_enabled: bool = False
    memory_store_tool_name: str = "memory-store"
    memory_store_namespaces: dict[str, str] = Field(default_factory=dict)
    memory_store_writable: bool = True
    artifacts_enabled: bool = False
    artifacts_tool_name: str = "artifact"
    sandbox_base_path: str | None = None
    has_sub_agent_tools: bool = False
    role: str | None = None
    instructions: str | None = None


class AgentPromptManager:
    """
    Manager for holding and managing model-specific prompts for an agent.

    Each agent instance has its own prompt manager that stores all
    prompts needed during the agent's lifetime, including prompt blocks,
    variables, and generation logic.

    Usage:
        agent.prompt_manager.history_prompt
        agent.prompt_manager.max_loops_prompt
        agent.prompt_manager.generate_prompt()
    """

    def __init__(
        self,
        model_name: str = None,
        tool_description: str = "",
        response_format_schema: dict | None = None,
    ):
        """
        Initialize the prompt manager.

        Args:
            model_name: The LLM model name for model-specific prompts
            tool_description: Description of available tools
            response_format_schema: Optional JSON schema (as a dict) that the agent's
                final answer must conform to. Rendered into the RESPONSE FORMAT block
                so the LLM sees the target shape in free-text modes.
        """
        self.model_name = model_name

        self.max_loops_prompt: str = REACT_MAX_LOOPS_PROMPT

        self.agent_template: str = AGENT_PROMPT_TEMPLATE

        self._prompt_blocks: dict[str, str] = {
            "date": "{{ date }}",
            "tools": "{{ tool_description }}",
            "instructions": "",
            "context": "{{ context }}",
        }

        # Store initial variables for reset
        self._initial_variables: dict[str, Any] = {
            "tool_description": tool_description,
            "date": utc_now().strftime("%d %B %Y"),
        }
        if response_format_schema is not None:
            self._initial_variables["response_format_schema"] = json.dumps(response_format_schema, indent=2)
        self._prompt_variables: dict[str, Any] = self._initial_variables.copy()

    def set_block(self, block_name: str, content: str):
        """Sets or updates a specific prompt block."""
        self._prompt_blocks[block_name] = content

    def update_blocks(self, blocks: dict[str, str]):
        """Updates multiple prompt blocks at once."""
        self._prompt_blocks.update(blocks)

    def set_variable(self, var_name: str, value: Any):
        """Sets or updates a specific prompt variable."""
        self._prompt_variables[var_name] = value

    def update_variables(self, variables: dict[str, Any], merge: bool = True):
        """
        Updates multiple prompt variables at once.

        Args:
            variables: Dictionary of variables to update
            merge: If True, merge with existing variables. If False, replace existing variables.
        """
        if merge:
            self._prompt_variables.update(variables)
        else:
            self._prompt_variables = variables.copy()

    def set_initial_variable(self, var_name: str, value: Any):
        """
        Sets or updates a specific initial variable that persists across resets.

        This method should be used when you need to update the initial state
        that the manager returns to when reset() is called.

        Args:
            var_name: Name of the variable to set
            value: Value to set for the variable
        """
        self._initial_variables[var_name] = value
        self._prompt_variables[var_name] = value

    def clone(self) -> "AgentPromptManager":
        """Return an independent copy so parallel cloned agents never share prompt blocks or variables."""
        cloned = object.__new__(AgentPromptManager)
        cloned.model_name = self.model_name
        cloned.max_loops_prompt = self.max_loops_prompt
        cloned.agent_template = self.agent_template
        cloned._prompt_blocks = self._prompt_blocks.copy()
        cloned._initial_variables = self._initial_variables.copy()
        cloned._prompt_variables = self._prompt_variables.copy()
        return cloned

    def reset(self):
        """
        Resets prompt manager to its initial state.

        This should be called between runs to prevent variable accumulation.
        Prompt variables are reset to their initial state.
        The date is refreshed on each reset to ensure it's always current.
        """
        self._prompt_variables = self._initial_variables.copy()
        self._prompt_variables["date"] = utc_now().strftime("%d %B %Y")

    def generate_prompt(self, block_names: list[str] | None = None, **kwargs) -> str:
        """
        Generates the prompt using specified blocks and variables.

        Args:
            block_names: Optional list of block names to include. If None, includes all blocks.
            **kwargs: Additional variables to use for rendering

        Returns:
            The generated prompt string
        """
        temp_variables = self._prompt_variables.copy()
        temp_variables.update(kwargs)

        formatted_prompt_blocks = {}
        for block, content in self._prompt_blocks.items():
            if (block_names is None or block in block_names) and content:
                # Skip Jinja compilation for literal or fully raw-wrapped blocks to avoid thrashing the LRU cache.
                if "{{" not in content and "{%" not in content:
                    formatted_content = content
                elif (
                    content.startswith("{% raw %}")
                    and content.endswith("{% endraw %}")
                    and content.count("{% raw %}") == 1
                    and content.count("{% endraw %}") == 1
                ):
                    formatted_content = content[len("{% raw %}") : -len("{% endraw %}")]
                else:
                    formatted_content = compile_template(content).render(temp_variables)
                formatted_prompt_blocks[block] = formatted_content

        render_context = {**temp_variables, **formatted_prompt_blocks}
        prompt = compile_template(self.agent_template).render(render_context).strip()
        prompt = self._clean_prompt(prompt)
        return textwrap.dedent(prompt)

    def render_max_loops_prompt(self) -> str:
        """Render ``max_loops_prompt`` with the manager's current variables.

        The template may reference prompt variables such as ``response_format_schema``
        so the fallback LLM call sees any schema constraints the rest of the
        prompt carries.
        """
        return compile_template(self.max_loops_prompt).render(self._prompt_variables)

    def render_block(self, block_name: str, **kwargs) -> str:
        """
        Renders a specific prompt block with variables.

        This is useful for rendering individual blocks like 'plan', 'assign', 'final',
        or 'handle_input' in AgentManager workflows.

        Args:
            block_name: Name of the block to render
            **kwargs: Additional variables to merge with existing prompt variables

        Returns:
            Rendered block content as string
        """
        template_content = self._prompt_blocks.get(block_name)
        if not template_content:
            logger.warning(f"Block '{block_name}' not found in prompt blocks")
            return ""

        variables = self._prompt_variables.copy()
        variables.update(kwargs)

        # Pass dict directly to avoid crash on non-identifier keys
        return compile_template(template_content).render(variables)

    @staticmethod
    def _clean_prompt(prompt: str) -> str:
        """
        Cleans the generated prompt by removing excess blank lines.

        Args:
            prompt: The prompt to clean

        Returns:
            Cleaned prompt string
        """
        prompt = re.sub(r"\n{3,}", "\n\n", prompt)
        return prompt.strip()

    def setup_for_base_agent(self) -> None:
        """Setup prompts for base Agent class."""
        if not self.model_name:
            return

        self.agent_template = get_prompt_constant(self.model_name, "AGENT_PROMPT_TEMPLATE", AGENT_PROMPT_TEMPLATE)

        if self.agent_template != AGENT_PROMPT_TEMPLATE:
            logger.info(f"Applied model-specific AGENT_PROMPT_TEMPLATE for model '{self.model_name}'")

    def build_react_prompt(self, config: ReactPromptConfig) -> None:
        """Build the complete prompt for a ReAct-style agent from a single config.

        This is the single entry point for ReAct prompt assembly. It handles:
        model-specific template, instruction/tool blocks by inference mode,
        operational instructions from feature flags, environment block,
        user-provided role and instructions.
        """
        model = self.model_name

        agent_template = get_prompt_constant(model, "AGENT_PROMPT_TEMPLATE", AGENT_PROMPT_TEMPLATE)
        if agent_template:
            self.agent_template = agent_template

        instructions_default = get_prompt_constant(
            model, "REACT_BLOCK_INSTRUCTIONS_SINGLE", REACT_BLOCK_INSTRUCTIONS_SINGLE
        )
        react_block_tools = get_prompt_constant(model, "REACT_BLOCK_TOOLS", REACT_BLOCK_TOOLS)
        instructions_no_tools = get_prompt_constant(
            model, "REACT_BLOCK_INSTRUCTIONS_NO_TOOLS", REACT_BLOCK_INSTRUCTIONS_NO_TOOLS
        )
        if config.inference_mode == InferenceMode.FUNCTION_CALLING:
            output_format = get_prompt_constant(
                model,
                "REACT_BLOCK_OUTPUT_FORMAT_FUNCTION_CALLING",
                REACT_BLOCK_OUTPUT_FORMAT_FUNCTION_CALLING,
            )
        elif config.inference_mode == InferenceMode.STRUCTURED_OUTPUT:
            output_format = get_prompt_constant(
                model,
                "REACT_BLOCK_OUTPUT_FORMAT_STRUCTURED_OUTPUT",
                REACT_BLOCK_OUTPUT_FORMAT_STRUCTURED_OUTPUT,
            )
        else:
            output_format = get_prompt_constant(model, "REACT_BLOCK_OUTPUT_FORMAT", REACT_BLOCK_OUTPUT_FORMAT)

        prompt_blocks: dict[str, str] = {
            "tools": "" if not config.has_tools else react_block_tools,
            "instructions": instructions_no_tools if not config.has_tools else instructions_default,
            "output_format": output_format,
            "operational_instructions": "",
            "environment": "",
            "role": "",
        }

        match config.inference_mode:
            case InferenceMode.FUNCTION_CALLING:
                prompt_blocks["instructions"] = get_prompt_constant(
                    model, "REACT_BLOCK_INSTRUCTIONS_FUNCTION_CALLING", REACT_BLOCK_INSTRUCTIONS_FUNCTION_CALLING
                )
                if config.has_tools:
                    prompt_blocks["tools"] = get_prompt_constant(
                        model, "REACT_BLOCK_TOOLS_BRIEF", REACT_BLOCK_TOOLS_BRIEF
                    )
            case InferenceMode.STRUCTURED_OUTPUT:
                if config.has_tools:
                    prompt_blocks["instructions"] = get_prompt_constant(
                        model, "REACT_BLOCK_INSTRUCTIONS_STRUCTURED_OUTPUT", REACT_BLOCK_INSTRUCTIONS_STRUCTURED_OUTPUT
                    )
                else:
                    prompt_blocks["instructions"] = get_prompt_constant(
                        model,
                        "REACT_BLOCK_INSTRUCTIONS_STRUCTURED_OUTPUT_NO_TOOLS",
                        REACT_BLOCK_INSTRUCTIONS_STRUCTURED_OUTPUT_NO_TOOLS,
                    )
            case InferenceMode.XML:
                xml_no_tools = get_prompt_constant(
                    model, "REACT_BLOCK_XML_INSTRUCTIONS_NO_TOOLS", REACT_BLOCK_XML_INSTRUCTIONS_NO_TOOLS
                )
                xml_with_tools = get_prompt_constant(
                    model, "REACT_BLOCK_XML_INSTRUCTIONS_SINGLE", REACT_BLOCK_XML_INSTRUCTIONS_SINGLE
                )
                prompt_blocks["instructions"] = xml_no_tools if not config.has_tools else xml_with_tools

        # Recovering from a failed tool call needs tools, so an agent without any gets no such rules.
        autonomy = get_prompt_constant(model, "REACT_BLOCK_AUTONOMY", REACT_BLOCK_AUTONOMY)
        if config.has_tools and autonomy:
            prompt_blocks["instructions"] = f"{prompt_blocks['instructions'].rstrip()}\n\n{autonomy}"

        # Operational instructions from feature flags
        ops_parts: list[str] = []
        if config.parallel_tool_calls_enabled and config.has_tools:
            ops_parts.append(REACT_BLOCK_MULTI_TOOL_PLANNING)
        # Only an agent tool can return its answer as the final output, so without one the rules are noise.
        if config.delegation_allowed and config.has_sub_agent_tools:
            if config.inference_mode == InferenceMode.XML:
                ops_parts.append(DELEGATION_INSTRUCTIONS_XML)
            else:
                ops_parts.append(DELEGATION_INSTRUCTIONS)
        if config.context_compaction_enabled:
            ops_parts.append(CONTEXT_MANAGER_INSTRUCTIONS)
            if config.notes_file_path:
                ops_parts.append(PERSISTENT_NOTES_INSTRUCTIONS_TEMPLATE.format(notes_path=config.notes_file_path))
        if config.todo_management_enabled:
            ops_parts.append(TODO_TOOLS_INSTRUCTIONS)
        if config.memory_store_enabled:
            # The environment block renders before this one (see AGENT_PROMPT_TEMPLATE), and it
            # calls the sandbox the agent's long-term memory. Contradict it here, immediately
            # above the protocol, so the correction is the later of the two.
            if config.sandbox_base_path:
                ops_parts.append(SANDBOX_VS_MEMORY_STORE_TEMPLATE.format(tool=config.memory_store_tool_name))
            ops_parts.append(_build_memory_store_instructions(config))
        if config.artifacts_enabled:
            ops_parts.append(ARTIFACTS_INSTRUCTIONS_TEMPLATE.format(tool=config.artifacts_tool_name))
        if config.has_sub_agent_tools:
            ops_parts.append(SUB_AGENT_INSTRUCTIONS)

        if config.instructions:
            user_instructions = config.instructions
            # Rendered through Jinja, so caller text goes in raw tags to keep its braces literal, unless it has its own.
            if ("{% raw %}" not in user_instructions) and ("{% endraw %}" not in user_instructions):
                user_instructions = f"{{% raw %}}{user_instructions}{{% endraw %}}"
            ops_parts.append(user_instructions)

        if ops_parts:
            prompt_blocks["operational_instructions"] = "\n\n".join(ops_parts)

        if config.sandbox_base_path:
            prompt_blocks["environment"] = SANDBOX_INSTRUCTIONS_TEMPLATE.format(
                base_path=config.sandbox_base_path,
            )
            if config.artifacts_enabled:
                prompt_blocks["environment"] = prompt_blocks["environment"].replace(
                    SANDBOX_OUTPUT_FILES_RULE, SANDBOX_OUTPUT_FILES_RULE_WITH_ARTIFACTS
                )

        if config.role:
            if ("{% raw %}" in config.role) or ("{% endraw %}" in config.role):
                prompt_blocks["role"] = config.role
            else:
                prompt_blocks["role"] = f"{{% raw %}}{config.role}{{% endraw %}}"

        self._prompt_blocks.update(prompt_blocks)
        self.max_loops_prompt = get_prompt_constant(model, "REACT_MAX_LOOPS_PROMPT", REACT_MAX_LOOPS_PROMPT)
