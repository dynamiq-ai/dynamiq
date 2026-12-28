import hashlib
import html
import json
import posixpath
import re
import types
from concurrent.futures import as_completed
from typing import Any, Callable, Literal, Mapping, Union, get_args, get_origin

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationError, field_validator, model_validator
from pydantic_core import from_json

from dynamiq.callbacks import AgentStreamingParserCallback, StreamingQueueCallbackHandler
from dynamiq.checkpoints.types import RunPausedException
from dynamiq.executors.context import ContextAwareThreadPoolExecutor
from dynamiq.nodes.agents.base import Agent as BaseAgent
from dynamiq.nodes.agents.base import _model_output_rewritten, _run_extra_tools, _shared_sandbox_tools
from dynamiq.nodes.agents.components import parser, schema_generator
from dynamiq.nodes.agents.components.history_manager import HistoryManagerMixin
from dynamiq.nodes.agents.exceptions import (
    ActionParsingException,
    HookBlockedException,
    HookStopException,
    JSONParsingError,
    MaxLoopsExceededException,
    OutputFileNotFoundError,
    ParsingError,
    RecoverableAgentException,
    TagNotFoundError,
    ToolBlockedException,
)
from dynamiq.nodes.agents.hooks import HookPoint
from dynamiq.nodes.agents.prompts.manager import AgentPromptManager, ReactPromptConfig
from dynamiq.nodes.agents.utils import (
    SummarizationConfig,
    XMLParser,
    drop_answer_after_xml_action,
    extract_message_text,
    first_xml_output_block,
    xml_reply_has_action,
    xml_reply_has_answer,
)
from dynamiq.nodes.node import Node, NodeDependency
from dynamiq.nodes.schema_utils import strip_inaccessible_fields
from dynamiq.nodes.tools.agent_tool import SubAgentTool
from dynamiq.nodes.tools.context_manager import TOOL_OUTPUT_METADATA_KEY, ContextManagerTool
from dynamiq.nodes.tools.parallel_tool_calls import PARALLEL_TOOL_NAME, ParallelToolCallsInputSchema, ToolCallItem
from dynamiq.nodes.tools.todo_tools import TodoItem, TodoWriteTool
from dynamiq.nodes.types import ActionType, Behavior, InferenceMode
from dynamiq.prompts import Message, MessageRole, VisionMessage
from dynamiq.runnables import RunnableConfig, RunnableStatus
from dynamiq.types.cancellation import CanceledException, check_cancellation
from dynamiq.types.llm_tool import Tool
from dynamiq.types.streaming import (
    AgentReasoningEventMessageData,
    AgentToolData,
    AgentToolInputErrorEventMessageData,
    AgentToolResultEventMessageData,
    InputStreamingTimeoutError,
    StreamingMode,
)
from dynamiq.utils import generate_uuid, serialize_files_in_value
from dynamiq.utils.json_parser import parse_llm_json_output
from dynamiq.utils.logger import logger


class ToolCallArguments(BaseModel):
    """Flat function-calling arguments: `thought` sibling of the tool's real params.

    Tool params arrive via Pydantic's `extra="allow"` and are extracted via
    `to_action_input()`.
    """

    model_config = ConfigDict(extra="allow")

    thought: str = ""

    def to_action_input(self) -> dict | str:
        """Return the non-thought fields as the tool's real params.

        Legacy compatibility: if the model still emits the old nested shape
        (`action_input` as the sole sibling of `thought`), unwrap it so tools
        receive the real params instead of `{"action_input": ...}`. Callers
        json-decode a returned string.
        """
        fields = self.model_dump(exclude={"thought"})
        if set(fields) == {"action_input"}:
            return fields["action_input"]
        return fields

    @field_validator("thought", mode="before")
    @classmethod
    def _coerce_thought(cls, v: Any) -> str:
        return v or ""


class FinalAnswerArguments(BaseModel):
    thought: str = ""
    answer: str | dict | list
    output_files: str | list[str] = ""

    @field_validator("thought", mode="before")
    @classmethod
    def _coerce_thought(cls, v: Any) -> str:
        return v or ""

    @field_validator("output_files", mode="before")
    @classmethod
    def _coerce_output_files(cls, v: Any) -> str:
        return v or ""


CUT_OFF_REPLY_MESSAGE = (
    "Your previous response was cut off at the output token limit, so it was incomplete and was not used. "
    "Send less in one response: split long content across several tool calls (for example, write a file in "
    "parts and append the rest)."
)


class FunctionCall(BaseModel):
    name: str
    arguments: dict = Field(default_factory=dict)

    @field_validator("arguments", mode="before")
    @classmethod
    def parse_arguments(cls, v: Any) -> Any:
        if isinstance(v, str):
            if not v.strip():
                return {}
            try:
                return json.loads(v, strict=False)
            except json.JSONDecodeError:
                # Truncated mid-emission (LLM stopped mid-tool-call): parse the
                # partial document, dropping the incomplete trailing value.
                try:
                    return from_json(v, allow_partial=True)
                except ValueError as e:
                    raise ValueError(f"Tool call arguments are not valid JSON: {e}")
        return v or {}

    def parse_as_tool_call(self) -> ToolCallArguments:
        try:
            return ToolCallArguments.model_validate(self.arguments)
        except Exception:
            raise ActionParsingException(
                "Your tool call is missing required fields. "
                "Every tool call must include 'thought' (a few words on what the call does) "
                "and the tool's parameters as top-level fields.",
                recoverable=True,
            )

    def parse_as_final_answer(self) -> FinalAnswerArguments:
        try:
            return FinalAnswerArguments.model_validate(self.arguments)
        except Exception:
            raise ActionParsingException(
                "Your final answer call is missing required fields. "
                "The 'provide_final_answer' function must include 'thought' (a few words on what the answer "
                "covers) and 'answer' (your final response to the user).",
                recoverable=True,
            )


class ToolCall(BaseModel):
    id: str | None = None
    function: FunctionCall


class AgentState(BaseModel):
    """
    Encapsulates the dynamic state of an agent during execution.

    Tracks loop progress and todos for checkpointing and run cleanup.
    """

    current_loop: int = 0
    max_loops: int = 0
    todos: list[TodoItem] = Field(default_factory=list)

    def reset(self, max_loops: int = 0) -> None:
        """Reset state for a new execution."""
        self.current_loop = 0
        self.max_loops = max_loops
        self.todos = []

    def update_loop(self, current: int) -> None:
        """Update current loop number."""
        self.current_loop = current

    def update_todos(self, todos: list[dict | TodoItem]) -> None:
        """Update todo list from dicts or TodoItem objects."""
        self.todos = [t if isinstance(t, TodoItem) else TodoItem(**t) for t in todos]


UNKNOWN_TOOL_NAME = "unknown_tool"

TOOL_ERROR_PREFIX = "[tool_error]"

RUN_FAILING_TOOL_RESULT = "The tool failed with an error that ended the run."

# Calls these leave open: a canceled call and a timed-out wait for a person are ended by the run that resumes,
# and a hook that ends the run streams its own event.
CALL_LEFT_OPEN = (CanceledException, InputStreamingTimeoutError, HookBlockedException, RunPausedException)


def is_sub_agent_hook_stop(error: Exception) -> bool:
    """A sub-agent stopped by its own hook: that hook's event is on the sub-agent's run, not on this call.

    Its stop reaches this agent rebuilt without a hook name, which a block by this agent's own hooks always has.
    """
    return isinstance(error, HookStopException) and error.hook is None


def mark_tool_failure(content: str, success: Any) -> str:
    """Tag a failed tool result so the model can tell it apart from a success.

    Only ``success is False`` counts as a failure; ``None`` is left alone. Already-tagged
    content is returned unchanged so repeated passes cannot stack prefixes.
    """
    if success is False and not content.startswith(TOOL_ERROR_PREFIX):
        return f"{TOOL_ERROR_PREFIX} {content}"
    return content


def default_cache_control(llm: Node) -> BaseModel | None:
    """Prompt caching config for providers that cache nothing without a breakpoint.

    Returns None when the node has no ``cache_control`` field, the model does not support
    caching, or the caller already chose -- ``cache_control=False`` is how you opt out, and
    breakpoints of their own (``cache_control_injection_points``) are a choice too: ours on
    top could pass Anthropic's limit of 4 and fail every request.

    Keyed on the field's value, not ``model_fields_set``: deserialization marks every
    field as set, so that would read a YAML round trip as an opt-out.
    """
    field = type(llm).model_fields.get("cache_control")
    if field is None or llm.cache_control is not None:
        return None
    if (llm.model_extra or {}).get("cache_control_injection_points"):
        return None

    # `Bedrock` serves far more than Claude, and an unsupporting model rejects the request
    # outright rather than ignoring the breakpoint.
    if not llm.supports_prompt_caching():
        return None
    config_cls = next(
        (arg for arg in get_args(field.annotation) if isinstance(arg, type) and issubclass(arg, BaseModel)),
        None,
    )
    return config_cls() if config_cls else None


class ReactStep(BaseModel):
    """Outcome of one ReAct reasoning step, in one of three shapes:

    - ``kind="tool_call"``: run ``action`` with ``action_input``.
    - ``kind="final_answer"``: return ``final_answer`` from the loop.
    - ``kind="recovery"``: skip to the next loop iteration (parser asked for a retry).
    """

    kind: Literal["tool_call", "final_answer", "recovery"]
    thought: str | None = None
    action: str | None = None
    action_input: Any = None
    final_answer: Any = None


class Agent(HistoryManagerMixin, BaseAgent):
    """Unified Agent that uses a ReAct-style strategy for processing tasks by interacting with tools in a loop."""

    name: str = "agent"
    max_loops: int = Field(default=15, ge=2)
    max_total_tokens: int | None = Field(
        default=None, ge=1, description="Optional run-level token budget across all LLM calls."
    )
    max_cost_usd: float | None = Field(
        default=None, gt=0, description="Optional run-level USD cost budget across all LLM calls."
    )
    inference_mode: InferenceMode = Field(default=InferenceMode.DEFAULT)
    behaviour_on_max_loops: Behavior = Field(
        default=Behavior.RAISE,
        description="Define behavior when max loops are exceeded. Options are 'raise' or 'return'.",
    )
    direct_tool_output_enabled: bool = Field(
        default=False,
        description="Enable direct tool output capability. "
        "When True, the agent can return raw tool outputs directly without summarization.",
    )

    format_schema: list = Field(default_factory=list)
    summarization_config: SummarizationConfig = Field(default_factory=SummarizationConfig)
    state: AgentState = Field(default_factory=AgentState, exclude=True)
    response_format: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Optional JSON schema (dict) for structured final output. Also accepts a "
            "pydantic BaseModel subclass as input convenience — it is converted to its "
            "JSON schema dict immediately and stored as dict. When set, the agent's "
            "final answer is parsed from JSON into a dict. Default None keeps the "
            "existing string-return behaviour."
        ),
    )

    _tools: list[Tool] = PrivateAttr(default_factory=list)
    _response_format: dict[str, Any] | None = PrivateAttr(default=None)
    _requested_output_files: list[str] = PrivateAttr(default_factory=list)
    _streaming_tool_run_id: str | None = PrivateAttr(default=None)
    _streaming_tool_run_ids: list[str] = PrivateAttr(default_factory=list)
    # Raw text of the most recent LLM call; kept so loop-level recovery
    # handlers can echo it back to the model after a parsing failure.
    _last_llm_output: str = PrivateAttr(default="")
    _fixed_context_over_limit_warned: bool = PrivateAttr(default=False)
    _pending_fc_tool_call_ids: list[str] = PrivateAttr(default_factory=list)
    _recent_tool_fingerprints: list[tuple[str, str, bool, str]] = PrivateAttr(default_factory=list)
    _doom_loop_triggered: bool = PrivateAttr(default=False)
    _run_total_tokens: int = PrivateAttr(default=0)
    _run_total_cost_usd: float = PrivateAttr(default=0.0)

    @property
    def to_dict_exclude_tracing_params(self) -> dict[str, bool]:
        return super().to_dict_exclude_tracing_params | {"format_schema": True}

    @field_validator("response_format", mode="before")
    @classmethod
    def _normalize_response_format(cls, v):
        """Normalize any accepted input to a raw JSON schema dict.

        Routes all non-None inputs through ``unwrap_response_format`` so the
        stored value has a single shape regardless of how it was constructed:
        BaseModel class, litellm-wrapped dict, or raw schema dict all land as
        the raw schema dict.
        """
        if v is None:
            return v

        from dynamiq.nodes.agents.components import schema_generator

        return schema_generator.unwrap_response_format(v)

    def get_clone_attr_initializers(self) -> dict[str, Callable[[Node], Any]]:
        """
        Define attribute initializers for cloning.

        Ensures that cloned agents get a fresh AgentState, to avoid race conditions in parallel execution.

        Returns:
            Dictionary mapping attribute names to initializer functions
        """
        base = super().get_clone_attr_initializers()
        base.update(
            {
                "state": lambda _: AgentState(),
            }
        )
        return base

    def reset_run_state(self):
        """Resets the agent's run state including AgentState.

        When resuming from a checkpoint, AgentState is not wiped — it will be
        restored from the checkpoint data inside _run_agent().
        """
        super().reset_run_state()
        if not self.is_resumed:
            self.state.reset()
            self.clear_pending_tool_call()
            for tool in self.tools:
                if isinstance(tool, TodoWriteTool):
                    tool._list_created_this_run = False
        self._streaming_tool_run_id = None
        self._streaming_tool_run_ids = []
        self._pending_fc_tool_call_ids = []
        self._fixed_context_over_limit_warned = False
        self._todos_dirty = False
        self._recent_tool_fingerprints = []
        self._doom_loop_triggered = False
        self._run_total_tokens = 0
        self._run_total_cost_usd = 0.0

    def log_reasoning(self, thought: str, action: str, action_input: str, loop_num: int) -> None:
        """
        Logs reasoning step of agent.

        Action name stays at INFO.
        Thought and action_input may contain user data and are logged at DEBUG.

        Args:
            thought (str): Reasoning about next step.
            action (str): Chosen action.
            action_input (str): Input to the tool chosen by action.
            loop_num (int): Number of reasoning loop.
        """
        logger.info(
            "Agent %s - %s: Loop %s: Action: %s",
            self.name,
            self.id,
            loop_num,
            action,
        )
        logger.debug(
            "Agent %s - %s: Loop %s: Thought: %s | Action Input: %s",
            self.name,
            self.id,
            loop_num,
            thought,
            action_input,
        )

    def log_final_output(self, thought: str, final_output: str, loop_num: int) -> None:
        """
        Logs final output of the agent.

        Emits a payload-free INFO line; thought and final answer go to DEBUG.

        Args:
            final_output (str): Final output of agent.
            loop_num (int): Number of reasoning loop
        """
        logger.info(
            "Agent %s - %s: Loop %s: final answer produced",
            self.name,
            self.id,
            loop_num,
        )
        logger.debug(
            "Agent %s - %s: Loop %s: Thought: %s | Final answer: %s",
            self.name,
            self.id,
            loop_num,
            thought,
            final_output,
        )

    def _emit_tool_input_error(
        self, error: Exception, loop_num: int, config: "RunnableConfig | None" = None, **kwargs
    ) -> None:
        """Emit a streaming event to signal that a tool input parse failed.

        Consumers that received partial tool_input chunks can use the
        tool_run_id in the event to discard them.
        """
        self._stream_agent_event(
            AgentToolInputErrorEventMessageData(
                tool_run_id=self._streaming_tool_run_id or "",
                name=self.name,
                error=str(error),
                loop_num=loop_num,
            ),
            "tool_input_error",
            config,
            **kwargs,
        )
        self._streaming_tool_run_id = None

    @staticmethod
    def _annotation_accepts_none(annotation: Any) -> bool:
        """Return True if a Pydantic field annotation includes ``NoneType``."""
        if annotation is type(None):
            return True
        origin = get_origin(annotation)
        if origin in (Union, types.UnionType):
            return type(None) in get_args(annotation)
        return False

    @staticmethod
    def _annotation_is_dict_like(annotation: Any) -> bool:
        """Return True if the annotation is ``dict`` / ``dict[...]`` or a union including one."""
        if annotation is dict:
            return True
        origin = get_origin(annotation)
        if origin is dict:
            return True
        if origin in (Union, types.UnionType):
            return any(Agent._annotation_is_dict_like(arg) for arg in get_args(annotation))
        return False

    @staticmethod
    def _annotation_accepts_str(annotation: Any) -> bool:
        if annotation is str:
            return True
        if get_origin(annotation) in (Union, types.UnionType):
            return str in get_args(annotation)
        return False

    @staticmethod
    def _extract_basemodel(annotation: Any) -> type[BaseModel] | None:
        """Return the BaseModel subclass in an annotation (handles ``Model | None``), else None."""
        if isinstance(annotation, type) and issubclass(annotation, BaseModel):
            return annotation
        origin = get_origin(annotation)
        if origin in (Union, types.UnionType):
            for arg in get_args(annotation):
                if isinstance(arg, type) and issubclass(arg, BaseModel):
                    return arg
        return None

    def _normalize_fields(self, fields: Mapping[str, Any], data: Any) -> None:
        """Reconcile raw tool ``data`` against its Pydantic ``fields`` in one walk.

        Strict tool-calling encodes two things on the wire that the tool's schema
        can't accept directly; this single pass reverses both, recursing into
        nested ``BaseModel`` fields *and list elements* so they apply at any depth
        (e.g. ``list[SubModel]``). Call with ``tool.input_schema.model_fields`` and
        the raw ``action_input``.

        - **Free-form ``dict[str, Any]`` shipped as a JSON string.** Strict mode
          can't express an open object, so the provider converters send those
          fields as JSON-encoded strings. When the field is dict-typed and the
          model supplied a JSON string, parse it back into a dict. A nested model
          below a recursive one (a tree's children) is described as an open object
          too, so it comes back the same way and is parsed for its model.
        - **``None`` for a non-nullable field.** Strict mode keeps every property in
          ``required`` and uses ``null`` as the "leave it at the default" signal. A
          field with a non-nullable default (``encoding: str = "utf-8"``) can't take
          that ``None`` — drop the key so the Pydantic default applies. Fields that
          genuinely accept ``None`` (``encoding: str | None = None``) keep it.
        """
        if not isinstance(data, dict):
            return
        for name in list(data):
            field = fields.get(name)
            if field is None:
                continue
            value = data[name]
            if value is None:
                # Strict mode's "use the default" signal — drop unless the field
                # genuinely accepts None. (Only meaningful for dict keys; a None
                # list element is left in place by ``_normalize_value``.)
                if not self._annotation_accepts_none(field.annotation):
                    del data[name]
            else:
                data[name] = self._normalize_value(field.annotation, value)

    def _normalize_value(self, annotation: Any, value: Any) -> Any:
        """Normalize one value against its annotation; return the (possibly new) value.

        Dicts and lists are mutated in place; a parsed JSON string yields a new dict.
        Recurses through nested ``BaseModel`` fields and list/tuple/set elements so
        both wire-encoding reversals apply at any depth.
        """
        if isinstance(value, str):
            # Free-form dict shipped as a JSON string — parse it back. So is a nested model, unless the field also
            # takes a string, which may then be meant as text.
            nested_model = None if self._annotation_accepts_str(annotation) else self._extract_basemodel(annotation)
            if nested_model is not None or self._annotation_is_dict_like(annotation):
                stripped = value.strip()
                if stripped.startswith("{") and stripped.endswith("}"):
                    try:
                        parsed = json.loads(stripped)
                    except json.JSONDecodeError:
                        return value  # leave as string; Pydantic will surface the error
                    if nested_model is not None and isinstance(parsed, dict):
                        self._normalize_fields(nested_model.model_fields, parsed)
                    return parsed
            return value
        if isinstance(value, dict):
            nested_model = self._extract_basemodel(annotation)
            if nested_model is not None:
                self._normalize_fields(nested_model.model_fields, value)
            return value
        if isinstance(value, list):
            element_annotation = self._list_element_annotation(annotation)
            if element_annotation is not None:
                for i, item in enumerate(value):
                    value[i] = self._normalize_value(element_annotation, item)
            return value
        return value

    @staticmethod
    def _list_element_annotation(annotation: Any) -> Any | None:
        """Return the element type of a ``list``/``set``/``tuple`` annotation
        (handles ``list[X] | None`` / ``Optional[list[X]]``), else None.

        Heterogeneous ``tuple[X, Y]`` is skipped (returns None) — only homogeneous
        ``tuple[X, ...]`` yields an element type.
        """
        origin = get_origin(annotation)
        if origin in (Union, types.UnionType):
            for arg in get_args(annotation):
                elem = Agent._list_element_annotation(arg)
                if elem is not None:
                    return elem
            return None
        if origin in (list, set, frozenset):
            args = get_args(annotation)
            return args[0] if args else None
        if origin is tuple:
            args = get_args(annotation)
            if len(args) == 2 and args[1] is Ellipsis:  # tuple[X, ...]
                return args[0]
        return None

    def _should_delegate_final(
        self,
        tool: Node | None,
        action_input: Any,
    ) -> bool:
        """Only Agent tools with per-call delegate_final flag can delegate."""
        if not self.delegation_allowed:
            return False

        if not isinstance(tool, SubAgentTool):
            return False

        if isinstance(action_input, str):
            try:
                action_input = json.loads(action_input)
            except json.JSONDecodeError:
                return False

        if isinstance(action_input, Mapping):
            return bool(action_input.get("delegate_final"))

        return False

    @model_validator(mode="after")
    def _resolve_cache_control(self):
        """Turn on prompt caching for an LLM whose provider caches nothing without a breakpoint.

        Written onto the node once, at construction, so every caller sharing the instance
        inherits it -- including the summarizer. Each node in the fallback chain is asked
        separately: a fallback may be another provider, or an unsupporting model.
        """
        seen: set[int] = set()
        node = self.llm
        while node is not None and id(node) not in seen:
            seen.add(id(node))
            # Only assign a real config: `BaseLLM` allows extra fields and spreads them into
            # the request, so a `None` on a node without the field would be sent.
            if (control := default_cache_control(node)) is not None:
                node.cache_control = control
            node = getattr(getattr(node, "fallback", None), "llm", None)
        return self

    @model_validator(mode="after")
    def _ensure_context_manager_tool(self):
        """Automatically add ContextManagerTool when summarization is enabled."""
        try:
            if self.summarization_config.enabled:
                has_context_tool = any(isinstance(t, ContextManagerTool) for t in self.tools)
                if not has_context_tool:
                    context_tool = ContextManagerTool(
                        llm=self.llm,
                        name="context-manager",
                        token_budget_ratio=self.summarization_config.token_budget_ratio,
                    )
                    self.tools.append(context_tool)
                    self._excluded_tool_ids.add(context_tool.id)
        except Exception as e:
            logger.error(f"Failed to ensure ContextManagerTool: {e}")
        return self

    @model_validator(mode="after")
    def _ensure_todo_tools(self):
        """Automatically add TodoWriteTool when todo is enabled in file_store config."""
        try:
            if self.file_store.enabled and self.file_store.todo_enabled:
                has_todo_write = any(isinstance(t, TodoWriteTool) for t in self.tools)

                if not has_todo_write:
                    todo_tool = TodoWriteTool(
                        name="todo-write",
                        file_store=self.file_store.backend,
                    )
                    self.tools.append(todo_tool)
                    self._excluded_tool_ids.add(todo_tool.id)
                    logger.info("Agent: Added TodoWriteTool")
        except Exception as e:
            logger.error(f"Failed to ensure TodoWriteTool: {e}")
        return self

    @model_validator(mode="after")
    def validate_inference_mode(self):
        """Validate (and where safe, auto-correct) the inference mode for the chosen model.

        Runs after auto-tool validators so self.tools reflects the final set
        (including any ContextManagerTool / TodoWriteTool appended above).
        When ``response_format`` is set together with DEFAULT or XML
        inference modes, auto-switch to STRUCTURED_OUTPUT.
        """
        if self.response_format is not None and self.inference_mode in (
            InferenceMode.DEFAULT,
            InferenceMode.XML,
        ):
            self.inference_mode = InferenceMode.STRUCTURED_OUTPUT

        model = self.llm.model
        match self.inference_mode:
            case InferenceMode.FUNCTION_CALLING:
                if not self.llm.is_function_calling_supported:
                    raise ValueError(
                        f"Model {model} does not support function calling. "
                        f"Try inference_mode=InferenceMode.XML or InferenceMode.DEFAULT."
                    )

            case InferenceMode.STRUCTURED_OUTPUT:
                if self.tools and "bedrock/" in model:
                    fallback = InferenceMode.XML
                    logger.warning(
                        "Agent: STRUCTURED_OUTPUT + tools is not safe on Bedrock model '%s' "
                        "(LiteLLM emulates response_format via a forced json_tool_call that "
                        "providers reject when other tools are present). Auto-downgrading to %s.",
                        model,
                        fallback.value,
                    )
                    self.inference_mode = fallback
                    return self

                if not self.llm.is_response_schema_supported:
                    logger.warning(
                        "Agent: model '%s' may not fully support json_schema "
                        "structured output. Proceeding anyway; if it fails at runtime, switch "
                        "to inference_mode=InferenceMode.FUNCTION_CALLING or InferenceMode.XML.",
                        model,
                    )

        return self

    def _append_recovery_instruction(
        self,
        *,
        error_label: str,
        error_detail: str,
        extra_guidance: str | None = None,
    ) -> None:
        """Append a correction instruction to prompt for recoverable agent errors.

        In FUNCTION_CALLING mode with pending tool_call ids the correction is
        delivered as ``tool`` replies, phrased in an error-result voice — what the
        failed call "returned" — which suits the tool role better than a directive.
        Otherwise it is appended as a ``user``-role correction instruction.
        """

        guidance_suffix = f" {extra_guidance.strip()}" if extra_guidance else ""

        pending_ids = self._current_tool_call_ids()
        if self.inference_mode == InferenceMode.FUNCTION_CALLING and pending_ids:
            tool_error_message = (
                "Tool call failed: the previous call could not be processed "
                f"('{error_label}: {error_detail}'). Retry with a valid function call whose "
                "arguments are well-formed JSON." + guidance_suffix
            )
            for tc_id in pending_ids:
                self._prompt.messages.append(
                    Message(role=MessageRole.TOOL, content=tool_error_message, tool_call_id=tc_id, static=True)
                )
            self._pending_fc_tool_call_ids = []
            return

        correction_message = (
            "Correction Instruction: The previous response could not be parsed due to the "
            f"following error: '{error_label}: {error_detail}'. Please regenerate the response "
            "strictly following the required format, ensuring all tags or labeled sections are "
            "present and correctly structured, and that any JSON content is valid." + guidance_suffix
        )
        self._prompt.messages.append(
            Message(role=MessageRole.USER, content=correction_message, static=True)
        )

    def _stream_agent_event(
        self,
        content: AgentReasoningEventMessageData | AgentToolResultEventMessageData | AgentToolInputErrorEventMessageData,
        step: str,
        config: RunnableConfig,
        **kwargs,
    ) -> None:
        """Stream agent event if streaming is enabled.

        Args:
            content: The event data (reasoning or tool result).
            step: Event type ("reasoning" or "tool").
            config: Configuration for the runnable.
            **kwargs: Additional keyword arguments.
        """
        if not (self.streaming.enabled and self.streaming.mode == StreamingMode.ALL):
            return

        source = content.tool.name if step == "reasoning" else content.name
        try:
            stream_content = content.to_dict() if hasattr(content, "to_dict") else content.model_dump()
        except Exception as e:
            logger.error(f"Failed to serialize stream agent event via to_dict, applying fallback: {e}")
            stream_content = serialize_files_in_value(content.model_dump())
        self.stream_content(
            content=stream_content,
            source=source,
            step=step,
            config=config,
            **kwargs,
        )

    def _stream_batch_reasoning_event(
        self,
        prepared_tools: list[dict[str, Any]],
        thought: str | None,
        loop_num: int,
        config: RunnableConfig,
        **kwargs,
    ) -> str:
        """Stream a single batch reasoning event for parallel tool calls.

        Builds per-tool reasoning objects (assigning a ``tool_run_id`` to each
        prepared tool payload) and emits one ``run_parallel`` reasoning event
        whose ``action_input`` is the list of per-tool reasoning dicts.

        Args:
            prepared_tools: Mutable list of tool payloads; each dict gets a
                ``tool_run_id`` key added in-place.
            thought: The agent's reasoning text.
            loop_num: Current loop iteration number.
            config: Configuration for the runnable.
            **kwargs: Additional keyword arguments forwarded to streaming.

        Returns:
            str: The batch tool_run_id used for the run_parallel event.
        """
        per_tool_reasoning = []
        for i, tp in enumerate(prepared_tools):
            tid = self._streaming_tool_run_ids[i] if i < len(self._streaming_tool_run_ids) else generate_uuid()
            tp["tool_run_id"] = tid
            resolved = self.tool_by_names.get(self.sanitize_tool_name(tp["name"]))
            tool_data = AgentToolData(
                name=resolved.name if resolved else tp["name"],
                type=resolved.type if resolved else "unknown",
                action_type=resolved.action_type.value if resolved and resolved.action_type else None,
                id=resolved.id if resolved else None,
            )
            per_tool_reasoning.append(
                AgentReasoningEventMessageData(
                    tool_run_id=tid,
                    thought=tp.get("thought", ""),
                    action=tp["name"],
                    tool=tool_data,
                    action_input=tp["input"],
                    loop_num=loop_num,
                ).model_dump()
            )

        self._pending_tool_run_ids = [tp["tool_run_id"] for tp in prepared_tools]
        batch_tool_run_id = (
            generate_uuid() if self._streaming_tool_run_ids else self._streaming_tool_run_id or generate_uuid()
        )
        self._streaming_tool_run_id = None
        self._streaming_tool_run_ids = []
        batch_tool_data = AgentToolData(
            name=PARALLEL_TOOL_NAME,
            type="tool",
            action_type=ActionType.PARALLEL_EXECUTION.value,
        )
        self._stream_agent_event(
            AgentReasoningEventMessageData(
                tool_run_id=batch_tool_run_id,
                thought=thought or "",
                action=PARALLEL_TOOL_NAME,
                tool=batch_tool_data,
                action_input=per_tool_reasoning,
                loop_num=loop_num,
            ),
            "reasoning",
            config,
            **kwargs,
        )
        return batch_tool_run_id

    def _stream_batch_tool_result_event(
        self,
        batch_tool_run_id: str,
        prepared_tools: list[dict[str, Any]],
        all_results: list[dict[str, Any]],
        loop_num: int,
        config: RunnableConfig,
        **kwargs,
    ) -> None:
        """Stream a completion event after all parallel tools have finished.

        Emits a single ``run_parallel`` tool-result event summarizing which
        tools were executed and their status, without including the actual results.

        Args:
            batch_tool_run_id: The tool_run_id from the batch reasoning event.
            prepared_tools: The tool payloads (with ``tool_run_id`` assigned).
            all_results: Collected results from all tool executions.
            loop_num: Current loop iteration number.
            config: Configuration for the runnable.
            **kwargs: Additional keyword arguments forwarded to streaming.
        """
        results_by_run_id = {r.get("tool_run_id"): r for r in all_results if r.get("tool_run_id")}
        per_tool_summary = []
        for tp in prepared_tools:
            tool_name = tp["name"]
            result_entry = results_by_run_id.get(tp.get("tool_run_id"), {})
            resolved = self.tool_by_names.get(self.sanitize_tool_name(tool_name))
            tool_data = AgentToolData(
                name=resolved.name if resolved else tool_name,
                type=resolved.type if resolved else "unknown",
                action_type=resolved.action_type.value if resolved and resolved.action_type else None,
                id=resolved.id if resolved else None,
            )
            per_tool_summary.append(
                AgentToolResultEventMessageData(
                    tool_run_id=tp.get("tool_run_id", ""),
                    name=tool_name,
                    tool=tool_data,
                    input=tp["input"],
                    result=None,
                    loop_num=loop_num,
                    status=(
                        RunnableStatus.SKIP
                        if tp.get("tool_run_id") in self._blocked_tool_run_ids
                        # A call with no result never started: an earlier one failed the run.
                        or not (result_entry or tp.get("refused"))
                        else RunnableStatus.SUCCESS if result_entry.get("success") else RunnableStatus.FAILURE
                    ),
                ).model_dump()
            )

        batch_tool_data = AgentToolData(
            name=PARALLEL_TOOL_NAME,
            type="tool",
            action_type=ActionType.PARALLEL_EXECUTION.value,
        )

        overall_status = (
            RunnableStatus.SUCCESS
            if all(s.get("status") in (RunnableStatus.SUCCESS, RunnableStatus.SKIP) for s in per_tool_summary)
            else RunnableStatus.FAILURE
        )

        self._stream_agent_event(
            AgentToolResultEventMessageData(
                tool_run_id=batch_tool_run_id,
                name=PARALLEL_TOOL_NAME,
                tool=batch_tool_data,
                input=[{"name": tp["name"], "input": tp["input"]} for tp in prepared_tools],
                result=per_tool_summary,
                loop_num=loop_num,
                status=overall_status,
            ),
            "tool",
            config,
            **kwargs,
        )

    def _append_assistant_message(self, llm_result: Any, llm_generated_output: str) -> None:
        """
        Appends the assistant's message to conversation history based on inference mode.

        Args:
            llm_result: The full LLM result object (needed for function calling mode).
            llm_generated_output: The generated text output from the LLM.
        """
        if self.inference_mode == InferenceMode.FUNCTION_CALLING:
            self._pending_fc_tool_call_ids = []
            if not llm_result.output.get("tool_calls"):
                # A reply without a function call stays in history: the correction that follows refers to
                # it, and the model can resend it through provide_final_answer instead of rewriting it.
                if llm_generated_output:
                    self._prompt.messages.append(
                        Message(role=MessageRole.ASSISTANT, content=llm_generated_output, static=True)
                    )
            else:
                try:
                    tool_calls = llm_result.output["tool_calls"]
                    payload: list[dict] = []
                    pending_ids: list[str] = []
                    fa_stub_ids: list[str] = []
                    for tc in tool_calls:
                        function_name = tc["function"]["name"].strip()
                        tc_id = tc.get("id") or generate_uuid()
                        # Written back so the parse pass below reuses this id.
                        tc["id"] = tc_id
                        raw_args = tc["function"]["arguments"]
                        arguments_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args)
                        entry = {
                            "id": tc_id,
                            "type": "function",
                            "function": {
                                "name": function_name,
                                "arguments": arguments_str,
                            },
                        }
                        if function_name == "provide_final_answer":
                            payload.append(entry)
                            fa_stub_ids.append(tc_id)
                        else:
                            payload.append(entry)
                            pending_ids.append(tc_id)
                    if payload:
                        called_names = ", ".join(p["function"]["name"] for p in payload)
                        self._prompt.messages.append(
                            Message(
                                role=MessageRole.ASSISTANT,
                                content=f"Calling: {called_names}",
                                tool_calls=payload,
                                # The model's reasoning before these calls, which the next call continues from.
                                reasoning_details=llm_result.output.get("reasoning_details"),
                                static=True,
                            )
                        )
                        # Declined when batched with tools: the answer predates their results.
                        final_answer_reply = (
                            "Not accepted: you requested tools in this same step, so this answer was "
                            "written before their results existed. Their results follow — answer "
                            "again using them."
                            if pending_ids
                            else "Acknowledged."
                        )
                        for fa_id in fa_stub_ids:
                            self._prompt.messages.append(
                                Message(
                                    role=MessageRole.TOOL,
                                    content=final_answer_reply,
                                    tool_call_id=fa_id,
                                    name="provide_final_answer",
                                    static=True,
                                )
                            )
                        self._pending_fc_tool_call_ids = pending_ids
                except Exception as e:
                    logger.warning(f"Failed to extract tool call from LLM result: {e}. Using raw output instead.")
                    self._prompt.messages.append(
                        Message(
                            role=MessageRole.ASSISTANT,
                            content=llm_generated_output or "Cannot extract tool call from LLM result.",
                            static=True,
                        )
                    )
        elif llm_generated_output:
            self._prompt.messages.append(Message(role=MessageRole.ASSISTANT, content=llm_generated_output, static=True))

    def _handle_default_mode(
        self, llm_generated_output: str, loop_num: int
    ) -> tuple[str | None, str | None, dict | list | None]:
        """Handle DEFAULT inference mode parsing."""
        if not llm_generated_output or not llm_generated_output.strip():
            self._append_recovery_instruction(
                error_label="EmptyResponse",
                error_detail="The model returned an empty reply while using the Thought/Action format.",
                extra_guidance=(
                    "Re-evaluate the latest observation and respond with 'Thought:' followed by either "
                    "an 'Action:' plus JSON 'Action Input:' or a final 'Answer:' section."
                ),
            )
            return None, None, None

        if parser.is_default_final_answer(llm_generated_output, self._is_tool_action):
            thought, final_answer, output_files_raw = parser.extract_default_final_answer(llm_generated_output)
            self._requested_output_files = self._parse_output_files_csv(output_files_raw)
            self.log_final_output(thought, final_answer, loop_num)
            return thought, "final_answer", final_answer

        thought, action, action_input = parser.parse_default_action(llm_generated_output)
        self.log_reasoning(thought, action, action_input, loop_num)
        return thought, action, action_input

    def _handle_function_calling_mode(
        self, llm_result: Any, loop_num: int
    ) -> tuple[str | None, str | None, dict | list | None] | tuple[str, str, str]:
        """Handle FUNCTION_CALLING inference mode parsing.

        When the LLM returns multiple tool_calls (native parallel tool calling),
        all calls are collected and routed through the existing parallel execution
        path using PARALLEL_TOOL_NAME, preserving identical streaming events.

        Returns:
            tuple: (thought, action, action_input) for normal actions
                   (thought, "final_answer", final_answer) for final answers
        """
        if self.verbose:
            logger.info(f"Agent {self.name} - {self.id}: using function calling inference mode")

        if not llm_result.output.get("tool_calls"):
            logger.warning(f"Agent {self.name} - {self.id}: the model replied without calling a function.")
            raise ActionParsingException(
                "You must always respond by calling a function. "
                "Call a tool function to continue, or call 'provide_final_answer' to finish.",
                recoverable=True,
            )

        try:
            tool_calls = [ToolCall.model_validate(tc) for tc in llm_result.output["tool_calls"]]
        except Exception as e:
            raise ActionParsingException(f"Error parsing tool calls: {e}", recoverable=True)

        if not tool_calls:
            raise ActionParsingException(
                "You must always respond by calling a function. "
                "Call a tool function to continue, or call 'provide_final_answer' to finish.",
                recoverable=True,
            )

        actual_tool_calls = [tc for tc in tool_calls if tc.function.name.strip() != "provide_final_answer"]

        # Searched by name, not position: llama-3.3-70b puts it last.
        final_answer_call = next((tc for tc in tool_calls if tc.function.name.strip() == "provide_final_answer"), None)

        if final_answer_call is not None and not actual_tool_calls:
            final_args = final_answer_call.function.parse_as_final_answer()
            thought = final_args.thought
            self._requested_output_files = self._parse_output_files_csv(final_args.output_files)
            self.log_final_output(thought, final_args.answer, loop_num)
            return thought, "final_answer", final_args.answer

        # parallel_tool_calls_enabled decides concurrency, not whether calls run at all.
        if len(actual_tool_calls) > 1:
            tool_items = []
            for tc in actual_tool_calls:
                tc_name = tc.function.name.strip()
                args = tc.function.parse_as_tool_call()
                tc_input = args.to_action_input()
                if isinstance(tc_input, str):
                    try:
                        tc_input = json.loads(tc_input, strict=False)
                    except json.JSONDecodeError as e:
                        raise ActionParsingException(f"Error parsing action_input string. {e}", recoverable=True)
                if not isinstance(tc_input, dict):
                    tc_input = {"input": tc_input}
                tc_tool = self.tool_by_names.get(self.sanitize_tool_name(tc_name))
                if tc_tool is not None:
                    self._normalize_fields(tc_tool.resolved_input_schema.model_fields, tc_input)
                tool_items.append(
                    ToolCallItem(
                        name=tc_name,
                        input=tc_input,
                        thought=args.thought,
                        tool_call_id=tc.id,
                    )
                )
            thought = "\n".join(item.thought for item in tool_items if item.thought)
            validated = ParallelToolCallsInputSchema(tools=tool_items)
            action_input = validated.model_dump()
            self.log_reasoning(thought, PARALLEL_TOOL_NAME, action_input["tools"], loop_num)
            return thought, PARALLEL_TOOL_NAME, action_input

        single_call = actual_tool_calls[0]
        action = single_call.function.name.strip()
        args = single_call.function.parse_as_tool_call()
        thought = args.thought
        action_input = args.to_action_input()
        if isinstance(action_input, str):
            try:
                action_input = json.loads(action_input, strict=False)
            except json.JSONDecodeError as e:
                raise ActionParsingException(f"Error parsing action_input string. {e}", recoverable=True)
        if not isinstance(action_input, dict):
            action_input = {"input": action_input}

        tool = self.tool_by_names.get(self.sanitize_tool_name(action))
        if tool is not None:
            self._normalize_fields(tool.resolved_input_schema.model_fields, action_input)

        self.log_reasoning(thought, action, action_input, loop_num)
        return thought, action, action_input

    def _handle_structured_output_mode(
        self, llm_generated_output: str | dict, loop_num: int
    ) -> tuple[str | None, str | None, dict | list | None] | tuple[str, str, str]:
        """Handle STRUCTURED_OUTPUT inference mode parsing.

        Returns:
            tuple: (thought, action, action_input) for normal actions
                   (thought, "final_answer", final_answer) for final answers
        """
        if self.verbose:
            logger.info(f"Agent {self.name} - {self.id}: using structured output inference mode")

        try:
            if isinstance(llm_generated_output, str):
                try:
                    llm_generated_output_json = json.loads(llm_generated_output, strict=False)
                except json.JSONDecodeError:
                    # Handle known LLM bug where multiple JSON objects are returned.
                    # Use raw_decode to parse only the first valid JSON object.
                    decoder = json.JSONDecoder(strict=False)
                    llm_generated_output_json, _ = decoder.raw_decode(llm_generated_output.strip())
            else:
                llm_generated_output_json = llm_generated_output
        except (json.JSONDecodeError, ValueError) as e:
            raise ActionParsingException(f"Error parsing action. {e}", recoverable=True)

        # `null`, a list or a string parse cleanly, then raise TypeError below.
        if not isinstance(llm_generated_output_json, dict):
            raise ActionParsingException("Expected a JSON object containing 'thought' and 'action'.", recoverable=True)

        # Checked up front: reading a missing key below raises an unrecoverable KeyError.
        missing = [key for key in ("thought", "action", "action_input") if key not in llm_generated_output_json]
        if missing:
            raise ActionParsingException(f"Missing required field(s): {', '.join(missing)}.", recoverable=True)

        thought = llm_generated_output_json["thought"]
        action = llm_generated_output_json["action"]
        action_input = llm_generated_output_json["action_input"]

        if action == "finish":
            self._requested_output_files = self._parse_output_files_csv(
                llm_generated_output_json.get("output_files") or ""
            )
            self.log_final_output(thought, action_input, loop_num)
            return thought, "final_answer", action_input

        try:
            if isinstance(action_input, str):
                action_input = action_input.replace("\\'", "'")
                action_input = json.loads(action_input, strict=False)
        except json.JSONDecodeError as e:
            # Names the fix: the bare decoder error alone gets the same plain-text input sent back.
            raise ActionParsingException(
                f"Error parsing action_input string. {e}. For a tool action, 'action_input' must be a JSON "
                "object encoded as a string that maps the tool's argument names to values, for example "
                '"{\\"query\\": \\"latest sales\\"}" - never plain text or a bare value.',
                recoverable=True,
            )

        self.log_reasoning(thought, action, action_input, loop_num)
        return thought, action, action_input

    @staticmethod
    def _first_output_block(text: str) -> str:
        """Return only the first ``<output>...</output>`` block; see ``first_xml_output_block``.

        Thin wrapper kept so the parse path and the streaming callback share one boundary scan.
        """
        return first_xml_output_block(text)

    def _handle_xml_mode(
        self, llm_generated_output: str, loop_num: int, config: RunnableConfig, **kwargs
    ) -> tuple[str | None, str | None, dict | list | None]:
        """Handle XML inference mode parsing."""
        if self.verbose:
            logger.info(f"Agent {self.name} - {self.id}: using XML inference mode")

        if not llm_generated_output or not llm_generated_output.strip():
            self._append_recovery_instruction(
                error_label="EmptyResponse",
                error_detail="The model returned an empty reply while XML format was required.",
                extra_guidance=(
                    "Respond with <thought>...</thought> and "
                    "either <action>/<action_input> or <answer> tags, "
                    "making sure to address the latest observation."
                ),
            )
            return None, None, None

        try:
            if xml_reply_has_action(llm_generated_output, self._is_tool_action) and not xml_reply_has_answer(
                llm_generated_output
            ):
                # The only <answer> in a reply that calls a tool is text inside its thought or its tool input.
                raise TagNotFoundError("The reply has no <answer> of its own.")
            parsed_data = XMLParser.parse(
                llm_generated_output,
                required_tags=["answer"],
                optional_tags=["thought", "output", "output_files"],
            )
            thought = parsed_data.get("thought", "")
            final_answer = parsed_data.get("answer")

            self._requested_output_files = self._parse_output_files_csv(parsed_data.get("output_files") or "")

            self.log_final_output(thought, final_answer, loop_num)
            return thought, "final_answer", final_answer

        except TagNotFoundError:
            logger.debug("XMLParser: Not a final answer structure, trying action structure.")
            try:
                parsed_data = XMLParser.parse(
                    llm_generated_output,
                    required_tags=["action"],
                    optional_tags=["thought", "action_input", "output"],
                    json_fields=["action_input"],
                )
                thought = parsed_data.get("thought", "")
                action = parsed_data.get("action")
                action_input = parsed_data.get("action_input", {})
                if action and not self.tool_by_names.get(self.sanitize_tool_name(action)):
                    action, action_input = self._unnest_xml_action(action, action_input)
                self.log_reasoning(thought, action, action_input, loop_num)
                return thought, action, action_input
            except JSONParsingError as e:
                logger.warning(f"XMLParser: Invalid JSON in action_input: {e}")
                raise ActionParsingException(
                    "The <action_input> value must be valid JSON. Put the whole JSON on one line; "
                    'use \\n for newlines inside strings and \\" for quotes. '
                    "Provide <thought> with <action> and <action_input> again.",
                    recoverable=True,
                )
            except ParsingError as e:
                logger.warning(f"XMLParser: Empty or invalid XML response for action parsing: {e}")
                raise ActionParsingException(
                    "The previous response was empty or invalid. "
                    "Provide <thought> with either <action>/<action_input> or <answer>.",
                    recoverable=True,
                )

        except ParsingError as e:
            logger.warning(f"XMLParser: Empty or invalid XML response: {e}")
            raise ActionParsingException(
                "The previous response was empty or invalid. " "Please provide the required XML tags.",
                recoverable=True,
            )

    def _is_tool_action(self, action: str) -> bool:
        """Whether the action a reply names is one of the agent's tools, as its parsing resolves it."""
        name = self._unnest_xml_action(action.strip(), None)[0]
        return bool(self.tool_by_names.get(self.sanitize_tool_name(name)))

    def _unnest_xml_action(self, action: str, action_input: Any) -> tuple[str, Any]:
        """Read the tool from an action some models (e.g. Amazon Nova) wrap in extra elements.

        ``<action><tool>input</tool></action>`` with no ``<action_input>`` takes the element's JSON, or its
        child elements as a dict, as the input; an action whose name is a known tool once its tags are
        removed, such as ``<action>tool``, keeps its own input. Anything else is returned unchanged.
        """
        text = html.unescape(action)
        bare = re.sub(r"</?[\w.-]+>", "", text).strip()
        if bare != text.strip() and self.tool_by_names.get(self.sanitize_tool_name(bare)):
            return bare, action_input
        nested = re.fullmatch(r"\s*<([\w.-]+)>(.*)</\1>\s*", text, re.DOTALL)
        if action_input or not nested or not self.tool_by_names.get(self.sanitize_tool_name(nested.group(1))):
            return action, action_input
        body = nested.group(2).strip()
        try:
            return nested.group(1), json.loads(body) if body else {}
        except json.JSONDecodeError:
            fields = re.findall(r"<([\w.-]+)>(.*?)</\1>", body, re.DOTALL)
            return (nested.group(1), {k: v.strip() for k, v in fields}) if fields else (action, action_input)

    def _setup_stop_sequences(self) -> None:
        """Configure LLM stop sequences based on the current inference mode."""
        stop_sequences = []
        if self.inference_mode == InferenceMode.DEFAULT:
            stop_sequences.extend(["Observation: ", "\nObservation:"])
        elif self.inference_mode == InferenceMode.XML:
            stop_sequences.extend(["\nObservation:", "Observation:", "</output>\n<", "</output><"])
        self.llm.stop = stop_sequences

    def _setup_prompt_and_stop_sequences(
        self,
        input_message: Message | VisionMessage,
        history_messages: list[Message] | None = None,
    ) -> None:
        """Setup the prompt with system message, history, and configure stop sequences.

        Args:
            input_message: The user's input message
            history_messages: Optional conversation history
        """
        # Reflect a run-time borrowed shared sandbox (tools/env attached after the init-time build).
        self._sync_react_prompt_for_shared_sandbox()
        tools = self._runtime_tools
        is_fc = self.inference_mode == InferenceMode.FUNCTION_CALLING
        offered_names = self._offered_tool_names(tools)
        system_message = Message(
            role=MessageRole.SYSTEM,
            content=self.generate_prompt(
                tools_name=",".join(offered_names),
                tool_description="" if is_fc else self.tool_description,
                input_formats=(
                    ""
                    if is_fc
                    else schema_generator.generate_input_formats(
                        tools, self.sanitize_tool_name, offered_names=offered_names
                    )
                ),
                tool_description_overflow=(
                    schema_generator.function_description_overflow(
                        tools, self.sanitize_tool_name, offered_names=offered_names
                    )
                    if is_fc
                    else ""
                ),
            ),
            static=True,
        )

        if history_messages:
            self._prompt.messages = [system_message, *history_messages, input_message]
        else:
            self._prompt.messages = [system_message, input_message]

        self._history_offset = 1
        self._pinned_input = input_message
        self._setup_stop_sequences()

    def _setup_streaming_callback(
        self, config: RunnableConfig, loop_num: int, **kwargs
    ) -> tuple[AgentStreamingParserCallback | None, RunnableConfig, bool]:
        """Setup streaming callback and modify LLM config if agent streaming is enabled.

        Args:
            config: The runnable configuration
            loop_num: Current loop iteration number
            **kwargs: Additional parameters

        Returns:
            tuple: (streaming_callback, modified_config, original_streaming_enabled)
        """
        streaming_callback = None
        original_streaming_enabled = self.llm.streaming.enabled

        if self.streaming.enabled:
            streaming_callback = AgentStreamingParserCallback(
                agent=self,
                config=config,
                loop_num=loop_num,
                suppress_answer=self._buffers_final_answer(),
                answer_filter=self._live_answer_filter(),
                **kwargs,
            )

            if not original_streaming_enabled:
                self.llm.streaming.enabled = True

            llm_config = config.model_copy(deep=False)
            llm_config.callbacks = [
                callback for callback in llm_config.callbacks if not isinstance(callback, StreamingQueueCallbackHandler)
            ]
            llm_config.callbacks.append(streaming_callback)
        else:
            llm_config = config

        return streaming_callback, llm_config, original_streaming_enabled

    def _execute_single_tool(
        self,
        action: str,
        action_input: Any,
        thought: str,
        loop_num: int,
        config: RunnableConfig,
        update_run_depends: bool = True,
        collect_dependency: bool = False,
        is_parallel: bool = False,
        tool_run_id: str | None = None,
        **kwargs,
    ) -> tuple[Any, list, bool, bool, dict | None]:
        """Execute a single tool.

        Args:
            update_run_depends: Whether to update self._run_depends. Set to False for parallel execution.
            collect_dependency: Whether to collect and return the dependency dict.
            is_parallel: Whether this tool is being executed in parallel with other tools.
                When True, the tool will be cloned for thread-safe execution.
            tool_run_id: Pre-generated tool run ID. When provided, reuses it instead of
                generating a new one, so tool result events match the batch reasoning event.

        Returns:
            tuple: (tool_result, tool_files, is_delegated, success, dependency)
        """
        tool = self.tool_by_names.get(self.sanitize_tool_name(action))

        if not tool:
            return self._unknown_tool_message(action), [], False, False, None

        if isinstance(action_input, dict):
            action_input, stripped_fields = strip_inaccessible_fields(tool.resolved_input_schema, action_input)
            if stripped_fields:
                logger.warning(
                    f"Agent {self.name} - {self.id}: stripped {stripped_fields} from '{tool.name}' input; "
                    "these fields are not accessible to the agent (is_accessible_to_agent=False)."
                )

        tool_run_id = tool_run_id or self._streaming_tool_run_id or generate_uuid()
        self._streaming_tool_run_id = None
        self._streaming_tool_run_ids = []
        tool_data = AgentToolData(
            name=tool.name,
            type=tool.type,
            action_type=tool.action_type.value if tool.action_type else None,
            id=tool.id,
        )

        self._stream_agent_event(
            AgentReasoningEventMessageData(
                tool_run_id=tool_run_id,
                thought=thought or "",
                action=action,
                tool=tool_data,
                action_input=action_input,
                loop_num=loop_num,
            ),
            "reasoning",
            config,
            **kwargs,
        )
        result_streamed = False
        try:
            check_cancellation(config)
            if isinstance(tool, ContextManagerTool):
                to_summarize, to_preserve = self._split_history()
                pending_ids = set(self._current_tool_call_ids())
                if not to_preserve and to_summarize and pending_ids:
                    # The assistant message carrying this call stays, with what follows it (such as the stub reply
                    # to a provide_final_answer in the same batch): the replies to its tool calls follow it, and a
                    # reply whose call was summarized away is dropped before the request is sent.
                    start = next(
                        (
                            index
                            for index in range(len(to_summarize) - 1, -1, -1)
                            if pending_ids & {call.get("id") for call in to_summarize[index].tool_calls or []}
                        ),
                        len(to_summarize) - 1,
                    )
                    to_summarize, to_preserve = to_summarize[:start], [m.model_copy() for m in to_summarize[start:]]
                if not to_summarize:
                    logger.info(f"Agent {self.name} - {self.id}: Nothing to summarize, skipping context compaction.")
                    skip_message = (
                        "Nothing was summarized because the conversation history is small enough to fit in context."
                    )
                    result_streamed = True
                    self._stream_agent_event(
                        AgentToolResultEventMessageData(
                            tool_run_id=tool_run_id,
                            name=tool.name,
                            tool=tool_data,
                            input=action_input,
                            result=skip_message,
                            files=[],
                            loop_num=loop_num,
                            output={},
                            status=RunnableStatus.SKIP,
                        ),
                        "tool",
                        config,
                        **kwargs,
                    )
                    return skip_message, [], False, True, None
                to_summarize = self._run_hooks(HookPoint.BEFORE_MODEL, to_summarize, config, **kwargs).value
                tool_input = {**(action_input if isinstance(action_input, dict) else {}), "messages": to_summarize}
            else:
                tool_input = action_input

            delegate_final = self._should_delegate_final(tool, action_input)

            # Every call runs, including one identical to an earlier call: tools are not assumed
            # idempotent, and a shell, file or query result can change between two identical calls.
            dependency: dict | None = None
            try:
                run_tool_result = self._run_tool(
                    tool,
                    tool_input,
                    config,
                    delegate_final=delegate_final,
                    update_run_depends=update_run_depends,
                    collect_dependency=collect_dependency,
                    is_parallel=is_parallel,
                    tool_run_id=tool_run_id,
                    **kwargs,
                )
            except InputStreamingTimeoutError:
                # An approval nobody answered in time pauses the run; it is not a summarizer failure.
                raise
            except (ValueError, RecoverableAgentException) as e:
                # A call the tool rejects for its input is for the model to correct, with the history intact.
                if not isinstance(tool, ContextManagerTool) or not self._accepts_input(tool, tool_input):
                    raise
                run_tool_result = self._summary_failure_fallback(e, len(to_summarize), collect_dependency)
            if collect_dependency:
                tool_result, tool_files, tool_output_meta, dependency = run_tool_result
            else:
                tool_result, tool_files, tool_output_meta = run_tool_result

            if delegate_final:
                self.log_final_output(thought, tool_result, loop_num)
                shown_result = tool_result
                if self.streaming.enabled:
                    live_filter = self._live_answer_filter()
                    if self._buffers_final_answer():
                        shown_result = ""
                    elif live_filter and isinstance(tool_result, str):
                        shown_result = live_filter.mask_all(tool_result)
                # Stream tool result (with files) before streaming final answer
                result_streamed = True
                self._stream_agent_event(
                    AgentToolResultEventMessageData(
                        tool_run_id=tool_run_id,
                        name=tool.name,
                        tool=tool_data,
                        input=action_input,
                        result=shown_result,
                        files=tool_files,
                        loop_num=loop_num,
                        output=tool_output_meta,
                    ),
                    "tool",
                    config,
                    **kwargs,
                )
                if self.streaming.enabled and not self._buffers_final_answer():
                    live_filter = self._live_answer_filter()
                    self.stream_content(
                        content=live_filter.mask_all(tool_result) if live_filter else tool_result,
                        source=tool.name,
                        step="answer",
                        config=config,
                        **kwargs,
                    )
                return tool_result, tool_files, True, True, dependency

            if isinstance(tool, TodoWriteTool):
                self._todos_dirty = True

            if isinstance(tool, ContextManagerTool):
                self._compact_history(
                    summary=tool_output_meta.get("summary", tool_result),
                    pinned_content=extract_message_text(self._pinned_input) if self._pinned_input else None,
                    preserved=to_preserve,
                )

            result_streamed = True
            self._stream_agent_event(
                AgentToolResultEventMessageData(
                    tool_run_id=tool_run_id,
                    name=tool.name,
                    tool=tool_data,
                    input=action_input,
                    result=tool_result,
                    files=tool_files,
                    loop_num=loop_num,
                    output=tool_output_meta,
                ),
                "tool",
                config,
                **kwargs,
            )

            return tool_result, tool_files, False, True, dependency

        except ToolBlockedException as e:
            self._blocked_tool_run_ids.add(tool_run_id)
            self._stream_agent_event(
                AgentToolResultEventMessageData(
                    tool_run_id=tool_run_id,
                    name=tool.name,
                    tool=tool_data,
                    input=action_input,
                    result=str(e),
                    files=[],
                    loop_num=loop_num,
                    output={"blocked": True, "blocked_by": e.hook},
                    status=RunnableStatus.SKIP,
                ),
                "tool",
                config,
                **kwargs,
            )
            return str(e), [], False, False, None

        except RecoverableAgentException as e:
            if not e.recoverable:
                raise
            # Stream error result with the same tool_run_id used for reasoning
            error_message = f"{type(e).__name__}: {e}"
            self._stream_agent_event(
                AgentToolResultEventMessageData(
                    tool_run_id=tool_run_id,
                    name=tool.name,
                    tool=tool_data,
                    input=action_input,
                    result=error_message,
                    files=[],
                    loop_num=loop_num,
                    output={},
                    status=RunnableStatus.FAILURE,
                ),
                "tool",
                config,
                **kwargs,
            )
            return error_message, [], False, False, None

        except Exception as error:
            if result_streamed or (isinstance(error, CALL_LEFT_OPEN) and not is_sub_agent_hook_stop(error)):
                raise
            # The call still gets its end event, without the error's text: no AFTER_TOOL hook has seen it, so it
            # could show what a hook would have masked.
            try:
                self._stream_agent_event(
                    AgentToolResultEventMessageData(
                        tool_run_id=tool_run_id,
                        name=tool.name,
                        tool=tool_data,
                        input=action_input,
                        result=RUN_FAILING_TOOL_RESULT,
                        files=[],
                        loop_num=loop_num,
                        output={},
                        status=RunnableStatus.FAILURE,
                    ),
                    "tool",
                    config,
                    **kwargs,
                )
            except Exception as stream_error:
                # The run fails with the tool's error, not with the stream's.
                logger.error(f"Failed to stream the end of tool call {tool_run_id}: {stream_error}")
            raise

    @staticmethod
    def _accepts_input(tool: Node, tool_input: Any) -> bool:
        try:
            tool.resolved_input_schema.model_validate(tool_input)
        except ValidationError:
            return False
        return True

    def _summary_failure_fallback(self, error: Exception, dropped: int, collect_dependency: bool) -> tuple:
        """What compaction does when no summary could be generated: drop the messages instead of ending the run.

        The summarizer can fail or keep returning nothing (a provider outage, a reasoning model or a safety
        filter answering with empty content). The messages it was given are removed with a note in their
        place; the original request and the preserved recent messages are kept as after any compaction.
        Returns the shape ``_run_tool`` returns.
        """
        logger.warning(
            f"Agent {self.name} - {self.id}: context compaction could not generate a summary, so the "
            f"{dropped} oldest messages are dropped instead. Error: {error}"
        )
        result = "The conversation history could not be summarized, so its oldest messages were removed."
        summary = f"[{dropped} earlier messages were removed to fit the context window; no summary could be generated.]"
        meta = {"summary": summary}
        return (result, [], meta, None) if collect_dependency else (result, [], meta)

    def _add_observation(self, tool_result: Any) -> None:
        """Add observation to prompt.

        Args:
            tool_result: The result from the tool execution.
        """
        observation = f"Observation: {tool_result}\n"
        self._prompt.messages.append(
            Message(role=MessageRole.USER, content=observation, static=True, metadata={TOOL_OUTPUT_METADATA_KEY: True})
        )

    def _unanswered_tool_call_ids(self) -> list[str]:
        """Recover tool_call ids from history that still have no ``role: tool`` reply.

        ``_pending_fc_tool_call_ids`` is in-memory scratch state, normally live for the
        few milliseconds between the LLM emitting a tool call and the tool returning. An
        interruption in that window (a HITL input timeout that checkpoints and resumes)
        loses it, and without the ids the result would be appended as an unattached
        ``role: user`` observation, leaving the assistant's tool_calls unanswered.

        The ids are still in the restored conversation, so read them back: walk from the
        newest message, collecting replies already given, until the most recent assistant
        message carrying tool_calls; whatever it requested and did not get back is
        outstanding. Returns them in the order the assistant emitted them, matching how
        ``_emit_tool_observations`` zips them against per-tool results.
        """
        answered: set[str] = set()
        for msg in reversed(self._prompt.messages):
            if msg.role == MessageRole.TOOL and msg.tool_call_id:
                answered.add(msg.tool_call_id)
            elif msg.role == MessageRole.ASSISTANT:
                if not msg.tool_calls:
                    return []
                return [tc_id for tc in msg.tool_calls if (tc_id := tc.get("id")) is not None and tc_id not in answered]
        return []

    def _current_tool_call_ids(self) -> list[str]:
        """Ids still awaiting a reply: the live stash, or read back from history.

        The stash is lost across a checkpoint/resume, so it cannot be the only source.
        """
        pending = getattr(self, "_pending_fc_tool_call_ids", None) or []
        if not pending and self.inference_mode == InferenceMode.FUNCTION_CALLING:
            pending = self._unanswered_tool_call_ids()
        return pending

    def _emit_tool_observations(
        self,
        tool_result: Any,
        ordered_results: list[dict[str, Any]] | None = None,
        success: Any = None,
    ) -> None:
        """Append tool observations to prompt history.

        In FUNCTION_CALLING mode every pending tool_call_id gets a reply, since a request
        carrying an unanswered one is rejected by the provider. Results are matched by id
        rather than position; an id with no result of its own is answered with
        ``tool_result``. Falls back to the legacy ``role: "user"``
        ``Observation: ...`` message in all other cases.

        Args:
            success: Status of ``tool_result``, for the ids answered with it. Per-call
                results carry their own; ``None`` means no status was reported.
        """
        pending_ids = self._current_tool_call_ids()
        if self.inference_mode == InferenceMode.FUNCTION_CALLING and pending_ids:
            by_id = {
                tc_id: result
                for result in (ordered_results or [])
                if (tc_id := result.get("tool_call_id")) is not None
            }
            for tc_id in pending_ids:
                result = by_id.get(tc_id)
                self._prompt.messages.append(
                    Message(
                        role=MessageRole.TOOL,
                        content=(
                            mark_tool_failure(str(result.get("result", "")), result.get("success"))
                            if result
                            else mark_tool_failure(str(tool_result), success)
                        ),
                        tool_call_id=tc_id,
                        name=result.get("tool_name") if result else None,
                        static=True,
                    )
                )
            self._pending_fc_tool_call_ids = []
            return
        self._add_observation(mark_tool_failure(str(tool_result), success) if success is False else tool_result)

    def _repair_parallel_input(self, action_input: Any) -> Any:
        """The batch in the shape ParallelToolCallsInputSchema takes, from the shapes models also write.

        A bare list of calls; "arguments" or "parameters" for "input"; a tool's arguments written next to "name";
        "input" as a JSON string, or as a plain string for a tool with one required parameter.
        """
        if isinstance(action_input, list):
            action_input = {"tools": action_input}
        if not isinstance(action_input, dict) or not isinstance(action_input.get("tools"), list):
            return action_input
        tools = []
        for item in action_input["tools"]:
            if not isinstance(item, dict):
                tools.append(item)
                continue
            item = dict(item)
            for alias in ("arguments", "parameters", "args"):
                if alias in item and "input" not in item:
                    item["input"] = item.pop(alias)
            tool_input = item.get("input", {})
            if isinstance(tool_input, str):
                try:
                    tool_input = json.loads(tool_input, strict=False)
                except json.JSONDecodeError:
                    tool = self.tool_by_names.get(self.sanitize_tool_name(str(item.get("name", ""))))
                    required = (
                        [n for n, f in tool.resolved_input_schema.model_fields.items() if f.is_required()]
                        if tool
                        else []
                    )
                    if len(required) == 1:
                        tool_input = {required[0]: tool_input}
            flattened = {k: item.pop(k) for k in list(item) if k not in ToolCallItem.model_fields}
            if isinstance(tool_input, dict):
                tool_input = {**flattened, **tool_input}
            item["input"] = tool_input
            tools.append(item)
        return {**action_input, "tools": tools}

    def _validate_parallel_tool_input(self, action_input: Any) -> list[dict[str, Any]] | None:
        """Validate and parse parallel tool input schema.

        If validation fails, logs error and adds observation for agent recovery.

        Args:
            action_input: Raw input from LLM for the parallel tool.

        Returns:
            list: Validated tools list, or None if validation failed
        """
        try:
            validated = ParallelToolCallsInputSchema.model_validate(self._repair_parallel_input(action_input))
            return validated.model_dump()["tools"]
        except Exception as e:
            error_message = f"Invalid parallel tool input: {e}"
            logger.warning(error_message)
            # Emitted, not added as a bare observation: every id in the batch needs a reply.
            self._emit_tool_observations(error_message, success=False)
            return None

    def _check_subagent_limits(self, tools_data: list[dict[str, Any]], action: str) -> str | None:
        """Check if any SubAgentTool in the batch would exceed its max_calls.

        Returns an error message if limit exceeded, None if all OK.
        """
        subagent_calls: dict[str, int] = {}
        is_parallel = self.sanitize_tool_name(action) == PARALLEL_TOOL_NAME

        for td in tools_data:
            name = td.get("name", action) if (is_parallel and isinstance(td, dict)) else action
            sanitized = self.sanitize_tool_name(name)
            tool = self.tool_by_names.get(sanitized)
            if tool and isinstance(tool, SubAgentTool) and tool.max_calls is not None:
                subagent_calls[sanitized] = subagent_calls.get(sanitized, 0) + 1

        exceeded = []
        for name, batch_count in subagent_calls.items():
            tool = self.tool_by_names[name]
            remaining = tool.max_calls - tool._call_count
            if batch_count > remaining:
                exceeded.append(
                    f"'{tool.name}' needs {batch_count} call(s) but only {remaining} remaining "
                    f"(limit: {tool.max_calls}, used: {tool._call_count})"
                )

        if exceeded:
            return (
                f"Sub-agent invocation limit exceeded. {'; '.join(exceeded)}. "
                f"No sub-agent calls in this batch were executed. "
                f"Use other tools or provide a final answer using information already gathered."
            )

        return None

    def _should_skip_parallel_mode(
        self, action: str | None, action_input: Any
    ) -> tuple[bool, str | None, Any, list[str]]:
        """Check if parallel mode should be skipped for ContextManagerTool.

        When ContextManagerTool is detected in a parallel tool list, we filter
        to only execute that tool to ensure safe context modification.

        Args:
            action: The action to execute
            action_input: The action input (list for parallel mode)

        Returns:
            tuple: (skip_parallel, action_name, action_input, skipped_tools)
                - skip_parallel: True if parallel mode should be skipped
                - action_name: The tool name to execute
                - action_input: The tool input to use
                - skipped_tools: List of tool names that were skipped
        """
        context_manager_names = {
            self.sanitize_tool_name(t.name) for t in self.tools if isinstance(t, ContextManagerTool)
        }

        if isinstance(action_input, list):
            for tool_data in action_input:
                if isinstance(tool_data, dict):
                    tool_name = self.sanitize_tool_name(tool_data.get("name", ""))
                    if tool_name in context_manager_names:
                        skipped_tools = [
                            td.get("name", "unknown")
                            for td in action_input
                            if isinstance(td, dict)
                            and self.sanitize_tool_name(td.get("name", "")) not in context_manager_names
                        ]
                        logger.info(
                            f"Agent {self.name} - {self.id}: ContextManagerTool detected in parallel call. "
                            f"Filtering to execute only ContextManagerTool. Skipped tools: {skipped_tools}"
                        )
                        return True, tool_data.get("name", ""), tool_data.get("input", {}), skipped_tools
        elif isinstance(action, str) and self.sanitize_tool_name(action) in context_manager_names:
            return True, action, action_input, []

        return False, action, action_input, []

    def _record_llm_usage(self, llm_result: Any, captured_usage: list[dict[str, Any]] | None = None) -> None:
        """Accumulate run-level token and USD cost usage for budget enforcement."""
        entries: list[dict[str, Any]] = list(captured_usage or ())
        if not entries and isinstance(getattr(llm_result, "output", None), dict):
            raw = llm_result.output.get("usage_data") or llm_result.output.get("usage")
            if isinstance(raw, dict):
                entries.append(raw)
            elif hasattr(raw, "model_dump"):
                entries.append(raw.model_dump())
        for entry in entries:
            tok = entry.get("total_tokens")
            if tok is None:
                tok = (entry.get("prompt_tokens") or 0) + (entry.get("completion_tokens") or 0)
            self._run_total_tokens += int(tok or 0)
            cost = (
                entry.get("total_tokens_cost_usd")
                if entry.get("total_tokens_cost_usd") is not None
                else entry.get("total_cost", entry.get("response_cost", entry.get("cost")))
            )
            if cost is not None:
                self._run_total_cost_usd += float(cost)

    def _check_run_budgets(self) -> str | None:
        """Return a reason string when a configured token or USD cost budget is exhausted."""
        if self.max_total_tokens is not None and self._run_total_tokens >= self.max_total_tokens:
            return (
                f"Agent {self.name} (ID: {self.id}) exceeded max_total_tokens budget "
                f"({self._run_total_tokens} >= {self.max_total_tokens})."
            )
        if self.max_cost_usd is not None and self._run_total_cost_usd >= self.max_cost_usd:
            return (
                f"Agent {self.name} (ID: {self.id}) exceeded max_cost_usd budget "
                f"(${self._run_total_cost_usd:.6f} >= ${self.max_cost_usd:.6f})."
            )
        return None

    def _record_tool_fingerprint(self, tool_name: str, args: Any, success: bool, result_text: Any) -> str | None:
        """Detect repeated identical failing tool calls (doom loops).

        Returns a recovery nudge on 2+ consecutive failures (or 3+ in the last 4 calls),
        and sets ``_doom_loop_triggered`` on 4 consecutive identical failures.
        """
        sanitized = self.sanitize_tool_name(tool_name or "")
        try:
            args_repr = json.dumps(args, sort_keys=True, default=str)
        except Exception:
            args_repr = repr(args)
        args_hash = hashlib.sha256(args_repr.encode("utf-8", errors="ignore")).hexdigest()[:16]
        err_prefix = "" if success else str(result_text or "")[:120]

        self._recent_tool_fingerprints.append((sanitized, args_hash, bool(success), err_prefix))
        if len(self._recent_tool_fingerprints) > 12:
            self._recent_tool_fingerprints = self._recent_tool_fingerprints[-12:]

        if success:
            return None

        # Count consecutive trailing identical failures.
        consecutive = 0
        for name, ah, ok, _ in reversed(self._recent_tool_fingerprints):
            if not ok and name == sanitized and ah == args_hash:
                consecutive += 1
            else:
                break

        recent_window = self._recent_tool_fingerprints[-4:]
        window_repeats = sum(1 for name, ah, ok, _ in recent_window if not ok and name == sanitized and ah == args_hash)

        if consecutive >= 4:
            self._doom_loop_triggered = True
            return (
                f"\n\n[Loop guard: '{sanitized}' failed {consecutive} times in a row with identical arguments. "
                "Stopping tool execution.]"
            )
        if consecutive >= 2 or window_repeats >= 3:
            return (
                f"\n\n[Loop guard: '{sanitized}' already failed {max(consecutive, window_repeats)} times with these "
                "exact arguments. Do NOT repeat the same call — change the arguments, try a different approach, "
                "or provide your final answer now.]"
            )
        return None

    def _finish_on_limit(
        self, reason: str, input_message: Message | VisionMessage, config: RunnableConfig | None = None, **kwargs
    ) -> str:
        """Honor ``behaviour_on_max_loops`` for max loops, budget exhaustion, or doom-loop stop."""
        if self.behaviour_on_max_loops == Behavior.RAISE:
            raise MaxLoopsExceededException(message=reason)
        max_loop_final_answer = self._handle_max_loops_exceeded(input_message, config, **kwargs)
        self._resolve_requested_output_files(strict=False)
        if self.streaming.enabled and not self._buffers_final_answer():
            live_filter = self._live_answer_filter()
            self.stream_content(
                content=(
                    live_filter.mask_all(max_loop_final_answer) if live_filter is not None else max_loop_final_answer
                ),
                source=self.name,
                step="answer",
                config=config,
                **kwargs,
            )
        if self.response_format is not None:
            try:
                max_loop_final_answer = self._coerce_to_response_format(max_loop_final_answer)
            except ParsingError as e:
                raise ParsingError(f"Max-loops fallback answer could not be coerced to response_format: {e}") from e
        return max_loop_final_answer

    def _execute_tools_and_update_prompt(
        self,
        action: str | None,
        action_input: Any,
        thought: str | None,
        loop_num: int,
        config: RunnableConfig,
        **kwargs,
    ) -> str | None:
        """Execute tools based on action and update prompt with observations.

        Args:
            action: The action/tool name to execute
            action_input: Input parameters for the tool
            thought: The agent's reasoning
            loop_num: Current loop iteration number
            config: Runnable configuration
            **kwargs: Additional parameters

        Returns:
            str | None: Final answer if delegation occurred, None to continue loop
        """
        check_cancellation(config)
        # `_runtime_tools`, not `self.tools`: per-run overlays (memory store, LTM) may be the only
        # tools an agent has, and `tool_by_names` resolves against the overlay too.
        if action and self._runtime_tools:
            tool_result = None
            skipped_tools: list[str] = []

            if self.sanitize_tool_name(action) == PARALLEL_TOOL_NAME:
                action_input = self._validate_parallel_tool_input(action_input)
                if action_input is None:
                    return None

            raw_batch = action_input if isinstance(action_input, list) else None
            skip_parallel, action, action_input, skipped_tools = self._should_skip_parallel_mode(action, action_input)

            tools_data = action_input if isinstance(action_input, list) else [action_input]

            subagent_error = self._check_subagent_limits(tools_data, action)
            if subagent_error:
                # Emitted, not added as a bare observation: every id in the batch needs a reply.
                self._emit_tool_observations(subagent_error, success=False)
                return None

            ordered_results: list[dict[str, Any]] = []
            # Stays None on the batch path, where each result carries its own status.
            tool_success: Any = None
            if self.sanitize_tool_name(action) == PARALLEL_TOOL_NAME and not skip_parallel:
                tool_result, _, ordered_results = self._execute_tools(
                    tools_data, thought, loop_num, config, **kwargs
                )
                # The answer is already streamed; continuing would produce a second one.
                delegated = next((r for r in ordered_results if r.get("is_delegated")), None)
                if delegated is not None:
                    return delegated.get("result")
            else:
                tool_result, tool_files, is_delegated, tool_success, _ = self._execute_single_tool(
                    action, action_input, thought, loop_num, config, **kwargs
                )
                if is_delegated:
                    return tool_result
                # Wrapped in the shape _execute_tools produces, so the result reaches its id.
                pending_ids = self._current_tool_call_ids()
                if len(pending_ids) == 1:
                    ordered_results = [
                        {
                            "order": 0,
                            "tool_call_id": pending_ids[0],
                            "tool_name": action,
                            "success": tool_success,
                            "result": tool_result,
                            "files": tool_files,
                        }
                    ]
                elif skip_parallel and raw_batch and len(pending_ids) == len(raw_batch):
                    cm_sanitized = self.sanitize_tool_name(action)
                    skipped_msg = (
                        "Tool was NOT executed because context-manager must run alone. "
                        "Call it again separately after context compression completes."
                    )
                    cm_assigned = False
                    for idx, (tc_id, td) in enumerate(zip(pending_ids, raw_batch)):
                        td_name = td.get("name", "unknown") if isinstance(td, dict) else "unknown"
                        if not cm_assigned and self.sanitize_tool_name(td_name) == cm_sanitized:
                            cm_assigned = True
                            ordered_results.append(
                                {
                                    "order": idx,
                                    "tool_call_id": tc_id,
                                    "tool_name": action,
                                    "success": tool_success,
                                    "result": tool_result,
                                    "files": tool_files,
                                }
                            )
                        else:
                            ordered_results.append(
                                {
                                    "order": idx,
                                    "tool_call_id": tc_id,
                                    "tool_name": td_name,
                                    "success": False,
                                    "result": skipped_msg,
                                    "files": [],
                                }
                            )

            if skipped_tools and not ordered_results:
                skipped_notice = (
                    f"\n\n[Note: The following tools were NOT executed because context-manager "
                    f"must run alone: {', '.join(skipped_tools)}. Please call them separately after "
                    f"context compression completes.]"
                )
                tool_result = f"{tool_result}{skipped_notice}" if tool_result else skipped_notice

            # Track tool-call fingerprints for doom-loop detection.
            if ordered_results:
                is_batch = self.sanitize_tool_name(action) == PARALLEL_TOOL_NAME and not skip_parallel
                for entry in ordered_results:
                    if is_batch:
                        t_name = entry.get("tool_name") or action
                        t_args = tools_data[entry["order"]].get("input", {})
                    elif entry.get("tool_name") == action:
                        t_name, t_args = action, action_input
                    else:
                        # Skipped calls never ran, so they cannot be repeated failures.
                        continue
                    nudge = self._record_tool_fingerprint(
                        t_name, t_args, bool(entry.get("success", True)), entry.get("result")
                    )
                    if nudge:
                        entry["result"] = f"{entry.get('result', '')}{nudge}"
            else:
                nudge = self._record_tool_fingerprint(
                    action, action_input, bool(tool_success if tool_success is not None else True), tool_result
                )
                if nudge:
                    tool_result = f"{tool_result or ''}{nudge}"

            self._emit_tool_observations(tool_result, ordered_results, success=tool_success)

        return None

    def _run_react_llm_step(self, config: RunnableConfig | None, loop_num: int, **kwargs) -> ReactStep:
        """Run one ReAct LLM call and resolve it to a ReactStep.

        Handles streaming-callback setup, the LLM invocation (restoring the
        streaming flag afterwards), appending the assistant message,
        inference-mode parsing, and final-answer resolution. The raw LLM text
        is stored on ``self._last_llm_output`` before parsing so loop-level
        recovery handlers can echo it back to the model even when parsing
        raises.

        Returns:
            ReactStep: a tool call to execute, a final answer to return, or a
                recovery retry.
        """
        streaming_callback, llm_config, original_streaming_enabled = self._setup_streaming_callback(
            config, loop_num, **kwargs
        )

        try:
            native_parallel = self.parallel_tool_calls_enabled and self.inference_mode == InferenceMode.FUNCTION_CALLING
            fc_tools, response_format = self._effective_inference_schemas()
            # In FUNCTION_CALLING mode with tools present, force a tool call so
            # the model cannot bail out with a text-only response. Honour any
            # explicit caller override (kwargs / self.llm.tool_choice).
            forced_tool_choice = None
            if (
                self.inference_mode == InferenceMode.FUNCTION_CALLING
                and fc_tools
                and "tool_choice" not in kwargs
                and getattr(self.llm, "tool_choice", None) is None
                and self.llm.supports_forced_tool_choice()
            ):
                forced_tool_choice = "required"
            original_stop = list(self.llm.stop) if getattr(self.llm, "stop", None) else []
            self._setup_stop_sequences()
            try:
                llm_result = self._run_llm(
                    messages=self._prompt.messages,
                    tools=fc_tools,
                    response_format=response_format,
                    config=llm_config,
                    parallel_tool_calls=True if native_parallel else None,
                    **({"tool_choice": forced_tool_choice} if forced_tool_choice else {}),
                    **kwargs,
                )
            finally:
                # Restore stop sequences so shared LLM instances (e.g. ContextManagerTool) never truncate early.
                self.llm.stop = original_stop
        finally:
            if not original_streaming_enabled:
                try:
                    self.llm.streaming.enabled = original_streaming_enabled
                except Exception:
                    logger.error("Failed to restore llm.streaming.enabled state")

        check_cancellation(config)

        if streaming_callback and streaming_callback.accumulated_content and not _model_output_rewritten.get():
            llm_generated_output = streaming_callback.accumulated_content
        else:
            llm_generated_output = llm_result.output.get("content", "")
        if self.inference_mode == InferenceMode.DEFAULT and llm_generated_output:
            llm_generated_output = parser.normalize_default_labels(llm_generated_output, self._is_tool_action)
            cut = parser.cut_default_reply_at_observation(llm_generated_output, self._is_tool_action)
            if cut != llm_generated_output:
                logger.warning(
                    f"Agent {self.name} - {self.id}: model wrote its own Observation after the action; "
                    "keeping only the action."
                )
                llm_generated_output = cut
        if self.inference_mode == InferenceMode.XML and llm_generated_output:
            # Drop fabricated trailing <output> blocks so history and parsing see only the real step.
            first_block = self._first_output_block(llm_generated_output)
            if first_block != llm_generated_output:
                logger.warning(
                    f"Agent {self.name} - {self.id}: model emitted more than one <output> block; "
                    "keeping only the first block and dropping the rest."
                )
                llm_generated_output = first_block
            without_answer = drop_answer_after_xml_action(llm_generated_output, self._is_tool_action)
            if without_answer != llm_generated_output:
                logger.warning(
                    f"Agent {self.name} - {self.id}: model wrote an <answer> after its <action>; running the action."
                )
                llm_generated_output = without_answer
        self._last_llm_output = llm_generated_output

        llm_reasoning = (
            llm_generated_output[:200] if llm_generated_output else str(llm_result.output.get("tool_calls", ""))[:200]
        )
        logger.debug(f"Agent {self.name} - {self.id}: Loop {loop_num}, reasoning:\n{llm_reasoning}...")

        # Append BEFORE parsing so the LLM can see its own output during error recovery.
        self._append_assistant_message(llm_result, llm_generated_output)

        cut_off = llm_result.output.get("finish_reason") == "length"
        try:
            match self.inference_mode:
                case InferenceMode.DEFAULT:
                    result = self._handle_default_mode(llm_generated_output, loop_num)
                case InferenceMode.FUNCTION_CALLING:
                    result = self._handle_function_calling_mode(llm_result, loop_num)
                case InferenceMode.STRUCTURED_OUTPUT:
                    result = self._handle_structured_output_mode(llm_generated_output, loop_num)
                case InferenceMode.XML:
                    result = self._handle_xml_mode(llm_generated_output, loop_num, config, **kwargs)
        except (ActionParsingException, ParsingError) as e:
            # A reply cut off inside its action fails to parse; saying why gets a shorter reply next time.
            if cut_off:
                raise ActionParsingException(CUT_OFF_REPLY_MESSAGE, recoverable=True) from e
            raise

        # A cut-off action runs only if it is complete. Function calling parses a cut-off call's partial arguments,
        # and XML reads an action without <action_input> as one that takes none; a DEFAULT or structured reply
        # that ran on past a complete action parses as that action.
        incomplete = self.inference_mode == InferenceMode.FUNCTION_CALLING or (
            self.inference_mode == InferenceMode.XML and "</action_input>" not in (llm_generated_output or "").lower()
        )
        if cut_off and incomplete and result[1] not in (None, "final_answer"):
            raise ActionParsingException(CUT_OFF_REPLY_MESSAGE, recoverable=True)

        if result[1] == "final_answer":
            self._resolve_requested_output_files(strict=True)
            final_answer = result[2]
            if (
                self.inference_mode == InferenceMode.DEFAULT
                and streaming_callback
                and not streaming_callback._answer_started
                and final_answer
                and not self._buffers_final_answer()
            ):
                # The stream reads labels as the model wrote them, so it carried no answer written under a label
                # that had to be normalized first, such as "### Answer" or "answer:".
                live_filter = self._live_answer_filter()
                self.stream_content(
                    content=live_filter.mask_all(final_answer) if live_filter else final_answer,
                    source=self.name,
                    step="answer",
                    config=config,
                    **kwargs,
                )
            if self.response_format is not None:
                final_answer = self._coerce_to_response_format(final_answer)
            return ReactStep(kind="final_answer", final_answer=final_answer)

        # A (None, None, None) result signals the inference mode wants a retry.
        if result[1] is None:
            return ReactStep(kind="recovery")

        thought, action, action_input = result
        return ReactStep(kind="tool_call", thought=thought, action=action, action_input=action_input)

    def _run_agent(
        self,
        input_message: Message | VisionMessage,
        history_messages: list[Message] | None = None,
        config: RunnableConfig | None = None,
        **kwargs,
    ) -> str:
        """
        Executes the ReAct strategy by iterating through thought, action, and observation cycles.
        Args:
            config (RunnableConfig | None): Configuration for the agent run.
            **kwargs: Additional parameters for running the agent.
        Returns:
            str: Final answer provided by the agent.
        Raises:
            RuntimeError: If the maximum number of loops is reached without finding a final answer.
            Exception: If an error occurs during execution.
        """
        self.state.max_loops = self.max_loops

        completed = self.get_start_iteration()
        self._adopt_restored_hook_state()
        start_loop = completed + 1 if completed > 0 else 1
        self._requested_output_files = []

        # Resume the restored prompt/state when either previous loops completed
        # or a tool call was checkpointed mid-loop (e.g. a HITL input timeout).
        resuming = (start_loop > 1 or self._pending_action is not None) and bool(self._prompt.messages)
        if resuming:
            logger.info(
                f"Agent {self.name} - {self.id}: resuming from loop {start_loop}, "
                f"skipping {completed} completed loops"
            )
            self._pinned_input = input_message
            self._sync_react_prompt_for_shared_sandbox()
            self._setup_stop_sequences()
        else:
            self._setup_prompt_and_stop_sequences(input_message, history_messages)
        self.state.max_loops = self.max_loops
        self._refresh_agent_state(start_loop)
        self.reset_resumed_flag()

        for loop_num in range(start_loop, self.max_loops + 1):
            check_cancellation(config)

            if loop_num > start_loop:
                if budget_reason := self._check_run_budgets():
                    return self._finish_on_limit(budget_reason, input_message, config, **kwargs)
                self._refresh_agent_state(loop_num)

            # On resume, replay the tool call captured before an interruption
            # (e.g. HITL input timeout) instead of regenerating it from the LLM.
            # Gated on `resuming` so a replay never runs against a freshly built
            # prompt — without the restored history there is no call to replay.
            replay_pending = resuming and loop_num == start_loop and self._pending_action is not None
            self._last_llm_output = ""

            try:
                if replay_pending:
                    step = ReactStep(
                        kind="tool_call",
                        thought=self._pending_thought,
                        action=self._pending_action,
                        action_input=self._pending_action_input,
                    )
                    logger.info(
                        f"Agent {self.name} - {self.id}: Loop {loop_num}, "
                        f"replaying checkpointed tool call '{step.action}' after resume"
                    )
                    self._streaming_tool_run_ids = list(self._pending_tool_run_ids)
                    self.log_reasoning(step.thought, step.action, step.action_input, loop_num)
                else:
                    step = self._run_react_llm_step(config, loop_num, **kwargs)

                if step.kind == "final_answer":
                    return step.final_answer
                if step.kind == "recovery":
                    continue

                thought, action, action_input = step.thought, step.action, step.action_input

                check_cancellation(config)

                # Capture the tool call so an interruption during execution
                # (e.g. HITL input timeout) can persist it to the checkpoint.
                replayed_id = self._pending_tool_run_id if replay_pending else None
                self._streaming_tool_run_id = self._streaming_tool_run_id or replayed_id or generate_uuid()
                self.set_pending_tool_call(action, action_input, thought, self._streaming_tool_run_id)

                final_answer = self._execute_tools_and_update_prompt(
                    action, action_input, thought, loop_num, config, **kwargs
                )
                check_cancellation(config)

                self.clear_pending_tool_call()
                self._completed_loops = loop_num

                if config and config.checkpoint and config.checkpoint.context:
                    config.checkpoint.context.save_mid_run(self.id)

                if final_answer is not None:
                    if self.response_format is not None:
                        final_answer = self._coerce_to_response_format(final_answer)
                    return final_answer

                if self._doom_loop_triggered:
                    return self._finish_on_limit(
                        f"Agent {self.name} (ID: {self.id}) stopped due to repeated identical tool failures "
                        "(doom loop).",
                        input_message,
                        config,
                        **kwargs,
                    )

            except OutputFileNotFoundError as e:
                self._requested_output_files = []
                self._append_recovery_instruction(
                    error_label=type(e).__name__,
                    error_detail=str(e),
                    extra_guidance=(
                        "The response format is correct, but some files could not be found. "
                        "Please create the missing files or correct the file paths, "
                        "then provide your final answer again."
                    ),
                )
                continue

            except ParsingError as e:
                extra_guidance = (
                    "Your final answer must be valid JSON that conforms exactly to the declared "
                    "response_format schema. Return only the JSON document — no prose, Markdown, "
                    "or code fences — and provide the final answer again."
                    if self.response_format is not None
                    else None
                )
                self._append_recovery_instruction(
                    error_label=type(e).__name__,
                    error_detail=str(e),
                    extra_guidance=extra_guidance,
                )
                continue

            except ActionParsingException as e:
                self._emit_tool_input_error(e, loop_num, config, **kwargs)

                extra_guidance = None
                if self.inference_mode == InferenceMode.XML:
                    extra_guidance = (
                        "Ensure the reply contains <thought> along "
                        "with either <action>/<action_input> or a final "
                        "<answer> tag."
                    )
                elif self.inference_mode == InferenceMode.DEFAULT:
                    extra_guidance = (
                        "Provide 'Thought:' and either 'Action:' "
                        "with a JSON 'Action Input:' or a final 'Answer:' section."
                    )
                elif self.inference_mode == InferenceMode.STRUCTURED_OUTPUT:
                    extra_guidance = (
                        "Return a single JSON object with 'thought', 'action', 'action_input' "
                        "(a JSON-encoded object string for tool calls), and 'output_files'."
                    )
                elif self.inference_mode == InferenceMode.FUNCTION_CALLING:
                    extra_guidance = (
                        "You MUST respond by calling a function — never plain text. "
                        "Call a tool with 'thought' and the tool's parameters as its arguments, "
                        "or call 'provide_final_answer' with 'thought' and 'answer' to finish. "
                        "If your last reply was the final answer, send it through 'provide_final_answer'."
                    )

                self._append_recovery_instruction(
                    error_label=type(e).__name__,
                    error_detail=str(e),
                    extra_guidance=extra_guidance,
                )
                continue

            # Inject automatic summarization if token limit exceeded (like Context Manager Tool)
            self._try_summarize_history(config=config, **kwargs)

        if self.behaviour_on_max_loops == Behavior.RAISE:
            error_message = (
                f"Agent {self.name} (ID: {self.id}) "
                f"has reached the maximum loop limit of {self.max_loops} "
                f"without finding a final answer. "
                f"Last response: {self._prompt.messages[-1].content}\n"
                f"Consider increasing the maximum number of loops or "
                f"reviewing the task complexity to ensure completion."
            )
            raise MaxLoopsExceededException(message=error_message)
        else:
            max_loop_final_answer = self._handle_max_loops_exceeded(input_message, config, **kwargs)
            self._resolve_requested_output_files(strict=False)
            if self.streaming.enabled and not self._buffers_final_answer():
                live_filter = self._live_answer_filter()
                self.stream_content(
                    content=(
                        live_filter.mask_all(max_loop_final_answer)
                        if live_filter and isinstance(max_loop_final_answer, str)
                        else max_loop_final_answer
                    ),
                    source=self.name,
                    step="answer",
                    config=config,
                    **kwargs,
                )
            if self.response_format is not None:
                try:
                    max_loop_final_answer = self._coerce_to_response_format(max_loop_final_answer)
                except ParsingError as e:
                    raise ParsingError(f"Max-loops fallback answer could not be coerced to response_format: {e}") from e
            return max_loop_final_answer

    def _try_summarize_history(
        self,
        config: RunnableConfig | None = None,
        **kwargs,
    ) -> None:
        """
        Check if summarization is needed and inject it automatically if token limit is exceeded.

        Works like an automatic Context Manager Tool invocation.

        Args:
            config: Configuration for the agent run
            **kwargs: Additional parameters for running the agent
        """
        if not self.summarization_config.enabled:
            return

        if self.is_token_limit_exceeded():
            if (
                self.summarization_config.micro_compaction_enabled
                and self._micro_compact_history()
                and not self.is_token_limit_exceeded()
            ):
                logger.info(
                    f"Agent {self.name} - {self.id}: Micro-compaction brought context under limit; "
                    "skipping LLM summarization."
                )
                return
            counts = self.count_context_tokens()
            fixed_tokens = self._fixed_context_tokens(counts)
            if self._exceeds_compaction_limit(fixed_tokens):
                if not self._fixed_context_over_limit_warned:
                    logger.warning(
                        f"Agent {self.name} - {self.id}: the system prompt and tool schemas alone exceed the "
                        "summarization limit, so only the history beyond max_preserved_tokens is summarized. "
                        "Raise max_token_context_length or context_usage_ratio, or give the agent fewer tools."
                    )
                    self._fixed_context_over_limit_warned = True
                to_summarize, _ = self._split_history(counts=counts, fixed_tokens=fixed_tokens)
                if not to_summarize:
                    return
            logger.info(
                f"Agent {self.name} - {self.id}: Token limit exceeded. Automatically invoking Context Manager Tool."
            )

            context_tool = next((t for t in self.tools if isinstance(t, ContextManagerTool)), None)

            if context_tool is None:
                logger.error(f"Agent {self.name} - {self.id}: Context Manager Tool not found.")
                return

            action = self.sanitize_tool_name(context_tool.name)

            self._execute_single_tool(
                action=action,
                action_input={},
                thought=None,
                loop_num=0,  # Use 0 for automatic invocation
                config=config,
                **kwargs,
            )

    @staticmethod
    def _parse_output_files_csv(raw: str | list | tuple | None) -> list[str]:
        """Parse a comma-separated string of file paths, or a list of them, into a list.

        Strips whitespace from each entry and drops empty entries.
        """
        if isinstance(raw, (list, tuple)):
            return [str(p).strip() for p in raw if str(p).strip()]
        if not raw or not raw.strip():
            return []
        return [p.strip() for p in raw.split(",") if p.strip()]

    @staticmethod
    def _output_file_candidates(path: str) -> list[str]:
        """Spellings of a requested output path to look up, the path as given first.

        The prompt asks for absolute paths while file store keys are relative, so ``/out/a.md`` and
        ``./out/a.md`` also try ``out/a.md``; a bare file name at the root is the last resort.
        """
        normalized = posixpath.normpath(path)
        candidates = [path, normalized, normalized.lstrip("/"), path.rsplit("/", 1)[-1]]
        return list(dict.fromkeys(c for c in candidates if c and c != "."))

    def _resolve_requested_output_files(self, *, strict: bool = True) -> None:
        """Resolve ``_requested_output_files`` against the file backend.

        Each requested path is checked as-is first, then by basename.
        When *strict* is ``True`` (inside the normal loop), missing files
        raise :class:`OutputFileNotFoundError` so the agent can retry.
        When *strict* is ``False`` (max-loops path), missing files are
        silently dropped because there are no retries left.
        """
        if not self._requested_output_files:
            return

        file_backend = self.sandbox_backend or self.file_store_backend
        if not file_backend:
            return

        resolved: list[str] = []
        file_not_found: list[str] = []
        for f in self._requested_output_files:
            found = next((c for c in self._output_file_candidates(f) if file_backend.exists(c)), None)
            if found is None:
                file_not_found.append(f)
            elif found not in resolved:
                resolved.append(found)

        if file_not_found and strict:
            raise OutputFileNotFoundError(f"File not found: {file_not_found}.", recoverable=True)

        if file_not_found and not strict:
            logger.warning(
                f"Agent {self.name} - {self.id}: " f"max-loops output_files not found (skipped): {file_not_found}"
            )

        self._requested_output_files = resolved

    def _handle_max_loops_exceeded(
        self, input_message: Message | VisionMessage, config: RunnableConfig | None = None, **kwargs
    ) -> str:
        """
        Handle the case where max loops are exceeded by crafting a thoughtful response.
        Uses XMLParser to extract the final answer from the LLM's last attempt.

        Args:
            input_message (Message | VisionMessage): Initial user message.
            config (RunnableConfig | None): Configuration for the agent run.
            **kwargs: Additional parameters for running the agent.

        Returns:
            str: Final answer provided by the agent.
        """
        # Use model-specific max loops prompt from prompt manager
        # Preserve the cached system prompt when the full history + wrap-up fits in context.
        max_loops_prompt = self.system_prompt_manager.render_max_loops_prompt()
        max_history_chars = max(int(self.llm.get_token_limit() * 3) - len(max_loops_prompt), 2000)
        original_streaming_enabled = self.llm.streaming.enabled
        if original_streaming_enabled:
            self.llm.streaming.enabled = False
        try:
            prompt_messages: list[Message | VisionMessage]
            if (
                self._prompt.messages
                and self._prompt.count_tokens(self.llm.model) + len(max_loops_prompt) // 3 < self.llm.get_token_limit()
            ):
                prompt_messages = [
                    *self._prompt.messages,
                    Message(content=max_loops_prompt, role=MessageRole.USER, static=True),
                ]
            else:
                system_message = Message(content=max_loops_prompt, role=MessageRole.SYSTEM, static=True)
                history_slice = self._prompt.messages[self._history_offset :]
                if history_slice and history_slice[0] == input_message:
                    history_slice = history_slice[1:]
                conversation_history = Message(
                    content=self.aggregate_history(history_slice, max_chars=max_history_chars),
                    role=MessageRole.USER,
                    static=True,
                )
                prompt_messages = [system_message, input_message, conversation_history]
            llm_final_attempt_result = self._run_llm(prompt_messages, config=config, **kwargs)
        finally:
            if original_streaming_enabled:
                self.llm.streaming.enabled = original_streaming_enabled
        llm_final_attempt = llm_final_attempt_result.output["content"]
        self._run_depends = [NodeDependency(node=self.llm).to_dict(for_tracing=True)]

        try:
            final_answer = XMLParser.extract_first_tag_lxml(llm_final_attempt, ["answer"])
            if final_answer is None:
                logger.warning("Max loops handler: lxml failed to extract <answer>, falling back to regex.")
                final_answer = XMLParser.extract_first_tag_regex(llm_final_attempt, ["answer"])

            if final_answer is None:
                logger.error(
                    "Max loops handler: Failed to extract <answer> tag even with fallbacks. Returning raw output."
                )
                final_answer = llm_final_attempt

            raw_output_files = XMLParser.extract_first_tag_lxml(llm_final_attempt, ["output_files"])
            if raw_output_files is None:
                raw_output_files = XMLParser.extract_first_tag_regex(llm_final_attempt, ["output_files"])
            self._requested_output_files = self._parse_output_files_csv(raw_output_files or "")

        except Exception as e:
            logger.error(f"Max loops handler: Error during final answer extraction: {e}. Returning raw output.")
            final_answer = llm_final_attempt
            self._requested_output_files = []

        if final_answer is None or not str(final_answer).strip():
            logger.warning(
                f"Agent {self.name} - {self.id}: max-loops fallback produced no answer "
                f"(LLM content: {llm_final_attempt!r}). Returning an empty answer."
            )
            return ""

        return str(final_answer)

    def _refresh_agent_state(self, loop_num: int, *, force_todos: bool = False) -> None:
        """
        Refresh the agent state with current values.

        Args:
            loop_num: Current loop iteration number.
            force_todos: Force reloading todos from backend (e.g. on checkpoint save).
        """
        self.state.update_loop(loop_num)

        if not (self._todos_dirty or force_todos):
            return

        todo_backend = None
        if self.sandbox_backend:
            todo_backend = self.sandbox_backend
        elif self.file_store.enabled and self.file_store.todo_enabled:
            todo_backend = self.file_store.backend

        if todo_backend:
            try:
                from dynamiq.nodes.tools.todo_tools import TODOS_FILE_PATH

                if todo_backend.exists(TODOS_FILE_PATH):
                    content = todo_backend.retrieve(TODOS_FILE_PATH)
                    data = json.loads(content.decode("utf-8"))
                    self.state.update_todos(data.get("todos", []))
            except Exception as e:
                logger.debug("Failed to load todo state (none or invalid): %s", e)
        self._todos_dirty = False

    def _build_inference_schemas(self, tools: list) -> tuple:
        """Build (function_calling_tools, response_format) for the given tool list.

        Returns the init-time defaults for modes that don't apply, so callers
        can substitute whichever value the current inference mode produces.
        """
        fc_tools = self._tools
        response_format = self._response_format
        if self.inference_mode == InferenceMode.FUNCTION_CALLING:
            fc_tools = schema_generator.generate_function_calling_schemas(
                tools,
                self.delegation_allowed,
                self.sanitize_tool_name,
                response_format=self.response_format,
                offered_names=self._offered_tool_names(tools),
            )
        elif self.inference_mode == InferenceMode.STRUCTURED_OUTPUT:
            response_format = schema_generator.generate_structured_output_schemas(
                tools, self.sanitize_tool_name, self.delegation_allowed, offered_names=self._offered_tool_names(tools)
            )
        return fc_tools, response_format

    def _effective_inference_schemas(self) -> tuple:
        """Inference schemas including any per-call tool overlay (LTM or borrowed shared sandbox)."""
        if not (_run_extra_tools.get() or _shared_sandbox_tools.get()):
            return self._tools, self._response_format
        tools = self._runtime_tools
        cache_key = (self._tool_cache_key(tools), id(self.response_format))
        cached = self._effective_schemas_cache
        if cached is not None and cached[0] == cache_key:
            return cached[1]
        built = self._build_inference_schemas(tools)
        self._effective_schemas_cache = (cache_key, built)
        return built

    def _init_prompt_blocks(self):
        """Initialize the prompt blocks required for the ReAct strategy."""
        offered = self._offered_tools(self.tools)
        if self.inference_mode == InferenceMode.FUNCTION_CALLING:
            self._tools = schema_generator.generate_function_calling_schemas(
                offered,
                self.delegation_allowed,
                self.sanitize_tool_name,
                response_format=self.response_format,
                offered_names=self._offered_tool_names(offered),
            )
        elif self.inference_mode == InferenceMode.STRUCTURED_OUTPUT:
            self._response_format = schema_generator.generate_structured_output_schemas(
                offered,
                self.sanitize_tool_name,
                self.delegation_allowed,
                offered_names=self._offered_tool_names(offered),
            )

        model_name = getattr(self.llm, "model", None)
        response_format_schema = (
            schema_generator.unwrap_response_format(self.response_format) if self.response_format is not None else None
        )
        self.system_prompt_manager = AgentPromptManager(
            model_name=model_name,
            tool_description=self.tool_description,
            response_format_schema=response_format_schema,
        )

        self.system_prompt_manager.build_react_prompt(self._react_prompt_config())

    def _react_prompt_config(self, tools: list | None = None) -> ReactPromptConfig:
        """Build the ReAct prompt config for the given tool list (defaults to ``self.tools``).

        Init passes ``self.tools`` — immune to any ancestor's per-run overlay that may be visible on
        the ContextVars while a factory subagent is being constructed inside the parent's execute().
        The run-time sandbox sync passes ``_runtime_tools`` so a borrower advertises the sandbox
        tools it only receives at run time.
        """
        tools = self._offered_tools(self.tools) if tools is None else tools
        ltm_enabled = self.long_term_memory is not None and self.long_term_memory.enabled
        return ReactPromptConfig(
            inference_mode=self.inference_mode,
            has_tools=bool(tools)
            or (self.skills.enabled and self.skills.source is not None)
            or any(server.discover_per_run for server in self._mcp_servers)
            or ltm_enabled
            or bool(self.memory_store_backend)
            or bool(self.artifacts_backend),
            parallel_tool_calls_enabled=self.parallel_tool_calls_enabled,
            delegation_allowed=self.delegation_allowed,
            context_compaction_enabled=self.summarization_config.enabled,
            notes_file_path=self.get_notes_file_path(),
            todo_management_enabled=(self.file_store.enabled and self.file_store.todo_enabled)
            or bool(self.sandbox_backend),
            memory_store_enabled=bool(self.memory_store_backend),
            memory_store_namespaces=(
                self.memory_store_backend.describe_namespaces() if self.memory_store_backend else {}
            ),
            memory_store_writable=bool(self.memory_store and self.memory_store.write_enabled),
            artifacts_enabled=bool(self.artifacts_backend),
            sandbox_base_path=self.sandbox_backend.base_path if self.sandbox_backend else None,
            has_sub_agent_tools=any(isinstance(t, SubAgentTool) for t in tools),
            role=self.role,
            instructions=self.instructions,
        )

    def _sync_react_prompt_for_shared_sandbox(self) -> None:
        """Rebuild the ReAct prompt so its tool instructions and sandbox environment reflect a
        borrowed shared sandbox, whose tools/view are attached at run time (after the init-time
        build). Symmetric: when a reused subagent later runs without borrowing, it restores the
        init-time structure and clears the borrowed environment block. No-op when the borrow state
        already matches the built prompt, so non-sharing runs are untouched.
        """
        borrowing = self._shared_sandbox_view is not None
        if borrowing == self._prompt_reflects_shared_sandbox:
            return
        self.system_prompt_manager.set_block("operational_instructions", "")
        self.system_prompt_manager.build_react_prompt(self._react_prompt_config(self._runtime_tools))
        # build_react_prompt only *sets* the environment block when a sandbox is present; it never
        # clears a stale one. Clear it explicitly when this run has no sandbox so a reused subagent
        # does not keep advertising a sandbox it released.
        if not self.sandbox_backend:
            self.system_prompt_manager.set_block("environment", "")
        self._prompt_reflects_shared_sandbox = borrowing

    def _coerce_to_response_format(self, final_answer: Any) -> Any:
        """Parse the raw final answer into a dict matching ``response_format``.

        ``response_format`` is always a JSON schema dict (BaseModel input is
        converted to dict at validation time). FUNCTION_CALLING mode may pass an
        already-parsed dict; other modes pass a JSON string that needs parsing.
        """
        if self.response_format is None:
            return final_answer

        if isinstance(final_answer, str):
            try:
                final_answer = parse_llm_json_output(final_answer)
            except ValueError as e:
                raise ParsingError(f"Final answer is not valid JSON for response_format: {e}") from e

        if isinstance(final_answer, (dict, list)):
            return final_answer

        raise ParsingError(
            f"Cannot coerce final answer of type {type(final_answer).__name__} to the requested response_format."
        )

    @staticmethod
    def _build_unique_file_key(files_map: dict[str, Any], base: str) -> str:
        key = base or "file"
        if key not in files_map:
            return key
        suffix = 1
        while f"{key}_{suffix}" in files_map:
            suffix += 1
        return f"{key}_{suffix}"

    def _merge_tool_files(self, aggregated: dict[str, Any], tool_name: str, files: Any) -> None:
        if not files:
            return

        sanitized_name = self.sanitize_tool_name(tool_name) or "tool"

        if isinstance(files, dict):
            for key, value in files.items():
                base_key = key or sanitized_name
                unique_key = self._build_unique_file_key(aggregated, base_key)
                aggregated[unique_key] = value
        elif isinstance(files, (list, tuple)):
            for idx, file_obj in enumerate(files):
                base_key = getattr(file_obj, "name", None) or f"{sanitized_name}_{idx}"
                unique_key = self._build_unique_file_key(aggregated, base_key)
                aggregated[unique_key] = file_obj
        else:
            unique_key = self._build_unique_file_key(aggregated, sanitized_name)
            aggregated[unique_key] = files

    def _is_tool_parallel_eligible(self, tool_name: str) -> bool:
        """Check whether a tool may run concurrently with the rest of its batch.

        Both ``parallel_tool_calls_enabled`` and the tool's own
        ``is_parallel_execution_allowed`` must allow it; otherwise it runs sequentially.
        """
        if not self.parallel_tool_calls_enabled:
            return False
        tool = self.tool_by_names.get(self.sanitize_tool_name(tool_name))
        return tool.is_parallel_execution_allowed if tool else False

    def _execute_tools(
        self,
        tools_data: list[dict[str, Any]],
        thought: str | None,
        loop_num: int,
        config: RunnableConfig,
        **kwargs,
    ) -> tuple[str, dict[str, Any], list[dict[str, Any]]]:
        """
        Execute one or more tools and gather their results.

        Tools are split into two groups based on their ``is_parallel_execution_allowed`` flag:
        parallel-eligible tools run concurrently first, then sequential-only
        tools run one-by-one.

        Args:
            tools_data (list): List of dictionaries containing name and input for each tool
            thought: The agent's reasoning
            loop_num: Current loop iteration number
            config (RunnableConfig): Configuration for the runnable
            **kwargs: Additional arguments for tool execution

        Returns:
            tuple: (combined_observation, aggregated_files, ordered_results)
                where ordered_results is a list of per-tool result dicts in
                input order. Each entry contains tool_name, success, result,
                and files keys.
        """
        all_results: list[dict[str, Any]] = []

        if not tools_data:
            return "", {}, []

        prepared_tools: list[dict[str, Any]] = []

        for idx, td in enumerate(tools_data):
            tool_name = td.get("name")
            tool_input = td.get("input")
            if tool_name is None or tool_input is None:
                error_message = "Invalid tool payload: missing 'name' or 'input'"
                logger.error(error_message)
                all_results.append(
                    {
                        "order": idx,
                        "tool_call_id": td.get("tool_call_id"),
                        "tool_name": tool_name or UNKNOWN_TOOL_NAME,
                        "success": False,
                        "result": error_message,
                        "files": [],
                    }
                )
                continue
            prepared_tools.append(
                {
                    "order": idx,
                    "tool_call_id": td.get("tool_call_id"),
                    "name": tool_name,
                    "input": tool_input,
                    "thought": td.get("thought", ""),
                }
            )

        # Refused before execution: _execute_single_tool streams the delegated answer.
        if len(prepared_tools) > 1:
            for tool_payload in prepared_tools:
                tool = self.tool_by_names.get(self.sanitize_tool_name(tool_payload["name"]))
                if not self._should_delegate_final(tool, tool_payload["input"]):
                    continue
                refusal = (
                    f"'{tool_payload['name']}' was not executed: delegate_final cannot be combined with "
                    "other tool calls. Call it on its own to return its answer directly, or call it "
                    "again without delegate_final to use its output as an observation."
                )
                logger.warning(f"Agent {self.name} - {self.id}: {refusal}")
                tool_payload["refused"] = True
                all_results.append(
                    {
                        "order": tool_payload["order"],
                        "tool_call_id": tool_payload.get("tool_call_id"),
                        "tool_name": tool_payload["name"],
                        "success": False,
                        "result": refusal,
                        "files": [],
                    }
                )

        # Refused calls stay in prepared_tools so the batch stream keeps one entry per requested
        # call: dropping them shifts every later tool onto a tool_run_id the client already bound
        # to a different tool. Only execution skips them.
        executable = [tp for tp in prepared_tools if not tp.get("refused")]

        # A run-failing error is held until the batch has streamed its end.
        run_failures: list[Exception] = []

        def _execute_single_tool_to_result(tool_payload: dict[str, Any], **extra) -> dict[str, Any]:
            """Execute a single tool and wrap the result as a dict."""
            try:
                tool_result, tool_files, is_delegated, success, dependency = self._execute_single_tool(
                    tool_payload["name"],
                    tool_payload["input"],
                    tool_payload.get("thought") or thought or "",
                    loop_num,
                    config,
                    collect_dependency=True,
                    **extra,
                    **kwargs,
                )
            except Exception as e:
                if isinstance(e, CALL_LEFT_OPEN) and not is_sub_agent_hook_stop(e):
                    # The batch stays open with this call, and the run still fails with the error that came first.
                    if run_failures:
                        raise run_failures[0]
                    raise
                run_failures.append(e)
                tool_result, tool_files, is_delegated, success, dependency = (
                    RUN_FAILING_TOOL_RESULT,
                    [],
                    False,
                    False,
                    None,
                )
            return {
                "order": tool_payload["order"],
                "tool_call_id": tool_payload.get("tool_call_id"),
                "tool_name": tool_payload["name"],
                "tool_run_id": tool_payload.get("tool_run_id"),
                "success": success,
                "result": tool_result,
                "files": tool_files,
                "dependency": dependency,
                # Carried up so the caller can end the loop; the answer is already streamed.
                "is_delegated": is_delegated,
            }

        sequential_group: list[dict[str, Any]] = []

        if prepared_tools:

            if len(prepared_tools) == 1:
                all_results.append(_execute_single_tool_to_result(prepared_tools[0], update_run_depends=True))
            else:
                batch_tool_run_id = self._stream_batch_reasoning_event(
                    prepared_tools, thought, loop_num, config, **kwargs
                )

                parallel_group = [tp for tp in executable if self._is_tool_parallel_eligible(tp["name"])]
                sequential_group = [tp for tp in executable if not self._is_tool_parallel_eligible(tp["name"])]

                if sequential_group:
                    seq_names = [tp["name"] for tp in sequential_group]
                    reason = (
                        "parallel_tool_calls_enabled=False"
                        if not self.parallel_tool_calls_enabled
                        else "is_parallel_execution_allowed=False"
                    )
                    logger.info(f"Agent {self.name} - {self.id}: running sequentially ({reason}): {seq_names}")

                if len(parallel_group) > 1:
                    # Bounded: the model decides how many tools to call, not thread count.
                    max_workers = min(len(parallel_group), self.max_parallel_tool_calls)
                    if len(parallel_group) > max_workers:
                        logger.info(
                            f"Agent {self.name} - {self.id}: {len(parallel_group)} parallel tool calls "
                            f"queued across {max_workers} workers (max_parallel_tool_calls)."
                        )
                    executor = ContextAwareThreadPoolExecutor(max_workers=max_workers)
                    # The executor waits for every call before the group's file names are forgotten.
                    with self._parallel_tool_calls(), executor:
                        future_map = {}
                        for tool_payload in parallel_group:
                            check_cancellation(config)
                            future = executor.submit(
                                _execute_single_tool_to_result,
                                tool_payload,
                                is_parallel=True,
                                update_run_depends=False,
                                tool_run_id=tool_payload["tool_run_id"],
                            )
                            future_map[future] = tool_payload

                        for future in as_completed(future_map.keys()):
                            if not run_failures:
                                check_cancellation(config)
                            all_results.append(future.result())
                elif len(parallel_group) == 1:
                    all_results.append(
                        _execute_single_tool_to_result(
                            parallel_group[0],
                            update_run_depends=False,
                            tool_run_id=parallel_group[0]["tool_run_id"],
                        )
                    )

                # Update run_depends from parallel results before sequential phase
                # so the first sequential tool depends on all parallel tools.
                if parallel_group:
                    parallel_deps = [r.get("dependency") for r in all_results if r.get("dependency")]
                    if parallel_deps:
                        self._run_depends = parallel_deps

                for tool_payload in sequential_group:
                    if run_failures:
                        break
                    check_cancellation(config)
                    all_results.append(
                        _execute_single_tool_to_result(
                            tool_payload,
                            update_run_depends=True,
                            tool_run_id=tool_payload["tool_run_id"],
                        )
                    )

                try:
                    self._stream_batch_tool_result_event(
                        batch_tool_run_id, prepared_tools, all_results, loop_num, config, **kwargs
                    )
                except Exception as stream_error:
                    if not run_failures:
                        raise
                    # The run fails with the tool's error, not with the stream's.
                    logger.error(f"Failed to stream the end of tool batch {batch_tool_run_id}: {stream_error}")

            if run_failures:
                raise run_failures[0]

        observation_parts: list[str] = []
        aggregated_files: dict[str, Any] = {}

        ordered_results = sorted(all_results, key=lambda r: r.get("order", 0))

        for result in ordered_results:
            tool_name = result.get("tool_name", UNKNOWN_TOOL_NAME)
            result_content = result.get("result", "")
            success_status = "SUCCESS" if result.get("success") else "ERROR"
            observation_parts.append(f"--- {tool_name} has resulted in {success_status} ---\n{result_content}")

            self._merge_tool_files(aggregated_files, tool_name, result.get("files"))

        # For parallel-only batches, set run_depends from collected results.
        # For batches with sequential tools, run_depends is already correct
        # (chained by update_run_depends=True in the sequential loop).
        if not sequential_group:
            dependencies = [result.get("dependency") for result in ordered_results if result.get("dependency")]
            if dependencies:
                self._run_depends = dependencies

        combined_observation = "\n\n".join(observation_parts)

        return combined_observation, aggregated_files, ordered_results
