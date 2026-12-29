import base64
import binascii
import hashlib
import io
import itertools
import json
import mimetypes
import posixpath
import re
import threading
import weakref
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from typing import Any, BinaryIO, Callable, ClassVar, Union
from urllib.parse import unquote_to_bytes
from uuid import uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    SerializeAsAny,
    ValidationInfo,
    field_validator,
    model_serializer,
    model_validator,
)

from dynamiq.artifacts import ArtifactBackend, ArtifactConfig
from dynamiq.checkpoints.types import RunPausedException
from dynamiq.connections.connections import merge_mcp_http_headers
from dynamiq.connections.managers import ConnectionManager
from dynamiq.memory import Memory, MemoryRetrievalStrategy, MemorySaveMode
from dynamiq.memory.long_term import LongTermMemoryConfig
from dynamiq.nodes import ErrorHandling, Node, NodeGroup
from dynamiq.nodes.agents.checkpoint import DEFAULT_HISTORY_OFFSET, USER_UPLOAD_SOURCE, AgentIterativeCheckpointMixin
from dynamiq.nodes.agents.exceptions import (
    HookAnswerException,
    HookBlockedException,
    HookStopException,
    InvalidActionException,
    ToolBlockedException,
    ToolExecutionException,
)
from dynamiq.nodes.agents.hooks import (
    Ask,
    BlockAs,
    Hook,
    HookContext,
    HookPoint,
    HookRun,
    HookRunner,
    LiveAnswerFilter,
    Skip,
    ToolCall,
    ToolResult,
    current_hook_ctx,
    resolve_hook,
)
from dynamiq.nodes.agents.hooks.core import current_tool_call_id, sanitize_tool_name
from dynamiq.nodes.agents.components.inference_modes import get_inference_strategy
from dynamiq.nodes.agents.prompts.manager import AgentPromptManager
from dynamiq.nodes.agents.prompts.templates import AGENT_PROMPT_TEMPLATE
from dynamiq.nodes.agents.run_context import AgentRunContext
from dynamiq.nodes.agents.shared_session import (
    SandboxSharingScope,
    SharedSession,
    _current_agent_run,
    _shared_session,
    active_browser_session,
)
from dynamiq.nodes.agents.utils import (
    IMAGE_URL_PREFIXES,
    TOOL_MAX_TOKENS,
    VIDEO_URL_PREFIXES,
    KeptOutputs,
    ToolOutputSandboxPersistenceConfig,
    convert_bytesio_to_file_info,
    decode_text_payload,
    extract_message_text,
    is_image_file,
    is_video_file,
    media_url,
    process_tool_output_for_agent,
    process_tool_output_with_sandbox_persistence,
    summarize_binary_tool_output,
    told_file_names,
    tool_output_text,
)
from dynamiq.nodes.cloning import carry_mock_exclusions, regenerate_node_ids, reply_waiting_nodes
from dynamiq.nodes.llms import BaseLLM
from dynamiq.nodes.node import NodeDependency, ensure_config, share_input_queues
from dynamiq.nodes.schema_utils import strip_inaccessible_fields
from dynamiq.nodes.tools.context_manager import ContextManagerTool
from dynamiq.nodes.tools.file_tools import (
    RESERVED_AGENT_PATH_PREFIX,
    FileListTool,
    FileReadTool,
    FileSearchTool,
    FileWriteTool,
)
from dynamiq.nodes.tools.mcp import MCP_HTTP_HEADERS_FIELD, MCPServer, MCPTool
from dynamiq.nodes.tools.memory_store_tool import MemoryStoreTool
from dynamiq.nodes.tools.parallel_tool_calls import PARALLEL_TOOL_NAME, ParallelToolCallsTool
from dynamiq.nodes.tools.python import Python
from dynamiq.nodes.tools.python_code_executor import PythonCodeExecutor
from dynamiq.nodes.tools.skills_tool import SkillsTool
from dynamiq.nodes.tools.todo_tools import TodoWriteTool
from dynamiq.nodes.tools.utils import sanitize_filename
from dynamiq.nodes.types import InferenceMode
from dynamiq.prompts import (
    Message,
    MessageRole,
    Prompt,
    VisionMessage,
    VisionMessageFileContent,
    VisionMessageFileData,
    VisionMessageImageContent,
    VisionMessageImageURL,
    VisionMessageTextContent,
)
from dynamiq.runnables import RunnableConfig, RunnableResult, RunnableStatus
from dynamiq.sandboxes.base import TOOL_OUTPUT_FOLDER, Sandbox, SandboxConfig
from dynamiq.sandboxes.exceptions import SandboxFileCollectionError
from dynamiq.skills.config import SkillsConfig
from dynamiq.skills.registries.dynamiq import Dynamiq
from dynamiq.skills.types import SkillMetadata
from dynamiq.skills.utils import ingest_skills_into_sandbox, normalize_sandbox_skills_base_path
from dynamiq.storages.file.base import FileExistsError as StoredFileExistsError
from dynamiq.storages.file.base import FileInfo
from dynamiq.storages.file.base import FileNotFoundError as StoredFileNotFoundError
from dynamiq.storages.file.base import FileStore, FileStoreConfig
from dynamiq.storages.file.in_memory import InMemoryFileStore
from dynamiq.storages.memory.base import MemoryStore, MemoryStoreConfig
from dynamiq.types.cancellation import CanceledException, check_cancellation
from dynamiq.types.feedback import ApprovalConfig, FeedbackMethod
from dynamiq.types.streaming import InputStreamingTimeoutError, StreamingMode
from dynamiq.utils.files import DEFAULT_CONTENT_TYPE, MAX_TOOL_RESULT_FILES, DiskFile
from dynamiq.utils.jinja import compile_template
from dynamiq.utils.logger import logger
from dynamiq.utils.utils import TRACING_REDACTED_KEYS, TRACING_REDACTED_PLACEHOLDER, deep_merge

# Longest function name OpenAI, Anthropic and Gemini accept.
MAX_TOOL_NAME_LENGTH = 64

# What a file is read in when its bytes are compared with a stored file's.
_COMPARED_CHUNK_BYTES = 2**20


def _fit_tool_name(name: str, max_length: int | None) -> str:
    """``name`` cut to ``max_length`` characters, ending in a hash of the whole name so two long names stay apart."""
    if max_length is None or len(name) <= max_length:
        return name
    digest = hashlib.sha256(name.encode()).hexdigest()[:8]
    return f"{name[: max_length - len(digest) - 1]}_{digest}"


def _mcp_server_of(tool: MCPTool) -> tuple[str | None, str | None]:
    """The id and name of the server that listed ``tool``: its owner, else the metadata saved with the tool."""
    if (owner := tool._owner_server) is not None:
        return owner.id, owner.name
    metadata = tool.server_metadata
    if isinstance(metadata, dict):  # the field defaults to a plain dict
        return metadata.get("id"), metadata.get("name")
    return metadata.id, metadata.name


_APPROVAL_LOCKS: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
_APPROVAL_LOCKS_GUARD = threading.Lock()
_agent_hook_contexts: ContextVar[dict[int, HookContext]] = ContextVar("agent_hook_contexts", default={})


_hold_answer_stream: ContextVar[bool] = ContextVar("dynamiq_agent_hold_answer_stream", default=False)


# Quoted: before Python 3.13 `threading.Lock` is a function, and `threading.Lock | None` raises when evaluated.
def _approval_lock_for(approver: "Node", config: RunnableConfig | None) -> "threading.Lock | None":
    """The lock of the input stream the approvals go through, shared by every run that uses the stream (Map items,
    sub-agents); ``None`` for a run without one (the console: each run keeps its own lock)."""
    streaming = getattr(getattr(config, "nodes_override", {}).get(approver.id), "streaming", None) or approver.streaming
    queue = streaming.input_queue if streaming.input_streaming_enabled else None
    if queue is None:
        return None
    with _APPROVAL_LOCKS_GUARD:
        return _APPROVAL_LOCKS.setdefault(queue.not_empty, threading.Lock())


_model_output_rewritten: ContextVar[bool] = ContextVar("dynamiq_agent_model_output_rewritten", default=False)


# Per-call tool overlay (e.g. LTM tools bound to a request's user_id); isolated
# per thread / per asyncio task via ContextVar.
_run_extra_tools: ContextVar[list["Node"] | None] = ContextVar("dynamiq_agent_run_extra_tools", default=None)

# Per-call overlay of shared-sandbox tools; isolated per thread / asyncio task, like `_run_extra_tools`.
_shared_sandbox_tools: ContextVar[list["Node"] | None] = ContextVar("dynamiq_shared_sandbox_tools", default=None)


class StreamChunkChoiceDelta(BaseModel):
    """Delta model for content chunks."""
    content: str | dict
    source: str
    step: str

    @field_validator('source')
    @classmethod
    def validate_source(cls, v):
        """Ensure source is always a string."""
        if not isinstance(v, str):
            raise ValueError(f"source must be a string, got {type(v).__name__}: {v}")
        return v

    def _recursive_serialize(self, obj, key_path: str = "", index: int = None):
        """Recursively serialize an object, converting any BytesIO objects to FileInfo objects."""
        if isinstance(obj, io.BytesIO):
            return convert_bytesio_to_file_info(obj, key_path, index).model_dump()

        elif isinstance(obj, dict):
            result = {}
            for k, v in obj.items():
                new_key_path = f"{key_path}.{k}" if key_path else k
                result[k] = self._recursive_serialize(v, new_key_path)
            return result

        elif isinstance(obj, list):
            result = []

            for i, item in enumerate(obj):
                new_key_path = f"{key_path}[{i}]" if key_path else f"item_{i}"
                result.append(self._recursive_serialize(item, new_key_path, i))
            return result

        else:
            return obj

    @model_serializer
    def serialize_content(self):
        """Serialize content dict, converting any BytesIO objects to base64 strings while preserving key structure."""
        if self.content is None or not isinstance(self.content, dict):
            return {"content": self.content, "source": self.source, "step": self.step}

        serialized_content = self._recursive_serialize(self.content)

        result = {
            "content": serialized_content,
            "source": self.source,
            "step": self.step,
        }

        return result


class StreamChunkChoice(BaseModel):
    """Stream chunk choice model."""

    delta: StreamChunkChoiceDelta


class StreamChunk(BaseModel):
    """Model for streaming chunks with choices containing delta updates."""

    choices: list[StreamChunkChoice]


# Errors the sandbox SDKs raise for a path that does not exist, matched by name since the SDKs are optional.
# E2B raises FileNotFoundException, a NotFoundException. Its sibling SandboxNotFoundException is a sandbox
# that is gone, so the family is not matched as a whole.
_MISSING_FILE_ERROR_NAMES = frozenset({"FileNotFoundException", "NotFoundException", "DaytonaNotFoundError"})
# Daytona raises its base DaytonaError for a failed download, with this code from the sandbox's daemon in it.
_DAYTONA_MISSING_FILE_CODE = "FILE_NOT_FOUND"


# ``{{ name }}`` or ``{{ name.key.0 }}``: all that is filled in the text of a run, which is otherwise sent as typed.
_FIELD_PLACEHOLDER = re.compile(r"\{\{\s*([^\W\d]\w*(?:\.\w+)*)\s*\}\}")


def _fill_field_names(text: str, fields: dict[str, Any]) -> str:
    """Replace ``{{ name }}`` with the field of that exact name, as text; a dotted path looks inside it.

    The text of a run may be code or a template for another system, so it is never compiled.
    """

    def fill(match: re.Match) -> str:
        name, *path = match[1].split(".")
        if name not in fields:
            return match[0]
        value = fields[name]
        # Only keys of dicts and items of lists: data a run carries, never the attributes of an object.
        for key in path:
            if isinstance(value, dict) and key in value:
                value = value[key]
            elif isinstance(value, list) and key.isdecimal() and int(key) < len(value):
                value = value[int(key)]
            else:
                return match[0]
        return str(value)

    return _FIELD_PLACEHOLDER.sub(fill, text)


def _is_missing_file_error(error: BaseException) -> bool:
    """Whether reading a sandbox file failed because the file does not exist.

    The model can correct a wrong path; an expired sandbox or a network failure it cannot, so those
    still end the run instead of sending the model looking for another path.
    """
    name = type(error).__name__
    return (
        isinstance(error, (FileNotFoundError, KeyError))
        or name in _MISSING_FILE_ERROR_NAMES
        or (name == "DaytonaError" and _DAYTONA_MISSING_FILE_CODE in str(error))
    )


class ToolParams(BaseModel):
    global_params: dict[str, Any] = Field(default_factory=dict, alias="global")
    by_name_params: dict[str, Union[dict[str, Any], "ToolParams"]] = Field(default_factory=dict, alias="by_name")
    by_id_params: dict[str, Union[dict[str, Any], "ToolParams"]] = Field(default_factory=dict, alias="by_id")


class AgentInputSchema(BaseModel):
    input: str = Field(default="", description="Text input for the agent.")
    images: list[str | bytes | io.BytesIO] | None = Field(
        default=None, description="Image inputs (http(s) or data: URLs, bytes, or file objects)."
    )
    videos: list[str | bytes | io.BytesIO] | None = Field(
        default=None,
        description="Video inputs (http(s), gs:// or data: URLs, bytes, or file objects). Only usable with an LLM "
        "that supports native video input (see BaseLLM.is_video_input_supported).",
    )
    files: list[io.BytesIO | bytes] | None = Field(
        default=None,
        description="List of file paths to pass to the agent.",
        json_schema_extra={"map_from_storage": True},
    )

    user_id: str | None = Field(default=None, description="Parameter to provide user ID.")
    session_id: str | None = Field(default=None, description="Parameter to provide session ID.")
    metadata: dict = Field(default={}, description="Parameter to provide metadata in key-value pairs.")

    model_config = ConfigDict(extra="allow", strict=True, arbitrary_types_allowed=True)

    tool_params: ToolParams | None = Field(
        default_factory=ToolParams,
        description=(
            "Structured parameters for tools. Use 'global_params' for all tools, "
            "'by_name' for tool names, or 'by_id' for tool IDs. "
            "Values are dictionaries merged with tool inputs."
        ),
        json_schema_extra={"is_accessible_to_agent": False},
    )

    @field_validator("tool_params", mode="before")
    @classmethod
    def handle_empty_tool_params(cls, v):
        if v == "" or v is None:
            return ToolParams()
        return v

    @field_validator("images", "videos")
    @classmethod
    def refuse_local_media_paths(cls, media: list | None, info: ValidationInfo) -> list | None:
        """Refuse a string that is not a URL: a run's input, or a parent agent's model, must not name a file of the
        agent's own process for it to read."""
        prefixes = VIDEO_URL_PREFIXES if info.field_name == "videos" else IMAGE_URL_PREFIXES
        for item in media or []:
            if isinstance(item, str):
                media_url(item, prefixes)
        return media

    @model_validator(mode="after")
    def validate_input_fields(self, context):
        ctx_msg = context.context.get("role") or ""
        messages = [Message(role=MessageRole.USER, content=ctx_msg)]
        if message := context.context.get("input_message"):
            messages.append(message)

        required_parameters = Prompt(messages=messages).get_required_parameters()

        parameters = self.model_dump()
        provided_parameters = set(parameters.keys())

        if not required_parameters.issubset(provided_parameters):
            raise ValueError(
                f"Error: Invalid parameters were provided. Expected: {required_parameters}. "
                f"Got: {provided_parameters}"
            )

        none_elements = []
        for key, value in parameters.items():
            if key in required_parameters and value is None:
                none_elements.append(key)

        if none_elements:
            raise ValueError(f"Error: None was provided for parameters {none_elements}.")

        return self


class Agent(AgentIterativeCheckpointMixin, Node):
    """Base class for an AI Agent that interacts with a Language Model and tools."""

    AGENT_PROMPT_TEMPLATE: ClassVar[str] = AGENT_PROMPT_TEMPLATE

    llm: BaseLLM = Field(..., description="LLM used by the agent.")
    group: NodeGroup = NodeGroup.AGENTS
    error_handling: ErrorHandling = Field(default_factory=lambda: ErrorHandling(timeout_seconds=3600))
    tools: list[Node] = []
    files: list[io.BytesIO | bytes] | None = None
    is_files_allowed: bool = True
    images: list[str | bytes | io.BytesIO] = None
    videos: list[str | bytes | io.BytesIO] = None
    name: str = "Agent"
    max_loops: int = 1
    tool_output_max_length: int = TOOL_MAX_TOKENS
    tool_output_truncate_enabled: bool = True
    hooks: list[SerializeAsAny[Hook]] = Field(
        default_factory=list,
        description=(
            "Hooks around user input, LLM calls, tool calls (sub-agents included) and the final answer. "
            "`type` is the hook's import path: a built-in (dynamiq.nodes.agents.hooks.PIIHook, PromptInjectionHook, "
            "ToolPolicyHook, CallLimitHook, RegexHook, TransformHook, JudgementHook; or the short name pii, "
            "prompt_injection, tool_policy, call_limit, regex, transform, judgement) or a Python subclass of Hook."
        ),
    )
    tool_output_sandbox_persistence: ToolOutputSandboxPersistenceConfig = Field(
        default_factory=ToolOutputSandboxPersistenceConfig,
        description="Configuration for saving large tool outputs to sandbox files.",
    )
    delegation_allowed: bool = Field(
        default=False,
        description="Allow returning a child agent tool's output directly via delegate_final flag.",
    )
    parallel_tool_calls_enabled: bool = Field(
        default=False,
        description="Run a step's tool calls concurrently. When False, every requested "
        "tool still runs, one after another — the flag controls how they run, never "
        "whether they run. Outside FUNCTION_CALLING mode, enabling it also adds the "
        "`run-parallel` tool, which is what lets the model request a batch at all.",
    )
    max_parallel_tool_calls: int = Field(
        default=8,
        ge=1,
        description="Upper bound on tools executing concurrently in one step. Calls beyond "
        "the limit queue and run as workers free up; none are dropped.",
    )
    memory: Memory | None = Field(None, description="Memory node for the agent.")
    memory_limit: int = Field(100, description="Maximum number of messages to retrieve from memory")
    memory_retrieval_strategy: MemoryRetrievalStrategy | None = MemoryRetrievalStrategy.ALL
    long_term_memory: LongTermMemoryConfig | None = Field(
        default=None,
        description=(
            "Long-term, fact-shaped, user-scoped memory config (enabled + backend + tools). "
            "Accessed via remember/recall tools. Independent of `memory` (short-term messages)."
        ),
    )
    verbose: bool = Field(False, description="Whether to print verbose logs.")
    file_store: FileStoreConfig = Field(
        default_factory=lambda: FileStoreConfig(enabled=False, backend=InMemoryFileStore()),
        description="Configuration for file storage used by the agent.",
    )
    memory_store: MemoryStoreConfig | None = Field(
        default=None,
        description=(
            "The agent's memory: notes it keeps across conversations, reached through its own tool. "
            "Kept separate from `file_store` so it stays available to sandbox-backed agents, which "
            "cannot enable a file store. Pass a `CompositeMemoryStore` backend for several memories."
        ),
    )
    artifacts: ArtifactConfig | None = Field(
        default=None,
        description="Where the agent publishes artifacts: versioned deliverables with a link, reached "
        "through its own tool. Artifacts move as files, so a run needs a sandbox (its own or one a parent "
        "shares) or a file store; without one the tool is not added.",
    )
    sandbox: SandboxConfig | None = Field(default=None, description="Configuration for sandbox used by the agent.")
    share_sandbox_with_subagents: bool = Field(
        default=False,
        description="When enabled, subagents (SubAgentTool) share this agent's sandbox "
        "instead of each provisioning their own. Each subagent gets an isolated working directory.",
    )
    share_browser_session_with_subagents: bool = Field(
        default=False,
        description=(
            "When True, this agent and its subagents share ONE live browser (Browserbase) session "
            "for the run, driven by one agent at a time. Independent of share_sandbox_with_subagents. "
            "The owner may browse itself and delegate — handoffs do not deadlock — while parallel "
            "subagents are serialized onto the one page."
        ),
    )
    sandbox_sharing_scope: SandboxSharingScope = Field(
        default=SandboxSharingScope.ALL,
        description=(
            "When share_sandbox_with_subagents is on, which subagents join the shared sandbox: "
            "ALL (default) routes every subagent onto the shared sandbox, overriding a subagent's "
            "own sandbox; AUGMENT only shares to subagents that bring no sandbox of their own."
        ),
    )
    skills: SkillsConfig = Field(
        default_factory=SkillsConfig,
        description="Skills config. When enabled and source registry is set, skills are on (Dynamiq or FileSystem).",
    )

    input_message: Message | VisionMessage | None = None
    role: str | None = Field(
        default=None,
        description="Agent persona, tone, style, and additional behavioral guidelines (rendered literally).",
    )
    instructions: str | None = Field(
        default=None,
        description="Additional operational instructions appended to the operational instructions block.",
    )
    description: str | None = Field(default=None, description="Short human-readable description of the agent.")
    _mcp_servers: list[MCPServer] = PrivateAttr(default_factory=list)
    _excluded_tool_ids: set[str] = PrivateAttr(default_factory=set)
    _own_sandbox_tool_ids: set[str] = PrivateAttr(default_factory=set)
    # Set when a run's uploads made this agent create its own in-memory file store.
    _file_store_auto_created: bool = PrivateAttr(default=False)
    _file_store_owner: tuple[str | None, str | None] | None = PrivateAttr(default=None)
    _file_store_restored: bool = PrivateAttr(default=False)
    _run_ctx: AgentRunContext = PrivateAttr(default_factory=AgentRunContext)
    _history_offset: int = PrivateAttr(
        default=DEFAULT_HISTORY_OFFSET,
    )
    system_prompt_manager: AgentPromptManager = Field(default_factory=AgentPromptManager)
    _sandbox_is_shared: bool = PrivateAttr(default=False)
    _hook_tools_checked: bool = PrivateAttr(default=False)
    # (server id, tool name, offered name) of each MCP tool offered under another name, so that is logged once.
    _renamed_tool_notices: set[tuple[str, str, str]] = PrivateAttr(default_factory=set)
    _tool_files_lock: threading.Lock = PrivateAttr(default_factory=threading.Lock)
    # A borrowed per-agent view of an owner's shared sandbox; when set it is this
    # agent's effective sandbox_backend for the whole run (tools, uploads, output).
    _shared_sandbox_view: Sandbox | None = PrivateAttr(default=None)
    # This agent's own dedicated backend when scope=ALL routed it onto the shared sandbox instead —
    # the orphan cleanup_factory_agent tears down. None when it had no distinct own backend.
    _overridden_own_backend: Sandbox | None = PrivateAttr(default=None)
    # Whether the currently built ReAct prompt reflects a borrowed shared sandbox; drives the
    # run-time prompt rebuild so a borrower advertises the sandbox tools it only gets at run time.
    _prompt_reflects_shared_sandbox: bool = PrivateAttr(default=False)
    # What keeps the whole of the tool outputs this agent cuts in its in-memory file store, made for the store it has
    # when the first is cut, under a lock of its own, as parallel calls may cut theirs at once.
    _kept_outputs: KeptOutputs | None = PrivateAttr(default=None)
    _kept_outputs_lock: threading.Lock = PrivateAttr(default_factory=threading.Lock)
    # Loop progress and pending-tool-call state are declared on AgentIterativeCheckpointMixin.

    @property
    def _run_artifacts(self) -> dict[str, dict[str, Any]]:
        return self._run_ctx.run_artifacts

    @_run_artifacts.setter
    def _run_artifacts(self, value: dict[str, dict[str, Any]]) -> None:
        self._run_ctx.run_artifacts = value

    @property
    def _blocked_tool_run_ids(self) -> set[str]:
        return self._run_ctx.blocked_tool_run_ids

    @_blocked_tool_run_ids.setter
    def _blocked_tool_run_ids(self, value: set[str]) -> None:
        self._run_ctx.blocked_tool_run_ids = value

    @property
    def _pinned_input(self) -> Message | VisionMessage | None:
        return self._run_ctx.pinned_input

    @_pinned_input.setter
    def _pinned_input(self, value: Message | VisionMessage | None) -> None:
        self._run_ctx.pinned_input = value

    @property
    def _current_call_context(self) -> dict[str, Any] | None:
        return self._run_ctx.current_call_context

    @_current_call_context.setter
    def _current_call_context(self, value: dict[str, Any] | None) -> None:
        self._run_ctx.current_call_context = value

    @property
    def _tool_input_overrides(self) -> dict[str, dict[str, Any]]:
        return self._run_ctx.tool_input_overrides

    @_tool_input_overrides.setter
    def _tool_input_overrides(self, value: dict[str, dict[str, Any]]) -> None:
        self._run_ctx.tool_input_overrides = value

    @property
    def _restored_hook_state(self) -> dict[str, Any] | None:
        return self._run_ctx.restored_hook_state

    @_restored_hook_state.setter
    def _restored_hook_state(self, value: dict[str, Any] | None) -> None:
        self._run_ctx.restored_hook_state = value

    @property
    def _tool_files_in_flight(self) -> dict[int, Counter[str]]:
        return self._run_ctx.tool_files_in_flight

    @_tool_files_in_flight.setter
    def _tool_files_in_flight(self, value: dict[int, Counter[str]]) -> None:
        self._run_ctx.tool_files_in_flight = value

    @property
    def _tool_file_suffixes(self) -> dict[tuple[int, str], int]:
        return self._run_ctx.tool_file_suffixes

    @_tool_file_suffixes.setter
    def _tool_file_suffixes(self, value: dict[tuple[int, str], int]) -> None:
        self._run_ctx.tool_file_suffixes = value

    @property
    def _parallel_saved_names(self) -> dict[int, set[str]] | None:
        return self._run_ctx.parallel_saved_names

    @_parallel_saved_names.setter
    def _parallel_saved_names(self, value: dict[int, set[str]] | None) -> None:
        self._run_ctx.parallel_saved_names = value

    @property
    def _offered_names_cache(self) -> tuple | None:
        return self._run_ctx.offered_names_cache

    @_offered_names_cache.setter
    def _offered_names_cache(self, value: tuple | None) -> None:
        self._run_ctx.offered_names_cache = value

    @property
    def _tool_by_names_cache(self) -> tuple | None:
        return self._run_ctx.tool_by_names_cache

    @_tool_by_names_cache.setter
    def _tool_by_names_cache(self, value: tuple | None) -> None:
        self._run_ctx.tool_by_names_cache = value

    @property
    def _effective_schemas_cache(self) -> tuple | None:
        return self._run_ctx.effective_schemas_cache

    @_effective_schemas_cache.setter
    def _effective_schemas_cache(self, value: tuple | None) -> None:
        self._run_ctx.effective_schemas_cache = value

    @property
    def _cached_tool_tokens(self) -> tuple | None:
        return self._run_ctx.cached_tool_tokens

    @_cached_tool_tokens.setter
    def _cached_tool_tokens(self, value: tuple | None) -> None:
        self._run_ctx.cached_tool_tokens = value

    @property
    def _cached_rf_tokens(self) -> tuple | None:
        return self._run_ctx.cached_rf_tokens

    @_cached_rf_tokens.setter
    def _cached_rf_tokens(self, value: tuple | None) -> None:
        self._run_ctx.cached_rf_tokens = value

    @property
    def _cached_system_tokens(self) -> tuple | None:
        return self._run_ctx.cached_system_tokens

    @_cached_system_tokens.setter
    def _cached_system_tokens(self, value: tuple | None) -> None:
        self._run_ctx.cached_system_tokens = value

    @property
    def _todos_dirty(self) -> bool:
        return self._run_ctx.todos_dirty

    @_todos_dirty.setter
    def _todos_dirty(self, value: bool) -> None:
        self._run_ctx.todos_dirty = value

    model_config = ConfigDict(arbitrary_types_allowed=True)
    input_schema: ClassVar[type[AgentInputSchema]] = AgentInputSchema
    _json_schema_fields: ClassVar[list[str]] = ["role", "description"]

    @field_validator("hooks", mode="before")
    @classmethod
    def _resolve_hooks(cls, value):
        """Build hooks from dicts (YAML): ``type: pkg.module.Class``, or a built-in's short name (``type: pii``)."""
        if isinstance(value, list):
            return [resolve_hook(item) for item in value]
        return value

    @field_validator("hooks")
    @classmethod
    def _hook_names_are_unique(cls, value):
        names = [hook.name for hook in value if hook.name]
        if duplicates := sorted({name for name in names if names.count(name) > 1}):
            raise ValueError(f"hook names must be unique (a name keys the hook's saved state): {duplicates}")
        return value

    @classmethod
    def _generate_json_schema(
        cls,
        llms: dict[type[BaseLLM], list[str]] | None = None,
        tools: list[type[Node]] | None = None,
        **kwargs,
    ) -> dict[str, Any]:
        """
        Generates full json schema for Agent with provided llms and tools.
        This schema is designed for compatibility with the WorkflowYamlParser,
        containing enough partial information to instantiate an Agent.
        Parameters name to be included in the schema are either defined in the _json_schema_fields class variable or
        passed via the fields parameter.

        It generates a schema using the provided LLMs and tools.

        Args:
            llms (dict[type[BaseLLM], list[str]]): Available llm providers and models.
            tools (list[type[Node]]): List of tools.

        Returns:
            dict[str, Any]: Generated json schema.
        """
        schema = super()._generate_json_schema(**kwargs)
        schema["properties"]["llm"] = {
            "anyOf": [
                {
                    "type": "object",
                    **llm._generate_json_schema(models=models, fields=["model", "temperature", "max_tokens"]),
                }
                for llm, models in llms.items()
            ],
            "additionalProperties": False,
        }

        schema["properties"]["tools"] = {
            "type": "array",
            "items": {"anyOf": [{"type": "object", **tool._generate_json_schema()} for tool in tools]},
        }

        from dynamiq.nodes.agents.hooks import hook_json_schemas

        hook_schemas = list(hook_json_schemas().values())
        for hook_schema in hook_schemas:
            schema.setdefault("$defs", {}).update(hook_schema.pop("$defs", {}))
        schema["properties"]["hooks"] = {"type": "array", "items": {"anyOf": hook_schemas}}

        schema["required"] += ["tools", "llm"]
        return schema

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        from dynamiq.nodes.tools.agent_tool import SubAgentTool
        self._run_depends: list[dict] = []
        self._prompt = Prompt(messages=[])
        # Added for backward compatibility with old Agent tools

        self.tools = [
            (
                SubAgentTool(agent=t, name=t.name, description=t.description or "")
                if isinstance(t, Agent) and not isinstance(t, SubAgentTool)
                else t
            )
            for t in self.tools
        ]

        expanded_tools = []
        for tool in self.tools:
            if isinstance(tool, MCPServer):
                self._mcp_servers.append(tool)
                if tool.discover_per_run:
                    # Listed at the start of each run instead, with that run's mcp_http_headers.
                    continue
                subtools = tool.get_mcp_tools()
                expanded_tools.extend(subtools)
                self._excluded_tool_ids.update(subtool.id for subtool in subtools)
            else:
                expanded_tools.append(tool)

        self.tools = expanded_tools
        tools_sandbox = self._resolve_tools_sandbox()
        if self.file_store_backend and tools_sandbox:
            raise ValueError("file_store and sandbox cannot both be enabled for an Agent at the same time")

        if tools_sandbox:
            # Not serialized; recreated from sandbox config on load.
            sandbox_tools = tools_sandbox.get_tools(llm=self.llm)
            self._excluded_tool_ids.update(t.id for t in sandbox_tools)
            self._own_sandbox_tool_ids.update(t.id for t in sandbox_tools)
            self.tools.extend(sandbox_tools)

        elif self.file_store_backend:
            file_tools = [
                FileReadTool(file_store=self.file_store_backend, llm=self.llm),
                FileSearchTool(file_store=self.file_store_backend),
                FileListTool(file_store=self.file_store_backend),
            ]
            if self.file_store.agent_file_write_enabled:
                file_tools.append(FileWriteTool(file_store=self.file_store_backend))
            elif self.artifacts_backend:
                logger.warning(
                    f"Agent {self.name} - {self.id}: artifacts move as files, but agent_file_write_enabled is off, "
                    "so the agent can publish only files already in its file store and cannot edit loaded ones."
                )
            # The agent recreates these tools from its file_store config on load, so they are not serialized.
            self._excluded_tool_ids.update(t.id for t in file_tools)
            self.tools.extend(file_tools)

        if self._skills_should_init():
            self._init_skills()

        # Strip any deserialized ParallelToolCallsTool when switching to native FC parallel mode.
        inference_mode = getattr(self, "inference_mode", None)
        use_native_parallel = (
            get_inference_strategy(inference_mode).uses_native_parallel_calls if inference_mode is not None else False
        )
        if use_native_parallel:
            self.tools = [t for t in self.tools if t.name != PARALLEL_TOOL_NAME]
        elif self.parallel_tool_calls_enabled:
            self.tools = [t for t in self.tools if t.name != PARALLEL_TOOL_NAME]
            # Nothing to batch without real tools. Runs after _init_skills so a
            # skills-only agent is not treated as tool-less.
            if self.tools:
                parallel_tool = ParallelToolCallsTool()
                self.tools.append(parallel_tool)
                # Recreated from parallel_tool_calls_enabled on load, so exclude from YAML serialization.
                self._excluded_tool_ids.add(parallel_tool.id)

        self._init_prompt_blocks()
        if self._skills_should_init():
            self._apply_skills_to_prompt()

        # Re-validate after auto-appending sandbox/file/skills/MCP tools so Bedrock+STRUCTURED_OUTPUT
        # downgrades to XML even when tools come only from those configs.
        if (revalidate := getattr(self, "validate_inference_mode", None)) is not None:
            revalidate()

    @model_validator(mode="after")
    def validate_input_fields(self):
        if self.input_message:
            self.input_message.role = MessageRole.USER

        return self

    def get_context_for_input_schema(self) -> dict:
        """Provides context for input schema that is required for proper validation."""
        role_for_validation = self.role or ""
        if role_for_validation and (
            "{% raw %}" not in role_for_validation and "{% endraw %}" not in role_for_validation
        ):
            role_for_validation = f"{{% raw %}}{role_for_validation}{{% endraw %}}"
        return {"input_message": self.input_message, "role": role_for_validation}

    @property
    def to_dict_exclude_params(self):
        return super().to_dict_exclude_params | {
            "llm": True,
            "tools": True,
            "memory": True,
            "long_term_memory": True,
            "files": True,
            "images": True,
            "videos": True,
            "file_store": True,
            "memory_store": True,
            "artifacts": True,
            "skills": True,
            "sandbox": True,
            "system_prompt_manager": True,  # Runtime state container, not serializable
        }

    @property
    def to_dict_exclude_tracing_params(self) -> dict[str, bool]:
        return super().to_dict_exclude_tracing_params | {"verbose": True}

    def to_dict(self, **kwargs) -> dict:
        """Converts the instance to a dictionary."""
        data = super().to_dict(**kwargs)
        data["llm"] = self.llm.to_dict(**kwargs)

        tools_to_serialize = [t for t in self.tools if t.id not in self._excluded_tool_ids]
        data["tools"] = [tool.to_dict(**kwargs) for tool in tools_to_serialize]
        data["tools"] = data["tools"] + [mcp_server.to_dict(**kwargs) for mcp_server in self._mcp_servers]

        data["hooks"] = [self._hook_to_dict(hook, dumped, **kwargs) for hook, dumped in zip(self.hooks, data["hooks"])]

        data["memory"] = self.memory.to_dict(**kwargs) if self.memory else None
        data["long_term_memory"] = self.long_term_memory.to_dict(**kwargs) if self.long_term_memory else None
        if self.files:
            data["files"] = [{"name": getattr(f, "name", f"file_{i}")} for i, f in enumerate(self.files)]
        if self.images:
            data["images"] = [{"name": getattr(f, "name", f"image_{i}")} for i, f in enumerate(self.images)]
        if self.videos:
            data["videos"] = [{"name": getattr(f, "name", f"video_{i}")} for i, f in enumerate(self.videos)]

        data["file_store"] = self.file_store.to_dict(**kwargs) if self.file_store else None
        data["memory_store"] = self.memory_store.to_dict(**kwargs) if self.memory_store else None
        data["artifacts"] = self.artifacts.to_dict(**kwargs) if self.artifacts else None
        data["sandbox"] = self.sandbox.to_dict(**kwargs) if self.sandbox else None
        data["skills"] = self.skills.to_dict(**kwargs)

        return data

    def init_components(self, connection_manager: ConnectionManager | None = None):
        """
        Initialize components for the manager and agents.

        Args:
            connection_manager (ConnectionManager, optional): The connection manager. Defaults to ConnectionManager.
        """
        connection_manager = connection_manager or ConnectionManager()
        super().init_components(connection_manager)
        if self.llm.is_postponed_component_init:
            self.llm.init_components(connection_manager)

        for tool in self.tools:
            if tool.is_postponed_component_init:
                tool.init_components(connection_manager)
            tool.is_optimized_for_agents = True

        for hook in self.hooks:
            for field_name in hook.embedded_node_fields:
                node = getattr(hook, field_name, None)
                if isinstance(node, Node) and node.is_postponed_component_init:
                    node.init_components(connection_manager)

        if self.long_term_memory and self.long_term_memory.backend.embedder.is_postponed_component_init:
            self.long_term_memory.backend.embedder.init_components(connection_manager)

        self._ensure_skills_ingested_for_sandbox()

    def _ensure_skills_ingested_for_sandbox(self) -> None:
        """When skills source is Dynamiq with sandbox_skills_base_path and sandbox is enabled, ingest skills at init."""
        if not self.sandbox_backend or not self._skills_should_init():
            return
        source = self.skills.source
        if source is None:
            return

        if not isinstance(source, Dynamiq) or not source.sandbox_skills_base_path:
            return
        try:
            if hasattr(self.sandbox_backend, "_ensure_sandbox"):
                self.sandbox_backend._ensure_sandbox()
            ingest_skills_into_sandbox(
                self.sandbox_backend,
                source,
                sandbox_skills_base_path=source.sandbox_skills_base_path,
            )
            logger.info("Agent %s: skills ingested into sandbox at init", self.name)
        except Exception as e:
            logger.warning("Agent %s: skills ingestion into sandbox failed: %s", self.name, e)

    def sanitize_tool_name(self, s: str):
        """Sanitize tool name to follow [^a-zA-Z0-9_-]."""
        return sanitize_tool_name(s)

    def _init_prompt_blocks(self):
        """Initializes default prompt blocks and variables."""
        model_name = getattr(self.llm, "model", None)

        self.system_prompt_manager = AgentPromptManager(model_name=model_name, tool_description=self.tool_description)
        self.system_prompt_manager.setup_for_base_agent()

    def _skills_should_init(self) -> bool:
        """True if skills support should be initialized (enabled and source set)."""
        return self.skills.enabled and self.skills.source is not None

    def _init_skills(self) -> None:
        """Add SkillsTool to self.tools so it is included in function-calling and structured-output schemas."""

        source = self.skills.source
        if source is None:
            logger.warning("Skills config missing or invalid (source required); skipping skills init")
            return
        skills_tool = SkillsTool(skill_registry=source)
        self.tools.append(skills_tool)
        self._excluded_tool_ids.add(skills_tool.id)

    def _apply_skills_to_prompt(self) -> None:
        """Set skills block and tool_description on the prompt manager after _init_prompt_blocks()."""
        source = self.skills.source
        if source is None:
            return
        metadata = self.skills.get_skills_metadata()
        sandbox_base = normalize_sandbox_skills_base_path(getattr(source, "sandbox_skills_base_path", None))
        skills_summary = self._format_skills_summary(
            metadata, sandbox_skills_base_path=sandbox_base if sandbox_base else None
        )
        if skills_summary and ("{% raw %}" not in skills_summary) and ("{% endraw %}" not in skills_summary):
            skills_summary = f"{{% raw %}}{skills_summary}{{% endraw %}}"
        self.system_prompt_manager.set_block("skills", skills_summary)
        self.system_prompt_manager.set_initial_variable("tool_description", self.tool_description)
        if sandbox_base:
            self.system_prompt_manager.set_initial_variable("sandbox_skills_base_path", sandbox_base)
        logger.info(
            f"Agent {self.name} - {self.id}: initialized with {len(metadata)} skills "
            f"(source={source.__class__.__name__})"
        )

    def _format_skills_summary(self, metadata: list[SkillMetadata], sandbox_skills_base_path: str | None = None) -> str:
        """Format skills summary for prompt.

        When sandbox_skills_base_path is set (caller must pass an already-normalized path or None),
        each line includes the path to read the skill in the sandbox so the agent can go straight
        to SandboxShellTool without calling SkillsTool list.
        """
        if not metadata:
            return ""

        base = sandbox_skills_base_path or ""
        lines = []
        for skill in metadata:
            if base:
                skill_path = f"{base}/{skill.name}/SKILL.md"
                lines.append(f"- **{skill.name}**: {skill.description} — read: `{skill_path}`")
            else:
                lines.append(f"- **{skill.name}**: {skill.description}")
        return "\n".join(lines)

    def set_block(self, block_name: str, content: str):
        """Adds or updates a prompt block."""
        self.system_prompt_manager.set_block(block_name, content)

    def set_prompt_variable(self, variable_name: str, value: Any):
        """Sets or updates a prompt variable."""
        self.system_prompt_manager.set_variable(variable_name, value)

    def _prepare_metadata(self, input_data: AgentInputSchema) -> dict:
        """
        Prepare metadata from input data.

        Args:
            input_data: Agent input schema containing user information

        Returns:
            dict: Processed metadata
        """
        custom_metadata = input_data.metadata.copy()

        # Clean up any leaked fields
        if "files" in custom_metadata:
            del custom_metadata["files"]
        if "images" in custom_metadata:
            del custom_metadata["images"]
        if "videos" in custom_metadata:
            del custom_metadata["videos"]
        if "tool_params" in custom_metadata:
            del custom_metadata["tool_params"]

        if input_data.user_id:
            custom_metadata["user_id"] = input_data.user_id
        if input_data.session_id:
            custom_metadata["session_id"] = input_data.session_id

        return custom_metadata

    def transform_input(self, input_data: dict, depends_result: dict[Any, Any], **kwargs) -> dict:
        """Transform as usual, and resolve any tool selectors while the dependencies are in scope.

        A tool called by an agent has no dependencies of its own, so its selector is resolved here
        instead — against everything the flow offered this node. Resolving now rather than at tool
        call time means `$.<node_id>.output.x` works even when this agent's own selector narrows
        its input, and only the selected values are kept.
        """
        self._tool_input_overrides = self._resolve_tool_input_overrides(input_data, depends_result)
        return super().transform_input(input_data=input_data, depends_result=depends_result, **kwargs)

    def _resolve_tool_input_overrides(
        self, input_data: dict, depends_result: dict[Any, Any] | None
    ) -> dict[str, dict[str, Any]]:
        """Run each tool's own selector over this node's input, keeping just what it names.

        The source is assembled locally and dropped on return — an upstream retriever's documents
        are read through, never stored. ``None`` results are discarded so an unmatched path leaves
        the parameter unset and the tool's own default stands.
        """
        targets = [node for tool in self.tools for node in (tool, getattr(tool, "agent", None)) if node is not None]
        targets = [node for node in targets if node.input_transformer.path or node.input_transformer.selector]
        if not targets:
            return {}

        source = dict(input_data) | {
            key: {"status": result.status.value, "output": result.output}
            for key, result in (depends_result or {}).items()
        }

        overrides: dict[str, dict[str, Any]] = {}
        for node in targets:
            try:
                resolved = node.transform(source, node.input_transformer)
            except Exception as e:
                logger.warning(f"Agent {self.name} - {self.id}: input_transformer of '{node.name}' failed: {e}")
                continue
            if isinstance(resolved, dict):
                overrides[node.id] = {key: value for key, value in resolved.items() if value is not None}
        return overrides

    def _clear_todos_file(self) -> None:
        """Delete the persisted todos file and reset in-memory todo state.

        Invoked unconditionally from execute()'s finally block.
        Failures are logged but never propagate — cleanup must not break the agent run.
        """
        try:
            # Use _runtime_tools, not self.tools, so a borrowed shared sandbox's TodoWriteTool
            # (delivered via the _shared_sandbox_tools overlay) also gets cleared — otherwise its
            # workdir keeps stale todos for the next run.
            for tool in self._runtime_tools:
                if isinstance(tool, TodoWriteTool):
                    tool.clear()
            if getattr(self, "state", None) is not None:
                self.state.update_todos([])
        except Exception as e:
            logger.warning(f"Agent {self.name} - {self.id}: todo cleanup failed: {e}")

    def execute(
        self,
        input_data: AgentInputSchema,
        input_message: Message | VisionMessage | None = None,
        config: RunnableConfig | None = None,
        **kwargs,
    ) -> dict[str, Any]:
        """
        Executes the agent with the given input data.
        """
        self.reset_run_state()
        self._keep_uploads_within_conversation((input_data.user_id, input_data.session_id))

        config = ensure_config(config)
        self.run_on_node_execute_run(config.callbacks, **kwargs)

        custom_metadata = self._prepare_metadata(input_data)
        self._current_call_context = {
            "user_id": input_data.user_id,
            "session_id": input_data.session_id,
            "metadata": custom_metadata,
        }

        standard_fields = set(AgentInputSchema.model_fields.keys())
        extra_fields = input_data.model_dump(exclude=standard_fields)
        run_text = input_message
        if run_text is None and self.input_message is None:
            run_text = Message(role=MessageRole.USER, content=input_data.input)
        message = run_text or self.input_message
        if isinstance(message, Message) and message.static:
            input_message = message.model_copy()
        elif isinstance(run_text, Message):
            input_message = run_text.model_copy(update={"content": _fill_field_names(run_text.content, extra_fields)})
        elif run_text is not None:
            # A vision message passed with a run keeps the template renderer: an address may take bytes from a field.
            input_message = run_text.format_message(**extra_fields) if extra_fields else run_text.model_copy()
        else:
            # Also for a static vision message: static freezes its text only, and its addresses are still filled.
            input_message = self.input_message.format_message(input=input_data.input, **extra_fields)
        input_message.static = True

        use_memory = self.memory and (input_data.user_id or input_data.session_id)

        ltm_tools = self._build_long_term_memory_tools(input_data)
        if ltm_tools:
            logger.info(
                "Agent %s - %s: attached %d long-term memory tools (%s)",
                self.name,
                self.id,
                len(ltm_tools),
                ", ".join(t.name for t in ltm_tools),
            )
        run_tools = ltm_tools + self._build_memory_store_tool(input_data)
        # Always set — a sub-agent without LTM would otherwise inherit the
        # parent's overlay via `ContextAwareThreadPoolExecutor`.
        ltm_token = _run_extra_tools.set(run_tools)
        my_run_key = f"{self.sanitize_tool_name(self.name) or 'agent'}-{uuid4().hex[:8]}"
        agent_run_token = _current_agent_run.set(my_run_key)
        hook_ctx = self._new_hook_context(input_data, custom_metadata, config)
        hook_ctx_token = current_hook_ctx.set(hook_ctx)
        hook_contexts_token = _agent_hook_contexts.set({**_agent_hook_contexts.get(), id(self): hook_ctx})
        self._warn_about_unknown_hook_tools()
        # Session/borrow setup lives INSIDE the try so the finally always resets the ContextVars and
        # releases any borrowed view, even if setup raises. Tokens stay None until each set succeeds.
        # Capture any view already active on this instance so a nested execute() restores it rather
        # than clearing the outer run's view.
        shared_session_token = None
        sandbox_overlay_token = None
        prev_shared_view = self._shared_sandbox_view
        try:
            shared_session_token = self._maybe_enter_shared_session(kwargs)
            # Always set the overlay (even to None, for non-borrowers) so a nested subagent does not
            # inherit this agent's overlay via ContextAwareThreadPoolExecutor.
            sandbox_overlay_token = _shared_sandbox_tools.set(self._maybe_borrow_shared_sandbox())
            if use_memory and not self.is_resumed:
                history_messages = self._retrieve_memory(input_data)
                if len(history_messages) > 0:
                    history_messages.insert(
                        0,
                        Message(
                            role=MessageRole.SYSTEM,
                            content="Below is the previous conversation history. "
                            "Use this context to inform your response.",
                            static=True,
                        ),
                    )
            else:
                history_messages = None

            images = []
            videos = []
            for item in input_data.images or []:
                if not isinstance(item, str) and is_video_file(item):
                    videos.append(item)
                else:
                    images.append(item)
            for item in input_data.videos or []:
                if not isinstance(item, str) and is_image_file(item):
                    images.append(item)
                else:
                    videos.append(item)

            other_files = []
            has_workspace = bool(self.sandbox_backend or self.file_store_backend)
            for file in input_data.files or []:
                if is_image_file(file):
                    images.append(file)
                    # The model sees it, and code and file tools need the file too. Media the model cannot
                    # take is added to the files further down.
                    if has_workspace and self.llm.is_vision_supported:
                        other_files.append(file)
                elif is_video_file(file):
                    videos.append(file)
                    if has_workspace and self.llm.is_video_input_supported:
                        other_files.append(file)
                else:
                    other_files.append(file)

            media_url_references = []

            if videos and not self.llm.is_video_input_supported:
                logger.warning(
                    "Agent %s - %s: LLM '%s' does not support video input; treating %d video "
                    "attachment(s) as generic files instead.",
                    self.name, self.id, self.llm.model, len(videos),
                )
                for index, video in enumerate(videos):
                    self._append_unsupported_media_attachment(
                        video, other_files, media_url_references, media_type="video", index=index
                    )
                videos = []

            if images and not self.llm.is_vision_supported:
                logger.warning(
                    "Agent %s - %s: LLM '%s' does not support vision input; treating %d image "
                    "attachment(s) as generic files instead.",
                    self.name, self.id, self.llm.model, len(images),
                )
                for index, image in enumerate(images):
                    self._append_unsupported_media_attachment(
                        image, other_files, media_url_references, media_type="image", index=index
                    )
                images = []

            if media_url_references:
                input_message = self._inject_attached_media_references_into_message(
                    input_message, media_url_references
                )

            if other_files:
                normalized_files = self._ensure_named_files(other_files)
                file_paths = []
                if self.sandbox_backend:
                    file_paths = self._upload_files_to_sandbox(normalized_files)
                else:
                    if not self.file_store_backend:
                        self._setup_in_memory_file_store_and_tools()
                    if self.file_store_backend:
                        file_paths = self._upload_files_to_file_store(normalized_files)
                input_message = self._inject_attached_files_into_message(
                    input_message, normalized_files, file_paths=file_paths
                )

            run_tools.extend(self._build_artifact_tool(input_data))

            if images or videos:
                input_message = self._inject_attached_media_into_message(input_message, images=images, videos=videos)

            if input_data.tool_params:
                kwargs["tool_params"] = input_data.tool_params

            run_tools.extend(self._list_per_run_mcp_tools(kwargs.get("tool_params")))

            self.system_prompt_manager.update_variables(dict(input_data))
            kwargs = kwargs | {"parent_run_id": kwargs.get("run_id")}
            kwargs.pop("run_depends", None)

            hook_blocked: HookAnswerException | None = None
            self._pinned_input = None
            try:
                try:
                    input_message = self._apply_input_hooks(input_message, config, **kwargs)
                    self._apply_input_hooks_to_context(input_data, config, **kwargs)
                    result = self._run_agent(input_message, history_messages, config=config, **kwargs)
                    result = self._run_hooks(HookPoint.ON_OUTPUT, result, config, **kwargs).value
                except HookAnswerException as blocked:
                    hook_blocked, result = blocked, blocked.message
                if self.streaming.enabled and not _hold_answer_stream.get() and (
                    hook_blocked or self._buffers_final_answer()
                ):
                    self.stream_content(
                        content=self._answer_as_text(result), source=self.name, step="answer", config=config, **kwargs
                    )
            except CanceledException:
                if use_memory:
                    try:
                        self._save_history_to_memory(custom_metadata)
                    except Exception as save_error:
                        logger.error(
                            f"Agent {self.name} - {self.id}: failed to save history to memory "
                            f"after cancel: {save_error}",
                        )
                        try:
                            self._append_user_input_to_memory(custom_metadata)
                        except Exception as save_error2:
                            logger.error(
                                f"Agent {self.name} - {self.id}: also failed to save user input "
                                f"after cancel: {save_error2}",
                            )
                raise
            except RunPausedException:
                raise
            except Exception:
                if use_memory:
                    try:
                        self._append_user_input_to_memory(custom_metadata)
                    except Exception as save_error:
                        logger.error(
                            f"Agent {self.name} - {self.id}: failed to save user input to memory "
                            f"after agent error: {save_error}",
                        )
                raise
            finally:
                self._current_call_context = None
                self._clear_todos_file()

            memory_result = result
            if not hook_blocked:
                for transform in current_hook_ctx.get().memory_transforms:
                    memory_result = transform(memory_result)
            if use_memory and not (hook_blocked and hook_blocked.point == HookPoint.ON_INPUT.value):
                try:
                    self._save_history_to_memory(
                        custom_metadata,
                        final_output=memory_result,
                        answer_rewritten=bool(hook_blocked or self.hooks or current_hook_ctx.get().hooks),
                    )
                except Exception as save_error:
                    logger.error(
                        "Agent %s - %s: failed to save history to memory: %s",
                        self.name,
                        self.id,
                        save_error,
                    )

            execution_result = {
                "content": result,
            }
            execution_result["blocked"] = hook_blocked is not None
            if hook_blocked is not None:
                execution_result["blocked_by"] = hook_blocked.hook

            requested_paths = None if hook_blocked else getattr(self, "_requested_output_files", None)

            if self.file_store_backend and requested_paths:
                try:
                    stored_files = self.file_store_backend.list_files_bytes(requested_paths)
                except Exception as e:
                    logger.warning(f"Agent {self.name} - {self.id}: failed to collect files from file store: {e}")
                    stored_files = []
                if stored_files:
                    execution_result["files"] = stored_files
                    logger.info(
                        f"Agent {self.name} - {self.id}: "
                        f"returning {len(stored_files)} requested file(s) from file store"
                    )

            if self.sandbox_backend and requested_paths:
                try:
                    sandbox_files = self.sandbox_backend.collect_files(file_paths=requested_paths)
                except SandboxFileCollectionError as e:
                    logger.error(f"Agent {self.name} - {self.id}: {e}")
                    sandbox_files = e.files
                    # The answer was written before the download and may say the files are attached.
                    if isinstance(execution_result["content"], str) and self.response_format is None:
                        names = ", ".join(path.rsplit("/", 1)[-1] for path in e.failed_paths)
                        execution_result["content"] += f"\n\nThese files could not be retrieved: {names}"
                except Exception as e:
                    logger.warning(f"Agent {self.name} - {self.id}: failed to collect files from sandbox: {e}")
                    sandbox_files = []
                if sandbox_files:
                    existing_files = execution_result.get("files", [])
                    execution_result["files"] = existing_files + sandbox_files
                    logger.info(
                        f"Agent {self.name} - {self.id}: "
                        f"returning {len(sandbox_files)} requested file(s) from sandbox"
                    )

            if self._run_artifacts:
                execution_result["artifacts"] = list(self._run_artifacts.values())

            self._maybe_surface_live_view(execution_result, shared_session_token)
            return execution_result
        finally:
            if sandbox_overlay_token is not None:
                _shared_sandbox_tools.reset(sandbox_overlay_token)
            self._release_shared_sandbox_view(restore_to=prev_shared_view)
            self._teardown_shared_browser(shared_session_token)
            _run_extra_tools.reset(ltm_token)
            _current_agent_run.reset(agent_run_token)
            current_hook_ctx.reset(hook_ctx_token)
            _agent_hook_contexts.reset(hook_contexts_token)
            self._exit_shared_session(shared_session_token)

    def retrieve_conversation_history(
        self,
        user_query: str = None,
        user_id: str = None,
        session_id: str = None,
        limit: int = None,
        strategy: MemoryRetrievalStrategy = MemoryRetrievalStrategy.ALL,
    ) -> list[Message]:
        """
        Retrieves conversation history for the agent using the specified strategy.

        Args:
            user_query: Current user input to find relevant context (for RELEVANT/HYBRID strategies)
            user_id: Optional user identifier
            session_id: Optional session identifier
            limit: Maximum number of messages to return (defaults to memory_limit)
            strategy: Which retrieval strategy to use (ALL, RELEVANT, or HYBRID)

        Returns:
            List of messages forming a valid conversation context
        """
        if not self.memory or not (user_id or session_id):
            return []

        filters = {}
        if user_id:
            filters["user_id"] = user_id
        if session_id:
            filters["session_id"] = session_id

        limit = limit or self.memory_limit

        if strategy == MemoryRetrievalStrategy.RELEVANT and not user_query:
            logger.warning("RELEVANT strategy selected but no user_query provided - falling back to ALL")
            strategy = MemoryRetrievalStrategy.ALL

        conversation = self.memory.get_agent_conversation(
            query=user_query,
            limit=limit,
            filters=filters,
            strategy=strategy,
        )
        return conversation

    def _retrieve_memory(self, input_data: AgentInputSchema) -> list[Message]:
        """
        Args:
            input_data: Agent input schema containing user information

        Returns:
            list[Message]: List of messages forming a valid conversation context
        Retrieves memory messages when user_id and/or session_id are provided.
        """
        history_messages = self.retrieve_conversation_history(
            user_query=input_data.input,
            user_id=input_data.user_id,
            session_id=input_data.session_id,
            strategy=self.memory_retrieval_strategy,
        )
        logger.info("Agent %s - %s: retrieved %d messages from memory", self.name, self.id, len(history_messages))
        return history_messages

    def _build_long_term_memory_tools(self, input_data: "AgentInputSchema") -> list[Node]:
        """Construct per-run long-term-memory tools, or [] when LTM is off/absent.

        Raises if LTM is enabled but `input_data.user_id` is missing — the prompt
        already advertises tool blocks at that point, so silently dropping the
        tools would leave the LLM with an empty `tool_description`.
        """
        if self.long_term_memory is None or not self.long_term_memory.enabled:
            return []
        user_id = getattr(input_data, "user_id", None)
        if not user_id:
            raise ValueError(
                "long_term_memory is enabled but input_data.user_id is missing; "
                "pass user_id or disable long_term_memory for this call"
            )
        from dynamiq.nodes.tools.long_term_memory import build_long_term_memory_tools

        tools = build_long_term_memory_tools(
            backend=self.long_term_memory.backend,
            user_id=user_id,
        )
        for tool in tools:
            tool.is_optimized_for_agents = True
        return tools

    def _build_memory_store_tool(self, input_data: "AgentInputSchema") -> list[Node]:
        """Construct the per-run memory-store tool, or [] when no store is configured.

        Per run like the LTM tools, so the run's ``user_id`` is bound into the instance -- one agent
        object serves concurrent runs, and a shared tool would read the wrong tenant's memories.
        A missing ``user_id`` is fine here: a single-tenant store has nothing to scope to.
        """
        if not self.memory_store_backend:
            return []
        return [
            MemoryStoreTool(
                backend=self.memory_store_backend,
                write_enabled=self.memory_store.write_enabled,
                user_id=getattr(input_data, "user_id", None),
            )
        ]

    def _build_artifact_tool(self, input_data: "AgentInputSchema") -> list[Node]:
        """Construct the per-run artifact tool, or [] when artifacts are not enabled."""
        if not (self.artifacts and self.artifacts.enabled):
            return []
        if not self.artifacts_backend:
            logger.warning(
                f"Agent {self.name} - {self.id}: artifacts move as files, but this run has neither a sandbox nor "
                "a file store, so the artifact tool is not added. Enable one to publish artifacts."
            )
            return []
        from dynamiq.nodes.tools.artifact_tool import ArtifactTool

        return [
            ArtifactTool(
                backend=self.artifacts_backend,
                workspace=self.sandbox_backend or self.file_store_backend,
                user_id=getattr(input_data, "user_id", None),
            )
        ]

    def _is_input_output_trace_message(self, message: Message) -> bool:
        """Return True when a message is an internal ReAct/tool-trace entry."""
        content = message.content.strip()

        if message.role == MessageRole.USER:
            return content.startswith("Observation:")

        if message.role == MessageRole.TOOL:
            return True

        if message.role == MessageRole.ASSISTANT:
            # In function calling the final answer is itself a tool call, made before the on_output hooks ran.
            if content.startswith("Thought:") or content.startswith("Function call:") or message.tool_calls:
                return True

            if self.inference_mode == InferenceMode.STRUCTURED_OUTPUT:
                try:
                    parsed_content = json.loads(content, strict=False)
                except (TypeError, ValueError):
                    parsed_content = None

                return isinstance(parsed_content, dict) and {"thought", "action"}.issubset(parsed_content)

            if self.inference_mode == InferenceMode.XML:
                return "<thought" in content and ("<action" in content or "<answer" in content)

        return False

    def _input_output_history(
        self,
        metadata: dict,
        snapshot_messages: list[Message],
        final_output: Any | None = None,
    ) -> list[Message]:
        """Return conversation history with internal trace removed.

        INPUT_OUTPUT mode is still snapshot-based: it rewrites the scoped memory
        slice with the current prompt state. The difference from FULL mode is that
        only user/assistant conversation turns are preserved while intermediate
        ReAct/tool messages are dropped.
        """
        history: list[Message] = []
        for message in snapshot_messages:
            if self._is_input_output_trace_message(message):
                continue
            history.append(
                Message(
                    role=message.role,
                    content=message.content,
                    metadata=metadata.copy(),
                    tool_calls=getattr(message, "tool_calls", None),
                    tool_call_id=getattr(message, "tool_call_id", None),
                    name=getattr(message, "name", None),
                )
            )

        if final_output is not None:
            final_output_text = str(final_output)
            if final_output_text:
                if history and history[-1].role == MessageRole.ASSISTANT:
                    history[-1] = Message(
                        role=MessageRole.ASSISTANT,
                        content=final_output_text,
                        metadata=metadata.copy(),
                    )
                else:
                    history.append(
                        Message(
                            role=MessageRole.ASSISTANT,
                            content=final_output_text,
                            metadata=metadata.copy(),
                        )
                    )
        return history

    @classmethod
    def _with_final_output(
        cls,
        metadata: dict,
        snapshot_messages: list[Message],
        final_output: Any | None,
    ) -> list[Message]:
        """Make the trailing assistant turn carry ``final_output`` (FULL save mode).

        ``final_output`` is the answer after on_output hooks / memory transforms, while
        the prompt still holds the raw model message (and, for function calling, the
        ``provide_final_answer`` call plus its stub results). Swap that tail for a plain
        assistant message so blocked or masked content never reaches memory.
        """
        text = cls._answer_as_text(final_output) if final_output is not None else ""
        if not text:
            return snapshot_messages

        end = len(snapshot_messages)
        while (
            end > 0
            and snapshot_messages[end - 1].role == MessageRole.TOOL
            and getattr(snapshot_messages[end - 1], "name", None) == "provide_final_answer"
        ):
            end -= 1
        if end > 0 and snapshot_messages[end - 1].role == MessageRole.ASSISTANT:
            end -= 1
        return snapshot_messages[:end] + [
            Message(role=MessageRole.ASSISTANT, content=text, metadata=metadata.copy())
        ]

    def _fallback_input_output_pair(
        self,
        metadata: dict,
        snapshot_messages: list[Message],
        final_output: Any | None = None,
    ) -> list[Message]:
        """Return the current user input and the latest assistant response.

        This fallback path is used when scoped snapshot replacement is not
        available. It must not apply ReAct trace filtering to assistant
        messages in FULL mode, otherwise final assistant turns starting with
        ``Thought:`` are silently lost.
        """
        pair: list[Message] = []

        if self._pinned_input is not None:
            pair.append(
                Message(
                    role=MessageRole.USER,
                    content=extract_message_text(self._pinned_input),
                    metadata=metadata.copy(),
                )
            )

        assistant_content = str(final_output) if final_output is not None else None
        if assistant_content == "":
            assistant_content = None

        if assistant_content is None:
            last_assistant = next(
                (m for m in reversed(snapshot_messages) if m.role == MessageRole.ASSISTANT),
                None,
            )
            if last_assistant is not None:
                assistant_content = (
                    self._extract_final_answer_from_tool_calls(last_assistant) or last_assistant.content
                )

        if assistant_content is not None:
            pair.append(
                Message(
                    role=MessageRole.ASSISTANT,
                    content=assistant_content,
                    metadata=metadata.copy(),
                )
            )

        return pair

    @staticmethod
    def _extract_final_answer_from_tool_calls(message: Message) -> str | None:
        """Return the ``answer`` field from a ``provide_final_answer`` tool_call.

        Used by the 2-message fallback so FUNCTION_CALLING runs that never
        produced a ``final_output`` still persist the real answer text
        instead of the placeholder ``content`` string the agent loop wrote
        next to the tool_call.
        """
        if not message.tool_calls:
            return None
        for call in message.tool_calls:
            fn = call.get("function") or {}
            if fn.get("name") != "provide_final_answer":
                continue
            args = fn.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    return None
            if isinstance(args, dict):
                answer = args.get("answer")
                if isinstance(answer, str) and answer.strip():
                    return answer
        return None

    def _save_history_to_memory(
        self,
        metadata: dict,
        final_output: Any | None = None,
        answer_rewritten: bool = True,
    ) -> None:
        """Snapshot prompt state into memory for current user/session scope.

        ``answer_rewritten`` tells FULL mode whether ``final_output`` may differ from the model's own final
        message (hooks or memory transforms ran); when False the prompt's final message is stored as is.

        Replaces only the messages matching current ``user_id``/``session_id``
        filters. What gets written depends on ``memory.save_mode``: FULL stores
        every non-system message (incl. tool calls/observations); INPUT_OUTPUT
        stores only the user input and final assistant response.

        Args:
            metadata: Metadata dict forwarded to each ``memory.add`` call.
        """
        user_id = metadata.get("user_id")
        session_id = metadata.get("session_id")
        if not user_id and not session_id:
            logger.warning(
                f"Agent {self.name} - {self.id}: skipping memory snapshot save "
                f"because at least one of user_id or session_id is required",
            )
            return

        fully_scoped = bool(user_id and session_id)

        if getattr(self, "inference_mode", None) == InferenceMode.FUNCTION_CALLING:
            sanitized_dicts = BaseLLM._sanitize_fc_messages([m.to_dict() for m in self._prompt.messages])
            source_messages = Prompt.deserialize_messages(sanitized_dicts)
        else:
            source_messages = self._prompt.messages

        raw_snapshot_messages: list[Message] = []
        for msg in source_messages:
            if msg.role == MessageRole.SYSTEM:
                continue
            raw_snapshot_messages.append(
                Message(
                    role=msg.role,
                    content=extract_message_text(msg),
                    metadata=metadata.copy(),
                    tool_calls=getattr(msg, "tool_calls", None),
                    tool_call_id=getattr(msg, "tool_call_id", None),
                    name=getattr(msg, "name", None),
                )
            )

        if not fully_scoped:
            logger.info(
                f"Agent {self.name} - {self.id}: only one of user_id/session_id provided, "
                "using append-only save to avoid cross-scope data loss.",
            )
            self._append_fallback_messages(metadata, raw_snapshot_messages, final_output=final_output)
            return

        snapshot_messages = raw_snapshot_messages
        if self.memory.save_mode == MemorySaveMode.INPUT_OUTPUT:
            snapshot_messages = self._input_output_history(metadata, snapshot_messages, final_output=final_output)
        elif answer_rewritten:
            snapshot_messages = self._with_final_output(metadata, snapshot_messages, final_output)

        saved = len(snapshot_messages)
        scope_filters = {"user_id": user_id, "session_id": session_id}
        try:
            self.memory.replace_messages(filters=scope_filters, messages=snapshot_messages)
        except NotImplementedError:
            logger.warning(
                f"Agent {self.name} - {self.id}: backend does not support scoped delete, "
                "falling back to appending user input and assistant response.",
            )
            self._append_fallback_messages(metadata, raw_snapshot_messages, final_output=final_output)
            return

        logger.info(
            f"Agent {self.name} - {self.id}: saved {saved} message(s) to memory",
        )

    def _append_user_input_to_memory(self, metadata: dict) -> None:
        """Append only the user input to memory (used on agent failure).

        Unlike ``_save_history_to_memory`` this never deletes existing data,
        making it safe to call when the agent errored before producing a response.
        """
        if self._pinned_input is None:
            return
        pinned_content = extract_message_text(self._pinned_input)
        self.memory.add(role=MessageRole.USER, content=pinned_content, metadata=metadata.copy())
        logger.info(f"Agent {self.name} - {self.id}: saved user input to memory after agent error")

    def _append_fallback_messages(
        self,
        metadata: dict,
        snapshot_messages: list[Message],
        final_output: Any | None = None,
    ) -> None:
        """Append only the user input and last assistant response to memory (safe fallback)."""
        pair = self._fallback_input_output_pair(metadata, snapshot_messages, final_output=final_output)
        for m in pair:
            self.memory.add(role=m.role, content=m.content, metadata=m.metadata)
        logger.info(f"Agent {self.name} - {self.id}: saved {len(pair)} message(s) to memory (fallback)")

    def _run_llm(
        self, messages: list[Message | VisionMessage], config: RunnableConfig | None = None, **kwargs
    ) -> RunnableResult:
        """Runs the LLM with a given prompt and handles streaming or full responses.

        Args:
            messages (list[Message | VisionMessage]): Input messages for llm.
            config (Optional[RunnableConfig]): Configuration for the runnable.
            kwargs: Additional keyword arguments.

        Returns:
            RunnableResult: Generated response.
        """
        try:
            check_cancellation(config)
            _model_output_rewritten.set(False)
            messages = self._run_hooks(HookPoint.BEFORE_MODEL, messages, config, **kwargs).value
            usage_collector = None
            llm_config = config
            if getattr(self, "max_total_tokens", None) is not None or getattr(self, "max_cost_usd", None) is not None:
                from dynamiq.callbacks import BaseCallbackHandler

                captured: list[dict[str, Any]] = []

                class _UsageCaptureHandler(BaseCallbackHandler):
                    def on_node_execute_run(self, serialized, **cb_kwargs):
                        if (u := cb_kwargs.get("usage_data")) is not None:
                            captured.append(u if isinstance(u, dict) else u.model_dump())

                usage_collector = captured
                base_callbacks = list(config.callbacks) if config and config.callbacks else []
                llm_config = (
                    config.model_copy(update={"callbacks": [*base_callbacks, _UsageCaptureHandler()]})
                    if config is not None
                    else RunnableConfig(callbacks=[_UsageCaptureHandler()])
                )
            llm_result = self.llm.run(
                input_data={},
                config=llm_config,
                prompt=Prompt(messages=messages),
                run_depends=deepcopy(self._run_depends),
                **kwargs,
            )
            if (recorder := getattr(self, "_record_llm_usage", None)) is not None:
                recorder(llm_result, usage_collector)
            self._run_depends = [NodeDependency(node=self.llm).to_dict(for_tracing=True)]
            if llm_result.status == RunnableStatus.CANCELED:
                raise CanceledException()
            if llm_result.status != RunnableStatus.SUCCESS:
                error_message = f"LLM '{self.llm.name}' failed: {llm_result.error.message}"
                raise ValueError(error_message)

            hook_runner = self._hook_runner()
            if hook_runner.has(HookPoint.AFTER_MODEL):
                hooked_output = hook_runner.run(
                    HookPoint.AFTER_MODEL, current_hook_ctx.get() or HookContext(), deepcopy(llm_result.output)
                ).value
                if hooked_output != llm_result.output:
                    llm_result.output = hooked_output
                    _model_output_rewritten.set(True)

            return llm_result

        except Exception:
            raise

    def stream_content(
        self,
        content: str | dict,
        source: str,
        step: str,
        config: RunnableConfig | None = None,
        **kwargs,
    ) -> str | dict:
        """
        Streams data.

        Args:
            content (str | dict): Data that will be streamed.
            source (str): Source of the content.
            step (str): Description of the step.
            config (Optional[RunnableConfig]): Configuration for the runnable.
            **kwargs: Additional keyword arguments.

        Returns:
            str | dict: Streamed data.
        """
        if not isinstance(source, str):
            raise ValueError(
                f"stream_content source parameter must be a string, got {type(source).__name__}: {source}. "
                f"This likely indicates incorrect parameter passing from the calling code."
            )

        return self.stream_response(content=content, source=source, step=step, config=config, **kwargs)

    def stream_response(
        self, content: str | dict, source: str, step: str, config: RunnableConfig | None = None, **kwargs
    ):
        if not isinstance(source, str):
            raise ValueError(
                f"stream_response source parameter must be a string, got {type(source).__name__}: {source}. "
                f"This likely indicates a parameter ordering issue in the calling code."
            )

        response_for_stream = StreamChunk(
            choices=[StreamChunkChoice(delta=StreamChunkChoiceDelta(content=content, source=source, step=step))]
        )

        self.run_on_node_execute_stream(
            callbacks=config.callbacks,
            chunk=response_for_stream.model_dump(),
            **kwargs,
        )
        return content

    def _run_agent(
        self,
        input_message: Message | VisionMessage,
        history_messages: list[Message] | None = None,
        config: RunnableConfig | None = None,
        **kwargs,
    ) -> str:
        """Runs the agent with the generated prompt and handles exceptions."""
        formatted_prompt = self.generate_prompt()
        system_message = Message(role=MessageRole.SYSTEM, content=formatted_prompt)
        if history_messages:
            self._prompt.messages = [system_message, *history_messages, input_message]
        else:
            self._prompt.messages = [system_message, input_message]

        self._pinned_input = input_message

        llm_result = self._run_llm(self._prompt.messages, config=config, **kwargs).output["content"]
        self._prompt.messages.append(Message(role=MessageRole.ASSISTANT, content=llm_result))

        if self.streaming.enabled:
            return self.stream_content(
                content=llm_result,
                source=self.name,
                step="answer",
                config=config,
                **kwargs,
            )
        return llm_result

    def _unknown_tool_message(self, action: str) -> str:
        """What the model is told when it calls a tool it was not offered."""
        if not (names := list(self.tool_by_names)):
            return f"Unknown tool: {action}. No tools are available; give your final answer."
        return (
            f"Unknown tool: {action}. Call one of the available tools by its exact name ({', '.join(names)}), "
            "or give your final answer."
        )

    def _apply_tool_input_transformer(self, tool: Node, tool_input: dict) -> bool:
        """Merge what this tool's selector resolved to into the arguments the model produced.

        Merged rather than replacing (the usual Node behavior for a transformer), because here the
        input *is* the tool call: replacing it would mean re-listing every parameter the model is
        allowed to send. Returns whether the tool declares a transformer, so the caller can stop
        ``run_sync`` from applying it a second time.
        """
        if not (tool.input_transformer.path or tool.input_transformer.selector):
            return False

        injected = self._tool_input_overrides.get(tool.id, {})
        if injected:
            tool_input.update(injected)
            if self.verbose:
                logger.debug(f"Agent {self.name} - {self.id}: '{tool.name}' input_transformer set {injected}")
        return True

    def _apply_parameters(self, merged_input: dict, params: dict, source: str, debug_info: list = None):
        """Apply parameters from the specified source to the merged input."""
        if debug_info is None:
            debug_info = []
        for key, value in params.items():
            if key == MCP_HTTP_HEADERS_FIELD and isinstance(value, dict) and isinstance(merged_input.get(key), dict):
                # Merged by header name whatever its case, as for listing the tools: a dict merge keeps both
                # spellings, and the server then authenticates the call as whichever one it reads.
                merged_input[key] = merge_mcp_http_headers(merged_input[key], value) or {}
                debug_info.append(f"  - From {source}: Merged nested {key}")
            elif key in merged_input and isinstance(value, dict) and isinstance(merged_input[key], dict):
                merged_nested = merged_input[key].copy()
                merged_input[key] = deep_merge(value, merged_nested)
                debug_info.append(f"  - From {source}: Merged nested {key}")
            else:
                logged_value = TRACING_REDACTED_PLACEHOLDER if key in TRACING_REDACTED_KEYS else value
                merged_input[key] = value
                debug_info.append(f"  - From {source}: Set {key}={logged_value}")

    def _apply_tool_param_lookups(
        self,
        merged_input: dict,
        lookups: list[tuple[str, Any]],
        is_child_agent: bool,
        debug_info: list,
    ) -> None:
        """Apply matching tool_params dicts in order so later entries win on the same key.

        Server-level and tool-level entries both apply: owner first, then the tool. Nested
        ``ToolParams`` are left for the child-agent path and are not merged into this tool's input.
        """
        seen: set[int] = set()
        for source, value in lookups:
            if value is None:
                continue
            value_id = id(value)
            if value_id in seen:
                continue
            seen.add(value_id)
            if isinstance(value, ToolParams):
                if self.verbose:
                    detail = "will apply to child agent" if is_child_agent else "ignored for non-agent tool"
                    debug_info.append(f"  - From {source}: encountered nested ToolParams ({detail})")
            elif isinstance(value, dict):
                self._apply_parameters(merged_input, value, source, debug_info)

    def _list_per_run_mcp_tools(self, tool_params: ToolParams | dict | None) -> list[Node]:
        """List the tools of every ``discover_per_run`` MCP server for this run, with this run's headers.

        The tools go into the run's tool overlay rather than ``self.tools``, so concurrent runs of a
        shared agent each get what the server listed for their own headers.
        """
        servers = [server for server in self._mcp_servers if server.discover_per_run]
        if not servers:
            return []
        if isinstance(tool_params, dict):
            tool_params = ToolParams.model_validate(tool_params)
        tools: list[Node] = []
        for server in servers:
            tools.extend(server.get_run_tools(headers=self._mcp_run_headers(server, tool_params)))
        # A tool takes the flag from its server, which a workflow loaded with postponed init never marks: unmarked,
        # the model would read each result as a raw MCP dump, and its files would stay base64 in the text.
        for tool in tools:
            tool.is_optimized_for_agents = True
        return tools

    def _mcp_run_headers(self, server: MCPServer, tool_params: ToolParams | None) -> dict[str, Any] | None:
        """The ``mcp_http_headers`` this run passes for ``server``, layered the way tool calls layer them.

        ``global`` first, then ``by_name`` (only while no other MCP server has the same name, as for
        tool calls), then ``by_id``. A later layer wins on the same header.
        """
        if not tool_params:
            return None
        layers = [tool_params.global_params]
        if sum(1 for other in self._mcp_servers if other.name == server.name) == 1:
            layers.append(tool_params.by_name_params.get(server.name))
            layers.append(tool_params.by_name_params.get(self.sanitize_tool_name(server.name)))
        elif tool_params.by_name_params.get(server.name) or tool_params.by_name_params.get(
            self.sanitize_tool_name(server.name)
        ):
            logger.warning(
                f"Agent {self.name} - {self.id}: tool_params entry by_name[{server.name!r}] is ambiguous - "
                f"more than one MCP server is named {server.name!r}, so it is not used to list that server's "
                "tools. Rename the servers, or key the params by server id instead."
            )
        layers.append(tool_params.by_id_params.get(server.id))
        headers: dict[str, Any] | None = None
        for layer in layers:
            if isinstance(layer, dict) and isinstance(layer.get(MCP_HTTP_HEADERS_FIELD), dict):
                headers = merge_mcp_http_headers(headers, layer[MCP_HTTP_HEADERS_FIELD])
        return headers or None

    def _owner_server_name_is_unambiguous(self, owner: Any) -> bool:
        """Whether ``owner.name`` identifies exactly one MCP server among this run's tools.

        ``MCPServer.name`` defaults to ``"mcp"`` and nothing enforces uniqueness, so two servers
        left unrenamed answer to the same ``by_name`` key. Params keyed by that name would reach
        both — and ``mcp_http_headers`` carries a credential, so a header meant for one server
        would be sent to the other server's host. The name match is refused in that case; the
        server's id still selects it unambiguously.
        """
        owner_ids = {
            other.id
            for tool in self._runtime_tools
            if (other := getattr(tool, "_owner_server", None)) is not None and other.name == owner.name
        }
        return len(owner_ids) <= 1

    def _clone_tool_for_execution(
        self,
        tool: Node,
        config: RunnableConfig | None,
        *,
        clone: bool = True,
        override_source_ids: list[str] | None = None,
        target_id: str | None = None,
        keep_ids: frozenset[str] = frozenset(),
    ) -> tuple[Node, RunnableConfig]:
        """Prepare a tool for isolated execution: optionally clone, regenerate IDs (except ``keep_ids``), align config
        overrides."""
        base_config = ensure_config(config)
        if tool is None:
            logger.warning(f"Agent {self.name} - {self.id}: no tool to clone for execution.")
            return tool, base_config
        original_id = tool.id
        id_map: dict[str, set[str]] = {}
        if clone:
            try:
                tool = regenerate_node_ids(tool.clone(), id_map, keep_ids=keep_ids)
            except Exception as e:
                logger.warning(f"Agent {self.name} - {self.id}: failed to clone tool {tool.name}: {e}")
                return tool, base_config
        else:
            try:
                regenerate_node_ids(tool, id_map)
            except Exception as e:
                logger.warning(f"Agent {self.name} - {self.id}: failed to regenerate IDs for tool {tool.name}: {e}")
                return tool, base_config

        if target_id:
            tool.id = target_id

        try:
            lookup_ids = [original_id] + (override_source_ids or [])
            override = None
            for oid in lookup_ids:
                override = base_config.nodes_override.get(oid)
                if override:
                    break
            if override and tool.id != original_id:
                base_config = base_config.model_copy(deep=False)
                base_config.nodes_override[tool.id] = override

            if target_id and original_id in id_map:
                id_map[original_id] = {target_id}
            base_config = carry_mock_exclusions(base_config, id_map)
        except Exception as e:
            logger.warning(f"Agent {self.name} - {self.id}: failed to align config override for tool {tool.name}: {e}")

        return tool, base_config

    @staticmethod
    def _extract_file_paths_from_input(tool: Node, merged_input: dict[str, Any]) -> list[str] | None:
        """Extract file path references from map_from_storage fields in tool input.

        Scans the tool's input schema for fields tagged with ``map_from_storage``
        and collects any string values the LLM provided for those fields.

        Returns:
            List of file path strings, or None if no paths were found.
        """
        paths: list[str] = []
        for field_name, field in tool.input_schema.model_fields.items():
            if not (field.json_schema_extra and field.json_schema_extra.get("map_from_storage", False)):
                continue
            value = merged_input.get(field_name)
            if value is None:
                continue
            if isinstance(value, str):
                paths.append(value)
            elif isinstance(value, (list, tuple)):
                paths.extend(v for v in value if isinstance(v, str))
            elif isinstance(value, dict):
                paths.extend(v for v in value.values() if isinstance(v, str))
        return paths or None

    def _inject_files_into_tool(self, tool: Node, merged_input: dict[str, Any]) -> None:
        """Inject files from file store or sandbox into tool input when applicable.

        Sandbox files are only collected when the LLM explicitly references paths
        in ``map_from_storage`` fields.  Otherwise the file store is used, which
        means ``Python`` and ``PythonCodeExecutor`` tools always receive files
        from the file store (never from the sandbox).
        """
        if not tool.is_files_allowed:
            return

        # Wiring the store is independent of whether anything is in it: a
        # PythonCodeExecutor refuses to run without one, and the store is empty
        # on any run where the user uploaded no files — which is most of them.
        if isinstance(tool, PythonCodeExecutor) and not tool.file_store and self.file_store_backend:
            tool.file_store = self.file_store_backend
            logger.debug(f"Agent {self.name} - {self.id}: injected file_store into PythonCodeExecutor tool {tool.name}")

        file_paths = self._extract_file_paths_from_input(tool, merged_input)
        storage_fields = {
            name: field.json_schema_extra
            for name, field in tool.input_schema.model_fields.items()
            if field.json_schema_extra and field.json_schema_extra.get("map_from_storage", False)
        }
        # A field marked ``named_files_only`` holds what its tool uploads or sends on, so it gets the files the model
        # names in it and no others. Any other stored-file field the model leaves empty gets the whole store.
        takes_whole_store = isinstance(tool, Python) or any(
            merged_input.get(name) is None and not extra.get("named_files_only", False)
            for name, extra in storage_fields.items()
        )

        if self.sandbox_backend and file_paths:
            try:
                files = self.sandbox_backend.collect_files(file_paths=file_paths)
            except FileNotFoundError as e:
                if not _is_missing_file_error(e.__cause__ or e):
                    raise
                # A mistyped or not-yet-created path is the model's to fix, not a reason to end the run.
                raise ToolExecutionException(
                    f"{e}. Pass the path of a file that exists in the sandbox and call '{tool.name}' again.",
                    recoverable=True,
                ) from e
            files_map = {path: file for path, file in zip(file_paths, files)}
        elif self.file_store_backend and (takes_whole_store or file_paths):
            files = self.file_store_backend.list_files_bytes(None if takes_whole_store else file_paths)
            files_map = {getattr(f, "name", f"file_{id(f)}"): f for f in files}
            if takes_whole_store:
                # The outputs the agent kept whole are the model's to read, not files for a tool to work on.
                files = [f for path, f in files_map.items() if not path.startswith(f"{TOOL_OUTPUT_FOLDER}/")]
        else:
            return

        if not files_map:
            return

        for field_name, extra in storage_fields.items():
            value = merged_input.get(field_name)
            if value is None:
                if files and not extra.get("named_files_only", False):
                    merged_input[field_name] = files
            elif isinstance(value, dict):
                merged_input[field_name] = {
                    k: files_map.get(v, v) if isinstance(v, str) else v for k, v in value.items()
                }
            elif isinstance(value, (list, tuple)):
                merged_input[field_name] = [files_map.get(v, v) if isinstance(v, str) else v for v in value]
            elif isinstance(value, str):
                merged_input[field_name] = files_map.get(value, value)

        if isinstance(tool, Python) and files:
            merged_input["files"] = files

    def _own_hook_pairs(self) -> list[tuple[str, Hook]]:
        """``(state key, hook)``: the key is the hook's name and its rank among the hooks of that name, not its list
        position, so adding a hook of another name between a pause and its resume keeps every saved state."""
        seen: dict[str, int] = {}
        pairs = []
        for hook in self.hooks:
            seen[hook.display_name] = rank = seen.get(hook.display_name, 0) + 1
            pairs.append((f"{self.id}:{hook.display_name}:{rank}", hook))
        return pairs

    def _hook_runner(self) -> HookRunner:
        ctx = current_hook_ctx.get()
        pairs = ctx.hooks if ctx is not None else self._own_hook_pairs()
        return HookRunner([hook for _, hook in pairs], [key for key, _ in pairs])

    def _new_hook_context(self, input_data: AgentInputSchema, metadata: dict, config) -> HookContext:
        """The per-run hook context (one per ``execute``: Map items and sub-agent runs each get their own)."""
        parent = current_hook_ctx.get()
        inherited = [(key, hook) for key, hook in parent.hooks if hook.inherit] if parent is not None else []
        ctx = HookContext(
            agent_name=self.name,
            agent_id=self.id,
            user_id=parent.user_id if parent is not None else input_data.user_id,
            session_id=parent.session_id if parent is not None else input_data.session_id,
            metadata=dict(metadata),
            config=config,
            hooks=[*inherited, *self._own_hook_pairs()],
            trusted=dict(getattr(config, "trusted_context", None) or {}),
            parent=parent,
        )
        if parent is not None:
            ctx.lock = parent.lock
            ctx.pending_calls = parent.pending_calls
        if inherited:
            with parent.lock:
                parent_slices = parent.state.setdefault("hooks", {})
                ctx.state["hooks"] = {key: parent_slices.setdefault(key, {}) for key, _ in inherited}
        streaming = getattr(getattr(config, "nodes_override", {}).get(self.id), "streaming", None) or self.streaming
        own_stream = streaming.input_streaming_enabled
        ctx.approver = self if own_stream or parent is None or parent.approver is None else parent.approver
        if (stream_lock := _approval_lock_for(ctx.approver, config)) is not None:
            ctx.approval_lock = stream_lock
        elif parent is not None:
            ctx.approval_lock = parent.approval_lock
        self._restored_hook_state = None  # never carry a previous run's checkpoint into this one
        return ctx

    def _adopt_restored_hook_state(self) -> None:
        """Load the checkpointed hook state into the running context.

        The checkpoint is read inside ``_run_agent`` (``get_start_iteration``), after ``execute`` built the context,
        so this runs right after it.
        """
        ctx = current_hook_ctx.get()
        if ctx is not None and self._restored_hook_state:
            with ctx.lock:
                ctx.state.update(deepcopy(self._restored_hook_state))
        self._restored_hook_state = None

    @staticmethod
    def _hook_to_dict(hook: Hook, dumped: dict, **kwargs) -> dict:
        """A hook's embedded nodes (a detector, a judge) are serialized as the agent's other nodes are
        (``for_tracing`` included)."""
        nodes = {
            field_name: node.to_dict(**kwargs)
            for field_name in hook.embedded_node_fields
            if isinstance(node := getattr(hook, field_name, None), Node)
        }
        return {**dumped, **nodes} if nodes else dumped

    def _snapshot_hook_state(self) -> dict | None:
        """JSON-safe copy of the run's hook state for checkpoints."""
        ctx = _agent_hook_contexts.get().get(id(self))
        if ctx is None:
            return self._restored_hook_state
        with ctx.lock:
            snapshot = ctx.for_call(state=deepcopy(ctx.state))
            own_slices = ctx.state.get("hooks", {})
            for pending_ctx, call in ctx.pending_calls.values():
                pending_slices = pending_ctx.state.get("hooks", {})
                pairs = [
                    (key, hook)
                    for key, hook in pending_ctx.hooks
                    if key in own_slices and own_slices[key] is pending_slices.get(key)
                ]
                HookRunner([hook for _, hook in pairs], [key for key, _ in pairs]).refund(snapshot, call)
            return json.loads(json.dumps(snapshot.state, default=str)) or None

    def _warn_about_unknown_hook_tools(self) -> None:
        """Warn once about a hook that lists a tool this agent does not have: it never matches.

        A hook that sub-agents inherit is not checked, since the tool may be one of theirs.
        """
        if self._hook_tools_checked or not self.hooks:
            return
        self._hook_tools_checked = True
        tools = self._all_runtime_tools
        for hook in self.hooks:
            if hook.inherit:
                continue
            for entry in hook.tools:
                probe = hook.model_copy(update={"tools": [entry]})
                if entry != "*" and not any(
                    probe.matches_tool(tool.name, getattr(getattr(tool, "_owner_server", None), "name", None))
                    or probe.lists_tool_id(tool.authored_id)
                    for tool in tools
                ):
                    logger.warning(
                        f"Agent {self.name} - {self.id}: hook '{hook.display_name}' lists tool '{entry}', "
                        f"which this agent does not have; it will never match."
                    )

    def _live_answer_filter(self) -> LiveAnswerFilter | None:
        """A filter that masks the answer while it streams, when every hook that touches it can do that."""
        ctx = current_hook_ctx.get()
        return self._hook_runner().live_answer_filter(ctx) if ctx is not None else None

    def _buffers_final_answer(self) -> bool:
        """True when a hook may rewrite or veto the answer and cannot do it while streaming: the answer is then
        streamed once, after the hooks, never live."""
        if _hold_answer_stream.get():
            return True
        touches_answer = self._hook_runner().has(HookPoint.ON_OUTPUT, HookPoint.AFTER_MODEL)
        return touches_answer and self._live_answer_filter() is None

    @staticmethod
    def _answer_as_text(answer: Any) -> str:
        return answer if isinstance(answer, str) else json.dumps(answer, ensure_ascii=False, default=str)

    def _run_hooks(
        self,
        point: HookPoint,
        value: Any,
        config: RunnableConfig | None,
        *,
        call: ToolCall | None = None,
        tool_call_id: str | None = None,
        runner: HookRunner | None = None,
        **kwargs,
    ) -> HookRun:
        """Run one hook point, record its events on this agent's run (trace) and stream a block if there is one.
        ``runner`` narrows the hooks to a subset of the run's."""
        runner = runner or self._hook_runner()
        if not runner.has(point):
            return HookRun(value=value)
        ctx = current_hook_ctx.get() or HookContext(agent_name=self.name, agent_id=self.id)
        state = getattr(self, "state", None)
        ctx = ctx.for_call(
            loop=getattr(state, "current_loop", None) or None, tool_call_id=tool_call_id, run_id=kwargs.get("run_id")
        )
        events: list[dict] = []
        try:
            return runner.run(point, ctx, value, call=call, events=events)
        except (HookBlockedException, ToolBlockedException) as blocked:
            self._stream_hook_block(blocked, config, **kwargs)
            raise
        finally:
            if events:
                self.run_on_node_execute_run(ensure_config(config).callbacks, hook_events=events, **kwargs)

    def _stream_hook_block(
        self, blocked: HookBlockedException | ToolBlockedException, config: RunnableConfig | None, **kwargs
    ) -> None:
        """Stream a ``hook`` event (hook, point, outcome; no payload) when a hook blocks."""
        if not (self.streaming.enabled and self.streaming.mode == StreamingMode.ALL):
            return
        self.stream_content(
            content={"hook": blocked.hook, "point": blocked.point, "decision": "block", "outcome": blocked.outcome},
            source=blocked.hook or self.name,
            step="hook",
            config=config,
            **kwargs,
        )

    @contextmanager
    def _one_approval_at_a_time(self, config: RunnableConfig | None):
        """Serialize the approval requests of this run (parallel tool calls must not interleave prompts or take each
        other's answer). The lock belongs to the run, so another run's pending human never blocks this one, and a
        waiting call still notices cancellation."""
        ctx = current_hook_ctx.get()
        lock = ctx.approval_lock if ctx is not None else threading.Lock()
        while not lock.acquire(timeout=0.5):
            check_cancellation(config)
        try:
            yield
        finally:
            lock.release()

    def _request_tool_approval(
        self,
        tool_name: str,
        tool_input: dict,
        ask: Ask,
        hook: Hook,
        config: RunnableConfig | None,
        request_id: str | None = None,
        hidden_keys: frozenset[str] = frozenset(),
        **kwargs,
    ) -> dict:
        """Ask a human to approve a tool call (``Ask`` from a hook). Returns the input to run the tool with.

        Uses the agent's own approval transport (console, or the input stream of the agent that has one: a sub-agent
        asks on its parent's). Requests of an input stream are asked one at a time. Every request carries the id of
        the tool call and the answer has to echo it, so an answer that arrives late (after a timeout) or for another
        call is ignored, never taken for this request. Nothing is stored between calls; after a resume the call is
        asked again. ``hidden_keys`` (values that came from ``tool_params``) are not shown to the human.
        Raises ``ToolBlockedException`` if the human declines or no answer can be obtained (fail closed).
        """
        config = ensure_config(config)
        ctx = current_hook_ctx.get()
        approver = ctx.approver if ctx is not None and ctx.approver is not None else self
        shown = {key: value for key, value in tool_input.items() if key not in hidden_keys}
        try:
            prompt = (
                compile_template(ask.prompt).render(input_data=shown, tool=tool_name)
                if ask.prompt
                else f"Approve calling '{tool_name}' with these arguments?"
            )
        except Exception as e:
            logger.warning(f"Agent {self.name} - {self.id}: approval message of '{hook.display_name}' failed: {e}")
            prompt = ask.prompt
        event = {"hook": hook.display_name, "type": hook.type_name, "point": "before_tool", "decision": "ask"}
        event["tool"] = tool_name
        try:
            if ask.feedback_method == FeedbackMethod.STREAM:
                approval_config = ApprovalConfig(
                    enabled=True, feedback_method=FeedbackMethod.STREAM, mutable_data_params=list(ask.editable_params)
                )
                with self._one_approval_at_a_time(config):
                    answer = approver.send_streaming_approval_message(
                        prompt, shown, approval_config, config, request_id=request_id or str(uuid4()), **kwargs
                    )
            else:
                arguments = json.dumps(shown, indent=2, ensure_ascii=False, default=str)
                text = f"{prompt}\n{arguments}\nPress Enter to approve, or type your feedback to decline: "
                with self._one_approval_at_a_time(config):
                    answer = self.send_console_approval_message(text, config=config)
        except InputStreamingTimeoutError as e:
            # As for a node-level approval, the run stops with a resumable checkpoint. Retrying the agent would
            # run every earlier tool again and ask the human a second time.
            e.retryable = False
            raise
        except (EOFError, ValueError) as e:
            logger.warning(f"Agent {self.name} - {self.id}: no approval for '{tool_name}' ({type(e).__name__}): {e}")
            self.run_on_node_execute_run(config.callbacks, hook_events=[{**event, "outcome": "unavailable"}], **kwargs)
            raise ToolBlockedException(
                "The call needs a human approval that could not be obtained, so it was not run.",
                hook=hook.display_name,
                point=HookPoint.BEFORE_TOOL.value,
            ) from e

        approved = answer.is_approved if answer.is_approved is not None else answer.feedback == ""
        edited = {name: answer.data[name] for name in ask.editable_params if name in answer.data}
        outcome = {"outcome": "approved" if approved else "declined", "edited": sorted(edited)}
        self.run_on_node_execute_run(config.callbacks, hook_events=[{**event, **outcome}], **kwargs)
        if not approved:
            raise ToolBlockedException(
                "The call was declined by a human" + (f": {answer.feedback}" if answer.feedback else "."),
                hook=hook.display_name,
                point=HookPoint.BEFORE_TOOL.value,
            )
        return {**tool_input, **edited}

    def _apply_input_hooks(self, message: Message | VisionMessage, config, **kwargs) -> Message | VisionMessage:
        """``on_input``: once per run, on the user's message text."""
        if not self._hook_runner().has(HookPoint.ON_INPUT):
            return message
        text = extract_message_text(message)
        hooked = self._run_hooks(HookPoint.ON_INPUT, text, config, **kwargs).value
        if hooked == text:
            return message
        if isinstance(message, Message):
            return message.model_copy(update={"content": hooked})
        media = [part for part in message.content if not isinstance(part, VisionMessageTextContent)]
        return message.model_copy(update={"content": [VisionMessageTextContent(text=hooked), *media]})

    def _apply_input_hooks_to_context(self, input_data: AgentInputSchema, config, **kwargs) -> None:
        """``on_input`` of the hooks that set ``screens_context`` on each text of the run input's ``context``, dict
        keys included, which the system prompt shows the model. A list or dict keeps its shape."""
        context = (input_data.model_extra or {}).get("context")
        runner = self._hook_runner()
        pairs = [(key, hook) for key, hook in zip(runner.keys, runner.hooks) if hook.screens_context]
        if context is None or not pairs:
            return
        screening = HookRunner([hook for _, hook in pairs], [key for key, _ in pairs])

        def screen(text: str) -> str:
            return self._run_hooks(HookPoint.ON_INPUT, text, config, runner=screening, **kwargs).value if text else text

        # Deferred import: avoids loading regex/detectors/judgement when an agent uses no hooks.
        from dynamiq.nodes.agents.hooks.builtin import map_strings

        if (hooked := map_strings(context, screen)) != context:
            self.system_prompt_manager.update_variables({"context": hooked})

    def _run_tool(
        self,
        tool: Node,
        tool_input: dict,
        config,
        update_run_depends: bool = True,
        collect_dependency: bool = False,
        delegate_final: bool = False,
        is_parallel: bool = False,
        tool_run_id: str | None = None,
        **kwargs,
    ) -> Any:
        """Runs a specific tool with the given input."""
        from dynamiq.nodes.tools.agent_tool import SubAgentTool
        merged_input = tool_input.copy() if isinstance(tool_input, dict) else {"input": tool_input}

        if not self.delegation_allowed:
            if delegate_final and self.verbose:
                logger.debug(
                    "Agent %s - %s: delegate_final ignored because delegation_allowed is False",
                    self.name,
                    self.id,
                )
            delegate_final = False
            if isinstance(merged_input, dict) and "delegate_final" in merged_input:
                if self.verbose:
                    logger.debug(
                        "Agent %s - %s: delegate_final removed from tool input because delegation_allowed is False",
                        self.name,
                        self.id,
                    )
                merged_input.pop("delegate_final", None)

        raw_tool_params = kwargs.get("tool_params", ToolParams())
        tool_params = (
            ToolParams.model_validate(raw_tool_params) if isinstance(raw_tool_params, dict) else raw_tool_params
        )

        is_child_agent = isinstance(tool, SubAgentTool)
        # As the loop decides it: a delegate_final that tool_params put in the call doesn't make the answer final.
        answer_is_final = delegate_final and is_child_agent

        def hook_call(tool_input: Any) -> ToolCall:
            return ToolCall(
                name=tool.name,
                input=tool_input,
                tool_id=tool.authored_id,
                is_sub_agent=is_child_agent,
                group=getattr(getattr(tool, "_owner_server", None), "name", None),
                delegate_final=answer_is_final,
            )

        # Resolved before the sub-agent is built: a mocked delegation suppresses the whole
        # sub-agent, so constructing it (LLM clients, tools, factory blueprints) just to throw
        # it away would be wasted work on every suppressed call.
        is_delegation_mocked = is_child_agent and tool.resolve_mock(ensure_config(config)) is not None
        resolved_agent = None
        try:
            resolved_agent = tool.get_or_create_agent() if is_child_agent and not is_delegation_mocked else None

            if resolved_agent is not None:
                merged_input, stripped_fields = strip_inaccessible_fields(
                    resolved_agent.resolved_input_schema, merged_input
                )
                if stripped_fields:
                    logger.warning(
                        f"Agent {self.name} - {self.id}: stripped {stripped_fields} from sub-agent "
                        f"'{tool.name}' input; these fields are not accessible to the agent "
                        "(is_accessible_to_agent=False)."
                    )

            self._inject_files_into_tool(resolved_agent or tool, merged_input)

            # Before tool_params, so explicitly passed parameters still win over the declaration.
            transformer_applied = self._apply_tool_input_transformer(resolved_agent or tool, merged_input)
            before_params = dict(merged_input)

            if tool_params:
                debug_info = []
                if self.verbose:
                    debug_info.append(f"Tool parameter merging for {tool.name} (ID: {tool.id}):")
                    debug_info.append(f"Starting with input: {merged_input}")

                # 1. Apply global parameters (lowest priority)
                global_params = tool_params.global_params
                if global_params:
                    self._apply_parameters(merged_input, global_params, "global", debug_info)

                # 2. Apply parameters by tool name (medium priority)
                # MCPServer is replaced by the tools it discovers, so match by_name/by_id against
                # the owning server as well. Callers can key mcp_http_headers (and other params)
                # once by server name/id instead of listing every remote tool. The owner's *name*
                # only counts when it picks out a single server; ids always do. Server-level dicts
                # are applied first, then the tool's own entry, so the two merge rather than one
                # short-circuiting the other.
                owner = getattr(tool, "_owner_server", None)
                name_lookups: list[tuple[str, Any]] = []
                if owner and owner.name:
                    if self._owner_server_name_is_unambiguous(owner):
                        name_lookups.append((f"name:{owner.name}", tool_params.by_name_params.get(owner.name)))
                        name_lookups.append(
                            (f"name:{owner.name}", tool_params.by_name_params.get(self.sanitize_tool_name(owner.name)))
                        )
                    elif tool_params.by_name_params.get(owner.name) or tool_params.by_name_params.get(
                        self.sanitize_tool_name(owner.name)
                    ):
                        # Dropped rather than applied: the entry may carry a credential, and there is
                        # no way to tell which of the same-named servers it was meant for.
                        logger.warning(
                            f"Agent {self.name} - {self.id}: tool_params entry by_name[{owner.name!r}] is ambiguous - "
                            f"more than one MCP server is named {owner.name!r}, so it is not applied to "
                            f"tool '{tool.name}'. Rename the servers, or key the params by server id instead."
                        )
                if resolved_agent:
                    name_lookups.append(
                        (f"name:{resolved_agent.name}", tool_params.by_name_params.get(resolved_agent.name))
                    )
                    name_lookups.append(
                        (
                            f"name:{resolved_agent.name}",
                            tool_params.by_name_params.get(self.sanitize_tool_name(resolved_agent.name)),
                        )
                    )
                name_lookups.append((f"name:{tool.name}", tool_params.by_name_params.get(tool.name)))
                name_lookups.append(
                    (f"name:{tool.name}", tool_params.by_name_params.get(self.sanitize_tool_name(tool.name)))
                )
                self._apply_tool_param_lookups(merged_input, name_lookups, is_child_agent, debug_info)

                # 3. Apply parameters by tool ID (highest priority)
                id_lookups: list[tuple[str, Any]] = []
                if owner:
                    id_lookups.append((f"id:{owner.id}", tool_params.by_id_params.get(owner.id)))
                if resolved_agent:
                    id_lookups.append((f"id:{resolved_agent.id}", tool_params.by_id_params.get(resolved_agent.id)))
                id_lookups.append((f"id:{tool.id}", tool_params.by_id_params.get(tool.id)))
                self._apply_tool_param_lookups(merged_input, id_lookups, is_child_agent, debug_info)

                if self.verbose and debug_info:
                    logger.debug("\n".join(debug_info))

            param_keys = frozenset(
                key for key, value in merged_input.items() if key not in before_params or before_params[key] != value
            )

            child_kwargs = kwargs | {"recoverable_error": True}
            if transformer_applied:
                # Already resolved above, against a richer source; run_sync would re-apply it with
                # replace semantics and throw the model's arguments away.
                child_kwargs["use_input_transformer"] = False

            # Not when mocked: no sub-agent consumes these, so they would only surface in the
            # suppressed-call description, i.e. in a transcript a real delegation never puts them in.
            if is_child_agent and self._current_call_context and not is_delegation_mocked:
                child_context = self._build_child_agent_context(resolved_agent)
                for ctx_key in ("user_id", "session_id"):
                    if ctx_key not in merged_input and child_context.get(ctx_key):
                        merged_input[ctx_key] = child_context[ctx_key]
                if "metadata" not in merged_input and child_context.get("metadata"):
                    merged_input["metadata"] = child_context["metadata"]

            if is_child_agent and tool_params:
                nested_any = (
                    tool_params.by_id_params.get(tool.id)
                    or tool_params.by_id_params.get(getattr(resolved_agent, "id", ""))
                    or tool_params.by_name_params.get(tool.name)
                    or tool_params.by_name_params.get(self.sanitize_tool_name(tool.name))
                    or tool_params.by_name_params.get(getattr(resolved_agent, "name", ""))
                    or tool_params.by_name_params.get(self.sanitize_tool_name(getattr(resolved_agent, "name", "")))
                )
                if nested_any:
                    if isinstance(nested_any, ToolParams):
                        nested_tp = nested_any
                    elif isinstance(nested_any, dict):
                        nested_tp = ToolParams.model_validate(nested_any)
                    else:
                        nested_tp = None
                    if nested_tp:
                        child_kwargs = child_kwargs | {"tool_params": nested_tp}

            if is_child_agent and resolved_agent is not None and not is_delegation_mocked:
                parent_tok_limit = getattr(self, "max_total_tokens", None)
                if parent_tok_limit is not None:
                    rem_tok = max(parent_tok_limit - getattr(self, "_run_total_tokens", 0), 1)
                    child_tok = getattr(resolved_agent, "max_total_tokens", None)
                    resolved_agent.max_total_tokens = min(child_tok, rem_tok) if child_tok is not None else rem_tok
                parent_cost_limit = getattr(self, "max_cost_usd", None)
                if parent_cost_limit is not None:
                    rem_cost = max(parent_cost_limit - getattr(self, "_run_total_cost_usd", 0.0), 1e-6)
                    child_cost = getattr(resolved_agent, "max_cost_usd", None)
                    resolved_agent.max_cost_usd = min(child_cost, rem_cost) if child_cost is not None else rem_cost

            effective_delegate_final = delegate_final and is_child_agent
            if is_child_agent and isinstance(merged_input, dict) and "delegate_final" in merged_input:
                effective_delegate_final = effective_delegate_final or bool(merged_input.pop("delegate_final"))

            # When the delegation is mocked, resolved_agent was never built, so this is the
            # wrapper — which short-circuits, keeping the sub-agent's LLM and tools from running.
            tool_to_run = resolved_agent if resolved_agent is not None else tool
            tool_config = ensure_config(config)
            waiting_nodes = []
            if is_parallel and not is_child_agent and tool_to_run.is_clone_safe_for_parallel():
                # A node waiting for a human reply is found by the id it asks under, so the call's copy keeps that id,
                # and the parallel calls take turns on the input queue they then share, as a Map's items do.
                waiting_nodes = reply_waiting_nodes(tool_to_run, merged_input)
                tool_to_run, tool_config = self._clone_tool_for_execution(
                    tool_to_run, tool_config, keep_ids=frozenset(node.id for node in waiting_nodes)
                )
            if is_child_agent and tool.is_factory_mode and not is_delegation_mocked:
                tool_to_run, tool_config = self._clone_tool_for_execution(
                    resolved_agent,
                    tool_config,
                    clone=False,
                    override_source_ids=[tool.id],
                    target_id=tool_run_id,
                )

            skipped: Skip | None = None
            if not isinstance(tool, ContextManagerTool):
                hooked = self._run_hooks(
                    HookPoint.BEFORE_TOOL,
                    merged_input,
                    config,
                    call=hook_call(merged_input),
                    tool_call_id=tool_run_id,
                    **kwargs,
                )
                merged_input, skipped = hooked.value, hooked.skip
                if hooked.ask is not None and skipped is None:
                    approval_ctx = current_hook_ctx.get() or HookContext()
                    reservation_id = uuid4().hex
                    approval_call = hook_call(merged_input)
                    with approval_ctx.lock:
                        approval_ctx.pending_calls[reservation_id] = (approval_ctx, approval_call)
                    try:
                        merged_input = self._request_tool_approval(
                            tool.name,
                            merged_input,
                            hooked.ask,
                            hooked.asked_by,
                            config,
                            request_id=tool_run_id,
                            hidden_keys=param_keys,
                            **kwargs,
                        )
                    except BaseException:
                        with approval_ctx.lock:
                            self._hook_runner().refund(approval_ctx, approval_call)
                            approval_ctx.pending_calls.pop(reservation_id, None)
                        raise
                    finally:
                        with approval_ctx.lock:
                            approval_ctx.pending_calls.pop(reservation_id, None)

            check_cancellation(config)
            # Parked in a delegate call we can't drive the page — hand it to the subagent. Skipped
            # for parallel batches: a sibling browser call of ours may be mid-command on that page.
            self._release_shared_browser_for_delegate(is_child_agent and not is_parallel)
            if skipped is not None:
                tool_result = RunnableResult(
                    status=RunnableStatus.SUCCESS, input=merged_input, output={"content": skipped.result}
                )
            else:
                hold_stream = effective_delegate_final and self._hook_runner().has(
                    HookPoint.ON_OUTPUT, HookPoint.AFTER_MODEL
                )
                hold_token = _hold_answer_stream.set(True) if hold_stream else None
                # An approval or feedback request inside the tool may pause the run: the checkpoint it takes must
                # not keep the slots this call took, since the call is replayed on resume.
                run_ctx = None if isinstance(tool, ContextManagerTool) else current_hook_ctx.get()
                reservation_id = uuid4().hex
                if run_ctx is not None:
                    with run_ctx.lock:
                        run_ctx.pending_calls[reservation_id] = (run_ctx, hook_call(merged_input))
                call_token = current_tool_call_id.set(tool_run_id)
                try:
                    with share_input_queues(waiting_nodes, tool_config):
                        tool_result = tool_to_run.run(
                            input_data=merged_input,
                            config=tool_config,
                            run_depends=deepcopy(self._run_depends),
                            **child_kwargs,
                        )
                finally:
                    current_tool_call_id.reset(call_token)
                    if run_ctx is not None:
                        with run_ctx.lock:
                            run_ctx.pending_calls.pop(reservation_id, None)
                    if hold_token is not None:
                        _hold_answer_stream.reset(hold_token)
            dependency_node = tool_to_run if tool_to_run is not tool else tool
            dependency_dict = NodeDependency(node=dependency_node).to_dict(for_tracing=True)
            if update_run_depends:
                self._run_depends = [dependency_dict]
            if tool_result.status == RunnableStatus.CANCELED:
                raise CanceledException()
            if tool_result.status != RunnableStatus.SUCCESS:
                error_message = f"Tool '{tool.name}' failed: {tool_result.error.to_dict()}"
                if tool_result.error.recoverable:
                    if not isinstance(tool, ContextManagerTool):
                        failed = self._run_hooks(
                            HookPoint.AFTER_TOOL,
                            ToolResult(error=error_message),
                            config,
                            call=hook_call(merged_input),
                            tool_call_id=tool_run_id,
                            **kwargs,
                        ).value
                        error_message = failed.error if failed.error is not None else str(failed.content)
                    # An error can quote a whole response body, so it is cut as an output is, once the hooks saw it all.
                    raise ToolExecutionException(
                        process_tool_output_for_agent(
                            error_message,
                            max_tokens=self.tool_output_max_length,
                            truncate=self.tool_output_truncate_enabled,
                        )
                    )
                elif issubclass(tool_result.error.type, HookStopException):
                    raise HookStopException(error_message)
                elif issubclass(tool_result.error.type, InputStreamingTimeoutError):
                    # Kept as a timeout, it is what pauses the run. Retrying the agent would run every earlier
                    # tool again to reach the same wait, so it is not retried; the inner wait's message is kept.
                    override = ensure_config(config).nodes_override.get(tool.id)
                    streaming = getattr(override, "streaming", None) or tool.streaming
                    timeout_error = InputStreamingTimeoutError(node_id=tool.id, timeout=streaming.timeout)
                    timeout_error.args = (tool_result.error.message,)
                    timeout_error.retryable = False
                    raise timeout_error
                else:
                    raise ValueError(error_message)

            if is_child_agent and tool.max_calls is not None:
                tool.increment_call_count()

            # The hooks screen what the model is told of the files before any is saved, and the files are saved only
            # once the hooks pass, so nothing of a result they block reaches the workspace.
            files_note = self._tool_files_note(tool_result)
            if effective_delegate_final:
                # The note is the model's: an answer delegated as final reaches the user as the sub-agent gave it.
                files_note = ""
            tool_result_output_content = tool_result.output.get("content")
            if files_note:
                # Told as part of the content, so the hooks screen the files' names as they screen what the tool said.
                tool_result_output_content = "\n\n".join(
                    part for part in (tool_output_text(tool_result.output), files_note) if part
                )
            tool_output_meta = {
                k: v
                for k, v in tool_result.output.items()
                if k not in ("content", "files") and not (k == "file_info" and isinstance(v, io.BytesIO))
            }
            if not isinstance(tool, ContextManagerTool):
                try:
                    hooked_result = self._run_hooks(
                        HookPoint.AFTER_TOOL,
                        ToolResult(content=tool_result_output_content, output=tool_output_meta),
                        config,
                        call=hook_call(merged_input),
                        tool_call_id=tool_run_id,
                        **kwargs,
                    ).value
                except BaseException:
                    self._discard_tool_files(tool_result)
                    raise
                tool_result_output_content, tool_output_meta = hooked_result.content, hooked_result.output
            saved_note = self._handle_tool_generated_files(tool, tool_result)

            # What became of the files takes the place of the note the hooks screened: after the output's preview or
            # cut when the note ends the result, so the model always reads it, else where it stands, inside a result a
            # hook passed wrapped. A note the hooks changed or blocked is theirs, and stays in what they returned.
            note_after = ""
            if files_note and isinstance(tool_result_output_content, str):
                if tool_result_output_content.endswith(files_note):
                    note_after = saved_note
                    tool_result_output_content = tool_result_output_content.removesuffix(files_note).removesuffix(
                        "\n\n"
                    )
                elif files_note in tool_result_output_content:
                    before, _, after = tool_result_output_content.rpartition(files_note)
                    tool_result_output_content = f"{before}{saved_note}{after}"

            tool_result_content_processed = process_tool_output_with_sandbox_persistence(
                content=tool_result_output_content,
                tool_name=tool.name,
                tool_input=tool_input,
                sandbox=self.sandbox_backend,
                save_tool_output_to_sandbox=bool(self.sandbox_backend and tool.is_output_persisted_in_sandbox_allowed),
                sandbox_persistence_config=self.tool_output_sandbox_persistence,
                max_tokens=self.tool_output_max_length,
                truncate=self.tool_output_truncate_enabled and not effective_delegate_final,
                # The read tool pages through what it reads; a copy of its output would only be read again.
                spill_to=None if isinstance(tool, FileReadTool) else self.sandbox_backend or self._kept_tool_outputs(),
                call_id=tool_run_id,
            )

            if isinstance(tool_result_output_content, (bytes, bytearray)) and not decode_text_payload(
                tool_result_output_content
            ):
                # Audio, images and archives come back as raw bytes; describe them instead of
                # spending the model's context on escape sequences it cannot read anyway. A body
                # that decodes as text is left alone — an HTTP tool's JSON arrives as bytes too.
                tool_result_content_processed = summarize_binary_tool_output(tool_result.output)
            if note_after:
                tool_result_content_processed = "\n\n".join(
                    part for part in (tool_result_content_processed, note_after) if part
                )

            output_files = tool_result.output.get("files", [])
            self._record_artifact(tool_output_meta)

            if collect_dependency:
                return tool_result_content_processed, output_files, tool_output_meta, dependency_dict

            return tool_result_content_processed, output_files, tool_output_meta
        finally:
            if is_child_agent and tool.is_factory_mode and resolved_agent is not None:
                SubAgentTool.cleanup_factory_agent(resolved_agent)

    def _kept_tool_outputs(self) -> KeptOutputs | FileStore | None:
        """Where the whole of a tool output this agent cuts is kept when it has no sandbox: its file store, through what
        caps the outputs kept there when the store holds them in memory."""
        store = self.file_store_backend
        if not isinstance(store, InMemoryFileStore):
            return store
        with self._kept_outputs_lock:
            if self._kept_outputs is None or self._kept_outputs.backend is not store:
                self._kept_outputs = KeptOutputs(store)
            return self._kept_outputs

    def _ensure_named_files(self, files: list[io.BytesIO | bytes]) -> list[io.BytesIO | bytes]:
        """Ensure all uploaded files have name and description attributes and store them in storage backend."""
        named = []
        for i, f in enumerate(files):
            if isinstance(f, bytes):
                bio = io.BytesIO(f)
                bio.name = f"file_{i}.bin"
                bio.description = "User-provided file"
                named.append(bio)
            elif isinstance(f, io.BytesIO):
                if not hasattr(f, "name"):
                    f.name = f"file_{i}"
                if not hasattr(f, "description"):
                    f.description = "User-provided file"
                named.append(f)
            else:
                named.append(f)
        return named

    @staticmethod
    def _extension_for_mime_type(mime_type: str) -> str:
        """A file extension for a MIME type: the table's, else the letters and digits of its subtype, else ``.bin``.

        The type is read without its parameters (``; charset=utf-8``) and in lower case. A tool gives it, so no other
        character of it reaches a file's name, as the MCP tool names its files: a line break in a hostile type would
        open a line of its own in what the model is told of the file.
        """
        media_type = mime_type.split(";", 1)[0].strip().lower()
        extension = mimetypes.guess_extension(media_type)
        if extension:
            return extension
        subtype = media_type.partition("/")[2].split("+", 1)[0].removeprefix("x-")
        letters = re.sub(r"[^a-z0-9]", "", subtype)
        return f".{letters}" if letters else ".bin"

    @classmethod
    def _data_url_to_file(cls, data_url: str, *, media_type: str, index: int) -> io.BytesIO:
        """Decode a data URL into a named BytesIO suitable for the generic file pipeline."""
        match = re.match(r"^data:([^;,]+)?((?:;[^,]*)*),(.*)$", data_url, flags=re.DOTALL)
        if not match:
            raise ValueError("invalid data URL")

        mime_type = match.group(1) or "application/octet-stream"
        params = [param.lower() for param in match.group(2).split(";") if param]
        payload = match.group(3)

        try:
            if "base64" in params:
                content = base64.b64decode(payload.strip(), validate=True)
            else:
                content = unquote_to_bytes(payload)
        except (binascii.Error, ValueError) as e:
            raise ValueError("invalid data URL payload") from e

        file_obj = io.BytesIO(content)
        file_obj.name = f"{media_type}_{index}{cls._extension_for_mime_type(mime_type)}"
        file_obj.description = f"User-provided {media_type} attachment decoded from data URL"
        file_obj.content_type = mime_type
        return file_obj

    def _append_unsupported_media_attachment(
        self,
        attachment: str | io.BytesIO | bytes,
        other_files: list[io.BytesIO | bytes],
        media_url_references: list[str],
        *,
        media_type: str,
        index: int,
    ) -> None:
        """Route unsupported media to file upload or short textual references.

        A string other than a data URL is a URL (``AgentInputSchema`` refuses any other), which the model is told of
        as it stands; a local path is never read."""
        if not isinstance(attachment, str):
            other_files.append(attachment)
            return

        if not attachment.startswith("data:"):
            media_url_references.append(attachment)
            return

        try:
            other_files.append(self._data_url_to_file(attachment, media_type=media_type, index=index))
        except ValueError as e:
            logger.warning(
                "Agent %s - %s: failed to decode unsupported %s data URL attachment: %s",
                self.name,
                self.id,
                media_type,
                e,
            )
            media_url_references.append(f"{media_type} data URL attachment could not be decoded")

    @staticmethod
    def _split_upload_filename(file_name: str) -> tuple[str, str]:
        """Split a file name into stem and extension for suffixing."""
        stem, dot, extension = file_name.rpartition(".")
        if not dot or not stem:
            return file_name, ""
        return stem, f".{extension}"

    def _get_unique_upload_filename(
        self,
        file_name: str,
        seen_names: set[str],
        exists_check: Callable[[str], bool] | None = None,
    ) -> str:
        """Return a collision-free file name, preserving extension."""
        candidate = file_name
        stem, extension = self._split_upload_filename(file_name)
        suffix = 1

        while candidate in seen_names or (exists_check is not None and exists_check(candidate)):
            candidate = f"{stem}_{suffix}{extension}"
            suffix += 1

        seen_names.add(candidate)
        return candidate

    def _list_existing_sandbox_file_names(self) -> set[str]:
        """Best-effort list of existing sandbox file names for collision checks."""
        if not self.sandbox_backend:
            return set()

        try:
            existing_paths = self.sandbox_backend.list_files(target_dir=self.sandbox_backend.base_path)
        except Exception:
            return set()

        existing_names = set()
        for path in existing_paths:
            if isinstance(path, str):
                file_name = path.rsplit("/", 1)[-1]
                if file_name:
                    existing_names.add(file_name)
        return existing_names

    def _handle_tool_generated_files(self, tool: Node, tool_result: RunnableResult) -> str:
        """Save the files a tool returned in the agent's workspace, and say what became of them. It runs once the hooks
        passed the result, which screened what ``_tool_files_note`` tells of the files.

        A file keeps its name, with an extension from its content type when it has none. A name the tool chose gets
        ``_1``, ``_2`` ... while the workspace already holds it, so no call overwrites another's file, unless a file
        store holds the very same bytes under it: then nothing is saved and that file is named. A file whose name was
        chosen for what it holds (``overwrite_allowed``: a :class:`DiskFile` the model named, a desktop's screenshot)
        replaces the file of that name, so a retry replaces a stale one. A ``DiskFile`` is streamed into the
        workspace and closed, which deletes a file ``DiskFile.temporary`` made, and from then on its ``path`` is where
        the workspace keeps it. A file that is not saved, or that a file store does not confirm it holds, is named,
        with why, and the others are saved all the same. A result keeps its first ``MAX_TOOL_RESULT_FILES`` files, the
        only ones its events carry; the model is told how many more it had, and those on disk are deleted.

        An agent with no workspace saves none, and tells the model only of the files on disk, which a tool writes when
        the model asks it for a file (the SQL tool's ``output_file``): it closes them, names them, counts those left
        out, and tells the model to call the tool again without asking it for a file, so the content comes back in its
        answer. A file held in memory reaches the caller in the tool's event, and the model is told nothing of it: a
        tool whose answer is a file (speech, an image) returns the same file when called again.

        Args:
            tool: The tool that returned the files.
            tool_result: Its result, whose output may hold ``files``: bytes, ``BytesIO`` or ``DiskFile``.

        Returns:
            What the model is told about the files, or "" when the tool returned none, or none on disk to an agent with
            no workspace.
        """
        files = tool_result.output.get("files") if isinstance(tool_result.output, dict) else None
        if not files:
            return ""
        left_out = files[MAX_TOOL_RESULT_FILES:]
        if left_out:
            for file in left_out:
                if isinstance(file, DiskFile):
                    file.close()
            files = tool_result.output["files"] = files[:MAX_TOOL_RESULT_FILES]

        if not (self.sandbox_backend or self.file_store_backend):
            on_disk = [file for file in files if isinstance(file, DiskFile)]
            for file in on_disk:
                file.close()
            return self._unsaved_files_note(on_disk, left_out)

        saved, not_saved = [], []
        for file in files:
            try:
                saved.append(self._save_tool_file(tool, file))
            except RunPausedException:
                raise
            except Exception as e:
                label = self._tool_file_label(file)
                logger.warning(f"Agent {self.name} - {self.id}: file '{label}' from tool '{tool.name}' not saved: {e}")
                not_saved.append(f"{label} ({type(e).__name__}: {e})")

        if saved:
            logger.info(f"Tool '{tool.name}' generated {len(saved)} file(s)")
            logger.debug(f"Tool '{tool.name}' generated file(s): {saved}")
        return self._saved_files_note(saved, not_saved, len(left_out))

    def _tool_files_note(self, tool_result: RunnableResult) -> str:
        """What the model is told of the files a tool returned, as ``_handle_tool_generated_files`` tells it once each
        is saved under its own name, for the hooks to screen before any is saved. Saving may still number a name
        (``name_1``) or fail, which the model is then told in its place. Nothing is saved or closed here.
        """
        files = tool_result.output.get("files") if isinstance(tool_result.output, dict) else None
        if not files:
            return ""
        kept, left_out = files[:MAX_TOOL_RESULT_FILES], files[MAX_TOOL_RESULT_FILES:]
        if not (self.sandbox_backend or self.file_store_backend):
            return self._unsaved_files_note([file for file in kept if isinstance(file, DiskFile)], left_out)
        root = f"{self.sandbox_backend.base_path.rstrip('/')}/" if self.sandbox_backend else ""
        saved, not_saved = [], []
        for file in kept:
            if isinstance(file, (io.BytesIO, bytes, DiskFile)):
                saved.append(f"{root}{self._tool_file_name(file)}")
            else:
                error = self._tool_file_type_error(file)
                not_saved.append(f"{self._tool_file_label(file)} ({type(error).__name__}: {error})")
        return self._saved_files_note(saved, not_saved, len(left_out))

    def _unsaved_files_note(self, on_disk: list[DiskFile], left_out: list[Any]) -> str:
        """What an agent with no workspace tells the model of the files on disk a tool returned, which it does not
        keep, or "" when there are none."""
        left_on_disk = sum(isinstance(file, DiskFile) for file in left_out)
        if not (on_disk or left_on_disk):
            return ""
        names = told_file_names([self._tool_file_label(file) for file in on_disk], left_on_disk)
        return (
            f"Files not saved (the agent has no sandbox or file store): {names}. If you asked the tool for a file,"
            " call it again without asking for one, so its answer holds the content."
        )

    @staticmethod
    def _saved_files_note(saved: list[str], not_saved: list[str], left_out: int) -> str:
        """What the model is told of the files a tool returned to an agent with a workspace: those saved, by where
        they are, and those not saved, with why, or left out past the first ``MAX_TOOL_RESULT_FILES``."""
        notes = [f"Files saved: {told_file_names(saved)}"] if saved else []
        if not_saved or left_out:
            why = f"the agent keeps at most {MAX_TOOL_RESULT_FILES} files of a tool's result"
            notes.append(f"Files not saved: {told_file_names(not_saved, left_out, why)}")
        return "\n".join(notes)

    @staticmethod
    def _discard_tool_files(tool_result: RunnableResult) -> None:
        """Close the files on disk of a result the hooks blocked, which is never saved: closing deletes the ones a tool
        made for it (``DiskFile.temporary``)."""
        files = tool_result.output.get("files") if isinstance(tool_result.output, dict) else None
        for file in files or []:
            if isinstance(file, DiskFile):
                file.close()

    @staticmethod
    def _tool_file_type_error(file: Any) -> TypeError:
        return TypeError(f"unsupported file type {type(file).__name__}")

    def _save_tool_file(self, tool: Node, file: Any) -> str:
        """Save one file a tool returned in the workspace and return where it is."""
        if isinstance(file, DiskFile):
            try:
                with file.open() as content:
                    path = self._store_tool_file(tool, file, content)
            finally:
                file.close()
            file.path = path
            return path
        if isinstance(file, io.BytesIO):
            file.seek(0)
            try:
                return self._store_tool_file(tool, file, file)
            finally:
                file.seek(0)
        if isinstance(file, bytes):
            return self._store_tool_file(tool, file, file)
        raise self._tool_file_type_error(file)

    def _store_tool_file(self, tool: Node, file: io.BytesIO | bytes | DiskFile, content: bytes | BinaryIO) -> str:
        """Store ``content``, the bytes of ``file``, under the name the workspace gives it; return its path."""
        workspace: Sandbox | FileStore = self.sandbox_backend or self.file_store_backend
        overwrite = bool(getattr(file, "overwrite_allowed", False))
        name = self._tool_file_name(file)
        if self.sandbox_backend:
            root = f"{self.sandbox_backend.base_path.rstrip('/')}/"

            def exists(candidate: str) -> bool:
                return self.sandbox_backend.exists(f"{root}{candidate}")

        else:
            root, exists = "", self.file_store_backend.exists
            # A sub-agent sharing the store may return a file its parent already saved, or the other way round.
            if not overwrite and self._file_store_holds(name, content):
                return name

        name = self._claim_tool_file_name(workspace, name, None if overwrite else exists)
        try:
            stored = workspace.store(
                file_path=f"{root}{name}",
                content=content,
                content_type=getattr(file, "content_type", None) or DEFAULT_CONTENT_TYPE,
                metadata={
                    "description": getattr(file, "description", None) or f"File the tool '{tool.name}' generated",
                    "source": "tool_generated",
                },
                overwrite=overwrite,
            )
            # A file store may keep a file saved under the name since it was claimed, and answer with that file.
            if not (overwrite or self.sandbox_backend or self._holds_content(stored, content)):
                raise StoredFileExistsError(f"another file was saved as {name} first", operation="store", path=name)
        finally:
            self._release_tool_file_name(workspace, name)
        return stored.path

    def _claim_tool_file_name(
        self, workspace: Sandbox | FileStore, name: str, exists: Callable[[str], bool] | None
    ) -> str:
        """Claim a name to save a file under, until ``_release_tool_file_name``.

        Without ``exists`` that is ``name``, which the file replaces, unless a save under way is using it or a call run
        at the same time saved a file under it (``_parallel_tool_calls``): then the file is refused, as only one of
        the two would be kept. Otherwise it is the first of ``name``, ``name_1``, ``name_2`` ..., from the one after
        the last this run gave out, that no save under way is using and the workspace holds no file of. The number
        goes before the extension of the file's own name, never into a folder's: ``reports.v2/data`` is followed by
        ``reports.v2/data_1``. The workspace is asked outside the lock, so other saves never wait on it: a name is
        claimed first, and let go again when the workspace holds it.
        """
        if exists is None:
            with self._tool_files_lock:
                saved_together = self._parallel_saved_names
                if self._tool_files_in_flight.get(id(workspace), Counter())[name] or (
                    saved_together is not None and name in saved_together.get(id(workspace), ())
                ):
                    raise StoredFileExistsError(
                        f"a call run at the same time saves a file as {name}; call the tool again with another file"
                        " name",
                        operation="store",
                        path=name,
                    )
                self._tool_files_in_flight.setdefault(id(workspace), Counter())[name] += 1
                if saved_together is not None:
                    saved_together.setdefault(id(workspace), set()).add(name)
            return name

        folder, slash, base = name.rpartition("/")
        base_stem, extension = self._split_upload_filename(base)
        stem = f"{folder}{slash}{base_stem}"
        key = (id(workspace), name)
        while True:
            with self._tool_files_lock:
                in_flight = self._tool_files_in_flight.setdefault(id(workspace), Counter())
                suffix = self._tool_file_suffixes.get(key, 0)
                candidate = f"{stem}_{suffix}{extension}" if suffix else name
                while in_flight[candidate]:
                    suffix += 1
                    candidate = f"{stem}_{suffix}{extension}"
                in_flight[candidate] += 1
            free = False
            try:
                free = not exists(candidate)
            finally:
                if not free:
                    self._release_tool_file_name(workspace, candidate)
            with self._tool_files_lock:
                self._tool_file_suffixes[key] = max(self._tool_file_suffixes.get(key, 0), suffix + 1)
                if free and self._parallel_saved_names is not None:
                    self._parallel_saved_names.setdefault(id(workspace), set()).add(candidate)
            if free:
                return candidate

    @contextmanager
    def _parallel_tool_calls(self):
        """Run the calls of a parallel group: none of them replaces a file another of them saved
        (``_claim_tool_file_name``). A later call replaces it as before."""
        self._parallel_saved_names = {}
        try:
            yield
        finally:
            self._parallel_saved_names = None

    def _release_tool_file_name(self, workspace: Sandbox | FileStore, name: str) -> None:
        with self._tool_files_lock:
            in_flight = self._tool_files_in_flight.get(id(workspace), Counter())
            in_flight[name] -= 1
            if in_flight[name] <= 0:
                del in_flight[name]
            if not in_flight:
                self._tool_files_in_flight.pop(id(workspace), None)

    def _file_store_holds(self, name: str, content: bytes | BinaryIO) -> bool:
        """Whether the file store holds ``content`` under ``name`` already. The store is asked for that one file and
        never listed, so saving many files costs each no more than saving it alone. Sizes are compared first, so
        ``content`` is read only when it may be the same."""
        try:
            held = self.file_store_backend.retrieve(name)
        except StoredFileNotFoundError:
            return False
        return len(held) == self._content_size(content) and self._same_bytes(held, content)

    @classmethod
    def _holds_content(cls, info: FileInfo, content: bytes | BinaryIO) -> bool:
        """Whether a stored file holds ``content``: by its size, and by its bytes where the store gives them."""
        return info.size == cls._content_size(content) and (
            info.content is None or cls._same_bytes(info.content, content)
        )

    @staticmethod
    def _same_bytes(held: bytes, content: bytes | BinaryIO) -> bool:
        """Whether ``content`` is ``held``, read a chunk at a time when it is a file, which is left where it was."""
        if isinstance(content, bytes):
            return held == content
        start = content.tell()
        content.seek(0)
        try:
            offset = 0
            while chunk := content.read(_COMPARED_CHUNK_BYTES):
                if not held.startswith(chunk, offset):
                    return False
                offset += len(chunk)
            return offset == len(held)
        finally:
            content.seek(start)

    @staticmethod
    def _content_size(content: bytes | BinaryIO) -> int:
        if isinstance(content, bytes):
            return len(content)
        start = content.tell()
        try:
            return content.seek(0, io.SEEK_END)
        finally:
            content.seek(start)

    def _tool_file_name(self, file: io.BytesIO | bytes | DiskFile) -> str:
        """The name a file a tool returned is saved under, relative to the workspace: its own name, with an
        extension from its content type when it has none, or ``file`` with that extension. The file's own name is
        cleaned again once the extension is on it, so the whole name keeps to the length of any file name."""
        name = getattr(file, "name", None)
        content_type = getattr(file, "content_type", None) or ""
        extension = self._extension_for_mime_type(content_type)
        folder, slash, base = self._workspace_file_name(name, default="").rpartition("/")
        if not base:
            base = f"file{extension}"
        elif not self._split_upload_filename(base)[1] and content_type not in ("", DEFAULT_CONTENT_TYPE):
            base += extension
        return f"{folder}{slash}{sanitize_filename(base)}"

    def _tool_file_label(self, file: Any) -> str:
        """How the model is told of a file it may not find in the workspace."""
        if isinstance(file, (io.BytesIO, bytes, DiskFile)):
            return self._tool_file_name(file)
        return sanitize_filename(str(getattr(file, "name", None) or ""), default=type(file).__name__)

    def _workspace_file_name(self, name: str | None, default: str) -> str:
        """Where a file a tool generated goes, relative to the workspace.

        The name keeps its folders, so files that share a file name stay apart: ``charts/q3.png`` stays
        as it is and ``/tmp/emea/result.csv`` becomes ``tmp/emea/result.csv``. A name in the sandbox's own
        folder (``/home/user/data/orders.jsonl``) or in the home folder (``~/data/orders.jsonl``) already names a
        place in the workspace, so it is taken from there, as ``data/orders.jsonl``, rather than nested in it once
        more. A drive letter, a leading ``/`` and any ``..`` that would climb out of the workspace are dropped,
        and a file aimed at the agent's own ``._agent/`` folder keeps only its file name, so a tool cannot write
        outside the workspace or over the agent's todo list. Each folder and the file name are then sanitized as
        any file name is (``sanitize_filename``): a character that does not show as itself goes, so a name cannot
        start a line of its own in what the model is told, and so do leading dots, so no tool writes a hidden file
        such as ``.profile`` or into the agent's own ``.tools/``.
        """
        path = posixpath.normpath(re.sub(r"^[A-Za-z]:", "", (name or "").replace("\\", "/")))
        base = f"{self.sandbox_backend.base_path.rstrip('/')}/" if self.sandbox_backend else None
        if base and path.startswith(base):
            path = path[len(base) :]
        parts = [part for part in path.removeprefix("~/").split("/") if part not in ("", ".", "..")]
        if parts and parts[0] == RESERVED_AGENT_PATH_PREFIX:
            return sanitize_filename(parts[-1], default=default)
        return "/".join(part for part in map(sanitize_filename, parts) if part) or default

    def _upload_files_to_sandbox(self, normalized_files: list) -> list[str]:
        """Upload file-like objects to the sandbox backend."""
        file_paths = [""] * len(normalized_files)
        seen_names = self._list_existing_sandbox_file_names()
        for index, file_obj in enumerate(normalized_files):
            file_name = getattr(file_obj, "name", None)
            if file_name and hasattr(file_obj, "read"):
                try:
                    if hasattr(file_obj, "seek"):
                        file_obj.seek(0)
                    content = file_obj.read()
                    if isinstance(content, str):
                        content = content.encode("utf-8")
                    unique_file_name = self._get_unique_upload_filename(file_name, seen_names)
                    input_path = f"{self.sandbox_backend.base_path.rstrip('/')}/input/{unique_file_name}"
                    destination_path = self.sandbox_backend.upload_file(
                        unique_file_name, content, destination_path=input_path
                    )
                    file_paths[index] = destination_path
                except Exception as e:
                    logger.warning(f"Failed to upload file {file_name} to sandbox: {e}")
        return file_paths

    def _upload_files_to_file_store(self, normalized_files: list) -> list[str]:
        """Store file-like objects in the file store backend."""
        file_paths = [""] * len(normalized_files)
        seen_names: set[str] = set()

        def file_exists(candidate: str) -> bool:
            try:
                return bool(self.file_store_backend.exists(candidate))
            except Exception:
                return False

        for index, file_obj in enumerate(normalized_files):
            file_name = getattr(file_obj, "name", None)
            if not file_name or not hasattr(file_obj, "read"):
                continue
            try:
                if hasattr(file_obj, "seek"):
                    file_obj.seek(0)
                content = file_obj.read()
                if isinstance(content, str):
                    content = content.encode("utf-8")
                description = getattr(file_obj, "description", "User-provided file")
                unique_file_name = self._get_unique_upload_filename(file_name, seen_names, exists_check=file_exists)
                self.file_store_backend.store(
                    file_path=unique_file_name,
                    content=content,
                    content_type=getattr(file_obj, "content_type", "application/octet-stream"),
                    metadata={"description": description, "source": USER_UPLOAD_SOURCE},
                    overwrite=False,
                )
                file_paths[index] = unique_file_name
            except Exception as e:
                logger.warning(f"Failed to store file {file_name} in file store: {e}")
        return file_paths

    def _setup_in_memory_file_store_and_tools(self) -> None:
        """Create in-memory file store and file tools when files are uploaded and no sandbox/file store exists."""
        had_artifacts = bool(self.artifacts_backend)
        self.file_store = FileStoreConfig(enabled=True, backend=InMemoryFileStore())
        self._file_store_auto_created = True
        file_tools = [
            FileReadTool(file_store=self.file_store_backend, llm=self.llm),
            FileSearchTool(file_store=self.file_store_backend),
            FileListTool(file_store=self.file_store_backend),
        ]
        # The agent recreates these tools from its file_store config on load, so they are not serialized.
        self._excluded_tool_ids.update(t.id for t in file_tools)
        self.tools.extend(file_tools)
        new_tool_description = self.tool_description
        self.system_prompt_manager.set_initial_variable("tool_description", new_tool_description)
        gained_artifacts = bool(self.artifacts_backend) and not had_artifacts
        from dynamiq.nodes.agents.agent import Agent

        if isinstance(self, Agent):
            # FUNCTION_CALLING and STRUCTURED_OUTPUT send the tool schemas built at init: without a
            # rebuild the prompt names the file tools while the request does not let the model call them.
            self._tools, self._response_format = self._build_inference_schemas(self._offered_tools(self.tools))
            if self.system_prompt_manager._prompt_blocks.get("tools") == "" or gained_artifacts:
                # The canonical config, not a second copy: the tools added above make
                # `has_tools` true on their own, and fields added later cannot be missed here.
                self.system_prompt_manager.build_react_prompt(self._react_prompt_config())

    def _keep_uploads_within_conversation(self, owner: tuple[str | None, str | None]) -> None:
        """Empty the store created for uploads when this run belongs to another user or session.

        One instance can serve many conversations, so a store kept from another one would show its
        files, possibly another user's, to this run. Later turns of the same conversation keep them,
        since its memory still names them. A resumed run keeps the files its checkpoint restored.
        """
        previous_owner, self._file_store_owner = self._file_store_owner, owner
        restored, self._file_store_restored = self._file_store_restored, False
        if previous_owner != owner and not restored:
            self._empty_auto_created_file_store()

    def _empty_auto_created_file_store(self) -> None:
        """Delete every file in the store created for uploads; a store the caller configured is left alone."""
        store = self.file_store_backend if self._file_store_auto_created else None
        if store is None:
            return
        for info in store.list_files(recursive=True):
            store.delete(info.path)

    def _inject_attached_files_into_message(
        self,
        input_message: Message | VisionMessage,
        files: list[io.BytesIO],
        file_paths: list[str] | None = None,
    ) -> Message | VisionMessage:
        if not files:
            return input_message

        if not isinstance(input_message, Message):
            return input_message

        file_lines = []

        normalized_paths = file_paths or []
        for index, f in enumerate(files):
            name = getattr(f, "name", None) or "unnamed_file"
            description = getattr(f, "description", "") or ""
            description = description.strip()
            saved_path = normalized_paths[index] if index < len(normalized_paths) else ""
            if not saved_path:
                saved_path = "File is not stored."

            saved_suffix = f" (saved as: {saved_path})"
            if description:
                file_lines.append(f"- {name}{saved_suffix}: {description}")
            else:
                file_lines.append(f"- {name}{saved_suffix}")

        if not file_lines:
            return input_message

        file_section = "\n".join(["\nAttached files available to you:"] + file_lines) + "\n"

        if isinstance(input_message.content, str):
            input_message.content = f"{input_message.content.rstrip()}{file_section}"
        else:
            input_message.content = input_message.content + file_section

        return input_message

    def _inject_attached_media_references_into_message(
        self, input_message: Message | VisionMessage, references: list[str]
    ) -> Message | VisionMessage:
        """Surface media URLs/paths as plain text when the LLM can't consume them as vision
        content. These are external references (not binary payloads), so they're rendered
        as text rather than routed through the file-upload pipeline, which only handles
        bytes/BytesIO content.
        """
        if not references or not isinstance(input_message, Message):
            return input_message

        lines = [f"- {ref}" for ref in references]
        section = (
            "\n".join(["\nMedia attachments not supported by this model (referenced by URL/path):"] + lines) + "\n"
        )

        if isinstance(input_message.content, str):
            input_message.content = f"{input_message.content.rstrip()}{section}"
        else:
            input_message.content = input_message.content + section

        return input_message

    def _inject_attached_media_into_message(
        self,
        input_message: Message | VisionMessage,
        images: list[str | io.BytesIO | bytes],
        videos: list[str | io.BytesIO | bytes],
    ) -> Message | VisionMessage:
        """Convert image/video attachments into vision content blocks the LLM can actually
        see, instead of leaving them as opaque text references.

        Only applies when input_message is still a plain Message -- a caller-provided
        VisionMessage (e.g. one built with its own Jinja placeholders, like `input_message=`
        on Agent construction) is left untouched, matching `_inject_attached_files_into_message`.
        Callers are expected to have already dropped any images/videos the configured LLM
        doesn't support (see `is_vision_supported`/`is_video_input_supported`).
        """
        if not images and not videos:
            return input_message

        if not isinstance(input_message, Message):
            return input_message

        content = []
        if input_message.content:
            content.append(VisionMessageTextContent(text=input_message.content))

        for image in images:
            try:
                content.append(VisionMessageImageContent(image_url=VisionMessageImageURL(url=media_url(image))))
            except Exception as e:
                logger.error(f"Agent {self.name} - {self.id}: error processing image attachment: {str(e)}")

        for video in videos:
            try:
                video_url = media_url(video, VIDEO_URL_PREFIXES)
                content.append(VisionMessageFileContent(file=VisionMessageFileData(file_data=video_url)))
            except Exception as e:
                logger.error(f"Agent {self.name} - {self.id}: error processing video attachment: {str(e)}")

        if not content:
            return input_message

        return VisionMessage(content=content, role=input_message.role, static=input_message.static)

    @property
    def file_store_backend(self) -> FileStore | None:
        """Get the file store backend from the configuration if enabled."""
        return self.file_store.backend if self.file_store.enabled else None

    @property
    def memory_store_backend(self) -> MemoryStore | None:
        """The agent's memory backend when one is enabled."""
        return self.memory_store.backend if self.memory_store and self.memory_store.enabled else None

    @property
    def artifacts_backend(self) -> ArtifactBackend | None:
        """The artifact backend when artifacts are enabled and the current run has a workspace for them."""
        if not (self.artifacts and self.artifacts.enabled):
            return None
        if not (self.sandbox_backend or self.file_store_backend):
            return None
        return self.artifacts.backend

    @property
    def sandbox_backend(self) -> Sandbox | None:
        """The effective sandbox backend: a borrowed shared-sandbox view when set (so uploads,
        output collection, skills and cleanup target it too), else the own configured backend.
        """
        if self._shared_sandbox_view is not None:
            return self._shared_sandbox_view
        return self.sandbox.backend if self.sandbox and self.sandbox.enabled else None

    def _maybe_enter_shared_session(self, kwargs: dict):
        """Establish a shared execution session for this subtree if this agent owns one.

        Returns a ContextVar token to reset later, or None when nothing was set
        (flag off, no sandbox, or a session already exists and is inherited).
        """
        if _shared_session.get() is not None:
            # Inherit the ancestor's session. By design the OUTERMOST sharing owner owns the whole
            # subtree's session: a nested agent that also sets share_sandbox_with_subagents does not
            # open a separate sub-session, so its own sharing_scope is intentionally not re-applied to
            # its descendants (they keep borrowing the outer owner's sandbox).
            return None

        # Sandbox sharing needs a view-capable backend; warn (but still consider browser sharing)
        # when the flag is on yet the sandbox is missing or not view-capable.
        wants_sandbox = False
        if self.share_sandbox_with_subagents:
            if self.sandbox_backend is None:
                logger.warning(
                    "Agent %s - %s: share_sandbox_with_subagents is enabled but this agent has no sandbox "
                    "of its own to share; subagents will not share a sandbox. Configure a sandbox on this "
                    "agent to enable sharing.",
                    self.name,
                    self.id,
                )
            elif not getattr(self.sandbox_backend, "supports_views", False):
                logger.warning(
                    "Agent %s - %s: share_sandbox_with_subagents is enabled but this agent's sandbox backend "
                    "(%s) does not support shared views; subagents will not share a sandbox. Use a "
                    "view-capable backend (e.g. E2B) to enable sharing.",
                    self.name,
                    self.id,
                    type(self.sandbox_backend).__name__,
                )
            else:
                wants_sandbox = True

        wants_browser = self.share_browser_session_with_subagents
        if not wants_sandbox and not wants_browser:
            return None

        session = SharedSession(
            sandbox=self.sandbox_backend if wants_sandbox else None,
            share_sandbox=wants_sandbox,
            share_browser=wants_browser,
            owner_run_id=str(kwargs.get("run_id") or self.id),
            owner_agent_id=self.id,
            sharing_scope=self.sandbox_sharing_scope,
        )
        return _shared_session.set(session)

    def _exit_shared_session(self, token) -> None:
        """Reset the ContextVar set by `_maybe_enter_shared_session`."""
        if token is not None:
            _shared_session.reset(token)

    def _release_shared_browser_for_delegate(self, should_release: bool) -> None:
        """Hand the shared page to a subagent for the duration of a delegate call.

        Holding control while parked would block a subagent that needs the page. Releasing costs
        nothing (one live session, nothing closes); this agent re-takes control at its next call.
        """
        if not should_release:
            return
        ss = active_browser_session()
        run_key = _current_agent_run.get()
        if ss is not None and run_key is not None:
            ss.release_page_control(run_key)

    def _teardown_shared_browser(self, shared_session_token) -> None:
        """Release the shared page, and — if this agent owns the session — end it.

        Runs in execute()'s finally for every agent. Releasing closes nothing; the session is ended
        once, by the owner (which also persists its Context).
        """
        ss = active_browser_session()
        if ss is None:
            return
        run_key = _current_agent_run.get()
        if run_key is not None:
            ss.release_page_control(run_key)
        if shared_session_token is not None:
            ss.end_browser_session()

    def _maybe_surface_live_view(self, execution_result: dict, shared_session_token) -> None:
        """Owner-only: add the shared browser's live-view URL to the run result."""
        if shared_session_token is None:
            return
        ss = active_browser_session()
        if ss is None:
            return
        url = ss.browser_live_view_url()
        if url:
            execution_result["live_view_url"] = url

    def _resolve_tools_sandbox(self):
        """The sandbox this agent builds its OWN tools from at construction — always its own
        backend. Borrowing is resolved at run time in ``execute()`` instead (that is what lets
        initialized-mode subagents share, since ``_shared_sandbox_view`` is None at construction).
        """
        return self.sandbox_backend

    def _configured_sandbox_backend(self) -> "Sandbox | None":
        """This agent's OWN configured sandbox backend, ignoring any borrowed shared view."""
        return self.sandbox.backend if self.sandbox and self.sandbox.enabled else None

    def _maybe_borrow_shared_sandbox(self) -> list[Node] | None:
        """Resolve a per-agent view of the owner's shared sandbox at run time.

        Called from ``execute()``. When this agent is a *borrower* under an active shared
        session, build sandbox tools on a fresh per-agent view of the shared sandbox and
        return them as a run-time overlay (published via ``_shared_sandbox_tools``). Returns
        None when this agent should not borrow:

        - no active/shareable session;
        - this agent *owns* the shared sandbox (its own tools already use it);
        - it uses a file store (file store and sandbox are mutually exclusive); or
        - scope is AUGMENT and it brings its own sandbox.

        Sets ``_shared_sandbox_view`` / ``_sandbox_is_shared`` when it borrows. Works for both
        factory- and initialized-mode subagents since the session ContextVar is visible in
        ``execute()`` regardless of when the instance was built.
        """
        session = _shared_session.get()
        if session is None or not session.share_sandbox:
            return None

        # Identify the owner by agent id, not backend object identity: a subagent may be configured
        # with the same Sandbox object as the owner and must still get its own isolated /work view.
        if session.owner_agent_id == self.id:
            return None  # the owner already uses the shared sandbox via its own tools

        own = self._configured_sandbox_backend()
        if self.file_store_backend is not None:
            return None  # file-store agents never join the shared sandbox

        if session.sharing_scope == SandboxSharingScope.AUGMENT and own is not None:
            return None  # augment: keep this subagent's own sandbox

        # Key the workdir on the stable instance id so a reused initialized subagent lands in the
        # SAME /work/<key> across calls (its relative-path files persist). Factory subagents are
        # rebuilt per call and so still rotate.
        key = f"{(self.sanitize_tool_name(self.name) or 'subagent').lower()}-{self.id}"
        view = session.sandbox_view_for(key)
        if view is None:
            return None

        # Build tools BEFORE committing any instance state, so a failure here leaves this agent
        # untouched: no latched view and the dedicated sandbox not yet released.
        tools = view.get_tools(llm=self.llm)
        for tool in tools:
            if tool.is_postponed_component_init:
                tool.init_components()
            tool.is_optimized_for_agents = True

        # A distinct own backend (not the shared sandbox itself) that scope=ALL routes off. We do NOT
        # tear it down here — reused initialized subagents must keep it for later standalone use; a
        # factory subagent's orphan is torn down in cleanup_factory_agent. Record it so cleanup can
        # find it, but never treat the shared sandbox object as an orphan to kill.
        overrode_own = own is not None and own is not session.get_sandbox()
        if overrode_own:
            logger.warning(
                "Agent %s - %s: sandbox_sharing_scope=ALL overrides this subagent's own sandbox; "
                "routing it onto the owner's shared sandbox instead.",
                self.name,
                self.id,
            )

        self._overridden_own_backend = own if overrode_own else None
        self._sandbox_is_shared = True
        self._shared_sandbox_view = view
        # Ingest this subagent's sandbox-skills into the borrowed view. Init-time ingestion was
        # skipped (it had no own sandbox then), but its SkillsTool reads SKILL.md files from the
        # shared sandbox, so they must be present there. No-op when the agent has no sandbox-skills.
        self._ensure_skills_ingested_for_sandbox()
        return tools

    def _release_shared_sandbox_view(self, restore_to: "Sandbox | None" = None) -> None:
        """Disconnect this call's borrowed view and restore the previously active one.

        ``restore_to`` is the view that was active before this call borrowed; passing it lets a
        nested ``execute()`` on the same instance restore the outer run's view instead of clearing
        it. ``kill=False`` keeps the shared sandbox alive for the owner and other subagents; only
        this call's client connection is dropped. ``_sandbox_is_shared`` stays latched so
        ``cleanup_factory_agent`` never kills the shared sandbox.
        """
        view = self._shared_sandbox_view
        self._shared_sandbox_view = restore_to
        if view is None or view is restore_to:
            return
        try:
            view.close(kill=False)
        except Exception as e:
            logger.warning("Agent %s - %s: shared sandbox view close failed: %s", self.name, self.id, e)

    @property
    def _runtime_tools(self) -> list[Node]:
        """The tools offered to the model: ``_all_runtime_tools`` minus those a hook always refuses."""
        return self._offered_tools(self._all_runtime_tools)

    @property
    def _all_runtime_tools(self) -> list[Node]:
        """Instance tools plus any per-call overlays, before hooks hide any.

        Overlays: long-term-memory tools bound to user_id (``_run_extra_tools``) and shared-sandbox
        tools bound to a per-agent view (``_shared_sandbox_tools``). When a shared-sandbox overlay is
        active, this agent's OWN sandbox tools are hidden (scope=ALL override) so the model sees a
        single, consistent sandbox toolset.
        """
        tools = self.tools
        sandbox_overlay = _shared_sandbox_tools.get()
        # Only strip own sandbox tools when the overlay actually provides replacements. An empty
        # (but non-None) overlay must not leave the agent with no sandbox tools at all.
        if sandbox_overlay and self._own_sandbox_tool_ids:
            tools = [t for t in tools if t.id not in self._own_sandbox_tool_ids]
        result = list(tools)
        ltm_overlay = _run_extra_tools.get()
        if ltm_overlay:
            result += ltm_overlay
        if sandbox_overlay:
            result += sandbox_overlay
        return result

    def _offered_tools(self, tools: list[Node]) -> list[Node]:
        """The tools minus those a hook always refuses (``tool_policy`` ``deny``): the model is not told about them,
        so it does not keep calling a tool that can only be refused."""
        ctx = current_hook_ctx.get()
        active_hooks = [hook for _, hook in ctx.hooks] if ctx is not None else self.hooks
        hiding = [hook for hook in active_hooks if type(hook).hides_tool is not Hook.hides_tool]
        if not hiding:
            return tools
        return [
            tool
            for tool in tools
            if not any(
                hook.hides_tool(tool.name, getattr(getattr(tool, "_owner_server", None), "name", None))
                or (
                    hasattr(hook, "lists_tool_id")
                    and hook.lists_tool_id(getattr(tool, "authored_id", None))
                    and getattr(hook, "deny", False)
                    and getattr(hook, "on_violation", None) == BlockAs.OBSERVATION
                )
                for hook in hiding
            )
        ]

    def _tool_cache_key(self, tools: list[Node]) -> tuple:
        ctx = current_hook_ctx.get()
        hooks = tuple(id(h) for _, h in ctx.hooks) if ctx is not None else tuple(id(h) for h in self.hooks)
        return (
            tuple(id(t) for t in tools),
            getattr(self, "inference_mode", None),
            hooks,
        )

    def _offered_tool_names(self, tools: list[Node]) -> list[str]:
        """The name the model is offered each of ``tools`` under, in the same order.

        That is ``sanitize_tool_name(tool.name)``, cut in function calling to the length providers accept, except for
        an MCP tool whose name another offered tool also has, or that keeps no character a provider accepts: it gets a
        name of its own (``github_search``). The names belong to this agent only. Tool objects are shared (a server's
        ``get_mcp_tools`` returns the same ones to every agent) and keep their own names, which hooks, tool_params,
        tracing and the MCP server go by. The agent's own tools are named first, so tools listed for one run never
        change the names the others get.
        """
        cache_key = self._tool_cache_key(tools)
        cached = getattr(self, "_offered_names_cache", None)
        if cached is not None and cached[0] == cache_key:
            return cached[1]
        named: dict[int, str] = {}
        taken: set[str] = set()
        for group in (self._offered_tools(self.tools), tools):
            fresh = list({id(tool): tool for tool in group if id(tool) not in named}.values())
            named.update(zip(map(id, fresh), self._assign_offered_names(fresh, taken)))
        result = [named[id(tool)] for tool in tools]
        self._offered_names_cache = (cache_key, result)
        return result

    def _assign_offered_names(self, tools: list[Node], taken: set[str]) -> list[str]:
        """Names for ``tools`` that differ from each other and from ``taken``, which gets them added."""
        inference_mode = getattr(self, "inference_mode", None)
        max_length = (
            get_inference_strategy(inference_mode).max_tool_name_length if inference_mode is not None else None
        )
        bases = [_fit_tool_name(self.sanitize_tool_name(tool.name), max_length) for tool in tools]
        counts = Counter(bases)
        clashing = {base for base in bases if counts[base] > 1 or base in taken}
        taken.update(bases)
        names = []
        for tool, base in zip(tools, bases):
            if isinstance(tool, MCPTool) and (not base or base in clashing):
                base = self._mcp_tool_name_apart(tool, taken, max_length)
                taken.add(base)
            names.append(base)
        return names

    def _mcp_tool_name_apart(self, tool: MCPTool, taken: set[str], max_length: int | None) -> str:
        """A name for ``tool`` that is not in ``taken``: its server's name and its own, then a hash while taken."""
        server_id, server_name = _mcp_server_of(tool)
        prefix = self.sanitize_tool_name(server_name or "") or "mcp"
        own = self.sanitize_tool_name(tool.name)
        name = _fit_tool_name(f"{prefix}_{own}" if own else prefix, max_length)
        if not own or name in taken:
            # Servers left at the default name share the prefix; the server id sets them apart, and the attempt
            # number covers servers that share an id too.
            seed = f"{server_id or tool.id}:{tool.name}"
            for attempt in itertools.count():
                digest = hashlib.sha256(f"{seed}:{attempt}".encode()).hexdigest()[:8]
                candidate = _fit_tool_name(f"{name}_{digest}", max_length)
                if candidate not in taken:
                    name = candidate
                    break
        notice = (server_id or tool.id, tool.name, name)
        if notice not in self._renamed_tool_notices:
            self._renamed_tool_notices.add(notice)
            reason = "another tool has the same name" if own else "its name has no character a provider accepts"
            logger.warning(
                f"Agent {self.name} - {self.id}: MCP tool '{tool.name}' of server '{server_name or prefix}' is "
                f"offered to the model as '{name}': {reason}."
            )
        return name

    @property
    def tool_description(self) -> str:
        """Returns a description of the tools available to the agent."""
        tools = self._runtime_tools
        lines = []
        for name, tool in zip(self._offered_tool_names(tools), tools):
            # Unless it had to be renamed, a tool is listed by its own name, as before.
            shown = tool.name if name == self.sanitize_tool_name(tool.name) else name
            lines.append(f"- {shown}: {(tool.description or '').strip()}")
        return "\n".join(lines)

    @property
    def tool_names(self) -> str:
        """Returns a comma-separated list of tool names available to the agent."""
        return ",".join(self._offered_tool_names(self._runtime_tools))

    @property
    def tool_by_names(self) -> dict[str, Node]:
        """Returns a dictionary mapping the names the model is offered to their Node objects."""
        tools = self._runtime_tools
        cache_key = self._tool_cache_key(tools)
        cached = getattr(self, "_tool_by_names_cache", None)
        if cached is not None and cached[0] == cache_key:
            return cached[1]
        mapping = dict(zip(self._offered_tool_names(tools), tools))
        self._tool_by_names_cache = (cache_key, mapping)
        return mapping

    def _record_artifact(self, tool_output_meta: dict[str, Any]) -> None:
        """Keep the latest ref per artifact created or updated this run; the run output returns them.

        The artifact tool returns one ref under ``artifact``; a sub-agent returns its run's refs under ``artifacts``.
        """
        refs = [tool_output_meta.get("artifact"), *(tool_output_meta.get("artifacts") or [])]
        for ref in refs:
            if isinstance(ref, dict) and ref.get("id"):
                self._run_artifacts[ref["id"]] = ref

    def reset_run_state(self):
        """Resets the agent's run state.

        IterativeCheckpointMixin fields (_iteration_state, _has_restored_iteration)
        are preserved — they are consumed once by _run_agent() via get_start_iteration().
        SubAgentTool call counts are preserved on resume so the per-run limit stays correct,
        and so are the tool outputs the paused run kept whole, which a new run drops.
        """
        self._run_depends = []
        self._run_ctx = self._run_ctx.reset(is_resumed=self.is_resumed)
        self._completed_loops = 0
        self.system_prompt_manager.reset()

        if not self.is_resumed:
            from dynamiq.nodes.tools.agent_tool import SubAgentTool

            for tool in self.tools:
                if isinstance(tool, SubAgentTool):
                    tool.reset_call_count()
            if self._kept_outputs is not None:
                self._kept_outputs.drop()

    def generate_prompt(self, block_names: list[str] | None = None, **kwargs) -> str:
        """Generates the prompt using specified blocks and variables."""
        return self.system_prompt_manager.generate_prompt(block_names=block_names, **kwargs)

    def _build_child_agent_context(self, child_agent: "Agent") -> dict[str, Any]:
        """Return context for child agents with per-agent ids to isolate their memory."""
        if not self._current_call_context:
            return {}

        suffix_raw = getattr(child_agent, "name", None) or getattr(child_agent, "id", None) or "subagent"
        suffix_clean = self.sanitize_tool_name(str(suffix_raw)) or "subagent"
        child_context: dict[str, Any] = {}

        for ctx_key in ("user_id", "session_id"):
            base_val = self._current_call_context.get(ctx_key)
            if base_val:
                child_context[ctx_key] = f"{base_val}:{suffix_clean}"

        if metadata := self._current_call_context.get("metadata"):
            child_context["metadata"] = metadata

        return child_context

    def get_clone_attr_initializers(self) -> dict[str, Callable[[Node], Any]]:
        base = super().get_clone_attr_initializers()
        from dynamiq.prompts import Prompt

        base.update(
            {
                "_prompt": (lambda _self: Prompt(messages=[]) if Prompt else None),
                # A clone keeps its outputs apart from the agent's, so neither's next run drops the other's.
                "_kept_outputs": lambda _self: None,
                "system_prompt_manager": lambda _self: _self.system_prompt_manager.clone(),
                "_run_ctx": lambda _self: AgentRunContext(),
                "_renamed_tool_notices": lambda _self: set(),
                "_excluded_tool_ids": lambda _self: set(_self._excluded_tool_ids),
            }
        )
        return base


class AgentManagerInputSchema(BaseModel):
    action: str = Field(..., description="Parameter to provide action to the manager")
    model_config = ConfigDict(extra="allow", strict=True, arbitrary_types_allowed=True)

    @model_validator(mode="after")
    def validate_action(self, context):
        action = self.action
        if not action or action not in context.context.get("actions"):
            error_message = (
                f"Invalid or missing action: {action}. "  # nosec B608: Static message construction, not SQL-related.
                "Please select an action "
                f"from {context.context.get('actions')}"  # nosec B608: Static message construction, not SQL-related.
            )
            raise InvalidActionException(error_message)
        return self


class AgentManager(Agent):
    """Manager class that extends the Agent class to include specific actions."""

    _actions: dict[str, Callable] = PrivateAttr(default_factory=dict)
    name: str = "agent-manager"
    input_schema: ClassVar[type[AgentManagerInputSchema]] = AgentManagerInputSchema

    @field_validator("hooks")
    @classmethod
    def _hooks_are_not_run(cls, value):
        if value:
            raise ValueError("A manager does not run hooks: set them on the agents it manages.")
        return value

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._init_actions()

    def to_dict(self, **kwargs) -> dict:
        """Converts the instance to a dictionary."""
        data = super().to_dict(**kwargs)
        data["_actions"] = {
            k: getattr(action, "__name__", str(action))
            for k, action in self._actions.items()
        }
        return data

    def _init_actions(self):
        """Initializes the default actions for the manager."""
        self._actions = {
            "plan": self._plan,
            "assign": self._assign,
            "final": self._final,
            "handle_input": self._handle_input,
        }

    def add_action(self, name: str, action: Callable):
        """Adds a custom action to the manager."""
        self._actions[name] = action

    def get_context_for_input_schema(self) -> dict:
        """Provides context for input schema that is required for proper validation."""
        return {"actions": list(self._actions.keys())}

    def execute(
        self, input_data: AgentManagerInputSchema, config: RunnableConfig | None = None, **kwargs
    ) -> dict[str, Any]:
        """Executes the manager agent with the given input data and action."""
        self.reset_run_state()
        config = config or RunnableConfig()
        self.run_on_node_execute_run(config.callbacks, **kwargs)

        action = input_data.action

        self.system_prompt_manager.update_variables(dict(input_data))

        kwargs = kwargs | {"parent_run_id": kwargs.get("run_id")}
        kwargs.pop("run_depends", None)
        _result_llm = self._actions[action](config=config, **kwargs)
        result = {"action": action, "result": _result_llm}

        return {
            "content": result,
        }

    def _plan(self, config: RunnableConfig, **kwargs) -> str:
        """Executes the 'plan' action."""
        prompt = self.system_prompt_manager.render_block(
            "plan", **(self.system_prompt_manager._prompt_variables | kwargs)
        )
        llm_result = self._run_llm([Message(role=MessageRole.USER, content=prompt)], config, **kwargs).output["content"]

        return llm_result

    def _assign(self, config: RunnableConfig, **kwargs) -> str:
        """Executes the 'assign' action."""
        prompt = self.system_prompt_manager.render_block(
            "assign", **(self.system_prompt_manager._prompt_variables | kwargs)
        )
        llm_result = self._run_llm([Message(role=MessageRole.USER, content=prompt)], config, **kwargs).output["content"]

        return llm_result

    def _final(self, config: RunnableConfig, **kwargs) -> str:
        """Executes the 'final' action."""
        prompt = self.system_prompt_manager.render_block(
            "final", **(self.system_prompt_manager._prompt_variables | kwargs)
        )
        llm_result = self._run_llm([Message(role=MessageRole.USER, content=prompt)], config, **kwargs).output["content"]
        if self.streaming.enabled:
            return self.stream_content(
                content=llm_result,
                step="manager_final_output",
                source=self.name,
                config=config,
                **kwargs,
            )
        return llm_result

    def _handle_input(self, config: RunnableConfig, **kwargs) -> str:
        """
        Executes the single 'handle_input' action to either respond or plan
        based on user request complexity.
        """
        prompt = self.system_prompt_manager.render_block(
            "handle_input", **(self.system_prompt_manager._prompt_variables | kwargs)
        )
        llm_result = self._run_llm([Message(role=MessageRole.USER, content=prompt)], config, **kwargs).output["content"]
        return llm_result
