import json
import threading
import traceback
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from functools import cached_property
from importlib.metadata import PackageNotFoundError, distribution
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from dynamiq.callbacks import BaseCallbackHandler
from dynamiq.callbacks.base import get_execution_run_id, get_parent_run_id, get_run_id
from dynamiq.clients import BaseTracingClient, DynamiqTracingClient
from dynamiq.utils import JsonWorkflowEncoder, format_value, generate_uuid

UTC = timezone.utc

PROMPT_MESSAGES_BASE_KEY = "messages_base"

# Module level because a handler is pickled by the process executor, and a lock cannot be.
_LAST_PROMPTS_LOCK = threading.Lock()

# Node keys a trace always keeps as they are: what the platform reads from a run (the trace graph, run stats, the
# LLM prompt) and the input and output some nodes carry in their configuration.
TRACING_NODE_KEPT_KEYS = frozenset({"id", "name", "type", "group", "model", "prompt", "input", "output"})
# Node keys whose values are data or schemas, where a null or an empty value needs to be included.
TRACING_NODE_VERBATIM_KEYS = frozenset(
    {
        "json_schema",
        "schema_",
        "format_schema",
        "response_format",
        "input_schema",
        "output_schema",
        "input_transformer",
        "output_transformer",
        "input_mapping",
        "input_props",
        "configurable_props",
        "input_fields",
        "output_fields",
        "code",
        "template",
    }
)
TRACING_VERBATIM_DATA_NODE_TYPES = frozenset(
    {"dynamiq.nodes.operators.Rules", "dynamiq.nodes.operators.DecisionTable", "dynamiq.nodes.operators.Choice"}
)
_NODE_KEYS = frozenset({"id", "type", "group"})
_NODE_REFERENCE_KEYS = ("id", "name", "type", "model")
_UNKNOWN = object()


def compact_node_for_tracing(
    serialized: dict[str, Any],
    defaults: dict[str, Any] | None = None,
    data_keys: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Return the configuration a trace stores for a node.

    Args:
        serialized (dict[str, Any]): The node's ``to_dict(for_tracing=True)``.
        defaults (dict[str, Any] | None): The defaults of the node's fields, as ``to_dict`` would show them.
        data_keys (frozenset[str]): Fields that hold data rather than settings, such as a request body or kwargs.
            Their value is kept exactly as it is, since a False or an ``"enabled": False`` in it means something.

    Returns:
        dict[str, Any]: A new dict; ``serialized`` is not changed.
    """
    defaults = defaults or {}
    compact = {}
    for key, value in serialized.items():
        if key in TRACING_NODE_KEPT_KEYS:
            compact[key] = value
            continue
        default = defaults.get(key, _UNKNOWN)
        if key in TRACING_NODE_VERBATIM_KEYS or key in data_keys:
            kept = _UNKNOWN if _is_unset_by_default(value, default) else value
        else:
            kept = _set_values(_with_node_references(value), default)
        if kept is not _UNKNOWN:
            compact[key] = kept
    return compact


def _is_unset_by_default(value: Any, default: Any) -> bool:
    return _is_empty(value) and (default is _UNKNOWN or _is_empty(default))


def _set_values(value: Any, default: Any = _UNKNOWN) -> Any:
    """The part of a setting that is set, compared with its default; ``_UNKNOWN`` when nothing is.

    A dict is cleaned key by key against its default dict, and a setting turned off with ``"enabled": False`` goes
    as a whole unless it is on by default. List items have no defaults: each is kept, cleaned of unset values.
    """
    if isinstance(value, dict):
        default_dict = default if isinstance(default, dict) else {}
        if value.get("enabled") is False and not default_dict.get("enabled"):
            return _UNKNOWN
        kept = {}
        for key, item in value.items():
            item_kept = _set_values(item, default_dict.get(key, _UNKNOWN))
            if item_kept is not _UNKNOWN:
                kept[key] = item_kept
        return _UNKNOWN if _is_unset_by_default(kept, default) else kept
    if _is_unset_by_default(value, default):
        return _UNKNOWN
    if isinstance(value, list):
        return [item if (cleaned := _set_values(item)) is _UNKNOWN else cleaned for item in value]
    return value


def _is_node(value: Any) -> bool:
    return isinstance(value, dict) and _NODE_KEYS <= value.keys()


def _with_node_references(value: Any) -> Any:
    if _is_node(value):
        return {key: value[key] for key in _NODE_REFERENCE_KEYS if value.get(key) is not None}
    if isinstance(value, dict):
        return {key: _with_node_references(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_with_node_references(item) for item in value]
    return value


def without_empty_values(value: Any) -> Any:
    """Drop the dict entries that are None, False, "", [] or {} once their own entries are dropped, at any depth."""
    if isinstance(value, dict):
        cleaned = {key: without_empty_values(item) for key, item in value.items()}
        return {key: item for key, item in cleaned.items() if not _is_empty(item)}
    if isinstance(value, list):
        return [without_empty_values(item) for item in value]
    return value


def _traced_data(data: Any, serialized: dict[str, Any], compact: bool) -> Any:
    """The input or output a trace stores for a node run; compacted, without its None, False and empty values."""
    value = format_value(data, for_tracing=True)
    if not compact or serialized.get("group") == "utils" or serialized.get("type") in TRACING_VERBATIM_DATA_NODE_TYPES:
        return value
    return without_empty_values(value)


def _is_empty(value: Any) -> bool:
    return value is None or value is False or (isinstance(value, (str, list, dict)) and not value)


class RunStatus(str, Enum):
    """Enumeration for run statuses."""
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    SKIPPED = "skipped"
    CANCELED = "canceled"


class RunType(str, Enum):
    """Enumeration for run types."""
    WORKFLOW = "workflow"
    FLOW = "flow"
    NODE = "node"


@dataclass
class ExecutionRun:
    """Data class for execution run details.

    Attributes:
        id (UUID): Execution run ID.
        start_time (datetime): Start time of the execution.
        end_time (datetime | None): End time of the execution.
        status (RunStatus | None): Status of the execution.
        input (Any | None): Input data for the execution.
        output (Any | None): Output data from the execution.
        error (Any | None): Error details if any.
        metadata (dict): Additional metadata.
    """
    id: UUID
    start_time: datetime
    end_time: datetime | None = None
    status: RunStatus | None = None
    input: Any | None = None
    output: Any | None = None
    error: Any | None = None
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Convert ExecutionRun to dictionary.

        Returns:
            dict: Dictionary representation of ExecutionRun.
        """
        return asdict(self)


@dataclass
class Run:
    """Data class for run details.

    Attributes:
        id (UUID): Run ID.
        name (str): Name of the run.
        type (RunType): Type of the run.
        trace_id (UUID | str): Trace ID.
        source_id (UUID | str): Source ID.
        session_id (UUID | str): Session ID.
        start_time (datetime): Start time of the run.
        end_time (datetime): End time of the run.
        parent_run_id (UUID): Parent run ID.
        status (RunStatus): Status of the run.
        input (Any): Input data for the run.
        output (Any): Output data from the run.
        metadata (Any): Additional metadata.
        error (Any): Error details if any.
        executions (list[ExecutionRun]): List of execution runs.
        tags (list[str]): List of tags.
        compact_run_data_enabled (bool): Whether ``to_dict`` leaves out empty tags and fields of
            executions.
    """
    id: UUID
    name: str
    type: RunType
    trace_id: UUID | str
    source_id: UUID | str
    session_id: UUID | str
    start_time: datetime
    end_time: datetime = None
    parent_run_id: UUID = None
    status: RunStatus = None
    input: Any = None
    output: Any = None
    metadata: Any = None
    error: Any = None
    executions: list[ExecutionRun] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    compact_run_data_enabled: bool = field(default=False)

    def to_dict(self) -> dict:
        """Convert Run to dictionary.

        Returns:
            dict: Dictionary representation of Run.
        """
        data = asdict(self)
        if data.pop("compact_run_data_enabled"):
            data["executions"] = [without_empty_values(execution) for execution in data["executions"]]
            if not data["tags"]:
                del data["tags"]
        return data

    def to_json(self) -> str:
        """Convert Run to JSON string.

        Returns:
            str: JSON string representation of Run.
        """
        return json.dumps(self.to_dict(), cls=JsonWorkflowEncoder)


class TracingCallbackHandler(BaseModel, BaseCallbackHandler):
    """Callback handler for tracing workflow events.

    Attributes:
        source_id (str | None): Source ID.
        trace_id (str | None): Trace ID.
        session_id (str | None): Session ID.
        client (BaseTracingClient | None): Tracing client.
        runs (dict[UUID, Run]): Dictionary of runs.
        tags (list[str]): List of tags.
        installed_pkgs (list[str]): List of installed packages.
        compact_llm_prompts_enabled (bool): Whether an LLM run that repeats the start of the prompt of the previous
            run of the same LLM under the same parent stores only the messages that follow that shared start.
        compact_run_data_enabled (bool): Whether runs leave out what says nothing about them: a node's unset and
            disabled settings, empty and false values in inputs and outputs, false flags and empty execution fields.
    """
    source_id: str | None = Field(default_factory=generate_uuid)
    trace_id: str | None = Field(default_factory=generate_uuid)
    session_id: str | None = Field(default_factory=generate_uuid)
    client: BaseTracingClient | None = None
    runs: dict[UUID, Run] = {}
    tags: list[str] = []
    metadata: dict = {}

    installed_pkgs: list[str] = Field(
        ["dynamiq"],
        description="List of installed packages to include in the host information.",
    )

    compact_llm_prompts_enabled: bool = Field(
        default=True,
        description=(
            "Store only the new prompt messages of an LLM run that continues the prompt of the previous run of the "
            "same LLM under the same parent, such as the iterations of an agent. Such a run gets "
            "'metadata.node.prompt.messages_base' = {'run_id': <previous run>, 'count': <shared messages>}, and its "
            "full prompt is the first 'count' messages of that run's full prompt followed by its own messages. "
            "A run under a parent that lists its whole prompt has 'messages_base' = None."
        ),
    )
    compact_run_data_enabled: bool = Field(
        default=False,
        description=(
            "Leave out of each run what says nothing about it. A node's configuration is its to_tracing_dict(): no "
            "unset values (None, False or empty, unless the default is set), disabled settings or fields in "
            "to_dict_exclude_tracing_params, and nested nodes as references. A node run's input and output leave out "
            "None, False and empty values, an LLM prompt leaves out its id and unset fields, is_mocked and "
            "is_output_from_cache are set only when true, and executions leave out None and empty fields."
        ),
    )

    _last_prompts: dict[tuple[Any, Any], tuple] = PrivateAttr(default_factory=dict)

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @cached_property
    def host(self) -> dict:
        """Get host information.

        Returns:
            dict: Host information including installed packages.
        """
        versions = {}
        for name in self.installed_pkgs:
            try:
                dist = distribution(name)
            except PackageNotFoundError:
                continue
            versions[dist.metadata["Name"]] = dist.version  # two spellings of one package in the list report it once
        return {"installed_pkgs": [{"name": name, "version": version} for name, version in versions.items()]}

    def _get_node_base_run(self, serialized: dict[str, Any], **kwargs: Any) -> Run:
        """Get base run details for a node.

        Args:
            serialized (dict[str, Any]): Serialized node data.
            **kwargs (Any): Additional arguments.

        Returns:
            Run: Base run details for the node.
        """
        run_id = get_run_id(kwargs)
        parent_run_id = get_parent_run_id(kwargs)

        from dynamiq.nodes import NodeGroup

        # Handle runtime LLM prompt override
        if serialized.get("group") == NodeGroup.LLMS:
            prompt = kwargs.get("prompt") or serialized.get("prompt")
            if isinstance(prompt, BaseModel):
                prompt = prompt.model_dump()
            if isinstance(prompt, dict) and self.compact_run_data_enabled:
                prompt = {k: v for k, v in prompt.items() if k == "messages" or (k != "id" and v is not None)}
            serialized["prompt"] = prompt

        run_depends = kwargs.get("run_depends", [])
        run = Run(
            id=run_id,
            name=serialized.get("name"),
            type=RunType.NODE,
            trace_id=self.trace_id,
            source_id=self.source_id,
            session_id=self.session_id,
            start_time=datetime.now(UTC),
            parent_run_id=parent_run_id,
            metadata={
                "node": serialized,
                "run_depends": without_empty_values(run_depends) if self.compact_run_data_enabled else run_depends,
                **self.metadata,
            },
            tags=self.tags,
            input=_traced_data(kwargs.get("input_data"), serialized, self.compact_run_data_enabled),
            compact_run_data_enabled=self.compact_run_data_enabled,
        )
        return run

    def on_workflow_start(
        self, serialized: dict[str, Any], input_data: dict[str, Any], **kwargs: Any
    ):
        """Called when the workflow starts.

        Args:
            serialized (dict[str, Any]): Serialized workflow data.
            input_data (dict[str, Any]): Input data for the workflow.
            **kwargs (Any): Additional arguments.
        """
        run_id = get_run_id(kwargs)

        self.runs[run_id] = Run(
            id=run_id,
            name="Workflow",
            type=RunType.WORKFLOW,
            trace_id=self.trace_id,
            source_id=self.source_id,
            session_id=self.session_id,
            start_time=datetime.now(UTC),
            input=format_value(input_data, for_tracing=True),
            metadata={
                "workflow": {"id": serialized.get("id"), "version": serialized.get("version")},
                **self.metadata,
            },
            tags=self.tags,
        )

    def on_workflow_end(
        self, serialized: dict[str, Any], output_data: dict[str, Any], **kwargs: Any
    ):
        """Called when the workflow ends.

        Args:
            serialized (dict[str, Any]): Serialized workflow data.
            output_data (dict[str, Any]): Output data from the workflow.
            **kwargs (Any): Additional arguments.
        """
        run = ensure_run(get_run_id(kwargs), self.runs)
        run.end_time = datetime.now(UTC)
        run.output = format_value(output_data, for_tracing=True)
        run.status = RunStatus.SUCCEEDED

        self.flush()

    def on_workflow_error(
        self, serialized: dict[str, Any], error: BaseException, **kwargs: Any
    ):
        """Called when the workflow errors.

        Args:
            serialized (dict[str, Any]): Serialized workflow data.
            error (BaseException): Error encountered.
            **kwargs (Any): Additional arguments.
        """
        run = ensure_run(get_run_id(kwargs), self.runs)
        run.end_time = datetime.now(UTC)
        run.status = RunStatus.FAILED

        failed_nodes = kwargs.get("failed_nodes", [])
        failed_nodes_info = [node.to_dict() if hasattr(node, "to_dict") else node for node in failed_nodes]
        if failed_nodes_info:
            run.metadata["failed_nodes"] = failed_nodes_info

        run.error = {
            "message": str(error),
            "traceback": traceback.format_exc(),
        }

        self.flush()

    def on_flow_start(
        self, serialized: dict[str, Any], input_data: dict[str, Any], **kwargs: Any
    ):
        """Called when the flow starts.

        Args:
            serialized (dict[str, Any]): Serialized flow data.
            input_data (dict[str, Any]): Input data for the flow.
            **kwargs (Any): Additional arguments.
        """
        run_id = get_run_id(kwargs)
        parent_run_id = get_parent_run_id(kwargs)

        self.runs[run_id] = Run(
            id=run_id,
            name="Flow",
            type=RunType.FLOW,
            trace_id=self.trace_id,
            source_id=self.source_id,
            session_id=self.session_id,
            start_time=datetime.now(UTC),
            parent_run_id=parent_run_id,
            input=format_value(input_data, for_tracing=True),
            metadata={"flow": {"id": serialized.get("id")}, **self.metadata},
            tags=self.tags,
        )

    def on_flow_end(
        self, serialized: dict[str, Any], output_data: dict[str, Any], **kwargs: Any
    ):
        """Called when the flow ends.

        Args:
            serialized (dict[str, Any]): Serialized flow data.
            output_data (dict[str, Any]): Output data from the flow.
            **kwargs (Any): Additional arguments.
        """
        run = ensure_run(get_run_id(kwargs), self.runs)
        run.end_time = datetime.now(UTC)
        run.output = format_value(output_data, for_tracing=True)
        run.status = RunStatus.SUCCEEDED
        # If parent_run_id is None, the run is the highest in the execution tree
        if run.parent_run_id is None:
            self.flush()

    def on_flow_error(
        self, serialized: dict[str, Any], error: BaseException, **kwargs: Any
    ):
        """Called when the flow errors.

        Args:
            serialized (dict[str, Any]): Serialized flow data.
            error (BaseException): Error encountered.
            **kwargs (Any): Additional arguments.
        """
        run = ensure_run(get_run_id(kwargs), self.runs)
        run.end_time = datetime.now(UTC)
        run.status = RunStatus.FAILED

        failed_nodes = kwargs.get("failed_nodes", [])
        failed_nodes_info = [node.to_dict() if hasattr(node, "to_dict") else node for node in failed_nodes]
        if failed_nodes_info:
            run.metadata["failed_nodes"] = failed_nodes_info

        run.error = {
            "message": str(error),
            "traceback": traceback.format_exc(),
        }

        # If parent_run_id is None, the run is the highest in the execution tree
        if run.parent_run_id is None:
            self.flush()

    def on_node_start(
        self, serialized: dict[str, Any], input_data: dict[str, Any], **kwargs: Any
    ):
        """Called when the node starts.

        Args:
            serialized (dict[str, Any]): Serialized node data.
            input_data (dict[str, Any]): Input data for the node.
            **kwargs (Any): Additional arguments.
        """
        run_id = get_run_id(kwargs)
        run = self._get_node_base_run(serialized, **kwargs)
        run.input = _traced_data(input_data, serialized, self.compact_run_data_enabled)
        self.runs[run_id] = run

    def on_node_end(
        self, serialized: dict[str, Any], output_data: dict[str, Any], **kwargs: Any
    ):
        """Called when the node ends.

        Args:
            serialized (dict[str, Any]): Serialized node data.
            output_data (dict[str, Any]): Output data from the node.
            **kwargs (Any): Additional arguments.
        """
        run = ensure_run(get_run_id(kwargs), self.runs)
        run.end_time = datetime.now(UTC)
        run.output = _traced_data(output_data, serialized, self.compact_run_data_enabled)
        run.status = RunStatus.SUCCEEDED
        self._set_run_flag(run, "is_output_from_cache", kwargs.get("is_output_from_cache", False))
        self._set_run_flag(run, "is_mocked", kwargs.get("is_mocked", False))
        # If parent_run_id is None, the run is the highest in the execution tree
        if run.parent_run_id is None:
            self.flush()

    def on_node_error(
        self, serialized: dict[str, Any], error: BaseException, **kwargs: Any
    ):
        """Called when the node errors.

        Args:
            serialized (dict[str, Any]): Serialized node data.
            error (BaseException): Error encountered.
            **kwargs (Any): Additional arguments.
        """
        run_id = get_run_id(kwargs)
        if (run := self.runs.get(run_id)) is None:
            run = self._get_node_base_run(serialized, **kwargs)
            self.runs[run_id] = run

        run.end_time = datetime.now(UTC)
        run.status = RunStatus.FAILED
        run.error = {
            "message": str(error),
            "traceback": traceback.format_exc(),
        }
        self._set_run_flag(run, "is_mocked", kwargs.get("is_mocked", False))

        # If parent_run_id is None, the run is the highest in the execution tree
        if run.parent_run_id is None:
            self.flush()

    def on_node_skip(
        self,
        serialized: dict[str, Any],
        skip_data: dict[str, Any],
        input_data: dict[str, Any],
        human_feedback: str | None = None,
        **kwargs: Any,
    ):
        """Called when the node skips.

        Args:
            serialized (dict[str, Any]): Serialized node data.
            skip_data (dict[str, Any]): Data related to the skip.
            input_data (dict[str, Any]): Input data for the node.
            human_feedback (str | None): Human feedback.
            **kwargs (Any): Additional arguments.
        """
        run_id = get_run_id(kwargs)
        if (run := self.runs.get(run_id)) is None:
            run = self._get_node_base_run(serialized, **kwargs)
            self.runs[run_id] = run

        run.input = _traced_data(input_data, serialized, self.compact_run_data_enabled)
        run.end_time = run.start_time
        run.status = RunStatus.SKIPPED
        run.metadata["skip"] = format_value(skip_data)
        if human_feedback:
            run.metadata["human_feedback"] = human_feedback

        # If parent_run_id is None, the run is the highest in the execution tree
        if run.parent_run_id is None:
            self.flush()

    def on_node_execute_start(
        self, serialized: dict[str, Any], input_data: dict[str, Any], **kwargs: Any
    ):
        """Called when the node execute starts.

        Args:
            serialized (dict[str, Any]): Serialized node data.
            input_data (dict[str, Any]): Input data for the node.
            **kwargs (Any): Additional arguments.
        """
        run = ensure_run(get_run_id(kwargs), self.runs)
        execution_run_id = get_execution_run_id(kwargs)
        execution = ExecutionRun(
            id=execution_run_id,
            start_time=datetime.now(UTC),
            metadata={},
        )
        run.executions.append(execution)

    def on_node_execute_end(
        self, serialized: dict[str, Any], output_data: dict[str, Any], **kwargs: Any
    ):
        """Called when the node execute ends.

        Args:
            serialized (dict[str, Any]): Serialized node data.
            output_data (dict[str, Any]): Output data from the node.
            **kwargs (Any): Additional arguments.
        """
        run = ensure_run(get_run_id(kwargs), self.runs)
        execution = ensure_execution_run(get_execution_run_id(kwargs), run.executions)
        execution.end_time = datetime.now(UTC)
        execution.status = RunStatus.SUCCEEDED

    def on_node_execute_error(
        self, serialized: dict[str, Any], error: BaseException, **kwargs: Any
    ):
        """Called when the node execute errors.

        Args:
            serialized (dict[str, Any]): Serialized node data.
            error (BaseException): Error encountered.
            **kwargs (Any): Additional arguments.
        """
        run = ensure_run(get_run_id(kwargs), self.runs)
        execution = ensure_execution_run(get_execution_run_id(kwargs), run.executions)
        execution.end_time = datetime.now(UTC)
        execution.status = RunStatus.FAILED
        execution.error = {
            "message": str(error),
            "traceback": traceback.format_exc(),
        }

    def on_node_execute_run(self, serialized: dict[str, Any], **kwargs: Any):
        """Called when the node execute runs.

        Args:
            serialized (dict[str, Any]): Serialized node data.
            **kwargs (Any): Additional arguments.
        """
        run = ensure_run(get_run_id(kwargs), self.runs)
        if usage := kwargs.get("usage_data"):
            run.metadata["usage"] = without_empty_values(usage) if self.compact_run_data_enabled else usage

        if prompt_messages := kwargs.get("prompt_messages"):
            run.metadata["node"]["prompt"]["messages"] = self._compact_prompt_messages(run, prompt_messages)

        if tool_data := kwargs.get("tool_data"):
            run.metadata["tool_data"] = tool_data

        if hook_events := kwargs.get("hook_events"):
            run.metadata.setdefault("hooks", []).extend(hook_events)

    def _set_run_flag(self, run: Run, name: str, value: bool) -> None:
        if value or not self.compact_run_data_enabled:
            run.metadata[name] = bool(value)

    def _compact_prompt_messages(self, run: Run, messages: list) -> list:
        """Return the prompt messages to store on an LLM run.

        With compaction enabled, the messages the run shares at the start of its prompt with the previous run of the
        same LLM under the same parent are left out, and the run records where to find them under
        PROMPT_MESSAGES_BASE_KEY. A run with no parent, the first run of an LLM under a parent, and a run that shares
        no message with the previous one keep every message; the last two record None as their base.

        Args:
            run (Run): The LLM run.
            messages (list): Every message of the run's prompt.

        Returns:
            list: The messages to store on the run.
        """
        if not self.compact_llm_prompts_enabled or run.parent_run_id is None or not isinstance(messages, list):
            return messages

        prompt = run.metadata["node"]["prompt"]
        # A retried run reports the same prompt again. Keeping what it first stored matters: a later run may already
        # use it as a base, and giving it a new base could make the two runs point at each other.
        if PROMPT_MESSAGES_BASE_KEY in prompt:
            return prompt["messages"]

        prompt[PROMPT_MESSAGES_BASE_KEY] = None
        key = (run.parent_run_id, run.metadata["node"].get("id"))
        with _LAST_PROMPTS_LOCK:
            previous = self._last_prompts.get(key)
            self._last_prompts[key] = (run.id, list(messages))

        if previous is None:
            return messages

        previous_run_id, previous_messages = previous
        shared = 0
        for previous_message, message in zip(previous_messages, messages):
            if previous_message != message:
                break
            shared += 1

        if shared == 0:
            return messages

        prompt[PROMPT_MESSAGES_BASE_KEY] = {"run_id": previous_run_id, "count": shared}
        return messages[shared:]

    @staticmethod
    def _canceled_message(kind: str, serialized: dict[str, Any]) -> str:
        """Build a human-readable cancellation message from serialized node/flow/workflow data."""
        name = serialized.get("name", serialized.get("id", "?"))
        return f"{kind} '{name}' was canceled during execution"

    def on_workflow_canceled(self, serialized: dict[str, Any], **kwargs: Any):
        """Called when the workflow is canceled mid-execution."""
        run = ensure_run(get_run_id(kwargs), self.runs)
        run.end_time = datetime.now(UTC)
        run.status = RunStatus.CANCELED
        run.error = {"message": self._canceled_message("Workflow", serialized)}
        self.flush()

    def on_flow_canceled(self, serialized: dict[str, Any], **kwargs: Any):
        """Called when the flow is canceled mid-execution."""
        run = ensure_run(get_run_id(kwargs), self.runs)
        run.end_time = datetime.now(UTC)
        run.status = RunStatus.CANCELED
        run.error = {"message": self._canceled_message("Flow", serialized)}

        if run.parent_run_id is None:
            self.flush()

    def on_node_canceled(self, serialized: dict[str, Any], **kwargs: Any):
        """Called when the node is canceled mid-execution."""
        run_id = get_run_id(kwargs)
        if (run := self.runs.get(run_id)) is None:
            run = self._get_node_base_run(serialized, **kwargs)
            self.runs[run_id] = run

        run.end_time = datetime.now(UTC)
        run.status = RunStatus.CANCELED
        run.error = {"message": self._canceled_message("Node", serialized)}

        if run.parent_run_id is None:
            self.flush()

    def flush(self):
        """Flush the runs to the tracing client."""
        if self.client:
            self.client.trace([run for run in self.runs.values()])


def ensure_run(run_id: UUID, runs: dict[UUID, Run]) -> Run:
    """Ensure the run exists in the runs dictionary.

    Args:
        run_id (UUID): Run ID.
        runs (dict[UUID, Run]): Dictionary of runs.

    Returns:
        Run: The run corresponding to the run ID.

    Raises:
        ValueError: If the run is not found.
    """
    run = runs.get(run_id)
    if not run:
        raise ValueError(f"run {run_id} not found")

    return runs[run_id]


def ensure_execution_run(execution_run_id: UUID, executions: list[ExecutionRun]) -> ExecutionRun:
    """Ensure the execution run exists in the executions list.

    Args:
        execution_run_id (UUID): Execution run ID.
        executions (list[ExecutionRun]): List of execution runs.

    Returns:
        ExecutionRun: The execution run corresponding to the execution run ID.

    Raises:
        ValueError: If the execution run is not found.
    """
    for execution in executions:
        if execution.id == execution_run_id:
            return execution

    raise ValueError(f"execution run {execution_run_id} not found")


class DynamiqTracingCallbackHandler(TracingCallbackHandler):
    client: DynamiqTracingClient | None = None

    def __init__(self, access_key: str | None = None, base_url: str | None = None, **kwargs):
        super().__init__(**kwargs)
        if self.client is None:
            self.client = DynamiqTracingClient(access_key=access_key, base_url=base_url)
