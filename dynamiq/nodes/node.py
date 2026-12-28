import asyncio
import builtins
import contextvars
import copy
import functools
import inspect
import logging
import random
import reprlib
import sys
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator
from concurrent.futures import TimeoutError
from contextlib import contextmanager
from datetime import datetime
from functools import cached_property
from queue import Empty
from types import FunctionType, ModuleType
from typing import TYPE_CHECKING, Any, Callable, ClassVar, Union, get_args, get_origin
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, computed_field, create_model, model_validator
from pydantic_core import PydanticUndefined

from dynamiq.cache.utils import cache_wf_entity, cache_wf_entity_async
from dynamiq.callbacks import BaseCallbackHandler, NodeCallbackHandler, TracingCallbackHandler
from dynamiq.callbacks.base import READS_STREAM_SERIALIZATION_ONLY
from dynamiq.callbacks.tracing import compact_node_for_tracing
from dynamiq.checkpoints.checkpoint import CheckpointNodeMixin
from dynamiq.checkpoints.types import RunPausedException
from dynamiq.connections import BaseConnection

if TYPE_CHECKING:
    from dynamiq.checkpoints.checkpoint import BaseCheckpointState

from dynamiq.connections.managers import ConnectionClientInitType, ConnectionManager, ConnectionManagerException
from dynamiq.executors.context import ContextAwareThreadPoolExecutor
from dynamiq.nodes.dry_run import DryRunMixin
from dynamiq.nodes.exceptions import (
    NodeConditionFailedException,
    NodeConditionSkippedException,
    NodeException,
    NodeFailedException,
    NodeSkippedException,
)
from dynamiq.nodes.schema_utils import apply_param_modes, strip_inaccessible_fields
from dynamiq.nodes.types import ActionType, Behavior, ChoiceCondition, DependencyTrigger, InputParamMode, NodeGroup
from dynamiq.runnables import Runnable, RunnableConfig, RunnableResult, RunnableStatus
from dynamiq.runnables.base import RunnableResultError
from dynamiq.storages.file.in_memory import InMemoryFileStore
from dynamiq.storages.vector.base import BaseVectorStoreParams
from dynamiq.types.cancellation import CanceledException, check_cancellation
from dynamiq.types.dry_run import DryRunConfig
from dynamiq.types.feedback import (
    ApprovalConfig,
    ApprovalInputData,
    ApprovalStreamingInputEventMessage,
    ApprovalStreamingOutputEventMessage,
    FeedbackMethod,
)
from dynamiq.types.mocking import MockConfig, RunMockConfig
from dynamiq.types.streaming import (
    STREAMING_EVENT,
    InputStreamingTimeoutError,
    StreamingConfig,
    StreamingEntitySource,
    StreamingEventMessage,
)
from dynamiq.utils import format_value, generate_uuid, merge
from dynamiq.utils.duration import format_duration
from dynamiq.utils.jinja import compile_template
from dynamiq.utils.jsonpath import filter as jsonpath_filter
from dynamiq.utils.jsonpath import mapper as jsonpath_mapper
from dynamiq.utils.logger import logger
from dynamiq.utils.run_context import current_node_run_id, reset_node_run_id, set_node_run_id
from dynamiq.utils.utils import clear_annotation, format_value_for_log

if TYPE_CHECKING:
    from concurrent.futures import ThreadPoolExecutor

# Hard ceiling on a single payload log line. `_LOG_REPR` should keep output well under
# this on realistic payloads; the cap is a backstop for shapes it does not anticipate.
LOG_PAYLOAD_MAX_CHARS = 4000
MOCK_SLEEP_POLL_INTERVAL = 0.1

# Bounded renderer for payload dumps. Truncates while rendering (rather than stringifying
# everything and slicing), so a huge node input/result cannot be fully materialized as text.
_LOG_REPR = reprlib.Repr()
_LOG_REPR.maxstring = 200
_LOG_REPR.maxother = 100
_LOG_REPR.maxlist = 5
_LOG_REPR.maxtuple = 5
_LOG_REPR.maxset = 5
_LOG_REPR.maxdict = 20
_LOG_REPR.maxlevel = 6


def ensure_config(config: RunnableConfig = None) -> RunnableConfig:
    """
    Ensure that a valid RunnableConfig is provided.

    Args:
        config (RunnableConfig, optional): The input configuration. Defaults to None.

    Returns:
        RunnableConfig: A valid RunnableConfig object.
    """
    if config is None:
        return RunnableConfig(callbacks=[])

    return config


# Node serializations reused by `run_on_node_execute_stream` inside `stream_serialization_scope`, keyed by
# (id(node), for_tracing). A context variable, so concurrent streams on other tasks or threads never share one.
_stream_serializations: contextvars.ContextVar[dict | None] = contextvars.ContextVar(
    "dynamiq_stream_serializations", default=None
)


@contextmanager
def stream_serialization_scope() -> Iterator[None]:
    """Serialize each node once for all the stream events emitted inside the block.

    Every stream event hands its callbacks the emitting node's `to_dict()`, and a token stream emits one event per
    token. Inside this block the first event's serialization is reused for the rest. Wrap only stretches in which no
    emitting node changes a serialized field, such as one LLM response stream.
    """
    token = _stream_serializations.set({})
    try:
        yield
    finally:
        _stream_serializations.reset(token)


def _copy_serialized(value: Any) -> Any:
    """A copy of a `to_dict()` result sharing no mutable value with it.

    `copy.deepcopy` costs more than serializing the node again, so the plain dicts, lists and tuples a serialization
    is made of are walked here, at a fraction of that. Any other container (a subclass, a set), rare in one, goes to
    `copy.deepcopy`; what is left (scalars, enums) is immutable.
    """
    value_type = type(value)
    if value_type is dict:
        return {key: _copy_serialized(item) for key, item in value.items()}
    if value_type is list:
        return [_copy_serialized(item) for item in value]
    if value_type is tuple:
        return tuple(_copy_serialized(item) for item in value)
    if isinstance(value, (dict, list, tuple, set)):
        return copy.deepcopy(value)
    return value


# retry waits are spread by this fraction so nodes failing together do not all wake at once
RETRY_JITTER_RATIO = 0.1


def is_streaming_event_message(data: Any) -> bool:
    """Whether ``data``, read off an input stream, is a message some reader of the stream could take."""
    try:
        StreamingEventMessage.model_validate_json(data)
    except ValueError:
        return False
    return True


def is_retryable_error(exc: BaseException) -> bool:
    """Whether waiting and trying again could plausibly succeed.

    Only certainly-permanent failures are non-retryable; anything unrecognised is retried
    as before. Every node type runs through this loop, not only LLMs.
    """
    if getattr(exc, "retryable", True) is False:
        return False
    # Only a litellm that finished importing raises its own errors, so its exceptions are read where its import left
    # them. Importing them here would take seconds where litellm is not imported, and could deadlock on the import
    # lock of a litellm that another thread is still importing.
    exceptions = sys.modules.get("litellm.exceptions")
    # BadRequestError also covers ContextWindowExceededError and UnsupportedParamsError.
    # RateLimitError is deliberately absent — retryable, and does not subclass these.
    permanent = tuple(
        getattr(exceptions, name, None)
        for name in (
            "AuthenticationError",
            "PermissionDeniedError",
            "BadRequestError",
            "NotFoundError",
            "BudgetExceededError",
        )
    )
    if None in permanent:
        return True
    return not isinstance(exc, permanent)


# The time.monotonic() by which the innermost node with a timeout that is running this code must finish.
_execution_deadline: contextvars.ContextVar[float | None] = contextvars.ContextVar(
    "dynamiq_execution_deadline", default=None
)


@contextmanager
def _deadline_after(timeout: float | None) -> Iterator[None]:
    """Give code started in the block a deadline ``timeout`` seconds away, unless an earlier one applies."""
    if timeout is None:
        yield
        return
    deadline = time.monotonic() + timeout
    current = _execution_deadline.get()
    token = _execution_deadline.set(deadline if current is None else min(current, deadline))
    try:
        yield
    finally:
        _execution_deadline.reset(token)


class _SharedInputQueue:
    """The state of an input queue while ``maps`` running Maps share it; ``missed`` is set once a request times out."""

    def __init__(self):
        self.lock = threading.Lock()
        self.maps = 0
        self.missed = False


# Keyed by the queue's not_empty condition, which the shallow copy of the queue in a node's clone shares.
_shared_input_queues: dict[threading.Condition, _SharedInputQueue] = {}
_shared_input_queues_guard = threading.Lock()


@contextmanager
def share_input_queues(nodes: Iterable["Node"], config: RunnableConfig) -> Iterator[None]:
    """Make the copies of ``nodes`` take turns on their input queues while the block runs.

    A Map's copies of a node keep its id, and a reply names only the node it answers, so it cannot tell their
    requests apart. A request on one of these queues waits until the one before it has its reply, and once a
    request times out, later ones raise InputStreamingTimeoutError without asking: the reply to the missed request
    may still come, and would be taken for theirs. The wait counts toward the timeout of the node making the
    request, which gives up without asking once that timeout has passed.
    """
    keys = set()
    for node in nodes:
        streaming = getattr(config.nodes_override.get(node.id), "streaming", None) or node.streaming
        if streaming.input_streaming_enabled:
            keys.add(streaming.input_queue.not_empty)
    with _shared_input_queues_guard:
        for key in keys:
            _shared_input_queues.setdefault(key, _SharedInputQueue()).maps += 1
    try:
        yield
    finally:
        with _shared_input_queues_guard:
            for key in keys:
                shared = _shared_input_queues[key]
                shared.maps -= 1
                if not shared.maps:
                    del _shared_input_queues[key]


# The copies made on this thread while isolated_in_memory_file_stores runs, by the id of the store copied.
_in_memory_file_store_copies = threading.local()


@contextmanager
def isolated_in_memory_file_stores() -> Iterator[None]:
    """Make the nodes cloned on this thread while the block runs copy the in-memory file stores they hold.

    Node.clone() shares a file store, so that the copy of a tool run in parallel writes where its agent reads. In the
    block each store is copied once, with the files it holds, and every node cloned there holds that copy in its place,
    so an agent and its file tools still share one store. A store that keeps its files elsewhere stays shared.
    """
    previous = getattr(_in_memory_file_store_copies, "copies", None)
    _in_memory_file_store_copies.copies = {}
    try:
        yield
    finally:
        _in_memory_file_store_copies.copies = previous


class ErrorHandling(BaseModel):
    """
    Configuration for error handling in nodes.

    Attributes:
        timeout_seconds (float | None): Timeout in seconds for node execution.
        retry_interval_seconds (float): Interval between retries in seconds.
        max_retries (int): Maximum number of retries.
        backoff_rate (float): Rate of increase for retry intervals.
        max_retry_interval_seconds (float | None): Hard ceiling on a single backoff wait,
            applied after jitter. Unset, waits grow unbounded as before.
        behavior (Behavior): Behavior for error handling.
    """
    timeout_seconds: float | None = None
    retry_interval_seconds: float = 1
    max_retries: int = 0
    backoff_rate: float = 1
    max_retry_interval_seconds: float | None = None
    behavior: Behavior = Behavior.RAISE


class Transformer(BaseModel):
    """
    Base class for input and output transformers.

    Attributes:
        path (str | None): JSONPath for data selection.
        selector (dict[str, str] | None): Mapping for data transformation.
    """
    path: str | None = None
    selector: dict[str, str] | None = None

    def to_dict(self, for_tracing: bool = False, **kwargs) -> dict | None:
        if for_tracing and self.path is None and self.selector is None:
            return None
        return self.model_dump(**kwargs)


class InputTransformer(Transformer):
    """Input transformer for nodes."""
    pass


class OutputTransformer(InputTransformer):
    """Output transformer for nodes."""
    pass


class CachingConfig(BaseModel):
    """
    Configuration for node caching.

    Attributes:
        enabled (bool): Whether caching is enabled for the node.
    """
    enabled: bool = False

    def to_dict(self, for_tracing: bool = False, **kwargs) -> dict:
        if for_tracing and not self.enabled:
            return {"enabled": False}
        return self.model_dump(**kwargs)


class NodeReadyToRun(BaseModel):
    """
    Represents a node ready to run with its input data and dependencies.

    Attributes:
        node (Node): The node to be run.
        is_ready (bool): Whether the node is ready to run.
        input_data (Any): Input data for the node.
        depends_result (dict[str, Any]): Results of dependent nodes.
    """
    node: "Node"
    is_ready: bool
    input_data: Any = None
    depends_result: dict[str, Any] = {}

    model_config = ConfigDict(arbitrary_types_allowed=True)


class NodeDependency(BaseModel):
    """
    Represents a dependency between nodes.

    Attributes:
        node (Node): The dependent node.
        option (str | None): Optional condition for the dependency.
        condition (ChoiceCondition | None): Condition on the upstream result that must hold.
        trigger (DependencyTrigger): Which upstream outcome lets the dependent run; `failure` makes an error edge.
    """
    node: "Node"
    option: str | None = None
    condition: ChoiceCondition | None = None
    trigger: DependencyTrigger = DependencyTrigger.SUCCESS

    def __init__(
        self,
        node: "Node",
        option: str | None = None,
        condition: ChoiceCondition | None = None,
        trigger: DependencyTrigger = DependencyTrigger.SUCCESS,
    ):
        super().__init__(node=node, option=option, condition=condition, trigger=trigger)

    @model_validator(mode="after")
    def validate_trigger(self) -> "NodeDependency":
        if self.trigger == DependencyTrigger.FAILURE and self.option:
            raise ValueError(
                f"Dependency on '{self.node.id}' cannot both select option '{self.option}' and trigger on failure."
            )
        return self

    def to_dict(self, **kwargs) -> dict:
        """Converts the instance to a dictionary.

        Returns:
            dict: A dictionary representation of the instance.
        """
        for_tracing: bool = kwargs.get("for_tracing", False)
        node_value: dict
        if for_tracing:
            node_value = {"id": self.node.id, "name": self.node.name, "type": self.node.type}
        else:
            node_value = self.node.to_dict(**kwargs)

        return {
            "node": node_value,
            "option": self.option,
            "condition": self.condition.model_dump() if self.condition else None,
            "trigger": self.trigger.value,
        }


class NodeMetadata(BaseModel):
    """
    Metadata for a node.

    Attributes:
        label (str | None): Optional label for the node.
    """
    label: str | None = None


class NodeOutputReference(BaseModel):
    """
    Represents a reference to a node output.

    Attributes:
        node (Node): The node to reference.
        output_key (str): Key for the output.
    """

    node: "Node"
    output_key: str


class NodeOutputReferences:
    """
    Provides output references for a node.

    Attributes:
        node (Node): The node to provide output references for.
    """

    def __init__(self, node: "Node"):
        self.node = node

    def __getattr__(self, key: Any):
        return NodeOutputReference(node=self.node, output_key=key)


@functools.cache
def _tracing_field_defaults(node_class: type["Node"]) -> dict[str, Any]:
    """The defaults of a node class's fields as ``to_dict`` dumps them, so a trace can tell a False that turns off
    what is on by default from one that is just unset.

    A default factory is called once per class; a field whose factory needs other fields is skipped.
    """
    defaults = {}
    for name, field_info in node_class.model_fields.items():
        if field_info.default_factory is None:
            default = field_info.default
            if default is PydanticUndefined:
                continue
        else:
            try:
                default = field_info.get_default(call_default_factory=True, validated_data={})
            except Exception as e:
                logger.warning(f"Skipping default factory for field {name} of node class '{node_class.__name__}': {e}")
                continue
        defaults[name] = default.model_dump() if isinstance(default, BaseModel) else default
    return defaults


def _annotation_has(annotation: Any, predicate: Callable[[Any], bool]) -> bool:
    return predicate(annotation) or any(_annotation_has(arg, predicate) for arg in get_args(annotation))


def _is_model(annotation: Any) -> bool:
    return isinstance(annotation, type) and issubclass(annotation, BaseModel)


def _is_free_form(annotation: Any) -> bool:
    origin = get_origin(annotation)
    return annotation is dict or origin is dict or (origin is list and Any in get_args(annotation))


@functools.cache
def _tracing_data_fields(node_class: type["Node"]) -> frozenset[str]:
    """The fields of a node class that hold free-form data, typed as a dict or a list of anything with no pydantic
    model in it: a request body, params, filters, kwargs. A trace keeps their values as they are, since a False or an
    ``"enabled": False`` there is data, not a setting turned off.
    """
    return frozenset(
        name
        for name, field_info in node_class.model_fields.items()
        if _annotation_has(field_info.annotation, _is_free_form)
        and not _annotation_has(field_info.annotation, _is_model)
    )


class Node(BaseModel, Runnable, DryRunMixin, CheckpointNodeMixin, ABC):
    """
    Abstract base class for all nodes in the workflow.

    Attributes:
        id (str): Unique identifier for the node.
        name (str | None): Optional name for the node.
        group (NodeGroup): Group the node belongs to.
        description (str | None): Optional description for the node.
        error_handling (ErrorHandling): Error handling configuration.
        input_transformer (InputTransformer): Input data transformer.
        output_transformer (OutputTransformer): Output data transformer.
        caching (CachingConfig): Caching configuration.
        depends (list[NodeDependency]): List of node dependencies.
        metadata (NodeMetadata | None): Optional metadata for the node.
        is_postponed_component_init (bool): Whether component initialization is postponed.
        is_optimized_for_agents (bool): Whether to optimize output for agents. By default is set to False.
        is_files_allowed (bool): Whether the node is permitted to access files. By default is set to False.
        is_parallel_execution_allowed (bool): Whether this node can be executed in parallel. Default False.
        _json_schema_fields (list[str]): List of parameter names that will be used when generating json schema
          with _generate_json_schema.

    Checkpoint Support:
        Node inherits from CheckpointNodeMixin which provides default checkpoint implementations.
        Subclasses can override to_checkpoint_state() and from_checkpoint_state() to
        save/restore node-specific internal state.
    """
    id: str = Field(default_factory=generate_uuid)
    name: str | None = None
    description: str | None = None
    group: NodeGroup
    error_handling: ErrorHandling = Field(default_factory=ErrorHandling)
    input_transformer: InputTransformer = Field(default_factory=InputTransformer)
    input_mapping: dict[str, Any] = {}
    output_transformer: OutputTransformer = Field(default_factory=OutputTransformer)
    caching: CachingConfig = Field(default_factory=CachingConfig)
    streaming: StreamingConfig = Field(default_factory=StreamingConfig)
    approval: ApprovalConfig = Field(default_factory=ApprovalConfig)
    mock: MockConfig = Field(
        default_factory=MockConfig,
        description=(
            "Mock config. When active the node is not executed; a synthetic result is "
            "returned instead. Validation, approval, transformers, callbacks and tracing are unaffected."
        ),
    )
    depends: list[NodeDependency] = []
    metadata: NodeMetadata | None = None

    is_postponed_component_init: bool = False
    is_optimized_for_agents: bool = False
    is_files_allowed: bool = Field(default=False, description="Whether the node is permitted to access files.")
    is_parallel_execution_allowed: bool = Field(
        default=False,
        description="Whether this node can be executed in parallel with other nodes inside an agent.",
    )
    is_output_persisted_in_sandbox_allowed: bool = Field(
        default=False,
        description=(
            "Whether a large output of this node, used as an agent tool, is saved to the agent's sandbox and shown "
            "as a preview. An output the agent cuts is kept whole in its sandbox or file store either way, unless "
            "the agent's tool_output_sandbox_persistence is turned off."
        ),
    )
    action_type: ActionType | None = Field(default=None, description="Action type classification for streaming.")

    _output_references: NodeOutputReferences = PrivateAttr()
    _pending_approval_response: ApprovalInputData | None = PrivateAttr(default=None)
    _authored_id: str | None = PrivateAttr(default=None)

    # Set to True in subclasses that manage their own background event loop
    # (e.g. CuaDesktopTool, E2BDesktopTool) to force run_async to offload
    # via run_in_executor instead of calling execute_async on the main loop.
    _force_thread_executor: ClassVar[bool] = False

    # False for the framework's own machinery (an agent's context manager, todo list, skills
    # tool): "mock all the tools" never means those, and mocking them corrupts the agent
    # rather than protecting the outside world. An explicit node-level mock still applies.
    is_mockable: ClassVar[bool] = True

    @property
    def authored_id(self) -> str:
        """The id the node was written with, which copies made for a Map item or a call keep."""
        return self._authored_id or self.id

    @property
    def has_native_async(self) -> bool:
        """Check if the subclass provides a native async execute implementation."""
        if self._force_thread_executor:
            return False
        return type(self).execute_async is not Node.execute_async

    model_config = ConfigDict(arbitrary_types_allowed=True)
    input_schema: builtins.type[BaseModel] | None = None
    input_param_modes: dict[str, InputParamMode] = Field(
        default_factory=dict,
        description=(
            "Per-field overrides for this node's optional input parameters, keyed by input_schema field name. "
            "Rewrites the input_schema model that drives BOTH the agent-facing tool schema and execution-time "
            "validation (agent and standalone runs alike). 'required' = make the optional param required (its "
            "default is dropped, so it must always be provided); 'hidden' = omit the param from the agent-facing "
            "schema (the field's own default is used; standalone callers may still pass it). JSON/YAML "
            "serializable; empty = use schema defaults."
        ),
    )
    callbacks: list[NodeCallbackHandler] = []
    _resolved_input_schema: builtins.type[BaseModel] | None = PrivateAttr(default=None)
    _json_schema_fields: ClassVar[list[str]] = []
    _clone_init_methods_names: ClassVar[list[str]] = ["reset_run_state"]

    @property
    def resolved_input_schema(self) -> builtins.type[BaseModel] | None:
        """Read-only view of ``input_schema`` with ``input_param_modes`` applied.

        Computed once at construction (see ``_resolve_input_schema``, called from
        ``__init__``) and stored in the private ``_resolved_input_schema``. This is the
        single source of truth for both the agent-facing tool schema (LLM
        function-calling / prompt input formats) AND execution-time validation, for agent
        and standalone runs alike. Equals ``input_schema`` when no modes are set.
        """
        return self._resolved_input_schema

    def _resolve_input_schema(self) -> None:
        """Compute ``_resolved_input_schema`` from ``input_schema`` + ``input_param_modes``.

        Called from ``__init__`` (deliberately NOT a ``model_validator``): pydantic runs
        after-validators on a model instance passed into a Node-typed field — including
        bare mocks in tests — which would touch these attributes on objects that don't
        have them. ``__init__`` only runs on real node construction (the same hook
        ``init_components`` uses), and ``input_schema`` is never reassigned afterward, so
        resolving once here is both safe and mock-friendly.
        """
        if self.input_param_modes and self.input_schema:
            self._resolved_input_schema = apply_param_modes(self.input_schema, self.input_param_modes)
        else:
            self._resolved_input_schema = self.input_schema

    @model_validator(mode="after")
    def validate_streaming_vs_error_handling_timeout(self):
        if not self.streaming.input_streaming_enabled:
            return self
        streaming_timeout = self.streaming.timeout
        node_timeout = self.error_handling.timeout_seconds
        if streaming_timeout is not None and node_timeout is not None and streaming_timeout >= node_timeout:
            raise ValueError(
                f"Node {self.name or self.id}: streaming.timeout ({streaming_timeout}s) must be smaller than "
                f"error_handling.timeout_seconds ({node_timeout}s) so the input-streaming timeout can fire "
                f"before the generic execution timeout."
            )
        return self

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._resolve_input_schema()
        if not self.is_postponed_component_init:
            self.init_components()

        self._output_references = NodeOutputReferences(node=self)

    @classmethod
    def _generate_json_schema(cls, fields: list[str] = None, **kwargs) -> dict[str, Any]:
        """
        Generates base json schema of Node for specified parameters.
        This schema is designed for compatibility with the WorkflowYamlParser,
        containing enough partial information to instantiate an Node.
        Parameters name to be included in the schema are either defined in the _json_schema_fields class variable or
        passed via the fields parameter.

        Supported Nodes: Simple (non-nested) nodes and agents.

        Args:
            fields (list[str]): List of parameters to include in schema.
            **kwargs: Additional keyword arguments.

        Returns:
            dict[str, Any]: Generated json schema.
        """
        fields_to_include = {}
        generated_schemas = {}
        for name in fields or cls._json_schema_fields:
            field = cls.model_fields[name]
            annotation = clear_annotation(field.annotation)

            schema_annotation = annotation
            if isinstance(annotation, type) and issubclass(annotation, BaseModel) and annotation is not BaseModel:
                schema_annotation = object

            parameter_name = name
            if field.alias:
                parameter_name = field.alias
            if hasattr(annotation, "_generate_json_schema"):
                generated_schemas[name] = annotation._generate_json_schema()
            else:
                description = (
                    field.description
                    if field.description
                    else (
                        annotation.__doc__
                        if issubclass(annotation, BaseModel) and annotation.__doc__
                        else "No description."
                    )
                )
                fields_to_include[parameter_name] = (schema_annotation, Field(..., description=description))

        model = create_model(cls.__name__, **fields_to_include)
        schema = model.model_json_schema()
        schema["additionalProperties"] = False
        for param, param_schema in generated_schemas.items():
            schema["properties"][param] = param_schema

        class_type = f"{cls.__module__.rsplit('.', 1)[0]}.{cls.__name__}"

        schema["properties"]["type"] = {"type": "string", "enum": [class_type]}

        if "required" not in schema:
            schema["required"] = []
        schema["required"].append("type")

        schema["type"] = "object"
        return schema

    @computed_field
    @cached_property
    def type(self) -> str:
        return f"{self.__module__.rsplit('.', 1)[0]}.{self.__class__.__name__}"

    @staticmethod
    def _validate_dependency_status(depend: NodeDependency, depends_result: dict[str, RunnableResult]):
        """
        Validate the status of a dependency.

        Args:
            depend (NodeDependency): The dependency to validate.
            depends_result (dict[str, RunnableResult]): Results of dependent nodes.

        Raises:
            NodeException: If the dependency result is missing.
            NodeFailedException: If the dependency failed.
            NodeSkippedException: If the dependency was skipped.
        """
        if not (dep_result := depends_result.get(depend.node.id)):
            raise NodeException(
                failed_depend=depend,
                message=f"Dependency {depend.node.id}: result missed",
            )

        if depend.trigger == DependencyTrigger.FAILURE:
            if dep_result.status != RunnableStatus.FAILURE:
                raise NodeSkippedException(failed_depend=depend, message=f"Dependency {depend.node.id}: did not fail")
            return

        if dep_result.status == RunnableStatus.FAILURE and depend.node.error_handling.behavior == Behavior.RAISE:
            raise NodeFailedException(
                failed_depend=depend, message=f"Dependency {depend.node.id}: failed"
            )

        if dep_result.status == RunnableStatus.SKIP and depend.node.error_handling.behavior == Behavior.RAISE:
            raise NodeSkippedException(failed_depend=depend, message=f"Dependency {depend.node.id}: skipped")

    @staticmethod
    def _validate_dependency_option(depend: NodeDependency, depends_result: dict[str, RunnableResult]):
        """
        Validate the option of a dependency.

        Args:
            depend (NodeDependency): The dependency to validate.
            depends_result (dict[str, RunnableResult]): Results of dependent nodes.

        Raises:
            NodeConditionFailedException: If the dependency option is not met.
            NodeConditionSkippedException: If the dependency option is skipped.
        """
        dep_output_data = depends_result.get(depend.node.id)
        # A Choice that failed or was skipped took no option. Under behavior "return" its dependents still get here,
        # and what it returned holds no option to check, so each of its branches would run.
        if dep_output_data and dep_output_data.status != RunnableStatus.SUCCESS:
            raise NodeConditionSkippedException(
                failed_depend=depend,
                message=f"Dependency {depend.node.id} option {depend.option}: not taken, the node did not succeed",
            )
        if (
            dep_output_data
            and (isinstance(dep_output_data.output, dict))
            and (dep_condition_result := dep_output_data.output.get(depend.option))
        ):
            if isinstance(dep_condition_result, dict):
                dep_condition_result = RunnableResult.model_validate(dep_condition_result)
            if dep_condition_result.status == RunnableStatus.FAILURE:
                raise NodeConditionFailedException(
                    failed_depend=depend,
                    message=f"Dependency {depend.node.id} option {depend.option}: result is false",
                )
            if dep_condition_result.status == RunnableStatus.SKIP:
                raise NodeConditionSkippedException(
                    failed_depend=depend,
                    message=f"Dependency {depend.node.id} option {depend.option}: skipped",
                )

    @staticmethod
    def _validate_dependency_condition(depend: NodeDependency, depends_result: dict[str, RunnableResult]):
        """
        Validate the result condition of a dependency.

        Args:
            depend (NodeDependency): The dependency to validate.
            depends_result (dict[str, RunnableResult]): Results of dependent nodes.

        Raises:
            NodeConditionFailedException: If the dependency result condition is not met.
        """
        if dep_result := depends_result.get(depend.node.id):
            from dynamiq.nodes.operators.operators import Choice

            if not Choice.evaluate(depend.condition, dep_result.to_dict()):
                raise NodeConditionFailedException(
                    failed_depend=depend,
                    message=f"Dependency {depend.node.id} result condition `{depend.condition}`: result is false",
                )

    @staticmethod
    def _validate_input_mapping_value_func(func: Callable):
        """
        Validate input mapping value function.

        Args:
            func (Callable): Input mapping value function.

        Raises:
            ValueError: If the function does not accept 'inputs' and 'outputs' or **kwargs.
        """
        params = inspect.signature(func).parameters

        if len(params) >= 2:
            return

        elif params and list(params.values())[0].kind == inspect.Parameter.VAR_KEYWORD:
            return

        raise ValueError(f"Input function '{func.__name__}' must accept parameters 'inputs' and 'outputs' or **kwargs.")

    def validate_depends(self, depends_result: dict[str, RunnableResult]):
        """
        Validate all dependencies of the node.

        Args:
            depends_result (dict): Results of dependent nodes.
            input_data (dict): Input data for the node.

        Raises:
            Various exceptions based on dependency validation results.
        """
        for dep in self.depends:
            self._validate_dependency_status(depend=dep, depends_result=depends_result)
            if dep.condition:
                self._validate_dependency_condition(depend=dep, depends_result=depends_result)
            if dep.option:
                self._validate_dependency_option(depend=dep, depends_result=depends_result)

    def validate_input_schema(self, input_data: dict[str, Any], **kwargs) -> dict[str, Any] | BaseModel:
        """
        Validate input data against the input schema. Returns instance of input_schema if it is provided.

        Args:
            input_data (Any): Input data to validate.

        Raises:
            NodeException: If input data does not match the input schema.
        """
        schema = self.resolved_input_schema
        if schema:
            try:
                return schema.model_validate(input_data, context=kwargs | self.get_context_for_input_schema())
            except Exception as e:
                if kwargs.get("recoverable_error", False):
                    from dynamiq.nodes.agents.exceptions import RecoverableAgentException

                    raise RecoverableAgentException(f"Input data validation failed: {e}")
                raise e

        return input_data

    def transform_input(
        self, input_data: dict, depends_result: dict[Any, RunnableResult], use_input_transformer: bool = True, **kwargs
    ) -> dict:
        """
        Transform input data for the node.

        Args:
            input_data (dict): Input data for the node.
            depends_result (dict): Results of dependent nodes.
            use_input_transformer (bool): Determines if InputTransformer will be applied to the input.

        Raises:
            NodeException: If a dependency result is missing or input mapping fails.

        Returns:
            dict: Transformed input data.
        """
        if (self.input_transformer.path or self.input_transformer.selector) and use_input_transformer:
            depends_result_as_dict = {k: result.to_depend_dict() for k, result in depends_result.items()}
            inputs = self.transform(input_data | depends_result_as_dict, self.input_transformer)
        else:
            inputs = input_data | {k: result.to_tracing_depend_dict() for k, result in depends_result.items()}

        for key, value in self.input_mapping.items():
            if isinstance(value, NodeOutputReference):
                depend_result = depends_result.get(value.node.id)
                if not depend_result:
                    raise NodeException(message=f"Dependency {value.node.id}: result not found.")
                if value.output_key not in depend_result.output:
                    raise NodeException(message=f"Dependency {value.node.id} output {value.output_key}: not found.")

                inputs[key] = depend_result.output[value.output_key]

            elif callable(value):
                try:
                    inputs[key] = value(inputs, {d_id: result.output for d_id, result in depends_result.items()})
                except Exception:
                    raise NodeException(message=f"Input mapping {key}: failed.")
            else:
                inputs[key] = value

        return inputs

    def init_components(self, connection_manager: ConnectionManager | None = None):
        """
        Initialize node components.

        Args:
            connection_manager (ConnectionManager, optional): The connection manager.
        """
        self.is_postponed_component_init = False

    @staticmethod
    def transform(data: Any, transformer: Transformer) -> Any:
        """
        Apply transformation to data.

        Args:
            data (Any): Input data to transform.
            transformer (Transformer): Transformer to apply.

        Returns:
            Any: Transformed data.
        """
        output = jsonpath_filter(data, transformer.path)
        output = jsonpath_mapper(output, transformer.selector)
        return output

    def transform_output(self, output_data: Any, **kwargs) -> Any:
        """
        Transform output data from the node.

        Args:
            output_data (Any): Output data to transform.

        Returns:
            Any: Transformed output data.
        """
        return self.transform(output_data, self.output_transformer)

    def get_clone_init_methods_names(self) -> list[str]:
        """List of method names to call on the clone to reset per-run state."""
        return list(self._clone_init_methods_names)

    def get_clone_attr_initializers(self) -> dict[str, Callable[["Node"], Any]]:
        """Mapping of attribute name -> initializer callable(node) -> value.

        Default: provides streaming isolation so clones do not share runtime state.
        """
        return {}

    def is_clone_safe_for_parallel(self) -> bool:
        """Whether this node may be cloned to run parallel tool calls in isolation.

        Default True (cloning isolates per-call state). A node owning an exclusive external resource
        (e.g. a shared browser session) overrides to False and serializes its own calls instead.
        """
        return True

    def clone(self) -> "Node":
        """Create a safe clone of the node."""
        cloned_node = self.model_copy(deep=False)
        file_store_copies = getattr(_in_memory_file_store_copies, "copies", None)

        def _clone_nested(value: Any) -> Any:
            if isinstance(value, (ModuleType, FunctionType)) or isinstance(value, type) or callable(value):
                return value
            if file_store_copies is not None and isinstance(value, InMemoryFileStore):
                if id(value) not in file_store_copies:
                    file_store_copies[id(value)] = value.model_copy(deep=True)
                return file_store_copies[id(value)]
            if getattr(value, "_clone_shared", False):
                return value
            if isinstance(value, Node):
                return value.clone()
            elif isinstance(value, BaseModel):
                # A model that knows how to copy itself, such as a Flow held by a SubWorkflow, keeps the
                # links between its parts that a field-by-field copy would break.
                if callable(getattr(value, "clone", None)):
                    return value.clone()
                try:
                    bm_copy = value.model_copy(deep=False)
                    for fname in getattr(value, "model_fields", {}):
                        try:
                            setattr(bm_copy, fname, _clone_nested(getattr(value, fname)))
                        except Exception as e:
                            logger.warning(f"Clone: failed to clone BaseModel field '{fname}': {e}")

                    return bm_copy
                except Exception as e:
                    logger.warning(f"Clone: BaseModel copy failed, falling back to shallow copy: {e}")
                    return copy.copy(value)
            elif isinstance(value, list):
                return [_clone_nested(v) for v in value]
            elif isinstance(value, dict):
                return {k: _clone_nested(v) for k, v in value.items()}
            try:
                return copy.copy(value)
            except Exception as e:
                logger.warning(f"Clone: failed to clone field '{value}': {e}")
                return value

        for _field_name in getattr(cloned_node, "model_fields", {}):
            _val = getattr(cloned_node, _field_name)
            _new_val = _clone_nested(_val)
            if _new_val is not _val:
                try:
                    setattr(cloned_node, _field_name, _new_val)
                except Exception as e:
                    logger.warning(f"Clone: unable to set field '{_field_name}' during nested clone: {e}")

        init_map = self.get_clone_attr_initializers()
        for attr_name, init_fn in init_map.items():
            try:
                if hasattr(cloned_node, attr_name):
                    value = init_fn(cloned_node) if callable(init_fn) else None
                    if value is not None:
                        setattr(cloned_node, attr_name, value)
                    else:
                        try:
                            setattr(cloned_node, attr_name, None)
                        except Exception as e:
                            logger.warning(f"Clone: failed to set attr '{attr_name}': {e}")
            except Exception as e:
                logger.warning(f"Clone: initializer for attr '{attr_name}' failed: {e}")

        for method_name in self.get_clone_init_methods_names():
            try:
                method = getattr(cloned_node, method_name, None)
                if callable(method):
                    method()
            except Exception as e:
                logger.warning(f"Clone: method '{method_name}' invocation failed: {e}")

        return cloned_node

    @property
    def to_dict_exclude_params(self):
        return {
            "client": True,
            "vector_store": True,
            "depends": True,
            "input_mapping": True,
            "input_transformer": True,
            "output_transformer": True,
            "caching": True,
            "streaming": True,
            "approval": True,
            "mock": True,
        }

    @property
    def to_dict_exclude_secure_params(self):
        return self.to_dict_exclude_params | {"connection": True}

    @property
    def to_dict_exclude_tracing_params(self) -> dict[str, bool]:
        """Fields a trace leaves out of this node's configuration, besides those ``to_dict`` leaves out."""
        return {
            "is_postponed_component_init": True,
            "callbacks": True,
            "input_param_modes": True,
            "action_type": True,
        }

    def to_dict(self, include_secure_params: bool = False, **kwargs) -> dict:
        """Converts the instance to a dictionary.

        Returns:
            dict: A dictionary representation of the instance.
        """
        for_tracing: bool = kwargs.pop("for_tracing", False)
        exclude = kwargs.pop(
            "exclude", self.to_dict_exclude_params if include_secure_params else self.to_dict_exclude_secure_params
        )
        data = self.model_dump(
            exclude=exclude,
            serialize_as_any=kwargs.pop("serialize_as_any", True),
            **kwargs,
        )

        it = self.input_transformer.to_dict(for_tracing=for_tracing, **kwargs)
        if it is not None:
            data["input_transformer"] = it
        ot = self.output_transformer.to_dict(for_tracing=for_tracing, **kwargs)
        if ot is not None:
            data["output_transformer"] = ot
        data["caching"] = self.caching.to_dict(for_tracing=for_tracing, **kwargs)
        data["streaming"] = self.streaming.to_dict(for_tracing=for_tracing, **kwargs)
        data["approval"] = self.approval.to_dict(for_tracing=for_tracing, **kwargs)
        data["mock"] = self.mock.to_dict(for_tracing=for_tracing, **kwargs)

        data["depends"] = [depend.to_dict(for_tracing=for_tracing, **kwargs) for depend in self.depends]
        data["input_mapping"] = format_value(self.input_mapping)

        if getattr(self, "connection", None):
            data["connection"] = self.connection.to_dict(for_tracing=for_tracing, **kwargs)

        if for_tracing:
            data = {k: v for k, v in data.items() if v is not None or k in ("input", "output")}
        return data

    def to_tracing_dict(self) -> dict:
        """Converts the instance to the dictionary a trace stores for each of its runs."""
        serialized = self.to_dict(for_tracing=True)
        try:
            excluded = self.to_dict_exclude_tracing_params
            kept = {key: value for key, value in serialized.items() if key not in excluded}
            node_class = type(self)
            return compact_node_for_tracing(kept, _tracing_field_defaults(node_class), _tracing_data_fields(node_class))
        except Exception as e:
            logger.warning(self._node_run_log(f"traces its full configuration, compacting it failed: {e}"))
            return serialized

    def _callback_dict(
        self,
        for_tracing: bool = False,
        callback: NodeCallbackHandler | BaseCallbackHandler | TracingCallbackHandler | None = None,
    ) -> dict:
        if not for_tracing:
            return self.to_dict()
        if getattr(callback, "compact_run_data_enabled", False):
            return self.to_tracing_dict()
        return self.to_dict(for_tracing=True)

    def send_streaming_approval_message(
        self,
        template: str,
        input_data: dict,
        approval_config: ApprovalConfig,
        config: RunnableConfig = None,
        request_id: str | None = None,
        **kwargs,
    ) -> ApprovalInputData:
        """
        Sends approval message and waits for response.

        Args:
            template (str): Template to send.
            input_data (dict): Data that will be sent.
            approval_config (ApprovalConfig): Configuration for approval.
            config (RunnableConfig, optional): Configuration for the runnable.
            request_id (str, optional): Id of the request. The answer has to echo it; answers with another id are
                ignored (they belong to an earlier request).
            **kwargs: Additional keyword arguments.

        Return:
            ApprovalInputData: Response to approval message.

        """
        event = ApprovalStreamingOutputEventMessage(
            wf_run_id=config.run_id,
            entity_id=self.id,
            data={
                "template": template,
                "data": input_data,
                "mutable_data_params": approval_config.mutable_data_params,
                "request_id": request_id,
            },
            event=approval_config.event,
            source=StreamingEntitySource(
                id=self.id,
                name=self.name,
                group=self.group,
                type=self.type,
            ),
        )

        logger.info(self._node_run_log("sending approval."))
        check_cancellation(config)

        with self._input_queue_turn(config):
            self.run_on_node_execute_stream(callbacks=config.callbacks, event=event, **kwargs)

            # Replies for other calls on the stream, such as an MCP form's answer after a resume; put back for them.
            others: list[str] = []
            try:
                while True:
                    output: ApprovalInputData = self.get_input_streaming_event(
                        event=approval_config.event,
                        event_msg_type=ApprovalStreamingInputEventMessage,
                        config=config,
                        others=others,
                    ).data
                    if request_id is None or output.request_id == request_id:
                        return output
                    logger.warning(
                        self._node_run_log(f"ignoring an approval answer that is not for request {request_id}.")
                    )
            finally:
                streaming = getattr(config.nodes_override.get(self.id), "streaming", None) or self.streaming
                for reply in others:
                    streaming.input_queue.put(reply)

    def send_console_approval_message(self, template: str, config: RunnableConfig = None) -> ApprovalInputData:
        """
        Sends approval message in console and waits for response.
        Cancellable: runs input() in a daemon thread and polls for cancellation.

        Args:
            template (str): Template to send.
            config (RunnableConfig, optional): Configuration for cancellation check.
        Returns:
            ApprovalInputData: Response to approval message.
        """
        import threading as _threading

        check_cancellation(config)

        result = {}

        def _read_input():
            try:
                result["feedback"] = input(template)
            except BaseException as e:  # noqa: BLE001 - re-raised in the caller; a thread would swallow it
                result["error"] = e

        input_thread = _threading.Thread(target=_read_input, daemon=True)
        input_thread.start()

        while input_thread.is_alive():
            check_cancellation(config)
            input_thread.join(timeout=0.5)

        if "error" in result:
            raise result["error"]
        return ApprovalInputData(feedback=result.get("feedback", ""))

    def send_approval_message(
        self, approval_config: ApprovalConfig, input_data: dict, config: RunnableConfig = None, **kwargs
    ) -> ApprovalInputData:
        """
        Sends approval message and determines if it was approved or disapproved (canceled).

        If the node has a stored approval response from a previous checkpoint (e.g., after
        a crash/restart), it will use that response instead of prompting the user again.

        Args:
            approval_config (ApprovalConfig): Configuration for the approval.
            input_data (dict): Data that will be sent.
            config (RunnableConfig, optional): Configuration for the runnable.
            **kwargs: Additional keyword arguments.

        Returns:
            ApprovalInputData: Result of approval.
        """
        if self._pending_approval_response is not None:
            logger.info(self._node_run_log("using stored approval response from checkpoint."))
            approval_result = self._pending_approval_response
        else:
            # The tracing form masks connection credentials, which a user-written template could otherwise render.
            message = compile_template(approval_config.msg_template).render(
                self.to_dict(for_tracing=True), input_data=input_data
            )

            check_cancellation(config)
            match approval_config.feedback_method:
                case FeedbackMethod.STREAM:
                    approval_result = self.send_streaming_approval_message(
                        message, input_data, approval_config, config=config, **kwargs
                    )
                case FeedbackMethod.CONSOLE:
                    approval_result = self.send_console_approval_message(message, config=config)
                case _:
                    raise ValueError(f"Error: Incorrect feedback method is chosen {approval_config.feedback_method}.")

            self._pending_approval_response = approval_result

        update_params = {
            feature_name: approval_result.data[feature_name]
            for feature_name in approval_config.mutable_data_params
            if feature_name in approval_result.data
        }
        approval_result.data = {**input_data, **update_params}

        if approval_result.is_approved is None:
            approval_result.is_approved = approval_result.feedback == approval_config.accept_pattern
            decision = "approved" if approval_result.is_approved else "canceled"
            logger.info(self._node_run_log(f"action was {decision} by human."))
            logger.debug(self._node_run_log(f"human feedback: {approval_result.feedback!r}"))

        return approval_result

    def get_approved_data_or_origin(
        self, input_data: dict[str, Any], config: RunnableConfig = None, **kwargs
    ) -> dict[str, Any]:
        """
        Approves or disapproves (cancels) Node execution by requesting feedback.
        Updates input data according to the feedback or leaves it the same.
        Raises NodeSkippedException if execution was canceled by feedback.

        Args:
            input_data(dict[str, Any]): Input data.
            config (RunnableConfig, optional): Configuration for the runnable.
            **kwargs: Additional keyword arguments.

        Returns:
            dict[str, Any]: Updated input data.

        Raises:
            NodeSkippedException: If Node execution was canceled by feedback.
        """
        if self.approval.enabled:
            check_cancellation(config)
            approval_result = self.send_approval_message(self.approval, input_data, config=config, **kwargs)
            if not approval_result.is_approved:
                raise NodeSkippedException(
                    message=f"Execution was canceled by human with feedback {approval_result.feedback}",
                    human_feedback=approval_result.feedback,
                    recoverable=True,
                    failed_depend=NodeDependency(self, option="Execution was canceled."),
                )
            return approval_result.data

        return input_data

    @property
    def mock_config(self) -> MockConfig:
        """The mock config governing this node.

        Almost always the node's own ``mock``. Overridden by nodes whose configuration lives
        on an owner that never executes itself — an ``MCPServer`` configures the tools it
        discovers — so the setting is read when the node runs rather than snapshotted earlier.
        """
        return self.mock

    @property
    def mock_identity(self) -> tuple[set[str], set[str]]:
        """The ids and names a run-level exclude list can match this node by.

        Usually just this node's own. A node whose mock config comes from an owner also
        answers to the owner, so the operator can exclude the thing they configured.
        """
        return {self.id}, ({self.name} if self.name else set())

    def resolve_mock(self, config: RunnableConfig = None) -> MockConfig | None:
        """
        Determine whether this node runs mocked (dry run) for the given run.

        The run-level ``RunnableConfig.mock`` policy, when present, arbitrates; otherwise the
        node's own ``mock`` config decides. A node whose mock is ``locked`` is never unmocked
        by a run-level policy, so a tool that writes to production stays inert.

        Args:
            config (RunnableConfig, optional): Configuration for the run.

        Returns:
            MockConfig | None: The config to mock with, or None to execute for real.
        """
        mock = self.mock_config
        run_mock: RunMockConfig | None = getattr(config, "mock", None)
        if run_mock is None:
            return mock if mock.enabled else None
        node_ids, node_names = self.mock_identity
        return run_mock.resolve(mock, node_ids, node_names, self.group.value, sweepable=self.is_mockable)

    def _mock_sleep(self, seconds: float, config: RunnableConfig = None) -> None:
        """Sleep for a mock's simulated latency, staying responsive to cancellation.

        Polls in short slices rather than blocking for the full duration, mirroring how
        console approval waits for input.
        """
        deadline = time.monotonic() + seconds
        while (remaining := deadline - time.monotonic()) > 0:
            check_cancellation(config)
            time.sleep(min(MOCK_SLEEP_POLL_INTERVAL, remaining))

    async def _mock_sleep_async(self, seconds: float, config: RunnableConfig = None) -> None:
        """Async twin of ``_mock_sleep``, so a long simulated latency stays cancellable."""
        deadline = time.monotonic() + seconds
        while (remaining := deadline - time.monotonic()) > 0:
            check_cancellation(config)
            await asyncio.sleep(min(MOCK_SLEEP_POLL_INTERVAL, remaining))

    def _build_mocked_output(self, mock: MockConfig, transformed_input: Any) -> Any:
        """
        Build the synthetic output for a mocked run, or raise the configured simulated error.

        Args:
            mock (MockConfig): The resolved mock config.
            transformed_input (Any): The validated input the node would have executed with.

        Returns:
            Any: The synthetic node output.

        Raises:
            ToolExecutionException: If the mock is configured with an ``error``.
        """
        from dynamiq.nodes.agents.exceptions import ToolExecutionException

        readable_input = transformed_input
        if isinstance(transformed_input, BaseModel):
            readable_input = transformed_input.model_dump()
        if isinstance(readable_input, dict):
            # The description of a suppressed call is shown to the model and stored in the trace,
            # so it must not carry fields the agent is not allowed to see. In a real run these
            # values go to the tool and never reach the transcript; mocking must not change that.
            readable_input, hidden = strip_inaccessible_fields(self.resolved_input_schema, readable_input)
            if hidden:
                logger.debug(self._node_run_log(f"mock description omits inaccessible fields: {sorted(hidden)}"))

        if mock.error is not None:
            logger.info(self._node_run_log(f"mocked execution raising simulated error: {mock.error}"))
            message = mock.error
            if mock.marker and not message.startswith(mock.marker):
                message = f"{mock.marker} {message}".strip()
            raise ToolExecutionException(message, recoverable=True)

        output = mock.render(node_name=self.name or self.id, node_id=self.id, input_data=readable_input)
        logger.info(self._node_run_log("execution mocked; node was not executed."))
        return output

    def to_checkpoint_state(self) -> "BaseCheckpointState":
        """
        Return node-specific state for checkpointing.

        Includes pending approval response if the node was waiting for or received
        human input before a checkpoint was taken.
        """
        from dynamiq.checkpoints.checkpoint import BaseCheckpointState

        state = BaseCheckpointState()
        if self._pending_approval_response:
            state.approval_response = self._pending_approval_response.model_dump()
        return state

    def from_checkpoint_state(self, state: "BaseCheckpointState | dict[str, Any]") -> None:
        """
        Restore node state from checkpoint.

        Restores pending approval response if present, allowing the node to skip
        re-prompting the user on resume.
        """
        super().from_checkpoint_state(state)
        state_dict = state if isinstance(state, dict) else state.model_dump()
        if (approval_response := state_dict.get("approval_response")) is not None:
            self._pending_approval_response = ApprovalInputData(**approval_response)

    def _prepare_execution(
        self,
        input_data: dict,
        config: RunnableConfig,
        depends_result: dict | None,
        **kwargs,
    ) -> tuple[RunnableConfig, dict, dict]:
        """Shared pre-execution setup for run_sync and _run_async_native.

        Returns:
            Tuple of (config, merged_kwargs, depends_result).
        """
        if not self.is_resumed:
            self._pending_approval_response = None

        config = ensure_config(config)
        run_id = uuid4()
        merged_kwargs = merge(kwargs, {"run_id": run_id, "parent_run_id": kwargs.get("parent_run_id", None)})
        # `is_mocked` is framework-reserved and set only by the mock seam below. Dropping any
        # caller-supplied value here — before validation can fail — keeps a real run from ever
        # being reported as mocked.
        merged_kwargs.pop("is_mocked", None)
        if depends_result is None:
            depends_result = {}
        return config, merged_kwargs, depends_result

    @staticmethod
    def _dump_for_log(value: Any) -> str:
        """Render a value for log payloads: file-safe, structurally truncated, size-capped.

        File-like inputs (``BytesIO`` / ``bytes``) are reduced to names via
        :func:`format_value_for_log` so content is never written to logs. The result is
        then rendered through :data:`_LOG_REPR` and hard-capped at
        :data:`LOG_PAYLOAD_MAX_CHARS`, so a large node input or result cannot produce an
        unbounded log line. Omitted items are marked with ``...`` by the renderer.
        """
        try:
            dumped = format_value_for_log(value)
        except Exception:
            dumped = value
            if hasattr(value, "model_dump"):
                try:
                    dumped = value.model_dump()
                except Exception:
                    dumped = value

        try:
            rendered = _LOG_REPR.repr(dumped)
        except Exception:
            rendered = f"<unrenderable {type(dumped).__name__}>"

        if len(rendered) > LOG_PAYLOAD_MAX_CHARS:
            return f"{rendered[:LOG_PAYLOAD_MAX_CHARS]}... [truncated]"
        return rendered

    def _node_run_log(self, message: str) -> str:
        """Format a node lifecycle log line with the active short run id."""
        return f"Node {self.name} - {self.id}: run={current_node_run_id()} {message}"

    def log_execution_start(self, input_data: Any) -> None:
        """Log a payload-free INFO start line; dump a truncated input at DEBUG when enabled."""
        logger.info(self._node_run_log("started."))
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(self._node_run_log(f"input: {self._dump_for_log(input_data)}"))

    def log_execution_finish(self, result: Any) -> None:
        """Log a payload-free INFO finish line; dump a truncated result at DEBUG when enabled."""
        logger.info(self._node_run_log("finished."))
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(self._node_run_log(f"result: {self._dump_for_log(result)}"))

    def _handle_skip(
        self,
        e: "NodeException",
        input_data: dict,
        depends_result: dict,
        config: RunnableConfig,
        **merged_kwargs,
    ) -> RunnableResult:
        """Handle node skip due to failed dependency or approval rejection."""
        transformed_input = input_data | {k: result.to_tracing_depend_dict() for k, result in depends_result.items()}
        skip_data = {"failed_dependency": e.failed_depend.to_dict(for_tracing=True)}
        self.run_on_node_skip(
            callbacks=config.callbacks,
            skip_data=skip_data,
            input_data=transformed_input,
            human_feedback=getattr(e, "human_feedback", None),
            **merged_kwargs,
        )
        logger.info(self._node_run_log("execution skipped."))
        return RunnableResult(
            status=RunnableStatus.SKIP,
            input=transformed_input,
            output=None,
            error=RunnableResultError.from_exception(e, recoverable=e.recoverable),
        )

    def _handle_success(
        self,
        output: Any,
        from_cache: bool,
        transformed_input: dict,
        config: RunnableConfig,
        time_start: datetime,
        log_prefix: str,
        merged_kwargs: dict,
        **kwargs,
    ) -> RunnableResult:
        """Handle successful execution — transform output, fire callbacks, return result."""
        callback_kwargs = {**merged_kwargs, "is_output_from_cache": from_cache}
        # transform_output uses original kwargs; run_on_node_end needs merged_kwargs with run_id
        transformed_output = self.transform_output(output, config=config, **kwargs)
        self.run_on_node_end(config.callbacks, transformed_output, **callback_kwargs)

        self._pending_approval_response = None

        logger.info(
            self._node_run_log(f"{log_prefix}execution succeeded in {format_duration(time_start, datetime.now())}.")
        )
        return RunnableResult(status=RunnableStatus.SUCCESS, input=dict(transformed_input), output=transformed_output)

    def _handle_failure(
        self,
        e: Exception,
        transformed_input: dict,
        config: RunnableConfig,
        time_start: datetime,
        log_prefix: str,
        **merged_kwargs,
    ) -> RunnableResult:
        """Handle execution failure — fire error callbacks, return failure result."""
        from dynamiq.nodes.agents.exceptions import RecoverableAgentException

        self.run_on_node_error(callbacks=config.callbacks, error=e, input_data=transformed_input, **merged_kwargs)
        if isinstance(e, RunPausedException):
            logger.info(self._node_run_log(f"{log_prefix}execution paused the run. {e}"))
        elif isinstance(e, InputStreamingTimeoutError):
            # No reply from a human in time: with checkpoints this is how a run pauses, and it is never a fault.
            logger.warning(self._node_run_log(f"{log_prefix}execution stopped waiting for input. {e}"))
        else:
            logger.error(
                self._node_run_log(
                    f"{log_prefix}execution failed in {format_duration(time_start, datetime.now())}. {e}"
                )
            )
        recoverable = isinstance(e, RecoverableAgentException)
        return RunnableResult(
            status=RunnableStatus.FAILURE,
            input=transformed_input,
            output=None,
            error=RunnableResultError.from_exception(e, recoverable=recoverable),
        )

    def _handle_canceled(
        self,
        config: RunnableConfig,
        time_start: datetime,
        log_prefix: str,
        **merged_kwargs,
    ) -> RunnableResult:
        """Handle cooperative cancel — fire on_node_canceled, return CANCELED result."""
        self.run_on_node_canceled(callbacks=config.callbacks, **merged_kwargs)
        logger.info(
            self._node_run_log(f"{log_prefix}execution canceled in {format_duration(time_start, datetime.now())}.")
        )
        return RunnableResult(
            status=RunnableStatus.CANCELED,
            input=None,
            output=None,
            error=RunnableResultError(
                type=CanceledException,
                message=f"Node '{self.name}' was canceled during execution",
            ),
        )

    def run_sync(
        self,
        input_data: dict,
        config: RunnableConfig = None,
        depends_result: dict = None,
        **kwargs,
    ) -> RunnableResult:
        """
        Run the node synchronously with given input data and configuration.

        Args:
            input_data (Any): Input data for the node.
            config (RunnableConfig, optional): Configuration for the run. Defaults to None.
            depends_result (dict, optional): Results of already executed nodes. Defaults to None.
            **kwargs: Additional keyword arguments.

        Returns:
            RunnableResult: Result of the node execution.
        """
        transformed_input = input_data
        time_start = datetime.now()
        config, merged_kwargs, depends_result = self._prepare_execution(input_data, config, depends_result, **kwargs)
        token = set_node_run_id(merged_kwargs["run_id"])
        logger.info(self._node_run_log("execution started."))

        mock = self.resolve_mock(config)

        try:
            try:
                self.validate_depends(depends_result)
                if mock is None:
                    input_data = self.get_approved_data_or_origin(input_data, config=config, **merged_kwargs)
                elif self.approval.enabled:
                    logger.info(self._node_run_log("approval skipped: node is mocked, so there is nothing to approve."))
            except NodeException as e:
                return self._handle_skip(e, input_data, depends_result, config, **merged_kwargs)

            transformed_input = self.validate_input_schema(
                self.transform_input(input_data=input_data, depends_result=depends_result, config=config, **kwargs),
                **kwargs,
            )
            self.run_on_node_start(config.callbacks, dict(transformed_input), **merged_kwargs)

            if mock is not None:
                merged_kwargs["is_mocked"] = True

                if mock.latency_seconds:
                    self._mock_sleep(mock.latency_seconds, config)
                check_cancellation(config)
                output, from_cache = self._build_mocked_output(mock, transformed_input), False
            else:
                cache = cache_wf_entity(
                    entity_id=self.id,
                    cache_enabled=self.caching.enabled,
                    cache_config=config.cache,
                )

                output, from_cache = cache(self.execute_with_retry)(transformed_input, config, **merged_kwargs)

            return self._handle_success(
                output, from_cache, transformed_input, config, time_start, "", merged_kwargs=merged_kwargs, **kwargs
            )
        except CanceledException:
            return self._handle_canceled(config, time_start, "", **merged_kwargs)
        except Exception as e:
            return self._handle_failure(e, transformed_input, config, time_start, "", **merged_kwargs)
        finally:
            reset_node_run_id(token)

    async def _run_async_native(
        self,
        input_data: dict,
        config: RunnableConfig = None,
        depends_result: dict = None,
        executor: "ThreadPoolExecutor | None" = None,
        **kwargs,
    ) -> RunnableResult:
        """
        Run the node asynchronously using native async execute.
        Mirrors run_sync() lifecycle but calls execute_async_with_retry().

        Blocking sync calls (approval queue read, client init) are offloaded to
        the provided executor when supplied, otherwise to the default asyncio
        thread pool via asyncio.to_thread.
        """
        transformed_input = input_data
        time_start = datetime.now()
        config, merged_kwargs, depends_result = self._prepare_execution(input_data, config, depends_result, **kwargs)
        token = set_node_run_id(merged_kwargs["run_id"])
        logger.info(self._node_run_log("async execution started."))

        mock = self.resolve_mock(config)

        try:
            try:
                self.validate_depends(depends_result)
                if mock is None:
                    # Offload blocking approval queue read to a thread to avoid blocking the event loop
                    input_data = await self._offload_to_executor(
                        executor, self.get_approved_data_or_origin, input_data, config=config, **merged_kwargs
                    )
                elif self.approval.enabled:
                    logger.info(self._node_run_log("approval skipped: node is mocked, so there is nothing to approve."))
            except NodeException as e:
                return self._handle_skip(e, input_data, depends_result, config, **merged_kwargs)

            transformed_input = self.validate_input_schema(
                self.transform_input(input_data=input_data, depends_result=depends_result, config=config, **kwargs),
                **kwargs,
            )
            self.run_on_node_start(config.callbacks, dict(transformed_input), **merged_kwargs)

            if mock is not None:
                merged_kwargs["is_mocked"] = True

                if mock.latency_seconds:
                    await self._mock_sleep_async(mock.latency_seconds, config)
                check_cancellation(config)
                output, from_cache = self._build_mocked_output(mock, transformed_input), False
            else:
                cache = cache_wf_entity_async(
                    entity_id=self.id,
                    cache_enabled=self.caching.enabled,
                    cache_config=config.cache,
                )
                output, from_cache = await cache(self.execute_async_with_retry)(
                    transformed_input, config, executor=executor, **merged_kwargs
                )

            return self._handle_success(
                output,
                from_cache,
                transformed_input,
                config,
                time_start,
                "async ",
                merged_kwargs=merged_kwargs,
                **kwargs,
            )
        except CanceledException:
            return self._handle_canceled(config, time_start, "async ", **merged_kwargs)
        except Exception as e:
            return self._handle_failure(e, transformed_input, config, time_start, "async ", **merged_kwargs)
        finally:
            reset_node_run_id(token)

    @staticmethod
    async def _offload_to_executor(executor: "ThreadPoolExecutor | None", func: Callable, *args, **kwargs) -> Any:
        """Run a blocking callable on the given executor (or default thread pool if None)."""
        fn = functools.partial(func, *args, **kwargs)
        if executor is None:
            return await asyncio.to_thread(fn)
        loop = asyncio.get_running_loop()
        if isinstance(executor, ContextAwareThreadPoolExecutor):
            return await loop.run_in_executor(executor, fn)
        ctx = contextvars.copy_context()
        return await loop.run_in_executor(executor, ctx.run, fn)

    async def run_async(
        self,
        input_data: dict,
        config: RunnableConfig = None,
        depends_result: dict = None,
        executor: "ThreadPoolExecutor | None" = None,
        **kwargs,
    ) -> RunnableResult:
        """
        Run the node asynchronously with given input data and configuration.

        If the node has a native async execute implementation (has_native_async),
        runs directly on the event loop. Otherwise, offloads sync execution to
        the provided executor (or the default asyncio executor if None).

        When the asyncio task is canceled (``task.cancel()``), the CancelledError is caught,
        the CancellationToken is signalled (so the background thread stops at the next check),
        and a CANCELED result is returned.

        Args:
            input_data (Any): Input data for the node.
            config (RunnableConfig, optional): Configuration for the run.
            depends_result (dict, optional): Results of dependent nodes.
            executor (ThreadPoolExecutor, optional): Thread pool executor for sync fallback.
            **kwargs: Additional keyword arguments.

        Returns:
            RunnableResult: Result of the node execution.
        """
        if self.has_native_async:
            return await self._run_async_native(
                input_data=input_data,
                config=config,
                depends_result=depends_result,
                executor=executor,
                **kwargs,
            )

        loop = asyncio.get_running_loop()
        fn = functools.partial(
            self.run_sync, input_data=input_data, config=config, depends_result=depends_result, **kwargs
        )
        if isinstance(executor, ContextAwareThreadPoolExecutor):
            future = loop.run_in_executor(executor, fn)
        else:
            ctx = contextvars.copy_context()
            future = loop.run_in_executor(executor, ctx.run, fn)

        # Shield the inner future so asyncio cancel can be translated into cooperative
        # cancel: signal the token, uncancel ourselves, and drain the thread so run_sync
        # fires its proper terminal callbacks (on_node_canceled / on_node_end).
        task = asyncio.ensure_future(future)
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            if config and getattr(config, "cancellation", None) and config.cancellation.token:
                config.cancellation.token.cancel()
            parent = asyncio.current_task()
            if parent is not None and hasattr(parent, "uncancel"):
                parent.uncancel()
            logger.info(self._node_run_log("asyncio task canceled, draining thread."))
            try:
                return await task
            except BaseException:
                if task.done() and not task.cancelled():
                    try:
                        return task.result()
                    except BaseException:
                        pass
            return RunnableResult(
                status=RunnableStatus.CANCELED,
                input=None,
                output=None,
                error=RunnableResultError(
                    type=CanceledException,
                    message=f"Node '{self.name}' was canceled during execution",
                ),
            )

    def ensure_client(self) -> None:
        """
        Ensure the client connection is alive and reconnect if needed.
        Override in subclasses that manage connections.
        """
        pass

    def _retry_backoff_seconds(self, attempt: int) -> float:
        """Wait before the retry that follows ``attempt``, shared by the sync and async loops."""
        time_to_sleep = self.error_handling.retry_interval_seconds * (self.error_handling.backoff_rate**attempt)
        jitter = random.uniform(-RETRY_JITTER_RATIO, RETRY_JITTER_RATIO)  # nosec B311
        time_to_sleep *= 1 + jitter
        if self.error_handling.max_retry_interval_seconds is not None:
            time_to_sleep = min(time_to_sleep, self.error_handling.max_retry_interval_seconds)
        return time_to_sleep

    def execute_with_retry(self, input_data: dict[str, Any] | BaseModel, config: RunnableConfig = None, **kwargs):
        """
        Execute the node with retry logic and automatic connection management.

        Args:
            input_data (dict[str, Any]): Input data for the node.
            config (RunnableConfig, optional): Configuration for the execution. Defaults to None.
            **kwargs: Additional keyword arguments.

        Returns:
            Any: Result of the node execution.

        Raises:
            Exception: If all retry attempts fail.
        """
        config = ensure_config(config)
        timeout = self.error_handling.timeout_seconds

        error = None
        n_attempt = self.error_handling.max_retries + 1
        executor = None
        timed_out = False

        try:
            if timeout is not None:
                executor = ContextAwareThreadPoolExecutor()

            for attempt in range(n_attempt):
                merged_kwargs = merge(kwargs, {"execution_run_id": uuid4()})
                check_cancellation(config)

                try:
                    self.ensure_client()
                except Exception as conn_error:
                    logger.warning(self._node_run_log(f"Failed to ensure client connection: {conn_error}"))
                    error = conn_error
                    if attempt < n_attempt - 1:
                        time_to_sleep = self._retry_backoff_seconds(attempt)
                        logger.info(self._node_run_log(f"retrying connection in {time_to_sleep:.2f} seconds."))
                        time.sleep(time_to_sleep)
                        continue
                    else:
                        raise

                self.run_on_node_execute_start(config.callbacks, input_data, **merged_kwargs)
                self.log_execution_start(input_data)

                try:
                    if executor and timeout is not None:
                        output = self.execute_with_timeout(
                            executor=executor,
                            timeout=timeout,
                            input_data=input_data,
                            config=config,
                            **merged_kwargs,
                        )
                    else:
                        output = self.execute(input_data=input_data, config=config, **merged_kwargs)

                    self.log_execution_finish(output)
                    self.run_on_node_execute_end(config.callbacks, output, **merged_kwargs)
                    return output
                except (CanceledException, RunPausedException):
                    raise
                except TimeoutError as e:
                    error = e
                    timed_out = True
                    self.run_on_node_execute_error(config.callbacks, error, **merged_kwargs)
                    logger.warning(self._node_run_log("timeout."))
                except Exception as e:
                    error = e
                    self.run_on_node_execute_error(config.callbacks, error, **merged_kwargs)
                    logger.warning(self._node_run_log(f"execution error: {e}"))

                # a permanent failure fails the same way on every attempt
                if not is_retryable_error(error):
                    logger.info(self._node_run_log(f"not retrying: {type(error).__name__} cannot succeed on a retry."))
                    break

                # do not sleep after the last attempt
                if attempt < n_attempt - 1:
                    time_to_sleep = self._retry_backoff_seconds(attempt)
                    logger.info(self._node_run_log(f"retrying in {time_to_sleep:.2f} seconds."))
                    time.sleep(time_to_sleep)

            # The run logs the failure at error level, once.
            logger.warning(self._node_run_log(f"execution failed after {attempt + 1} attempts."))
            raise error
        finally:
            if executor is not None:
                # Use cancel_futures=True and wait=False when timeout occurred to prevent
                # blocking on threads that may be stuck waiting (e.g., on input_queue.get())
                executor.shutdown(wait=not timed_out, cancel_futures=timed_out)

    def execute_with_timeout(
        self,
        executor: ContextAwareThreadPoolExecutor,
        timeout: float | None,
        input_data: dict[str, Any] | BaseModel,
        config: RunnableConfig = None,
        **kwargs,
    ):
        """
        Execute the node with a timeout.

        Args:
            executor (ContextAwareThreadPoolExecutor): Thread pool executor to use.
            timeout (float | None): Timeout duration in seconds.
            input_data (dict[str, Any]): Input data for the node.
            config (RunnableConfig, optional): Configuration for the runnable.
            **kwargs: Additional keyword arguments.

        Returns:
            Any: Result of the execution.

        Raises:
            TimeoutError: If execution exceeds the timeout.
            Exception: If execution fails.
        """
        with _deadline_after(timeout):
            future = executor.submit(self.execute, input_data, config=config, **kwargs)

        try:
            return future.result(timeout=timeout)
        except TimeoutError:
            # cancel() stops only a task that has not started; a running task is left to finish in its thread.
            future.cancel()
            raise

    async def execute_async_with_retry(
        self,
        input_data: dict[str, Any] | BaseModel,
        config: RunnableConfig = None,
        executor: "ThreadPoolExecutor | None" = None,
        **kwargs,
    ):
        """
        Execute the node asynchronously with retry logic.
        Uses asyncio.wait_for for timeout instead of thread-based timeout.
        Uses asyncio.sleep for non-blocking retry backoff.

        Blocking client initialization is offloaded to the provided executor
        when supplied (typically the per-flow ContextAwareThreadPoolExecutor),
        otherwise to the default asyncio thread pool.
        """
        config = ensure_config(config)
        timeout = self.error_handling.timeout_seconds
        error = None
        n_attempt = self.error_handling.max_retries + 1

        for attempt in range(n_attempt):
            merged_kwargs = merge(kwargs, {"execution_run_id": uuid4()})
            check_cancellation(config)

            try:
                # Offload blocking client initialization to a thread to avoid blocking the event loop
                await self._offload_to_executor(executor, self.ensure_client)
            except Exception as conn_error:
                logger.warning(self._node_run_log(f"Failed to ensure client connection: {conn_error}"))
                error = conn_error
                if attempt < n_attempt - 1:
                    time_to_sleep = self._retry_backoff_seconds(attempt)
                    logger.info(self._node_run_log(f"retrying connection in {time_to_sleep:.2f} seconds."))
                    await asyncio.sleep(time_to_sleep)
                    continue
                else:
                    raise

            self.run_on_node_execute_start(config.callbacks, input_data, **merged_kwargs)
            self.log_execution_start(input_data)

            try:
                if timeout is not None:
                    with _deadline_after(timeout):
                        output = await asyncio.wait_for(
                            self.execute_async(input_data=input_data, config=config, **merged_kwargs),
                            timeout=timeout,
                        )
                else:
                    output = await self.execute_async(input_data=input_data, config=config, **merged_kwargs)

                self.log_execution_finish(output)
                self.run_on_node_execute_end(config.callbacks, output, **merged_kwargs)
                return output
            except (CanceledException, RunPausedException):
                raise
            except asyncio.TimeoutError as e:
                error = e
                self.run_on_node_execute_error(config.callbacks, error, **merged_kwargs)
                logger.warning(self._node_run_log("timeout."))
            except Exception as e:
                error = e
                self.run_on_node_execute_error(config.callbacks, error, **merged_kwargs)
                logger.warning(self._node_run_log(f"execution error: {e}"))

            # a permanent failure fails the same way on every attempt
            if not is_retryable_error(error):
                logger.info(self._node_run_log(f"not retrying: {type(error).__name__} cannot succeed on a retry."))
                break

            if attempt < n_attempt - 1:
                time_to_sleep = self._retry_backoff_seconds(attempt)
                logger.info(self._node_run_log(f"retrying in {time_to_sleep:.2f} seconds."))
                await asyncio.sleep(time_to_sleep)

        # The run logs the failure at error level, once.
        logger.warning(self._node_run_log(f"execution failed after {attempt + 1} attempts."))
        raise error

    def get_context_for_input_schema(self) -> dict:
        """Provides context for input schema that is required for proper validation."""
        return {}

    @contextmanager
    def _input_queue_turn(self, config: RunnableConfig, until: Callable[[], bool] | None = None) -> Iterator[bool]:
        """Hold the node's input queue for one request and its reply, if a Map shares it (see share_input_queues).

        Yields whether the turn came: waiting for it ends early, without it, once ``until`` holds, as it may once the
        turn is taken, before a missed request stops the node from asking.
        """
        streaming = getattr(config.nodes_override.get(self.id), "streaming", None) or self.streaming
        with _shared_input_queues_guard:
            shared = _shared_input_queues.get(getattr(streaming.input_queue, "not_empty", None))
        if shared is None:
            yield True
            return
        deadline = _execution_deadline.get()

        def check_still_wanted() -> None:
            check_cancellation(config)
            # The node has timed out, so its thread only lingers: a request sent now would be for nobody.
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("Timed out waiting for a turn on the input queue.")

        while not shared.lock.acquire(timeout=0.5):
            check_still_wanted()
            if until is not None and until():
                yield False
                return
        try:
            check_still_wanted()
            if until is not None and until():
                yield False
                return
            if shared.missed:
                logger.warning(
                    self._node_run_log("not asking: the reply to an earlier request on its input queue never came.")
                )
                raise InputStreamingTimeoutError(node_id=self.id, timeout=streaming.timeout)
            try:
                yield True
            except InputStreamingTimeoutError:
                shared.missed = True
                raise
        finally:
            shared.lock.release()

    def get_input_streaming_event(
        self,
        event_msg_type: "type[StreamingEventMessage]" = StreamingEventMessage,
        event: str | None = None,
        config: RunnableConfig = None,
        others: list[str] | None = None,
    ) -> StreamingEventMessage:
        """
        Get the input streaming event from the input streaming.

        Args:
            event_msg_type (Type[StreamingEventMessage], optional): The event message type to use.
            event (str, optional): The event to use for the message.
            config (RunnableConfig, optional): Configuration for the runnable.
            others (list[str], optional): Where to keep, as they came, the messages read meanwhile that are for
                another reader of the stream (another event, or another type); without it they are dropped. The
                caller puts them back on the stream once its own wait ends.

        Returns:
            StreamingEventMessage: The validated streaming event message.

        Raises:
            ValueError: If input streaming is not enabled, timeout is exceeded, or the done event is set
                before receiving valid data.
        """
        streaming = getattr(config.nodes_override.get(self.id), "streaming", None) or self.streaming
        if not streaming.input_streaming_enabled:
            raise ValueError("Input streaming is not enabled.")

        def is_done() -> bool:
            return streaming.input_queue_done_event is not None and streaming.input_queue_done_event.is_set()

        poll_interval = streaming.input_queue_poll_interval
        # When cancellation is wired, use shorter poll intervals for responsiveness
        cancellation_active = config and config.cancellation and config.cancellation.token is not None
        cancellation_poll = 0.5
        elapsed = 0.0

        while not is_done():
            check_cancellation(config)
            if streaming.timeout is not None and elapsed >= streaming.timeout:
                checkpoint_ctx = config.checkpoint.context if config and config.checkpoint else None
                if checkpoint_ctx:
                    try:
                        checkpoint_ctx.save_on_input_timeout(self.id)
                    except Exception as e:
                        logger.warning(self._node_run_log(f"checkpoint save on input-streaming timeout failed: {e}"))
                raise InputStreamingTimeoutError(node_id=self.id, timeout=streaming.timeout)

            remaining = streaming.timeout - elapsed if streaming.timeout is not None else poll_interval
            wait_time = min(poll_interval, remaining)
            if cancellation_active:
                wait_time = min(wait_time, cancellation_poll)

            try:
                data = streaming.input_queue.get(timeout=wait_time)
            except Empty:
                elapsed += wait_time
                if is_done():
                    raise ValueError("Input streaming completed without receiving valid data.")
                continue

            try:
                event_msg = event_msg_type.model_validate_json(data)
                if event and event_msg.event != event:
                    raise ValueError()
            except ValueError:
                if others is not None and is_streaming_event_message(data):
                    others.append(data)
                    continue
                logger.error(
                    f"Invalid streaming event data: {data}. "
                    f"Allowed event: {event}, event_msg_type: {event_msg_type}"
                )
                continue

            return event_msg

        raise ValueError("Input streaming completed without receiving valid data.")

    def run_on_node_start(
        self,
        callbacks: list[BaseCallbackHandler],
        input_data: dict[str, Any],
        **kwargs,
    ) -> None:
        """
        Run callbacks on node start.

        Args:
            callbacks (list[BaseCallbackHandler]): List of callback handlers.
            input_data (dict[str, Any]): Input data for the node.
            **kwargs: Additional keyword arguments.
        """

        for callback in callbacks + self.callbacks:
            try:
                dict_kwargs = {}
                if isinstance(callback, TracingCallbackHandler):
                    dict_kwargs["for_tracing"] = True
                    input_data = input_data.to_dict(for_tracing=True) if hasattr(input_data, "to_dict") else input_data
                callback.on_node_start(self._callback_dict(callback=callback, **dict_kwargs), input_data, **kwargs)
            except Exception as e:
                logger.error(f"Error running callback {callback.__class__.__name__}: {e}")

    def run_on_node_end(
        self,
        callbacks: list[BaseCallbackHandler],
        output_data: dict[str, Any],
        **kwargs,
    ) -> None:
        """
        Run callbacks on node end.

        Args:
            callbacks (list[BaseCallbackHandler]): List of callback handlers.
            output_data (dict[str, Any]): Output data from the node.
            **kwargs: Additional keyword arguments.
        """
        for callback in callbacks + self.callbacks:
            try:
                dict_kwargs = {}
                if isinstance(callback, TracingCallbackHandler):
                    dict_kwargs["for_tracing"] = True
                    output_data = (
                        output_data.to_dict(for_tracing=True) if hasattr(output_data, "to_dict") else output_data
                    )
                callback.on_node_end(self._callback_dict(callback=callback, **dict_kwargs), output_data, **kwargs)
            except Exception as e:
                logger.error(f"Error running callback {callback.__class__.__name__}: {e}")

    def run_on_node_error(
        self,
        callbacks: list[BaseCallbackHandler],
        error: BaseException,
        **kwargs,
    ) -> None:
        """
        Run callbacks on node error.

        Args:
            callbacks (list[BaseCallbackHandler]): List of callback handlers.
            error (BaseException): The error that occurred.
            **kwargs: Additional keyword arguments.
        """
        for callback in callbacks + self.callbacks:
            try:
                dict_kwargs = {}
                if isinstance(callback, TracingCallbackHandler):
                    dict_kwargs["for_tracing"] = True
                callback.on_node_error(self._callback_dict(callback=callback, **dict_kwargs), error, **kwargs)
            except Exception as e:
                logger.error(f"Error running callback {callback.__class__.__name__}: {e}")

    def run_on_node_skip(
        self,
        callbacks: list[BaseCallbackHandler],
        skip_data: dict[str, Any],
        input_data: dict[str, Any],
        human_feedback: str | None = None,
        **kwargs,
    ) -> None:
        """
        Run callbacks on node skip.

        Args:
            callbacks (list[BaseCallbackHandler]): List of callback handlers.
            skip_data (dict[str, Any]): Data related to the skip.
            input_data (dict[str, Any]): Input data for the node.
            **kwargs: Additional keyword arguments.
        """
        for callback in callbacks + self.callbacks:
            try:
                dict_kwargs = {}
                if isinstance(callback, TracingCallbackHandler):
                    dict_kwargs["for_tracing"] = True
                    input_data = input_data.to_dict(for_tracing=True) if hasattr(input_data, "to_dict") else input_data
                callback.on_node_skip(
                    self._callback_dict(callback=callback, **dict_kwargs),
                    skip_data,
                    input_data,
                    human_feedback=human_feedback,
                    **kwargs,
                )
            except Exception as e:
                logger.error(f"Error running callback {callback.__class__.__name__}: {e}")

    def run_on_node_canceled(
        self,
        callbacks: list[BaseCallbackHandler],
        **kwargs,
    ) -> None:
        """
        Run callbacks on node cancellation.

        Args:
            callbacks (list[BaseCallbackHandler]): List of callback handlers.
            **kwargs: Additional keyword arguments.
        """
        for callback in callbacks + self.callbacks:
            try:
                dict_kwargs = {}
                if isinstance(callback, TracingCallbackHandler):
                    dict_kwargs["for_tracing"] = True
                callback.on_node_canceled(self._callback_dict(callback=callback, **dict_kwargs), **kwargs)
            except Exception as e:
                logger.error(f"Error running callback {callback.__class__.__name__}: {e}")

    def _minimal_callback_dict(self) -> dict[str, Any]:
        """Lightweight node metadata for tracing callbacks that do not read the full serialized config."""
        return {"id": self.id, "group": self.group.value, "type": self.type, "name": self.name}

    def _tracing_callback_dict(self, callback: TracingCallbackHandler, hook_name: str) -> dict[str, Any]:
        """Node data for a tracing handler's execute hook. The base hooks do not read it, so only a handler
        that overrides the hook pays for serialization, and it gets it without secrets."""
        if getattr(type(callback), hook_name) is getattr(TracingCallbackHandler, hook_name):
            return self._minimal_callback_dict()
        return self._callback_dict(callback=callback, for_tracing=True)

    def run_on_node_execute_start(
        self,
        callbacks: list[BaseCallbackHandler],
        input_data: dict[str, Any] | BaseModel,
        **kwargs,
    ) -> None:
        """
        Run callbacks on node execute start.

        Args:
            callbacks (list[BaseCallbackHandler]): List of callback handlers.
            input_data (dict[str, Any]): Input data for the node.
            **kwargs: Additional keyword arguments.
        """
        if isinstance(input_data, BaseModel):
            input_data = dict(input_data)

        for callback in callbacks + self.callbacks:
            try:
                if isinstance(callback, TracingCallbackHandler):
                    traced_input = (
                        input_data.to_dict(for_tracing=True) if hasattr(input_data, "to_dict") else input_data
                    )
                    callback.on_node_execute_start(
                        self._tracing_callback_dict(callback, "on_node_execute_start"), traced_input, **kwargs
                    )
                else:
                    callback.on_node_execute_start(self._callback_dict(callback=callback), input_data, **kwargs)
            except Exception as e:
                logger.error(f"Error running callback {callback.__class__.__name__}: {e}")

    def run_on_node_execute_end(
        self,
        callbacks: list[BaseCallbackHandler],
        output_data: dict[str, Any],
        **kwargs,
    ) -> None:
        """
        Run callbacks on node execute end.

        Args:
            callbacks (list[BaseCallbackHandler]): List of callback handlers.
            output_data (dict[str, Any]): Output data from the node.
            **kwargs: Additional keyword arguments.
        """
        for callback in callbacks + self.callbacks:
            try:
                if isinstance(callback, TracingCallbackHandler):
                    traced_output = (
                        output_data.to_dict(for_tracing=True) if hasattr(output_data, "to_dict") else output_data
                    )
                    callback.on_node_execute_end(
                        self._tracing_callback_dict(callback, "on_node_execute_end"), traced_output, **kwargs
                    )
                else:
                    callback.on_node_execute_end(self._callback_dict(callback=callback), output_data, **kwargs)
            except Exception as e:
                logger.error(f"Error running callback {callback.__class__.__name__}: {e}")

    def run_on_node_execute_error(
        self,
        callbacks: list[BaseCallbackHandler],
        error: BaseException,
        **kwargs,
    ) -> None:
        """
        Run callbacks on node execute error.

        Args:
            callbacks (list[BaseCallbackHandler]): List of callback handlers.
            error (BaseException): The error that occurred.
            **kwargs: Additional keyword arguments.
        """
        for callback in callbacks + self.callbacks:
            try:
                if isinstance(callback, TracingCallbackHandler):
                    callback.on_node_execute_error(
                        self._tracing_callback_dict(callback, "on_node_execute_error"), error, **kwargs
                    )
                else:
                    callback.on_node_execute_error(self._callback_dict(callback=callback), error, **kwargs)
            except Exception as e:
                logger.error(f"Error running callback {callback.__class__.__name__}: {e}")

    def run_on_node_execute_run(
        self,
        callbacks: list[BaseCallbackHandler],
        **kwargs,
    ) -> None:
        """
        Run callbacks on node execute run.

        Args:
            callbacks (list[BaseCallbackHandler]): List of callback handlers.
            **kwargs: Additional keyword arguments.
        """
        for callback in callbacks + self.callbacks:
            try:
                if isinstance(callback, TracingCallbackHandler):
                    callback.on_node_execute_run(self._tracing_callback_dict(callback, "on_node_execute_run"), **kwargs)
                else:
                    callback.on_node_execute_run(self._callback_dict(callback=callback), **kwargs)
            except Exception as e:
                logger.error(f"Error running callback {callback.__class__.__name__}: {e}")

    def run_on_node_execute_stream(
        self,
        callbacks: list[BaseCallbackHandler],
        chunk: dict[str, Any] | None = None,
        **kwargs,
    ) -> None:
        """
        Run callbacks on node execute stream.

        Callbacks that keep the no-op `on_node_execute_stream` of `BaseCallbackHandler` (tracing, for one) are
        skipped, so the node is not serialized for them. Inside `stream_serialization_scope` the node is serialized
        once for the whole scope rather than once per event, and only callbacks not marked with
        `reads_stream_serialization_only` receive a copy of it.

        Args:
            callbacks (list[BaseCallbackHandler]): List of callback handlers.
            chunk (dict[str, Any]): Chunk of streaming data.
            **kwargs: Additional keyword arguments.
        """
        serializations = _stream_serializations.get()
        for callback in callbacks + self.callbacks:
            on_stream = getattr(type(callback), "on_node_execute_stream", None)
            if on_stream is BaseCallbackHandler.on_node_execute_stream:
                continue
            try:
                for_tracing = isinstance(callback, TracingCallbackHandler)
                if for_tracing:
                    chunk = chunk.to_dict(for_tracing=True) if hasattr(chunk, "to_dict") else chunk
                read_only = getattr(on_stream, READS_STREAM_SERIALIZATION_ONLY, False)
                serialized = self._stream_serialization(serializations, for_tracing, read_only)
                callback.on_node_execute_stream(serialized, chunk, **kwargs)
            except Exception as e:
                logger.error(f"Error running callback {callback.__class__.__name__}: {e}")

    def _stream_serialization(self, serializations: dict | None, for_tracing: bool, read_only: bool) -> dict:
        """The node's `to_dict()` for a stream event, reused from `serializations` when a scope provides it."""
        dict_kwargs = {"for_tracing": True} if for_tracing else {}
        if serializations is None:
            return self._callback_dict(**dict_kwargs)
        key = (id(self), for_tracing)
        if (entry := serializations.get(key)) is None:
            # The entry holds the node too, so its id cannot be reused by another node while the scope lives.
            entry = serializations[key] = (self, self._callback_dict(**dict_kwargs))
        if read_only:
            return entry[1]
        # A copy per event, as fresh as a new `to_dict()`: a callback editing its dict at any depth cannot change what
        # the next callback or event receives.
        return _copy_serialized(entry[1])

    @abstractmethod
    def execute(self, input_data: dict[str, Any] | BaseModel, config: RunnableConfig = None, **kwargs) -> Any:
        """
        Execute the node with the given input.
        Args:
            input_data (dict[str, Any]): Input data for the node.
            config (RunnableConfig, optional): Configuration for the runnable.
            **kwargs: Additional keyword arguments.

        Returns:
            Any: Result of the execution.
        """
        pass

    async def execute_async(
        self, input_data: dict[str, Any] | BaseModel, config: RunnableConfig = None, **kwargs
    ) -> Any:
        """
        Async execution of the node. Override in subclasses for native async support.
        Raises NotImplementedError to fail loudly if invoked on a node that does not
        provide a native async implementation (run_async routes to the sync execute()
        via a thread executor when has_native_async is False).
        """
        raise NotImplementedError(
            f"Node {type(self).__name__} does not provide a native async execute_async() implementation."
        )

    def depends_on(
        self,
        nodes: Union["Node", list["Node"]],
        condition: ChoiceCondition | None = None,
        trigger: DependencyTrigger = DependencyTrigger.SUCCESS,
    ) -> "Node":
        """
        Add dependencies for this node. Accepts either a single node or a list of nodes.

        Args:
            nodes (Node or list[Node]): A single node or list of nodes this node depends on.
            condition (ChoiceCondition, optional): The condition for the dependency.
            trigger (DependencyTrigger, optional): `failure` runs this node only when the upstream node failed.

        Raises:
            TypeError: If the input is neither a Node nor a list of Node instances.
            ValueError: If an empty list is provided.

        Returns:
            self: Enables method chaining.
        """

        if nodes is None:
            raise ValueError("Nodes cannot be None.")

        if isinstance(nodes, Node):
            nodes = [nodes]

        if not isinstance(nodes, list) or not all(isinstance(node, Node) for node in nodes):
            raise TypeError(f"Expected a Node or a list of Node instances, but got {type(nodes).__name__}.")

        if not nodes:
            raise ValueError("Cannot add an empty list of dependencies.")

        for node in nodes:
            self.depends.append(NodeDependency(node=node, condition=condition, trigger=trigger))

        return self

    def enable_streaming(self, event: str = STREAMING_EVENT):
        """
        Enable streaming for the node and optionally set the event name.

        Args:
            event (str): The event name for streaming. Defaults to 'streaming'.

        Returns:
            self: Enables method chaining.
        """
        self.streaming.enabled = True
        self.streaming.event = event
        return self

    @property
    def outputs(self):
        """
        Provide the output references for the node.
        """
        return self._output_references

    def inputs(self, **kwargs):
        """
        Add input mappings for the node.

        Returns:
            self: Enables method chaining.

        Examples:
            from dynamiq.nodes.llms import OpenAI

            openai_1_node = OpenAI(...)
            openai_2_node = OpenAI(...)
            openai_3_node = OpenAI(...)

            def merge_and_short_content(inputs: dict, outputs: dict[str, dict]):
                return (
                    f"- {outputs[openai_1_node.id]['content'][:200]} \n - {outputs[openai_2_node.id]['content'][:200]}"
                )

            openai_4_node = (
                OpenAI(
                    ...
                    prompt=prompts.Prompt(
                        messages=[
                            prompts.Message(
                                role="user",
                                content=(
                                    "Please simplify that information for {{purpose}}:\n"
                                    "{{extra_instructions}}\n"
                                    "{{content}}\n"
                                    "{{extra_content}}"
                                ),
                            )
                        ],
                    ),
                )
                .inputs(
                    purpose="10 years old kids",
                    extra_instructions="Please return information in readable format.",
                    content=merge_and_short_content,
                    extra_content=openai_3_node.outputs.content,
                )
                .depends_on([openai_1_node, openai_2_node, openai_3_node])
            )
        """
        for key, value in kwargs.items():
            if callable(value):
                self._validate_input_mapping_value_func(value)

            self.input_mapping[key] = value
        return self

    def deep_merge(self, source: dict, destination: dict) -> dict:
        """
        Recursively merge dictionaries with proper override behavior.

        Args:
            source: Source dictionary with higher priority values
            destination: Destination dictionary with lower priority values

        Returns:
            dict: Merged dictionary where source values override destination values,
                  and lists are concatenated when both source and destination have lists
        """
        result = destination.copy()
        for key, value in source.items():
            if key in result:
                if isinstance(value, dict) and isinstance(result[key], dict):
                    result[key] = self.deep_merge(value, result[key])
                elif isinstance(value, list) and isinstance(result[key], list):
                    result[key] = result[key] + value
                else:
                    result[key] = value
            else:
                result[key] = value
        return result

    def dry_run_cleanup(self, dry_run_config: DryRunConfig | None = None) -> None:
        """Clean up resources created during dry run.
        This method provides a default implementation that nodes can override
        to perform specific cleanup operations. By default, it does nothing
        but provides the interface for node-level cleanup.

        Args:
            dry_run_config: Configuration for dry run behavior.
        """
        pass


class ConnectionNode(Node, ABC):
    """
    Abstract base class for nodes that require a connection.

    Attributes:
        connection (BaseConnection | None): The connection to use.
        client (Any | None): The client instance.
        CLIENT_INIT_TYPE (ClassVar[ConnectionClientInitType]): Which of the connection's clients the node gets from
            the connection manager.
    """

    connection: BaseConnection | None = None
    client: Any | None = None
    _connection_manager: ConnectionManager | None = PrivateAttr(default=None)

    CLIENT_INIT_TYPE: ClassVar[ConnectionClientInitType] = ConnectionClientInitType.DEFAULT

    @model_validator(mode="after")
    def validate_connection_client(self):
        """Validate that either connection or client is specified."""
        if not self.client and not self.connection:
            raise ValueError("'connection' or 'client' should be specified")
        return self

    def init_components(self, connection_manager: ConnectionManager | None = None):
        """
        Initialize components for the node.

        Args:
            connection_manager (ConnectionManager, optional): The connection manager. Defaults to ConnectionManager.
        """
        connection_manager = connection_manager or ConnectionManager()
        self._connection_manager = connection_manager
        super().init_components(connection_manager)
        if self.client is None:
            self.client = connection_manager.get_connection_client(
                connection=self.connection, init_type=self.CLIENT_INIT_TYPE
            )

    def is_client_closed(self) -> bool:
        """
        Check if the client connection is closed.

        Returns:
            bool: True if client is closed, False otherwise
        """
        if self.client is None:
            return False

        if hasattr(self.client, "closed"):
            return self.client.closed

        if hasattr(self.client, "is_closed") and callable(self.client.is_closed):
            return self.client.is_closed()

        if hasattr(self.client, "_closed"):
            return self.client._closed

        return False

    async def get_async_client(self) -> Any:
        """Resolve the per-loop async client for this node's connection.

        Delegates to ``ConnectionManager.get_async_connection_client``, which caches
        the client per ``(connection, running_loop)``. The node does not cache the
        client itself so a node reused across event loops always gets the right client.
        """
        if self._connection_manager is None:
            self._connection_manager = ConnectionManager()
        if self.connection is None:
            raise ValueError(
                f"Node {type(self).__name__} requires a connection to build an async client."
            )
        return await self._connection_manager.get_async_connection_client(self.connection)

    def ensure_client(self) -> None:
        """
        Ensure the client is alive and reconnect if needed.
        Automatically detects closed connections and reinitializes them.
        """
        if self.is_client_closed():
            if self.connection is None:
                logger.debug(
                    self._node_run_log("Client connection is closed but no connection available for reinitialization.")
                )
                return

            logger.warning(self._node_run_log("Client connection is closed. Reinitializing."))
            connection_manager = self._connection_manager or ConnectionManager()

            try:
                self.client = connection_manager.get_connection_client(
                    connection=self.connection, init_type=self.CLIENT_INIT_TYPE
                )
                logger.info(self._node_run_log("Client reinitialized successfully."))
            except Exception as e:
                logger.error(self._node_run_log(f"Failed to reinitialize client: {e}"))
                raise ConnectionManagerException(f"Failed to reinitialize client for node {self.name}: {e}") from e


class VectorStoreNode(ConnectionNode, BaseVectorStoreParams, ABC):
    vector_store: Any | None = None

    @model_validator(mode="after")
    def validate_connection_client(self):
        if not self.vector_store and not self.connection:
            raise ValueError("'connection' or 'vector_store' should be specified")
        return self

    @property
    @abstractmethod
    def vector_store_cls(self):
        raise NotImplementedError

    @property
    def vector_store_params(self):
        return self.model_dump(include=set(BaseVectorStoreParams.model_fields)) | {
            "connection": self.connection,
            "client": self.client,
        }

    def connect_to_vector_store(self):
        vector_store_params = self.vector_store_params
        vector_store = self.vector_store_cls(**vector_store_params)

        logger.debug(
            self._node_run_log(f"connected to {self.vector_store_cls.__name__} vector store with {vector_store_params}")
        )

        return vector_store

    def init_components(self, connection_manager: ConnectionManager | None = None):
        """
        Initialize components for the node.

        Args:
            connection_manager (ConnectionManager, optional): The connection manager. Defaults to ConnectionManager.
        """
        connection_manager = connection_manager or ConnectionManager()
        self._connection_manager = connection_manager

        if self.vector_store:
            self.client = self.vector_store.client

        super().init_components(connection_manager)

        if self.vector_store is None:
            self.vector_store = self.connect_to_vector_store()

    def is_client_closed(self) -> bool:
        """
        Check if the client or vector store connection is closed.

        Returns:
            bool: True if client/vector_store is closed, False otherwise
        """
        if self.vector_store and hasattr(self.vector_store, "client"):
            vector_store_client = self.vector_store.client
            if vector_store_client is None:
                return False
            if hasattr(vector_store_client, "closed"):
                return vector_store_client.closed

        return super().is_client_closed()

    def ensure_client(self) -> None:
        """
        Ensure the client and vector store are alive and reconnect if needed.
        Automatically detects closed connections and reinitializes them.
        """
        if self.is_client_closed():
            if self.connection is None:
                logger.debug(
                    self._node_run_log(
                        "Vector store client connection is closed but no connection available for reinitialization."
                    )
                )
                return

            logger.warning(self._node_run_log("Vector store client connection is closed. Reinitializing."))
            connection_manager = self._connection_manager or ConnectionManager()

            try:
                self.client = connection_manager.get_connection_client(connection=self.connection)
                self.vector_store = self.connect_to_vector_store()
                logger.info(self._node_run_log("Vector store reinitialized successfully."))
            except Exception as e:
                logger.error(self._node_run_log(f"Failed to reinitialize vector store: {e}"))
                raise ConnectionManagerException(
                    f"Failed to reinitialize vector store for node {self.name}: {e}"
                ) from e
