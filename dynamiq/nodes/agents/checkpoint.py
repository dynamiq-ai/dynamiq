"""Agent-specific checkpoint state and the iterative checkpoint mixin.

Separated from ``base.py`` so the Agent's checkpoint/resume machinery — the
loop-level (iteration) state, LLM/tool sub-state, and the pending tool call
captured for HITL-timeout replay — lives in one focused module.
"""

from typing import Any

from pydantic import BaseModel, Field

from dynamiq.checkpoints.checkpoint import (
    BaseCheckpointState,
    CheckpointNodeMixin,
    IterationState,
    IterativeCheckpointMixin,
)
from dynamiq.prompts import Prompt
from dynamiq.sandboxes.base import TOOL_OUTPUT_FOLDER
from dynamiq.storages.file.in_memory import InMemoryFileStore
from dynamiq.utils.logger import logger

# Number of leading prompt messages that summarization keeps: the system message.
DEFAULT_HISTORY_OFFSET = 1

MAX_CHECKPOINT_FILE_STORE_BYTES = 10 * 1024 * 1024

USER_UPLOAD_SOURCE = "user_upload"


class FinishedToolCall(BaseModel):
    """What the agent got from a call that finished before another call of the same batch paused the run.

    The files a call returned are left out: they are in the agent's sandbox or file store by then.
    """

    result: Any = None
    success: bool = True
    blocked: bool = False
    blocked_by: str | None = None


class AgentIterationData(BaseModel):
    """Typed iteration data for Agent loop-level checkpoints."""

    prompt_messages: list[dict] | None = None
    agent_state: dict | None = None
    history_offset: int = DEFAULT_HISTORY_OFFSET
    # Tool call selected by the LLM but not yet completed (e.g. interrupted by an
    # input-streaming/HITL timeout). Persisted so it can be replayed exactly on
    # resume instead of asking the LLM to regenerate the same action.
    pending_action: str | None = None
    pending_action_input: Any = None
    pending_thought: str | None = None
    pending_tool_run_id: str | None = None
    pending_tool_run_ids: list[str] = Field(default_factory=list)
    # The calls of a pending batch that are done, by tool run ID. A tool may do something that must not
    # happen twice, so a resumed run takes their results from here and runs only the others.
    finished_tool_calls: dict[str, FinishedToolCall] = Field(default_factory=dict)
    hook_state: dict | None = None
    artifacts: dict[str, dict] = Field(default_factory=dict)


class AgentCheckpointState(BaseCheckpointState):
    """Checkpoint state for Agent nodes.

    Loop-level resume data is stored in the inherited ``iteration`` field
    (from BaseCheckpointState) via the IterativeCheckpointMixin protocol.
    """

    history_offset: int = Field(default=DEFAULT_HISTORY_OFFSET, description="Offset for agent conversation history")
    llm_state: dict = Field(default_factory=dict, description="LLM component checkpoint state")
    tool_states: dict[str, dict] = Field(
        default_factory=dict, description="Tool component checkpoint states keyed by tool ID"
    )
    sandbox_state: dict | None = Field(
        default=None,
        description="Reconnect info (type, sandbox_id, base_path) for the agent's own sandbox, if one was started",
    )
    file_store_state: dict | None = Field(
        default=None,
        description="Files in the agent's in-memory file store that a resumed run would otherwise lose",
    )


class AgentIterativeCheckpointMixin(IterativeCheckpointMixin):
    """Checkpoint/resume behaviour for the Agent's ReAct loop.

    Extends ``IterativeCheckpointMixin`` (per-iteration resume) with the
    Agent-specific pieces: LLM and tool sub-state, serialized prompt messages,
    the pending tool call replayed after an input-streaming timeout, and the
    files of an in-memory file store.

    Designed to be mixed into ``Agent``; the methods read host attributes
    (``llm``, ``tools``, ``state``, ``sandbox``, ``file_store``, ``_prompt``, ``_history_offset``,
    ``_run_artifacts``) and call ``_setup_in_memory_file_store_and_tools``, provided by the concrete class.
    """

    # Loop-level progress and the in-flight tool call captured before tool
    # execution, so an interruption (e.g. HITL input timeout) can persist them.
    _completed_loops: int = 0
    _pending_action: str | None = None
    _pending_action_input: Any = None
    _pending_thought: str | None = None
    _pending_tool_run_id: str | None = None
    _pending_tool_run_ids: list[str] = []  # only ever reassigned, never mutated in place
    _finished_tool_calls: dict[str, FinishedToolCall] = {}  # a batch replaces it, and its calls add to the new one

    def to_checkpoint_state(self) -> AgentCheckpointState:
        """Extract agent state for checkpointing, including LLM, tool, and loop-level states."""
        llm_checkpoint = self.llm.to_checkpoint_state()

        tool_states = {}
        for tool in self.tools:
            if isinstance(tool, CheckpointNodeMixin):
                tool_checkpoint = tool.to_checkpoint_state()
                tool_state = tool_checkpoint.model_dump() if hasattr(tool_checkpoint, "model_dump") else tool_checkpoint
                if tool_state:
                    tool_states[tool.id] = tool_state

        base_fields = super().to_checkpoint_state().model_dump(exclude_none=True)
        state = AgentCheckpointState(
            history_offset=self._history_offset,
            llm_state=llm_checkpoint.model_dump() if hasattr(llm_checkpoint, "model_dump") else llm_checkpoint,
            tool_states=tool_states,
            sandbox_state=self._sandbox_checkpoint_state(),
            file_store_state=self._file_store_checkpoint_state(),
            **base_fields,
        )
        self._save_iteration_to_checkpoint(state)
        return state

    def _own_sandbox(self):
        """The agent's own configured sandbox backend, or None.

        Deliberately not the ``sandbox_backend`` property: a borrowed
        shared-sandbox view belongs to the owning agent, which checkpoints it.
        """
        sandbox_config = getattr(self, "sandbox", None)
        if sandbox_config is not None and sandbox_config.enabled:
            return sandbox_config.backend
        return None

    def _sandbox_checkpoint_state(self) -> dict | None:
        """Reconnect info for the agent's own sandbox, or None if never started.

        Only the id is needed to reconnect; type and base_path are stored so
        restore can refuse to point a differently-configured backend at it.
        """
        sandbox = self._own_sandbox()
        sandbox_id = getattr(sandbox, "current_sandbox_id", None)
        if not sandbox_id:
            return None
        return {"type": sandbox.type, "sandbox_id": sandbox_id, "base_path": sandbox.base_path}

    def _restore_sandbox_state(self, sandbox_state: dict) -> None:
        """Point the agent's own sandbox at a checkpointed sandbox id.

        The reconnect itself stays lazy — the first sandbox use calls
        ``_ensure_sandbox``, which reconnects by id or raises
        ``SandboxConnectionError`` if the sandbox has expired. Skipped when the
        agent has no own sandbox, the backend type changed, or an explicit
        different sandbox_id is already configured (explicit config wins).
        """
        saved_id = sandbox_state.get("sandbox_id")
        sandbox = self._own_sandbox()
        if not saved_id or sandbox is None or not hasattr(sandbox, "sandbox_id"):
            return

        saved_type = sandbox_state.get("type")
        if saved_type and saved_type != sandbox.type:
            logger.warning(
                f"Agent checkpoint restore: sandbox type changed ({saved_type} -> {sandbox.type}); "
                f"not reconnecting to sandbox {saved_id}."
            )
            return

        if sandbox.sandbox_id and sandbox.sandbox_id != saved_id:
            logger.info(
                f"Agent checkpoint restore: keeping explicitly configured sandbox_id {sandbox.sandbox_id} "
                f"over checkpointed {saved_id}."
            )
            return

        sandbox.sandbox_id = saved_id
        logger.info(f"Agent checkpoint restore: sandbox will reconnect to {saved_id} on first use.")

    def _own_in_memory_file_store(self) -> InMemoryFileStore | None:
        """The agent's enabled in-memory file store, or None."""
        file_store = getattr(self, "file_store", None)
        if file_store is not None and file_store.enabled and isinstance(file_store.backend, InMemoryFileStore):
            return file_store.backend
        return None

    def _file_store_checkpoint_state(self) -> dict | None:
        """Files in the agent's in-memory file store that a resumed run would lose, or None.

        A sandbox's files survive a resume because the agent reconnects to the sandbox, but an
        in-memory store ends with the process, so its files go into the checkpoint, up to
        ``MAX_CHECKPOINT_FILE_STORE_BYTES``: the ones the agent wrote, the ones its tools returned
        and any others, and only then the outputs it kept whole, which the model reads in part and
        can do without. Files it got from its input are left out, since a resumed run stores them
        again from its input and carrying them would store each one twice.
        """
        store = self._own_in_memory_file_store()
        if store is None or store.is_empty():
            return None
        kept = sorted(
            (
                info.path
                for info in store.list_files(recursive=True)
                if (info.metadata or {}).get("source") != USER_UPLOAD_SOURCE
            ),
            key=lambda path: path.startswith(f"{TOOL_OUTPUT_FOLDER}/"),
        )
        if not kept:
            return None
        state = store.to_checkpoint_state(max_bytes=MAX_CHECKPOINT_FILE_STORE_BYTES, file_paths=kept)
        return state if state["files"] else None

    def _restore_file_store_state(self, file_store_state: dict) -> None:
        """Put checkpointed files back into the agent's in-memory file store.

        An agent that creates its store only when input files arrive gets that store and its file
        tools now, as it had them when the checkpoint was taken. Skipped with a warning when the
        agent has a sandbox or another kind of file store instead.
        """
        store = self._own_in_memory_file_store()
        file_store = getattr(self, "file_store", None)
        if store is None and not (file_store and file_store.enabled) and not getattr(self, "sandbox_backend", None):
            self._setup_in_memory_file_store_and_tools()
            store = self._own_in_memory_file_store()
        if store is None:
            logger.warning(
                f"Agent checkpoint restore: no in-memory file store to restore "
                f"{len(file_store_state.get('files') or {})} file(s) into."
            )
            return
        # A store an earlier run on this instance created for its uploads holds that run's files, not the
        # paused run's, so it is emptied rather than merged into.
        self._empty_auto_created_file_store()
        store.from_checkpoint_state(file_store_state)
        self._file_store_restored = True
        # The outputs the paused run kept whole are the resumed run's, so the next run drops them with its own.
        self._kept_tool_outputs().adopt(
            path for path in file_store_state.get("files") or {} if path.startswith(f"{TOOL_OUTPUT_FOLDER}/")
        )

    def set_pending_tool_call(
        self, action: str | None, action_input: Any, thought: str | None, tool_run_id: str | None = None
    ) -> None:
        """Record the tool call about to run so it can be checkpointed on interruption.

        Replaying a checkpointed call, which has the same ``tool_run_id``, keeps what its batch has finished.
        """
        if tool_run_id is None or tool_run_id != self._pending_tool_run_id:
            self._finished_tool_calls = {}
        self._pending_action = action
        self._pending_action_input = action_input
        self._pending_thought = thought
        self._pending_tool_run_id = tool_run_id

    def clear_pending_tool_call(self) -> None:
        """Drop the recorded tool call once execution has completed."""
        self._pending_action = None
        self._pending_action_input = None
        self._pending_thought = None
        self._pending_tool_run_id = None
        self._pending_tool_run_ids = []
        self._finished_tool_calls = {}

    def get_iteration_state(self) -> IterationState:
        """Serialize ReAct loop progress for checkpoint persistence."""
        data = AgentIterationData(
            prompt_messages=self._serialize_prompt_messages(),
            agent_state=(
                self.state.model_dump() if hasattr(self, "state") and hasattr(self.state, "model_dump") else None
            ),
            history_offset=self._history_offset,
            pending_action=self._pending_action,
            pending_action_input=self._pending_action_input,
            pending_thought=self._pending_thought,
            pending_tool_run_id=self._pending_tool_run_id,
            pending_tool_run_ids=list(self._pending_tool_run_ids),
            finished_tool_calls=dict(self._finished_tool_calls),
            hook_state=self._snapshot_hook_state(),
            artifacts=dict(self._run_artifacts),
        )
        return IterationState(completed_iterations=self._completed_loops, iteration_data=data.model_dump())

    def restore_iteration_state(self, state: IterationState) -> None:
        """Restore prompt messages and AgentState from a checkpoint IterationState."""
        data = AgentIterationData(**state.iteration_data)
        if data.prompt_messages:
            self._prompt.messages = Prompt.deserialize_messages(data.prompt_messages)
        if data.agent_state:
            from dynamiq.nodes.agents.agent import AgentState

            self.state = AgentState(**data.agent_state)
        self._history_offset = data.history_offset
        self._pending_action = data.pending_action
        self._pending_action_input = data.pending_action_input
        self._pending_thought = data.pending_thought
        self._pending_tool_run_id = data.pending_tool_run_id
        self._pending_tool_run_ids = list(data.pending_tool_run_ids)
        self._finished_tool_calls = dict(data.finished_tool_calls)
        self._restored_hook_state = data.hook_state
        self._run_artifacts = dict(data.artifacts)
        # Mirror the completed-loop count back onto the instance so a snapshot
        # taken before any new loop finishes (e.g. an input timeout during the
        # replayed tool call) doesn't overwrite the saved progress with 0.
        self._completed_loops = state.completed_iterations

    def _serialize_prompt_messages(self) -> list[dict] | None:
        """Serialize current prompt messages for checkpoint persistence."""
        if not hasattr(self, "_prompt") or not self._prompt or not self._prompt.messages:
            return None
        return self._prompt.serialize_messages() or None

    def from_checkpoint_state(self, state: AgentCheckpointState | dict[str, Any]) -> None:
        """Restore agent state from checkpoint, including LLM, tool, and loop-level states."""
        super().from_checkpoint_state(state)
        state_dict = state if isinstance(state, dict) else state.model_dump()

        self._history_offset = state_dict.get("history_offset", DEFAULT_HISTORY_OFFSET)

        if (llm_state := state_dict.get("llm_state")) is not None:
            self.llm.from_checkpoint_state(llm_state)
        if (tool_states := state_dict.get("tool_states")) is not None:
            self._restore_tool_states(tool_states)
        if (sandbox_state := state_dict.get("sandbox_state")) is not None:
            self._restore_sandbox_state(sandbox_state)
        if (file_store_state := state_dict.get("file_store_state")) is not None:
            self._restore_file_store_state(file_store_state)

        self._restore_iteration_from_checkpoint(state_dict)

    def _restore_tool_states(self, tool_states: dict[str, dict]) -> None:
        """Restore checkpoint states for agent's tools."""
        tools_by_id = {tool.id: tool for tool in self.tools}
        for tool_id, tool_state in tool_states.items():
            tool = tools_by_id.get(tool_id)
            if tool and isinstance(tool, CheckpointNodeMixin):
                tool.from_checkpoint_state(tool_state)
