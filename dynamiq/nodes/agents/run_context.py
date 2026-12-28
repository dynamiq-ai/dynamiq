"""Per-run mutable execution state for agents.

Keeping every per-run field, cache, budget accumulator, and loop-guard buffer on a
single ``AgentRunContext`` instance guarantees clean cloning across parallel Map items
and sub-agents and makes run resets explicit and auditable.
"""

import hashlib
import json
from collections import Counter
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class AgentRunContext(BaseModel):
    """Mutable per-run state scoped to a single ``Agent.execute()`` invocation."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # Loop & streaming state
    requested_output_files: list[str] = Field(default_factory=list)
    streaming_tool_run_id: str | None = None
    streaming_tool_run_ids: list[str] = Field(default_factory=list)
    last_llm_output: str = ""
    pending_fc_tool_call_ids: list[str] = Field(default_factory=list)
    todos_dirty: bool = False
    fixed_context_over_limit_warned: bool = False

    # Safety & budget state
    recent_tool_fingerprints: list[tuple[str, str, bool, str]] = Field(default_factory=list)
    doom_loop_triggered: bool = False
    total_tokens: int = 0
    total_cost_usd: float = 0.0

    # Run metadata & overrides
    run_artifacts: dict[str, dict[str, Any]] = Field(default_factory=dict)
    blocked_tool_run_ids: set[str] = Field(default_factory=set)
    pinned_input: Any = None
    current_call_context: dict[str, Any] | None = None
    tool_input_overrides: dict[str, dict[str, Any]] = Field(default_factory=dict)
    restored_hook_state: dict[str, Any] | None = None

    # Per-run memoization caches
    offered_names_cache: tuple | None = None
    tool_by_names_cache: tuple | None = None
    effective_schemas_cache: tuple | None = None
    cached_tool_tokens: tuple | None = None
    cached_rf_tokens: tuple | None = None
    cached_system_tokens: tuple | None = None

    # Per-run tool file tracking
    tool_file_suffixes: dict[tuple[int, str], int] = Field(default_factory=dict)
    tool_files_in_flight: dict[int, Counter[str]] = Field(default_factory=dict)
    parallel_saved_names: dict[int, set[str]] | None = None

    def clear_caches(self) -> None:
        """Drop all memoized tool-name, schema, and token-count caches."""
        self.offered_names_cache = None
        self.tool_by_names_cache = None
        self.effective_schemas_cache = None
        self.cached_tool_tokens = None
        self.cached_rf_tokens = None
        self.cached_system_tokens = None

    def reset(self, *, is_resumed: bool = False) -> "AgentRunContext":
        """Return a fresh context for the next run.

        When ``is_resumed`` is True, state populated by ``restore_iteration_state()``
        (artifacts, restored hook state, pending FC tool-call ids) is preserved.
        """
        if not is_resumed:
            return AgentRunContext()
        return AgentRunContext(
            run_artifacts=dict(self.run_artifacts),
            restored_hook_state=self.restored_hook_state,
            pending_fc_tool_call_ids=list(self.pending_fc_tool_call_ids),
        )

    def record_llm_usage(
        self, llm_result: Any, captured_usage: list[dict[str, Any]] | None = None
    ) -> None:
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
            self.total_tokens += int(tok or 0)
            cost = (
                entry.get("total_tokens_cost_usd")
                if entry.get("total_tokens_cost_usd") is not None
                else entry.get("total_cost", entry.get("response_cost", entry.get("cost")))
            )
            if cost is not None:
                self.total_cost_usd += float(cost)

    def check_budgets(
        self,
        agent_name: str,
        agent_id: str,
        max_total_tokens: int | None,
        max_cost_usd: float | None,
    ) -> str | None:
        """Return a reason string when a configured token or USD cost budget is exhausted."""
        if max_total_tokens is not None and self.total_tokens >= max_total_tokens:
            return (
                f"Agent {agent_name} (ID: {agent_id}) exceeded max_total_tokens budget "
                f"({self.total_tokens} >= {max_total_tokens})."
            )
        if max_cost_usd is not None and self.total_cost_usd >= max_cost_usd:
            return (
                f"Agent {agent_name} (ID: {agent_id}) exceeded max_cost_usd budget "
                f"(${self.total_cost_usd:.6f} >= ${max_cost_usd:.6f})."
            )
        return None

    def record_tool_fingerprint(
        self, sanitized_name: str, args: Any, success: bool, result_text: Any
    ) -> str | None:
        """Detect repeated identical failing tool calls (doom loops).

        Returns a recovery nudge on 2+ consecutive failures (or 3+ in the last 4 calls),
        and sets ``doom_loop_triggered`` on 4 consecutive identical failures.
        """
        try:
            args_repr = json.dumps(args, sort_keys=True, default=str)
        except Exception:
            args_repr = repr(args)
        args_hash = hashlib.sha256(args_repr.encode("utf-8", errors="ignore")).hexdigest()[:16]
        err_prefix = "" if success else str(result_text or "")[:120]

        self.recent_tool_fingerprints.append((sanitized_name, args_hash, bool(success), err_prefix))
        if len(self.recent_tool_fingerprints) > 12:
            self.recent_tool_fingerprints = self.recent_tool_fingerprints[-12:]

        if success:
            return None

        consecutive = 0
        for name, ah, ok, _ in reversed(self.recent_tool_fingerprints):
            if not ok and name == sanitized_name and ah == args_hash:
                consecutive += 1
            else:
                break

        recent_window = self.recent_tool_fingerprints[-4:]
        window_repeats = sum(
            1 for name, ah, ok, _ in recent_window if not ok and name == sanitized_name and ah == args_hash
        )

        if consecutive >= 4:
            self.doom_loop_triggered = True
            return (
                f"\n\n[Loop guard: '{sanitized_name}' failed {consecutive} times in a row with identical arguments. "
                "Stopping tool execution.]"
            )
        if consecutive >= 2 or window_repeats >= 3:
            return (
                f"\n\n[Loop guard: '{sanitized_name}' already failed {max(consecutive, window_repeats)} times with "
                "these exact arguments. Do NOT repeat the same call — change the arguments, try a different "
                "approach, or provide your final answer now.]"
            )
        return None
