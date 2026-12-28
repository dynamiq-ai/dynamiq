from concurrent.futures import as_completed
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from dynamiq.executors.context import ContextAwareThreadPoolExecutor
from dynamiq.memory.long_term import LongTermMemoryBackend, RememberOutcome
from dynamiq.nodes.node import Node, ensure_config
from dynamiq.nodes.types import NodeGroup
from dynamiq.runnables import RunnableConfig
from dynamiq.types.cancellation import check_cancellation

REMEMBER_DESCRIPTION = """Save a durable fact about the current user to long-term memory across sessions.
Idempotent; near-paraphrases update the existing entry in place. Do not store ephemeral turn state, tool \
outputs, or file paths.
User scope is automatic; never pass a user id. Returns "Fact saved.", "Fact updated.", or "Already remembered."
Examples:
- {"content": "Prefers concise bullet answers"}
- {"content": "Allergic to peanuts", "metadata": {"category": "health"}}
"""

RECALL_DESCRIPTION = """Semantic search over the current user's long-term memory (scoped automatically).
Pass 1-5 query phrasings; results are merged, deduplicated, and ranked most relevant first.
Call proactively when prior preferences or decisions could affect the answer; skip for purely factual requests.
Returns a bullet list of facts or "No relevant facts."
Examples:
- {"queries": ["food preferences"]}
- {"queries": ["user role", "profession"], "limit": 3}
"""


class RememberFactInputSchema(BaseModel):
    """LLM-visible input for `remember_fact`. `user_id` is bound at construction."""

    content: str = Field(..., min_length=1, max_length=1000,
                         description="The fact to remember, as a short statement.")
    metadata: dict[str, Any] | None = Field(
        default=None,
        description="Optional free-form metadata (e.g. {'category': 'preference'}).",
    )


class RecallFactsInputSchema(BaseModel):
    """LLM-visible input for `recall_facts`. `user_id` is bound at construction."""

    queries: list[str] = Field(
        ...,
        min_length=1,
        max_length=5,
        description=(
            "One or more search phrasings. Semantic search is phrasing-sensitive, "
            "so 2–4 distinct angles usually beat a single query for fuzzy topics."
        ),
    )
    limit: int = Field(default=5, ge=1, le=20,
                       description="Max facts to return after merging across queries.")

    @field_validator("queries", mode="after")
    @classmethod
    def _strip_and_require_nonblank(cls, queries: list[str]) -> list[str]:
        cleaned = [q.strip() for q in queries]
        if any(not q for q in cleaned):
            raise ValueError("`queries` must not contain empty or whitespace-only strings")
        return cleaned


class _LongTermMemoryTool(Node):
    """Shared base for the long-term memory tools."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    group: Literal[NodeGroup.TOOLS] = NodeGroup.TOOLS
    backend: LongTermMemoryBackend
    user_id: str

    @property
    def to_dict_exclude_params(self) -> dict[str, Any]:
        return super().to_dict_exclude_params | {"backend": True}

    def to_dict(self, include_secure_params: bool = False, **kwargs) -> dict[str, Any]:
        data = super().to_dict(include_secure_params=include_secure_params, **kwargs)
        data["backend"] = self.backend.to_dict(include_secure_params=include_secure_params, **kwargs)
        return data


_OUTCOME_MESSAGES: dict[RememberOutcome, str] = {
    RememberOutcome.CREATED: "Fact saved.",
    RememberOutcome.UPDATED: "Fact updated.",
    RememberOutcome.UNCHANGED: "Already remembered.",
}


class RememberFactTool(_LongTermMemoryTool):
    """Write a fact to long-term memory, scoped to the bound user_id."""

    name: str = "remember_fact"
    description: str = REMEMBER_DESCRIPTION
    input_schema: ClassVar[type[RememberFactInputSchema]] = RememberFactInputSchema

    def execute(
        self, input_data: RememberFactInputSchema, config: RunnableConfig | None = None, **kwargs
    ) -> dict[str, Any]:
        config = ensure_config(config)
        check_cancellation(config)
        self.run_on_node_execute_run(config.callbacks, **kwargs)

        fact, outcome = self.backend.remember(
            content=input_data.content,
            user_id=self.user_id,
            metadata=input_data.metadata,
        )
        if self.is_optimized_for_agents:
            return {"content": _OUTCOME_MESSAGES[outcome]}
        return {"content": {"fact_id": fact.id, "outcome": outcome.value}}


class RecallFactsTool(_LongTermMemoryTool):
    """Search long-term memory for facts relevant to a query, scoped to user_id."""

    is_parallel_execution_allowed: bool = True
    name: str = "recall_facts"
    description: str = RECALL_DESCRIPTION
    input_schema: ClassVar[type[RecallFactsInputSchema]] = RecallFactsInputSchema

    def execute(
        self, input_data: RecallFactsInputSchema, config: RunnableConfig | None = None, **kwargs
    ) -> dict[str, Any]:
        config = ensure_config(config)
        check_cancellation(config)
        self.run_on_node_execute_run(config.callbacks, **kwargs)

        # Fan recalls out in parallel; merge by fact_id keeping the best score.
        queries = input_data.queries
        limit = input_data.limit
        if len(queries) == 1:
            per_query_hits = [self.backend.recall(query=queries[0], user_id=self.user_id, limit=limit)]
        else:
            with ContextAwareThreadPoolExecutor(max_workers=len(queries)) as executor:
                futures = [
                    executor.submit(self.backend.recall, query=q, user_id=self.user_id, limit=limit)
                    for q in queries
                ]
                per_query_hits = [f.result() for f in as_completed(futures)]

        best: dict[str, tuple[Any, float]] = {}
        for hits in per_query_hits:
            for fact, score in hits:
                prev = best.get(fact.id)
                if prev is None or score > prev[1]:
                    best[fact.id] = (fact, score)

        hits = sorted(best.values(), key=lambda pair: pair[1], reverse=True)[:limit]

        if self.is_optimized_for_agents:
            if not hits:
                return {"content": "No relevant facts."}
            return {"content": "\n".join(f"- {fact.content}" for fact, _ in hits)}
        return {"content": [{"content": fact.content, "score": round(score, 4)} for fact, score in hits]}


def build_long_term_memory_tools(*, backend: LongTermMemoryBackend, user_id: str) -> list[Node]:
    """Construct the long-term-memory tools (remember + recall) with `user_id` baked in."""
    return [
        RememberFactTool(backend=backend, user_id=user_id),
        RecallFactsTool(backend=backend, user_id=user_id),
    ]
