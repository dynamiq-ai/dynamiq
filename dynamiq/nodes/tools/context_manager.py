import json
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field

from dynamiq.checkpoints.checkpoint import BaseCheckpointState
from dynamiq.connections.managers import ConnectionManager
from dynamiq.nodes import ErrorHandling, Node, NodeGroup
from dynamiq.nodes.agents.prompts.react.instructions import HISTORY_SUMMARIZATION_PROMPT_REPLACE
from dynamiq.nodes.node import NodeDependency, ensure_config
from dynamiq.nodes.tools.parallel_tool_calls import PARALLEL_TOOL_NAME
from dynamiq.prompts import Message, MessageRole
from dynamiq.prompts.prompts import (
    Prompt,
    VisionMessage,
    VisionMessageFileContent,
    VisionMessageImageContent,
    VisionMessageTextContent,
)
from dynamiq.runnables import RunnableConfig, RunnableStatus
from dynamiq.types.cancellation import check_cancellation
from dynamiq.utils.litellm import token_counter
from dynamiq.utils.logger import logger

# The summarizer tells messages apart by these elements, so no content may open or close one.
_MESSAGE_TAG = re.compile(r"<(/?message)", re.IGNORECASE)
# The "thought" each inference mode asks of the agent: in the text and XML formats, and at the head of a
# STRUCTURED_OUTPUT reply cut short to fit the summarizer's budget, which no longer parses as JSON.
_TEXT_THOUGHT = re.compile(r"\A\s*Thought:.*?(?=(?:Action|Output Files|Answer)\s*:|\Z)", re.DOTALL)
# Only the tag that opens the reply or its first <output> block: models often write a sentence before <output>, and a
# <thought> tag anywhere else is the content of an answer or a tool input.
_XML_THOUGHT = re.compile(r"\A((?:(?!<output>).)*<output>\s*|\s*)<thought>.*?</thought>\s*", re.DOTALL | re.IGNORECASE)
_JSON_THOUGHT = re.compile(r'\A\s*\{\s*"thought"\s*:\s*"(?:[^"\\]|\\.)*"\s*,?\s*')
# Marks the user-role messages that carry a tool's result in the text protocols.
TOOL_OUTPUT_METADATA_KEY = "tool_output"

MERGE_SUMMARIES_PROMPT = (
    "The following are summaries of consecutive parts of one conversation, oldest first. Merge them into one summary "
    "with the same sections. Keep every exact value, and where a later part changes an earlier one, keep the later "
    "state."
)


# The summarizer gets the agent's calls, results and answers, but not its thoughts: Claude 5-family models refuse (stop
# reason `refusal`) to summarize a transcript that carries the agent's step explanations, as a request that reads as
# extracting the model's reasoning.
def _without_thought(arguments: dict) -> dict:
    return {key: value for key, value in arguments.items() if key != "thought"}


def _arguments_without_thought(name: str, arguments: Any) -> str:
    """A function call's arguments without the "thought" the agent's tool schemas add to every call, and to each call
    that a parallel call batches."""
    parsed = arguments
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments)
        except json.JSONDecodeError:
            return arguments
    if not isinstance(parsed, dict):
        return str(arguments)
    kept = _without_thought(parsed)
    if name == PARALLEL_TOOL_NAME and isinstance(kept.get("tools"), list):
        kept["tools"] = [_without_thought(call) if isinstance(call, dict) else call for call in kept["tools"]]
    return json.dumps(kept, ensure_ascii=False)


def _reply_without_thought(content: str) -> str:
    """An agent reply without its thought, in the text, XML and structured-output formats."""
    if not content.lstrip().startswith("{"):
        return _XML_THOUGHT.sub(r"\1", _TEXT_THOUGHT.sub("", content), count=1).strip()
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        return _JSON_THOUGHT.sub("{", content, count=1)
    # A final answer in the caller's response format can have fields of these names too.
    if not isinstance(parsed, dict) or not {"action", "action_input"} <= parsed.keys():
        return content
    return json.dumps(_without_thought(parsed), ensure_ascii=False)


class ContextManagerInputSchema(BaseModel):
    """Input for ContextManagerTool.

    - notes: Verbatim content that must be preserved as-is and prepended to the summary.
    - messages: List of messages to summarize.
    """

    notes: str | None = Field(
        default=None,
        description="Exact values to keep verbatim with the summary, such as IDs, file paths, URLs and figures.",
    )

    messages: list[Message | VisionMessage] = Field(
        default_factory=list,
        description="List of messages to summarize (conversation history).",
        json_schema_extra={"is_accessible_to_agent": False},
    )


class ContextManagerCheckpointState(BaseCheckpointState):
    """Checkpoint state for ContextManagerTool nodes."""

    llm_state: dict = Field(default_factory=dict, description="LLM component checkpoint state")


class ContextManagerTool(Node):
    """
    A tool that generates a conversation summary.

    When called by the agent, this tool:
    1. Generates a summary of the conversation using its own LLM
    2. Returns the summary as tool result
    3. Agent then decides how to apply the summary.

    The tool doesn't modify the agent's state - it just generates and returns the summary.

    Attributes:
        group (Literal[NodeGroup.TOOLS]): The group this node belongs to.
        name (str): The name of the tool.
        description (str): Tool description with usage warning.
        error_handling (ErrorHandling): Configuration for error handling.
        llm (Node): LLM instance for generating summaries.
    """

    group: Literal[NodeGroup.TOOLS] = NodeGroup.TOOLS
    # Agent machinery, not an outside-world integration: never swept in by MockPolicy.ALL.
    is_mockable: ClassVar[bool] = False
    name: str = "context-manager"
    description: str = (
        "Replaces the older messages of the conversation with a summary to free up context, keeping the most recent "
        "messages as they are."
    )

    error_handling: ErrorHandling = Field(default_factory=lambda: ErrorHandling(timeout_seconds=3600))
    token_budget_ratio: float = Field(default=0.75, gt=0, lt=1)
    max_retries: int = Field(
        default=3,
        ge=1,
        description="Number of attempts to retry when the LLM failed or returns empty content for a summary call.",
    )
    llm: Node = Field(..., description="LLM instance for generating summaries")

    model_config = ConfigDict(arbitrary_types_allowed=True)
    input_schema: ClassVar[type[ContextManagerInputSchema]] = ContextManagerInputSchema

    def init_components(self, connection_manager: ConnectionManager | None = None) -> None:
        """Initialize components for the tool."""
        connection_manager = connection_manager or ConnectionManager()
        super().init_components(connection_manager)
        if self.llm.is_postponed_component_init:
            self.llm.init_components(connection_manager)

    def reset_run_state(self):
        """Reset the intermediate steps (run_depends) of the node."""
        self._run_depends = []

    @property
    def to_dict_exclude_params(self) -> dict:
        """
        Property to define which parameters should be excluded when converting the class instance to a dictionary.

        Returns:
            dict: A dictionary defining the parameters to exclude.
        """
        return super().to_dict_exclude_params | {"llm": True}

    def to_dict(self, **kwargs) -> dict:
        """Converts the instance to a dictionary.

        Returns:
            dict: A dictionary representation of the instance.
        """
        data = super().to_dict(**kwargs)
        data["llm"] = self.llm.to_dict(**kwargs)
        return data

    def _get_token_budget(self) -> int:
        """Return the max input tokens available for conversation messages per chunk.

        Subtracts estimated prompt overhead (summarization/merge instructions)
        from the ratio-based budget so that chunk + prompt always fits within
        the LLM context window.
        """
        raw_budget = int(self.llm.get_token_limit() * self.token_budget_ratio)
        prompt_overhead = self._count_message_tokens(
            [
                Message(content=HISTORY_SUMMARIZATION_PROMPT_REPLACE, role=MessageRole.USER),
            ]
        )
        return max(raw_budget - prompt_overhead, 1)

    def _flatten_messages_to_single(self, messages: list[Message | VisionMessage]) -> Message:
        """Combine a list of conversation messages into one assistant message.

        Some providers (e.g. MiniMax via Together) return empty content when
        sent multi-turn assistant/tool histories without proper tool_call_id
        threading. Flattening to a single message with role-tagged blocks
        avoids that failure mode for summarization, where strict turn structure
        isn't needed.

        For FUNCTION_CALLING assistant turns the structured ``tool_calls``
        payload (function name and arguments) lives outside ``content``. Inline
        it so the summarizer can see what each tool was asked to do and what
        the agent answered in the final-answer call. The agent's thoughts are
        left out: the ``thought`` arguments of function calls, and the thought
        that opens a reply in the text, XML and structured-output formats.
        """
        parts: list[str] = []
        for m in messages:
            role = getattr(m, "role", None)
            role_str = role.value if hasattr(role, "value") else str(role)
            content = getattr(m, "content", "") or ""
            if (getattr(m, "metadata", None) or {}).get(TOOL_OUTPUT_METADATA_KEY):
                role_str = MessageRole.TOOL.value

            block_lines: list[str] = []

            tool_calls = getattr(m, "tool_calls", None)
            if tool_calls:
                for tc in tool_calls:
                    fn = tc.get("function", {})
                    name = fn.get("name", "<unknown>")
                    args = _arguments_without_thought(name, fn.get("arguments", ""))
                    block_lines.append(f"  {name}({args})")

            if isinstance(content, str):
                if role_str == MessageRole.ASSISTANT.value:
                    content = _reply_without_thought(content)
                if content:
                    block_lines.append(content)
            else:
                block_lines.extend(self._describe_content_part(part) for part in content)

            body = _MESSAGE_TAG.sub(r"&lt;\1", "\n".join(block_lines))
            parts.append(f'<message role="{role_str}">\n{body}\n</message>')
        return Message(content="\n\n".join(parts), role=MessageRole.ASSISTANT, static=True)

    @staticmethod
    def _describe_content_part(part: Any) -> str:
        """Text of a multimodal content part, or a placeholder for an image or file.

        The summarizer gets text only: inlining an image's data URL would spend tens of thousands of
        tokens on base64 it cannot read. A remote image keeps its URL so the summary can cite it.
        """
        if isinstance(part, VisionMessageTextContent):
            return part.text
        if isinstance(part, VisionMessageImageContent):
            url = part.image_url.url
            return f"[image: {url}]" if url.startswith(("http://", "https://")) else "[image]"
        if isinstance(part, VisionMessageFileContent):
            data = part.file.file_data or ""
            return f"[file: {data}]" if data.startswith(("http://", "https://", "gs://")) else "[file]"
        return f"[{getattr(part, 'type', 'content')}]"

    def _count_message_tokens(self, messages: list[Message | VisionMessage]) -> int:
        """Count tokens for a list of messages using the summarization LLM's tokenizer."""
        return token_counter(
            model=self.llm.model,
            messages=[m.model_dump(exclude={"metadata"}) for m in messages],
        )

    _TRUNCATION_MARKER = "\n\n[... truncated due to context limit ...]"

    def _truncate_message(self, msg: Message | VisionMessage, max_tokens: int) -> Message | VisionMessage:
        """Truncate a single message so it fits within *max_tokens*.

        Uses a ratio-based character estimate with token-count verification.
        Falls back to halving the cut point up to 3 times if still over budget.
        VisionMessages are flattened to text placeholders before truncating so
        oversized multimodal payloads cannot bypass the token budget.
        """
        if isinstance(msg, VisionMessage):
            text = "\n".join(self._describe_content_part(part) for part in msg.content)
            msg = Message(content=text, role=msg.role, static=True)

        msg_tokens = self._count_message_tokens([msg])
        if msg_tokens <= max_tokens:
            return msg

        content = msg.content
        ratio = max_tokens / msg_tokens
        cut_point = max(1, int(len(content) * ratio * 0.9))

        for _ in range(3):
            candidate = msg.model_copy(update={"content": content[:cut_point] + self._TRUNCATION_MARKER})
            if self._count_message_tokens([candidate]) <= max_tokens:
                break
            cut_point = cut_point // 2

        logger.warning(
            f"Context Manager Tool: Truncated oversized message "
            f"({msg_tokens} tokens > {max_tokens} token limit). Kept {cut_point}/{len(content)} chars."
        )
        return candidate

    def _split_messages_into_chunks(
        self,
        messages: list[Message | VisionMessage],
        budget: int,
    ) -> list[list[Message | VisionMessage]]:
        """Split messages into chunks that each fit within *budget* tokens.

        Messages are kept in order. A single message that exceeds the budget
        is truncated to fit.
        """
        chunks: list[list[Message | VisionMessage]] = []
        current_chunk: list[Message | VisionMessage] = []
        current_tokens = 0

        for msg in messages:
            msg_tokens = self._count_message_tokens([msg])

            if msg_tokens > budget:
                if current_chunk:
                    chunks.append(current_chunk)
                    current_chunk = []
                    current_tokens = 0
                truncated = self._truncate_message(msg, budget)
                chunks.append([truncated])
                continue

            if current_chunk and current_tokens + msg_tokens > budget:
                chunks.append(current_chunk)
                current_chunk = [msg]
                current_tokens = msg_tokens
            else:
                current_chunk.append(msg)
                current_tokens += msg_tokens

        if current_chunk:
            chunks.append(current_chunk)

        return chunks

    def _call_llm_for_summary(
        self,
        messages: list[Message | VisionMessage],
        config: RunnableConfig | None = None,
        **kwargs,
    ) -> str:
        """Send *messages* to the LLM and return the generated text.

        Retries on LLM failure and on empty content since reasoning-heavy
        models and safety filters can occasionally return content="" on an
        otherwise-successful call, and transient provider errors can surface
        as failed runs.
        """
        last_error: str | None = None
        for attempt in range(1, self.max_retries + 1):
            check_cancellation(config)
            llm_result = self.llm.run(
                input_data={},
                prompt=Prompt(messages=messages),
                config=config,
                **(kwargs | {"parent_run_id": kwargs.get("run_id"), "run_depends": []}),
            )
            dep = NodeDependency(node=self.llm).to_dict(for_tracing=True)
            if not getattr(self, "_run_depends", None):
                self._run_depends = [dep]
            else:
                self._run_depends.append(dep)

            if llm_result.status != RunnableStatus.SUCCESS:
                last_error = llm_result.error.message if llm_result.error else "Unknown error"
                suffix = " Retrying." if attempt < self.max_retries else ""
                logger.warning(
                    f"Context Manager Tool: LLM failed on attempt {attempt}/{self.max_retries}: "
                    f"{last_error}.{suffix}"
                )
                continue

            summary = (llm_result.output or {}).get("content", "") or ""
            if summary.strip():
                return summary

            last_error = "empty summary"
            suffix = " Retrying." if attempt < self.max_retries else ""
            logger.warning(f"Context Manager Tool: empty summary on attempt {attempt}/{self.max_retries}.{suffix}")

        raise ValueError(
            f"Context Manager Tool: LLM failed to generate summary after {self.max_retries} attempts "
            f"(last error: {last_error})."
        )

    def _summarize_replace_history(
        self,
        messages: list[Message | VisionMessage],
        config: RunnableConfig | None = None,
        **kwargs,
    ) -> str:
        """Generate a complete summary of the conversation (replace mode).

        When the conversation history exceeds the LLM's context window, the
        messages are split into chunks that fit, each chunk is summarised
        independently, and the per-chunk summaries are merged into one final
        summary.  If the merged text is still too large, a second merge pass
        is applied.

        Args:
            messages: List of messages to summarize.
            config: Configuration for the run.
            **kwargs: Additional parameters.

        Returns:
            str: The generated summary.
        """
        budget = self._get_token_budget()
        flattened_all = self._flatten_messages_to_single(messages)
        message_tokens = self._count_message_tokens([flattened_all])

        if message_tokens <= budget:
            logger.info("Context Manager Tool: History fits in context, single-pass summary.")
            summary_messages = [
                flattened_all,
                Message(content=HISTORY_SUMMARIZATION_PROMPT_REPLACE, role=MessageRole.USER, static=True),
            ]
            summary = self._call_llm_for_summary(summary_messages, config, **kwargs)
            logger.info(f"Context Manager Tool: Summary generated. Length: {len(summary)}")
            return summary

        chunks = self._split_messages_into_chunks(messages, budget)
        logger.info(
            f"Context Manager Tool: History ({message_tokens} tokens) exceeds budget "
            f"({budget} tokens). Splitting into {len(chunks)} chunks."
        )

        if len(chunks) == 1:
            chunk_messages = [
                self._flatten_messages_to_single(chunks[0]),
                Message(content=HISTORY_SUMMARIZATION_PROMPT_REPLACE, role=MessageRole.USER, static=True),
            ]
            chunk_summaries = [self._call_llm_for_summary(chunk_messages, config, **kwargs)]
        else:

            def _summarize_one(idx_chunk: tuple[int, list[Message | VisionMessage]]) -> tuple[int, str]:
                idx, chunk = idx_chunk
                check_cancellation(config)
                logger.info(f"Context Manager Tool: Summarizing chunk {idx + 1}/{len(chunks)}.")
                chunk_messages = [
                    self._flatten_messages_to_single(chunk),
                    Message(content=HISTORY_SUMMARIZATION_PROMPT_REPLACE, role=MessageRole.USER, static=True),
                ]
                return idx, self._call_llm_for_summary(chunk_messages, config, **kwargs)

            max_workers = min(len(chunks), 4)
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                ordered = sorted(executor.map(_summarize_one, enumerate(chunks)), key=lambda item: item[0])
            chunk_summaries = [text for _, text in ordered]

        combined = "\n\n---\n\n".join(chunk_summaries)
        combined_messages = [
            Message(content=combined, role=MessageRole.USER, static=True),
            Message(content=MERGE_SUMMARIES_PROMPT, role=MessageRole.USER, static=True),
        ]

        combined_tokens = self._count_message_tokens(combined_messages)
        if combined_tokens > budget:
            logger.info(
                "Context Manager Tool: Merged summaries still exceed budget "
                f"({combined_tokens} > {budget}). Running additional merge pass."
            )
            merge_chunks = self._split_messages_into_chunks(
                [Message(content=s, role=MessageRole.USER, static=True) for s in chunk_summaries],
                budget,
            )
            re_summaries: list[str] = []
            for merge_chunk in merge_chunks:
                check_cancellation(config)
                merge_chunk.append(Message(content=MERGE_SUMMARIES_PROMPT, role=MessageRole.USER, static=True))
                re_summaries.append(self._call_llm_for_summary(merge_chunk, config, **kwargs))
            combined = "\n\n".join(re_summaries)
            combined_messages = [
                Message(content=combined, role=MessageRole.USER, static=True),
                Message(content=MERGE_SUMMARIES_PROMPT, role=MessageRole.USER, static=True),
            ]

        summary = self._call_llm_for_summary(combined_messages, config, **kwargs)
        logger.info(f"Context Manager Tool: Chunked summary generated. Length: {len(summary)}")
        return summary

    def execute(
        self, input_data: ContextManagerInputSchema, config: RunnableConfig | None = None, **kwargs
    ) -> dict[str, Any]:
        """
        Generate conversation summary from provided messages.

        Returns:
            dict[str, Any]:
                - content: Short acknowledgment for the agent observation.
                - summary: The full generated summary used by ``_compact_history``.
        """
        config = ensure_config(config)
        self.reset_run_state()
        self.run_on_node_execute_run(config.callbacks, **kwargs)

        if not self.llm:
            raise ValueError("Context Manager Tool: No LLM configured.")

        if not input_data.messages:
            raise ValueError("Context Manager Tool: No messages provided to summarize.")

        logger.info(f"Context Manager Tool: Generating summary for {len(input_data.messages)} messages.")

        summary_result = self._summarize_replace_history(
            input_data.messages,
            config,
            **kwargs,
        )

        if input_data.notes:
            summary_result = f"Notes: {input_data.notes}\n\n{summary_result}"

        return {
            "content": f"Conversation history was summarized successfully ({len(input_data.messages)} "
            "messages compressed).",
            "summary": summary_result,
        }

    def to_checkpoint_state(self) -> ContextManagerCheckpointState:
        """Extract context manager state for checkpointing, including LLM component state."""
        base_fields = super().to_checkpoint_state().model_dump(exclude_none=True)
        return ContextManagerCheckpointState(
            llm_state=self.llm.to_checkpoint_state().model_dump(),
            **base_fields,
        )

    def from_checkpoint_state(self, state: ContextManagerCheckpointState | dict[str, Any]) -> None:
        """Restore context manager state from checkpoint, including LLM component state."""
        super().from_checkpoint_state(state)
        if isinstance(state, dict):
            if llm_state := state.get("llm_state"):
                self.llm.from_checkpoint_state(llm_state)
        else:
            if state.llm_state:
                self.llm.from_checkpoint_state(state.llm_state)
