"""History and context management mixin for agents."""

import json

from dynamiq.nodes.agents.prompts.secondary_instructions import AGENT_NOTES_FILENAME, NOTES_REVISIT_INSTRUCTION_TEMPLATE
from dynamiq.nodes.agents.utils import extract_message_text
from dynamiq.prompts import Message, MessageRole, VisionMessage, VisionMessageTextContent
from dynamiq.utils.litellm import token_counter
from dynamiq.utils.logger import logger

# Encrypted reasoning is opaque, so its tokens are estimated from the length of its data, at the characters per
# token of plain text.
_ENCRYPTED_REASONING_CHARS_PER_TOKEN = 4


def _reasoning_details_tokens(model: str, details: list[dict]) -> int:
    """Input tokens that replaying `details` adds to a request, which the message token count leaves out."""
    tokens = 0
    for detail in details:
        for key in ("text", "summary"):
            if isinstance(value := detail.get(key), str) and value:
                tokens += token_counter(model=model, text=value)
        if isinstance(data := detail.get("data"), str):
            tokens += len(data) // _ENCRYPTED_REASONING_CHARS_PER_TOKEN
    return tokens


class HistoryManagerMixin:
    """Mixin that provides conversation history and token limit management.

    This mixin expects the class using it to have the following attributes:
    - _prompt: Prompt object with messages
    - llm: LLM object with model and get_token_limit()
    - summarization_config: SummarizationConfig object
    - _history_offset: int offset past the system prompt (typically 1);
      everything from this index onward is eligible for summarization.
    - name: str agent name
    - id: str agent id
    - sandbox_backend (optional): sandbox used to resolve the persistent
      notes file path.
    """

    def get_notes_file_path(self) -> str | None:
        """Path of the dedicated persistent-notes file, or None without a sandbox.

        The file lives in the sandbox so exact values survive context
        compaction; the path is advertised in the system prompt and
        re-surfaced in the compaction observation.
        """
        sandbox = getattr(self, "sandbox_backend", None)
        if sandbox is not None:
            return f"{sandbox.base_path.rstrip('/')}/{AGENT_NOTES_FILENAME}"
        return None

    def count_context_tokens(self) -> dict[str, int]:
        """Tokens the request will carry, by component.

        ``tools`` and ``response_format`` are sent as request parameters rather than
        messages, so they are invisible to a message-only count. In FUNCTION_CALLING mode
        the schemas alone can be several thousand tokens.

        Split rather than summed because they are different levers: compaction shrinks the
        conversation and can do nothing about the schemas.
        """
        messages = self._prompt.count_tokens(self.llm.model) + self._replayed_reasoning_tokens(self._prompt.messages)

        # same accessor the request uses, so a run-time tool overlay is counted too
        if effective := getattr(self, "_effective_inference_schemas", None):
            tool_schemas, response_schema = effective()
        else:
            tool_schemas = getattr(self, "_tools", None)
            response_schema = getattr(self, "_response_format", None)

        tools = 0
        if tool_schemas:
            schema_key = (self.llm.model, tuple(id(s) for s in tool_schemas))
            cached_tools = getattr(self, "_cached_tool_tokens", None)
            if cached_tools is not None and cached_tools[0] == schema_key:
                tools = cached_tools[1]
            else:
                tools = token_counter(
                    model=self.llm.model,
                    messages=[],
                    tools=[s if isinstance(s, dict) else s.model_dump() for s in tool_schemas],
                )
                self._cached_tool_tokens = (schema_key, tools)

        response_format = 0
        if response_schema:
            rf_key = (self.llm.model, id(response_schema))
            cached_rf = getattr(self, "_cached_rf_tokens", None)
            if cached_rf is not None and cached_rf[0] == rf_key:
                response_format = cached_rf[1]
            else:
                response_format = token_counter(model=self.llm.model, text=json.dumps(response_schema))
                self._cached_rf_tokens = (rf_key, response_format)

        return {
            "messages": messages,
            "tools": tools,
            "response_format": response_format,
            "total": messages + tools + response_format,
        }

    def _exceeds_compaction_limit(self, tokens: int) -> bool:
        """Whether a request of ``tokens`` tokens is over the limit that triggers summarization."""
        return bool(
            (
                self.summarization_config.max_token_context_length
                and tokens > self.summarization_config.max_token_context_length
            )
            or (tokens / self.llm.get_token_limit() > self.summarization_config.context_usage_ratio)
        )

    def _replayed_reasoning_tokens(self, messages: list[Message | VisionMessage]) -> int:
        """Tokens of the reasoning the LLM sends back with `messages`, none for an LLM that sends none back."""
        if (replayed := getattr(self.llm, "replayed_reasoning_details", None)) is None:
            return 0
        return sum(
            _reasoning_details_tokens(self.llm.model, replayed(getattr(message, "reasoning_details", None)))
            for message in messages
        )

    def is_token_limit_exceeded(self) -> bool:
        """
        Check whether token limit for summarization is exceeded.

        Returns:
            bool: Whether token limit is exceeded
        """
        tokens = self.count_context_tokens()
        prompt_tokens = tokens["total"]

        exceeded = self._exceeds_compaction_limit(prompt_tokens)
        if exceeded:
            logger.info(
                f"Agent {self.name} - {self.id}: context at {prompt_tokens}/{self.llm.get_token_limit()} tokens "
                f"(messages={tokens['messages']}, tools={tokens['tools']}, "
                f"response_format={tokens['response_format']})."
            )
        return exceeded

    def _fixed_context_tokens(self, counts: dict[str, int] | None = None) -> int:
        """Tokens of the system prompt and the tool and response schemas, which compaction cannot shorten."""
        tokens = counts if counts is not None else self.count_context_tokens()
        system_msgs = self._prompt.messages[: self._history_offset]
        sys_key = (self.llm.model, tuple((m.role, extract_message_text(m)) for m in system_msgs))
        cached_sys = getattr(self, "_cached_system_tokens", None)
        if cached_sys is not None and cached_sys[0] == sys_key:
            system_tokens = cached_sys[1]
        else:
            system_tokens = token_counter(
                model=self.llm.model,
                messages=[m.model_dump(exclude={"metadata"}) for m in system_msgs],
            )
            self._cached_system_tokens = (sys_key, system_tokens)
        return system_tokens + tokens["tools"] + tokens["response_format"]

    def is_fixed_context_over_limit(self, counts: dict[str, int] | None = None) -> bool:
        """Whether the system prompt and the tool and response schemas alone exceed the summarization limit.

        Compaction only shortens the conversation, so it cannot get such a request under the limit, and it
        would summarize again on every loop.
        """
        return self._exceeds_compaction_limit(self._fixed_context_tokens(counts))

    def _split_history(
        self,
        counts: dict[str, int] | None = None,
        fixed_tokens: int | None = None,
    ) -> tuple[list[Message | VisionMessage], list[Message | VisionMessage]]:
        """Split conversation history into messages to summarize and messages to preserve.

        Walks from newest to oldest, greedily keeping messages that fit within
        ``max_preserved_tokens``.  Everything else goes to the summarize bucket.

        Returns:
            Tuple of (to_summarize, to_preserve).
        """
        conversation_history = self._prompt.messages[self._history_offset :]
        if counts is None:
            counts = self.count_context_tokens()
        if fixed_tokens is None:
            fixed_tokens = self._fixed_context_tokens(counts)

        n_tokens, preserve_count = 0, 0
        for msg in reversed(conversation_history):
            msg_tokens = token_counter(
                model=self.llm.model,
                messages=[msg.model_dump(exclude={"metadata"})],
            ) + self._replayed_reasoning_tokens([msg])
            if n_tokens + msg_tokens > self.summarization_config.max_preserved_tokens:
                break
            n_tokens += msg_tokens
            preserve_count += 1

        # What came after the model's last reply (tool results, a new question) it has not read yet, so that is kept
        # whole with the reply, past max_preserved_tokens if need be: a summary must not stand in for it. Only when
        # the model's context window cannot hold it, as with several large results at once, is it summarized too.
        last_reply = max(
            (index for index, msg in enumerate(conversation_history) if msg.role == MessageRole.ASSISTANT), default=None
        )
        if last_reply is not None and last_reply < len(conversation_history) - 1:
            unread = conversation_history[last_reply:]
            unread_tokens = token_counter(
                model=self.llm.model, messages=[msg.model_dump(exclude={"metadata"}) for msg in unread]
            ) + self._replayed_reasoning_tokens(unread)
            if fixed_tokens + unread_tokens <= self.llm.get_token_limit():
                preserve_count = max(preserve_count, len(unread))

        if preserve_count > 0:
            to_summarize = conversation_history[:-preserve_count]
            to_preserve = [m.model_copy() for m in conversation_history[-preserve_count:]]
        else:
            to_summarize = conversation_history
            to_preserve = []

        # Drop orphan tool replies whose assistant ended up in to_summarize —
        # an unpaired role:tool message at the boundary would 400 the next request.
        while to_preserve and to_preserve[0].role == MessageRole.TOOL:
            to_summarize = list(to_summarize) + [to_preserve.pop(0)]

        # Summarizing everything only helps when the conversation is what fills the context. When the system
        # prompt and tool schemas alone exceed the limit, it would summarize the whole history on every loop, unless
        # the request no longer fits the model's context window, which the provider would reject.
        total_tokens = counts["total"]
        if (
            to_summarize == []
            and self._exceeds_compaction_limit(total_tokens)
            and (not self._exceeds_compaction_limit(fixed_tokens) or total_tokens > self.llm.get_token_limit())
        ):
            if last_reply is not None and (last_reply > 0 or total_tokens <= self.llm.get_token_limit()):
                cut = last_reply
            else:
                cut = len(conversation_history)
            to_summarize = conversation_history[:cut]
            to_preserve = [m.model_copy() for m in conversation_history[len(to_summarize) :]]

        return to_summarize, to_preserve

    def _micro_compact_history(self, max_tool_chars: int = 2000) -> int:
        """Stub oversized older tool outputs in place before invoking LLM summarization.

        Only touches messages in the older ``to_summarize`` slice so the system prompt,
        original user message, and preserved recent tail remain verbatim.
        Returns the number of messages compacted.
        """
        to_summarize, _ = self._split_history()
        if not to_summarize:
            return 0
        end_idx = self._history_offset + len(to_summarize)
        head_keep, tail_keep = 400, 200
        compacted = 0
        for idx in range(self._history_offset, min(end_idx, len(self._prompt.messages))):
            msg = self._prompt.messages[idx]
            if isinstance(msg, VisionMessage) or not isinstance(msg.content, str):
                continue
            is_tool_output = msg.role == MessageRole.TOOL or (
                msg.role == MessageRole.USER
                and (
                    (getattr(msg, "metadata", None) or {}).get("tool_output") or msg.content.startswith("Observation:")
                )
            )
            if not is_tool_output or len(msg.content) <= max_tool_chars:
                continue
            omitted = len(msg.content) - (head_keep + tail_keep)
            if omitted <= 0:
                continue
            stub = (
                f"{msg.content[:head_keep]}"
                f"\n[... {omitted} chars omitted from older tool output ...]\n"
                f"{msg.content[-tail_keep:]}"
            )
            self._prompt.messages[idx] = msg.model_copy(update={"content": stub})
            compacted += 1
        if compacted:
            logger.info(f"Agent {self.name} - {self.id}: micro-compacted {compacted} older tool output(s).")
        return compacted

    def _compact_history(
        self,
        summary: str | None = None,
        preserved: list[Message | VisionMessage] | None = None,
        pinned_content: str | None = None,
    ) -> None:
        """Compact history, optionally inserting a summary before preserved messages.

        Replaces the conversation history with::

            [system prefix] [summary + original request] [preserved msgs …]

        If *pinned_content* is provided and not present in the preserved tail,
        the original user request is appended verbatim to the summary so it is
        never lost across repeated compactions.

        Args:
            summary: Optional summary text to insert after prefix.
            pinned_content: Plain-text content of the original user request.
            preserved: Pre-computed preserved messages from ``_split_history``.
                When supplied, skips the redundant ``_split_history`` call.
        """
        if preserved is None:
            _, preserved = self._split_history()

        self._prompt.messages = self._prompt.messages[: self._history_offset]

        if summary:
            if pinned_content is not None:
                preserved_has_pinned = any(extract_message_text(m) == pinned_content for m in preserved)
                if not preserved_has_pinned:
                    # Framed as context: a bare restatement after the summary reads as a new task,
                    # and the model starts over on steps the summary reports as done. It points at
                    # the summary's state rather than calling the work done: a summary lists next steps too.
                    summary = (
                        f"{summary}\n\nOriginal request (kept for reference; continue from the state "
                        f"described above instead of starting over): {pinned_content}"
                    )

            if notes_path := self.get_notes_file_path():
                summary = f"{summary}\n\n{NOTES_REVISIT_INSTRUCTION_TEMPLATE.format(notes_path=notes_path)}"

            self._prompt.messages.append(
                Message(role=MessageRole.USER, content=f"Observation: {summary}\n", static=True)
            )

        self._prompt.messages.extend(preserved)
        logger.info(
            f"Agent {self.name} - {self.id}: History compacted. "
            f"Summary: {'yes' if summary else 'no'}, preserved: {len(preserved)} messages."
        )

    @staticmethod
    def aggregate_history(messages: list[Message | VisionMessage], max_chars: int | None = None) -> str:
        """
        Concatenates multiple history messages into one unified string.

        Args:
            messages: List of messages to aggregate
            max_chars: Optional maximum character budget (keeps newest tail when exceeded)

        Returns:
            str: Aggregated content
        """
        chunks: list[str] = []

        for message in messages:
            if isinstance(message, VisionMessage):
                text = "".join(
                    content.text for content in message.content if isinstance(content, VisionMessageTextContent)
                )
                if text:
                    label = "USER MESSAGE" if message.role == MessageRole.USER else "TOOL OUTPUT"
                    chunks.append(f"-{label} START-\n{text}\n-{label} END-\n")
            else:
                if message.role == MessageRole.ASSISTANT:
                    block = f"-TOOL DESCRIPTION START-\n{message.content}\n"
                    for tool_call in message.tool_calls or []:
                        fn = tool_call.get("function", {})
                        block += f"Tool: {fn.get('name', '')}\nArguments: {fn.get('arguments', '')}\n"
                    block += "-TOOL DESCRIPTION END-\n"
                    chunks.append(block)
                elif message.role == MessageRole.TOOL or (
                    message.role == MessageRole.USER
                    and (
                        (getattr(message, "metadata", None) or {}).get("tool_output")
                        or (isinstance(message.content, str) and message.content.startswith("Observation:"))
                    )
                ):
                    chunks.append(f"-TOOL OUTPUT START-\n{message.content}\n-TOOL OUTPUT END-\n")
                elif message.role == MessageRole.USER:
                    chunks.append(f"-USER MESSAGE START-\n{message.content}\n-USER MESSAGE END-\n")

        history = "".join(chunks)
        if max_chars is not None and len(history) > max_chars:
            marker = "[... earlier history omitted due to context limit ...]\n"
            keep = max(max_chars - len(marker), 0)
            history = marker + history[-keep:] if keep else marker
        return history
