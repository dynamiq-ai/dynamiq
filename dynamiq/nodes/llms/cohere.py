from typing import Any

from pydantic import field_validator

from dynamiq.connections import Cohere as CohereConnection
from dynamiq.nodes.llms._strict import to_strict_subset_function
from dynamiq.nodes.llms.base import BaseLLM
from dynamiq.utils.litellm import on_litellm_import
from dynamiq.utils.logger import logger


def _patch_litellm_cohere_streamed_tool_calls() -> bool:
    """Make LiteLLM read the tool calls of a streamed Cohere (Chat API V2) response.

    LiteLLM's parser looks for them under ``delta.tool_calls`` of "tool-call-delta" events and skips
    "tool-call-start", but Cohere sends the call's id and name in "tool-call-start" and its arguments
    in "tool-call-delta", both under ``delta.message.tool_calls``. A streamed call therefore came back
    with no tool calls. Returns False, leaving LiteLLM untouched, if its internals have changed.
    """
    try:
        from litellm.llms.cohere import common_utils
    except Exception as exc:
        logger.debug("LiteLLM Cohere stream patch: import failed: %s", exc)
        return False

    iterator = getattr(common_utils, "CohereV2ModelResponseIterator", None)
    original = getattr(iterator, "chunk_parser", None)
    if original is None:
        logger.warning("LiteLLM Cohere stream patch: CohereV2ModelResponseIterator.chunk_parser not found; skipping.")
        return False
    if getattr(original, "__dynamiq_patch__", False):
        return True

    def _patched(self, chunk: dict):
        parsed = original(self, chunk)
        if chunk.get("type") not in ("tool-call-start", "tool-call-delta"):
            return parsed
        call = ((chunk.get("delta") or {}).get("message") or {}).get("tool_calls")
        if not isinstance(call, dict):
            return parsed
        function = call.get("function") or {}
        parsed["tool_use"] = {
            "id": call.get("id"),
            "type": "function",
            "function": {"name": function.get("name"), "arguments": function.get("arguments") or ""},
            "index": int(chunk.get("index", 0)),
        }
        return parsed

    _patched.__dynamiq_patch__ = True
    iterator.chunk_parser = _patched
    return True


on_litellm_import(_patch_litellm_cohere_streamed_tool_calls)


class Cohere(BaseLLM):
    """Cohere LLM node.

    This class provides an implementation for the Cohere Language Model node.

    Attributes:
        connection (CohereConnection): The connection to use for the Cohere LLM.
        strict_tools: Inherited from :class:`BaseLLM`. Cohere controls strictness
            at the request level (Chat API V2's ``strict_tools`` boolean), not via
            a per-tool ``strict`` field (which it rejects as an unknown field). When
            enabled, each tool's schema is tightened by :meth:`_to_strict_function`
            (no ``strict`` key) and ``strict_tools: true`` is forwarded on the
            request. Cohere requires Command-r7b-or-newer, at least one ``required``
            parameter per tool, and a maximum of 200 fields across all tools (the
            feature is experimental). Because the flag is request-level, Cohere
            cannot do partial (per-tool) strict tool calling, so a list value is
            coerced to ``True`` at validation (see :meth:`_normalize_strict_tools`).
    """
    connection: CohereConnection

    @field_validator("strict_tools")
    @classmethod
    def _normalize_strict_tools(cls, value: bool | list[str]) -> bool | list[str]:
        """Coerce a per-tool whitelist to ``True`` — Cohere can't do partial strict.

        Cohere applies ``strict_tools`` at the request level (all tools or none),
        so a non-empty list (which means "make only these tools strict" for
        per-tool providers) has no coherent meaning here — treat it as "enable
        strict for the whole request" and warn. An empty list stays falsy (strict
        off), matching :class:`BaseLLM`, which treats ``[]`` the same as ``False``.
        """
        if isinstance(value, list):
            if not value:
                return False
            logger.warning(
                "Cohere applies strict_tools at the request level and cannot do "
                "partial (per-tool) strict tool calling; coercing %r to True.",
                value,
            )
            return True
        return value

    def __init__(self, **kwargs):
        """Initialize the Cohere LLM node.

        Args:
            **kwargs: Additional keyword arguments.
        """
        if kwargs.get("client") is None and kwargs.get("connection") is None:
            kwargs["connection"] = CohereConnection()
        super().__init__(**kwargs)

    def _to_strict_function(self, fn: dict) -> dict:
        """Tighten one tool's schema to the strict subset WITHOUT the ``strict`` flag.

        Cohere rejects an unknown per-tool ``strict`` field, so we only tighten the
        schema (via :func:`to_strict_subset_function` with ``attach_flag=False``);
        strictness itself is enabled request-level in :meth:`update_completion_params`.
        """
        return to_strict_subset_function(fn, attach_flag=False)

    def get_messages(self, prompt, input_data) -> list[dict]:
        """Format messages the way Cohere's Chat API V2 accepts them.

        It rejects a ``name`` on tool results and text next to the tool calls of an assistant message.
        """
        messages = []
        for message in super().get_messages(prompt, input_data):
            if message.get("role") == "tool":
                message = {key: value for key, value in message.items() if key != "name"}
            elif message.get("tool_calls"):
                message = {**message, "content": None}
            messages.append(message)
        return messages

    def update_completion_params(self, params: dict[str, Any]) -> dict[str, Any]:
        """Forward Cohere's request-level ``strict_tools`` flag when strict is on, and turn citations off with tools.

        LiteLLM doesn't expose ``strict_tools`` as a supported Cohere param, so we
        inject it via ``extra_body`` — LiteLLM's HTTP handler merges ``extra_body``
        into the request body, reaching Cohere's Chat API V2. Only sent when strict
        is requested and tools are present.

        After tool results, Command models cite them with ``<co>...</co: 0:[0]>`` markup, which Cohere removes from
        text replies but leaves in tool-call arguments, such as an agent's final answer. A request with tools
        therefore asks for no citations.
        """
        params = super().update_completion_params(params)
        if params.get("tools"):
            extra_body = params.setdefault("extra_body", {})
            if self.strict_tools:
                extra_body["strict_tools"] = True
            extra_body["citation_options"] = {"mode": "OFF"}
        return params
