import asyncio
import base64
import inspect
import ipaddress
import math
import re
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from enum import Enum
from io import BytesIO
from json import JSONEncoder, loads
from types import NoneType, UnionType
from typing import TYPE_CHECKING, Any, Union, get_args, get_origin
from uuid import UUID, uuid4

from pydantic import BaseModel, PydanticUserError, RootModel

from dynamiq.utils.files import DiskFile
from dynamiq.utils.litellm import get_default_encoding

if TYPE_CHECKING:
    import tiktoken

TRUNCATE_EMBEDDINGS_LIMIT = 20
TRUNCATE_LIST_LIMIT = 50


class UntruncatedList(list):
    """A list a trace keeps whole: `format_value`'s `for_tracing` truncation skips it."""


CHARS_PER_TOKEN = 4
# OpenAI's embedding models take at most 8191 tokens per input.
EMBEDDING_MAX_INPUT_TOKENS = 8191
# The longest token of cl100k_base, a run of spaces, holds 128 bytes, so a text holds at least one token per 128 bytes.
_MAX_TOKEN_BYTES = 128
# Byte-pair encoding takes time that grows with the square of a pretoken's length, and a run of letters, of spaces or
# of punctuation is one pretoken however long it is. Longer runs are tokenized in pieces of this many characters.
_MAX_RUN_CHARS = 256
# Each alternative starts only where its run starts, so a run shorter than the limit is scanned once.
_LONG_RUN = re.compile(
    rf"(?<![^\W\d_])[^\W\d_]{{{_MAX_RUN_CHARS + 1},}}"
    rf"|(?<!\s)\s{{{_MAX_RUN_CHARS + 1},}}"
    rf"|(?<![^\w\s]|_)(?:[^\w\s]|_){{{_MAX_RUN_CHARS + 1},}}"
)

# Values for these keys are credentials; traces and logs must not persist them in cleartext.
TRACING_REDACTED_KEYS = frozenset({"mcp_http_headers"})
TRACING_REDACTED_PLACEHOLDER = "***"
# Logs redact these besides. A desktop tool's stream URL carries the stream's key: its result keeps the URL for the
# platform, which shows the stream, while the node's DEBUG dump of that result must not write it out.
LOG_REDACTED_KEYS = TRACING_REDACTED_KEYS | {"stream_url"}

# Exact types `format_value` returns unchanged. Its generic tail (a pydantic RootModel round trip) gives the same
# value for them, but costs a model build per leaf, and every streamed chunk is a tree of such leaves.
_JSON_SCALAR_TYPES = frozenset({str, int, float, bool, NoneType})


def redact_tracing_keys(value: Any) -> Any:
    """Replace the values of ``TRACING_REDACTED_KEYS`` at any depth, leaving the rest untouched.

    ``format_value`` redacts as it walks a plain dict, but the model and ``to_dict`` branches
    return an already-serialized structure it does not descend into. A per-run credential
    reaches tracing that way - ``tool_params`` is a ``ToolParams`` model, so the header dict sits
    nested inside a single ``model_dump()`` - so those branches redact their result with this.
    """
    if isinstance(value, dict):
        return {
            key: TRACING_REDACTED_PLACEHOLDER if key in TRACING_REDACTED_KEYS else redact_tracing_keys(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple, set)):
        return type(value)(redact_tracing_keys(item) for item in value)
    return value


class TruncationMethod(str, Enum):
    """Enum for text truncation methods."""

    START = "START"
    END = "END"
    MIDDLE = "MIDDLE"


def fits_without_tokenizing(text: str, max_tokens: int) -> bool:
    """Whether the text holds at most max_tokens tokens by its length alone: every token holds at least one byte."""
    return len(text.encode("utf-8")) <= max_tokens


def truncate_text_for_embedding(
    text: str,
    max_tokens: int = EMBEDDING_MAX_INPUT_TOKENS,
    truncation_method: TruncationMethod | str = TruncationMethod.MIDDLE,
    truncation_message: str = "...[truncated for embedding]...",
) -> str:
    """
    Truncate text for embedding models to prevent token limit exceeded errors.

    Tokens are counted with cl100k_base, the encoding of OpenAI's embedding models, from the copy litellm ships, so no
    tokenizer is downloaded. Other providers' tokenizers count differently, so for them max_tokens is an estimate.

    Only the ends of a long text are tokenized, and a run of letters, spaces or punctuation longer than 256
    characters is tokenized in pieces, since tokenizing it whole takes time that grows with the square of its length.
    A cut between pieces can change the count by about a token, so for such runs the count is an estimate.

    Args:
        text: The text to potentially truncate
        max_tokens: Maximum allowed token count (default: 8191, the input limit of OpenAI's embedding models)
        truncation_method: Method to use for truncation (TruncationMethod.START/END/MIDDLE)
        truncation_message: Message to insert when truncating

    Returns:
        Truncated text that fits within max_tokens tokens
    """
    if not text or fits_without_tokenizing(text, max_tokens):
        return text

    encoding = get_default_encoding()
    # Every token holds at most _MAX_TOKEN_BYTES bytes, so a longer text cannot fit and is never tokenized whole.
    if (
        len(text.encode("utf-8")) <= max_tokens * _MAX_TOKEN_BYTES
        and len(_leading_tokens(encoding, text, max_tokens + 1)) <= max_tokens
    ):
        return text

    message_tokens = len(encoding.encode(truncation_message, disallowed_special=()))
    if max_tokens <= message_tokens:
        return _decode_tokens(encoding, _leading_tokens(encoding, text, max_tokens))

    def split(budget: int) -> tuple[int, int]:
        if truncation_method == TruncationMethod.START or truncation_method == "START":
            return 0, budget
        if truncation_method == TruncationMethod.END or truncation_method == "END":
            return budget, 0
        return budget // 2, budget - budget // 2

    budget = max_tokens - message_tokens
    head, tail = split(budget)
    leading = _leading_tokens(encoding, text, head)
    trailing = _trailing_tokens(encoding, text, tail)
    while True:
        head, tail = split(budget)
        truncated = (
            _decode_tokens(encoding, leading[:head])
            + truncation_message
            # The tail window can hold fewer tokens than asked for; a negative start would then drop most of them.
            + _decode_tokens(encoding, trailing[max(len(trailing) - tail, 0) :] if tail else [])
        )
        # Text joined at a cut can tokenize into a few more tokens than its parts did.
        overflow = len(_encode(encoding, truncated)) - max_tokens
        if overflow <= 0 or budget == 0:
            return truncated
        budget = max(budget - overflow, 0)


def _leading_tokens(encoding: "tiktoken.Encoding", text: str, count: int) -> list[int]:
    """The first ``count`` tokens of a text, tokenizing only as much of its start as they need."""
    # A long text is never tokenized whole: the window doubles until it holds more than ``count`` tokens, which a cut
    # at its end cannot change, or the whole text.
    if count <= 0:
        return []
    window, limit = count, _token_window_limit(count)
    while True:
        tokens = _encode(encoding, text[:window])
        if len(tokens) > count or window >= len(text) or window >= limit:
            return tokens[:count]
        window *= 2


def _trailing_tokens(encoding: "tiktoken.Encoding", text: str, count: int) -> list[int]:
    """The last ``count`` tokens of a text, tokenizing only as much of its end as they need."""
    if count <= 0:
        return []
    window, limit = count, _token_window_limit(count)
    while True:
        tokens = _encode(encoding, text[-window:])
        if len(tokens) > count or window >= len(text) or window >= limit:
            return tokens[-count:]
        window *= 2


def _token_window_limit(count: int) -> int:
    """Most characters tokenized to find ``count`` tokens: a window this long holds more than ``count`` tokens."""
    return (count + 1) * _MAX_TOKEN_BYTES


def _encode(encoding: "tiktoken.Encoding", text: str) -> list[int]:
    """Tokenize a text, cutting runs longer than ``_MAX_RUN_CHARS`` into pieces so the time stays linear.

    A text without such runs tokenizes as a whole; a cut can change the count by about a token.
    """
    tokens: list[int] = []
    start = 0
    for run in _LONG_RUN.finditer(text):
        tokens += encoding.encode(text[start : run.start()], disallowed_special=())
        for piece in range(run.start(), run.end(), _MAX_RUN_CHARS):
            tokens += encoding.encode(text[piece : min(piece + _MAX_RUN_CHARS, run.end())], disallowed_special=())
        start = run.end()
    tokens += encoding.encode(text[start:], disallowed_special=())
    return tokens


def _decode_tokens(encoding: "tiktoken.Encoding", tokens: list[int]) -> str:
    # A cut can split a character's bytes; dropping the partial character keeps the text free of replacement marks.
    return encoding.decode_bytes(tokens).decode("utf-8", errors="ignore")


def generate_uuid() -> str:
    """
    Generate a UUID4 string.

    Returns:
        str: A string representation of a UUID4.
    """
    return str(uuid4())


def align_decimal_with_float(a: Any, b: Any) -> tuple[Any, Any]:
    """The two sides of a comparison, an arithmetic operation or a sum, with a finite float beside a Decimal read as
    the decimal it writes.

    A SQL NUMERIC column arrives as a Decimal, which Python compares with a float exactly and refuses to add to one,
    while a float holds the binary value nearest the number written: `Decimal('0.36') <= 0.36` is false. Read through
    its shortest repr, the float is the number its author wrote, `Decimal('0.36')`, and the Decimal keeps every digit
    it has. A NaN or an infinity is left as it is, so arithmetic between a Decimal and one still raises a TypeError,
    and ordering a NaN against a Decimal still raises.
    """
    if isinstance(a, Decimal) and isinstance(b, float) and math.isfinite(b):
        return a, Decimal(float.__repr__(b))
    if isinstance(b, Decimal) and isinstance(a, float) and math.isfinite(a):
        return Decimal(float.__repr__(a)), b
    return a, b


def serialize(obj: Any) -> dict[str, Any]:
    """
    Serialize an object to a JSON-compatible dictionary.

    Args:
        obj (Any): The object to be serialized.

    Returns:
        dict[str, Any]: A dictionary representation of the object, suitable for JSON serialization.
    """
    import jsonpickle

    return loads(jsonpickle.encode(obj, unpicklable=False))


def merge(a: Any, b: Any) -> dict[str, Any]:
    """
    Merge two dictionaries or objects.

    Args:
        a (Any): The first dictionary or object.
        b (Any): The second dictionary or object.

    Returns:
        dict[str, Any]: A new dictionary containing the merged key-value pairs from both inputs.
    """
    return {**a, **b}


def serialize_file(file_obj: Any) -> Any:
    """Serialize a file-like object (BytesIO, bytes) to a JSON-safe dict, as events carry it.

    A file held in memory carries its bytes whole, whatever its size, as base64 ``content`` beside its ``size`` and
    its ``name`` and ``mime_type`` where it has them: whatever receives the event may keep the file from them, and
    leaves them out of an event too large for its transport. A :class:`DiskFile` stays on disk: it serializes to its
    metadata (``name``, ``path``, ``size`` and ``mime_type``), without ``content``.

    Args:
        file_obj: A BytesIO, bytes, DiskFile, or other object to serialize.

    Returns:
        A dict with base64-encoded content and metadata, a DiskFile's metadata, or the original object if not binary.
    """
    if isinstance(file_obj, DiskFile):
        return file_obj.to_dict()
    if isinstance(file_obj, BytesIO):
        name = getattr(file_obj, "name", None)
        content_type = getattr(file_obj, "content_type", None)
        file_bytes = file_obj.getvalue()
        result = {"content": base64.b64encode(file_bytes).decode("utf-8"), "size": len(file_bytes)}
        if name:
            result["name"] = name
        if content_type:
            result["mime_type"] = content_type
        return result
    if isinstance(file_obj, bytes):
        return {"content": base64.b64encode(file_obj).decode("utf-8"), "size": len(file_obj)}
    return file_obj


def serialize_files_in_value(value: Any) -> Any:
    """Recursively walk a value and serialize any BytesIO/bytes objects found in dicts or lists.

    Args:
        value: Any Python value — dicts, lists, BytesIO, bytes, or primitives.

    Returns:
        The same structure with all BytesIO/bytes replaced by JSON-safe dicts.
    """
    if isinstance(value, (BytesIO, bytes, DiskFile)):
        return serialize_file(value)
    if isinstance(value, dict):
        return {k: serialize_files_in_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [serialize_files_in_value(v) for v in value]
    if isinstance(value, tuple):
        return tuple(serialize_files_in_value(v) for v in value)
    if isinstance(value, BaseModel):
        return {k: serialize_files_in_value(getattr(value, k)) for k in value.model_fields}
    return value


def _file_name_for_log(file_obj: Any, index: int | None = None) -> str:
    """Return a log-safe label for a file-like object (name only, never content)."""
    name = getattr(file_obj, "name", None)
    if name:
        return str(name)
    if index is not None:
        return f"file_{index}"
    return "<unnamed file>"


def _log_value_or_redaction(key: str, value: Any) -> Any:
    """The formatted value, or the placeholder when the key names a credential."""
    if key in LOG_REDACTED_KEYS:
        return TRACING_REDACTED_PLACEHOLDER
    return format_value_for_log(value)


def format_value_for_log(value: Any) -> Any:
    """Recursively replace BytesIO/bytes with file names for safe logging.

    Mirrors :func:`serialize_files_in_value` structure but never embeds file content —
    only ``name`` (or a ``file_{i}`` / ``<unnamed file>`` placeholder).

    Values of :data:`LOG_REDACTED_KEYS` are replaced too: the node lifecycle logs render
    a validated input instance and the node's result through here at DEBUG, and those carry
    the same credentials the trace redacts, and a desktop's stream URL, which the trace keeps.
    """
    if isinstance(value, (BytesIO, DiskFile)):
        return _file_name_for_log(value)
    if isinstance(value, bytes):
        return f"<bytes len={len(value)}>"
    if isinstance(value, dict):
        return {k: _log_value_or_redaction(k, v) for k, v in value.items()}
    if isinstance(value, list):
        return [
            _file_name_for_log(item, i) if isinstance(item, (BytesIO, DiskFile)) else format_value_for_log(item)
            for i, item in enumerate(value)
        ]
    if isinstance(value, tuple):
        return tuple(
            _file_name_for_log(item, i) if isinstance(item, (BytesIO, DiskFile)) else format_value_for_log(item)
            for i, item in enumerate(value)
        )
    if isinstance(value, BaseModel):
        data = {k: _log_value_or_redaction(k, getattr(value, k)) for k in type(value).model_fields}
        if value.model_extra:
            data.update({k: _log_value_or_redaction(k, v) for k, v in value.model_extra.items()})
        return data
    return value


def encode_bytes(value: bytes) -> str:
    """
    Encode a bytes object to an encoded string (lossy - for display/tracing).

    Args:
        value (bytes): The bytes object to be encoded.

    Returns:
        str: encoded string representation of the bytes object.
    """
    try:
        return value.decode()
    except UnicodeDecodeError:
        return base64.b64encode(value).decode()


def encode_reversible(value: Any) -> Any:
    """
    Encode a value with reversible markers for round-trip serialization.

    Unlike `encode()`, this function uses special markers (e.g., __bytes__, __bytesio__)
    that allow the original type to be restored during deserialization.

    Use this for checkpoints and other cases where data must be fully restored.

    Args:
        value: The value to be encoded.

    Returns:
        A JSON-serializable representation with type markers.
    """
    if isinstance(value, datetime):
        return {"__datetime__": value.isoformat()}
    if isinstance(value, date):
        return {"__date__": value.isoformat()}
    if isinstance(value, time):
        return {"__time__": value.isoformat()}
    if isinstance(value, timedelta):
        return {"__timedelta__": [value.days, value.seconds, value.microseconds]}
    if isinstance(value, UUID):
        return {"__uuid__": str(value)}
    if isinstance(value, (ipaddress.IPv4Network, ipaddress.IPv6Network)):
        return {"__ip_network__": str(value)}
    # An interface is a subclass of its address class, so it is matched before the address.
    if isinstance(value, (ipaddress.IPv4Interface, ipaddress.IPv6Interface)):
        return {"__ip_interface__": str(value)}
    if isinstance(value, (ipaddress.IPv4Address, ipaddress.IPv6Address)):
        return {"__ip_address__": str(value)}
    if isinstance(value, Enum):
        return value.value
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if isinstance(value, set):
        return {"__set__": list(value)}
    if isinstance(value, BytesIO):
        content = value.getvalue()
        return {
            "__bytesio__": base64.b64encode(content).decode("utf-8"),
            "name": getattr(value, "name", None),
        }
    if isinstance(value, bytes):
        return {"__bytes__": base64.b64encode(value).decode("utf-8")}
    if isinstance(value, Decimal):
        return {"__decimal__": str(value)}
    if hasattr(value, "__dict__"):
        return value.__dict__
    return value


# The keys `encode_reversible` and the checkpoint encoder mark a value with; `decode_reversible` turns them back.
REVERSIBLE_MARKERS = frozenset(
    {
        "__bytesio__",
        "__bytes__",
        "__datetime__",
        "__date__",
        "__time__",
        "__timedelta__",
        "__uuid__",
        "__ip_network__",
        "__ip_interface__",
        "__ip_address__",
        "__set__",
        "__decimal__",
        "__tuple__",
        "__dict_items__",
        "__int__",
        "__float__",
        "__str__",
    }
)


def decode_reversible(dct: dict) -> Any:
    """
    Decode a dictionary with reversible markers back to original types.

    This is the counterpart to `encode_reversible()`. It restores special types
    like bytes, BytesIO, datetime, UUID, etc. from their marker representations.

    Args:
        dct: Dictionary potentially containing type markers.

    Returns:
        The decoded object, or the original dict if no markers found.
    """
    if "__bytesio__" in dct:
        content = base64.b64decode(dct["__bytesio__"])
        bio = BytesIO(content)
        if dct.get("name"):
            bio.name = dct["name"]
        return bio
    if "__bytes__" in dct:
        return base64.b64decode(dct["__bytes__"])
    if "__datetime__" in dct:
        return datetime.fromisoformat(dct["__datetime__"])
    if "__date__" in dct:
        return date.fromisoformat(dct["__date__"])
    if "__time__" in dct:
        return time.fromisoformat(dct["__time__"])
    if "__timedelta__" in dct:
        return timedelta(*dct["__timedelta__"])
    if "__uuid__" in dct:
        return UUID(dct["__uuid__"])
    if "__ip_network__" in dct:
        return ipaddress.ip_network(dct["__ip_network__"])
    if "__ip_interface__" in dct:
        return ipaddress.ip_interface(dct["__ip_interface__"])
    if "__ip_address__" in dct:
        return ipaddress.ip_address(dct["__ip_address__"])
    if "__set__" in dct:
        return set(dct["__set__"])
    if "__decimal__" in dct:
        return Decimal(dct["__decimal__"])
    if "__tuple__" in dct:
        return tuple(dct["__tuple__"])
    if "__dict_items__" in dct:
        return dict(dct["__dict_items__"])
    if "__int__" in dct:
        return int(dct["__int__"])
    if "__float__" in dct:
        return float(dct["__float__"])
    if "__str__" in dct:
        return dct["__str__"].encode().decode("unicode_escape")
    return dct


def encode(value: Any) -> Any:
    """
    Encode a value into a JSON/YAML-serializable format.

    Handles specific object types like Enum, UUID, datetime objects, and other complex types
    to convert them into serializable formats.

    Args:
        value (Any): The value to be encoded.

    Returns:
        Any: A serializable representation of the value.
    """
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, DiskFile):
        return value.to_dict()
    if isinstance(value, (BytesIO, bytes, Exception)) or callable(value):
        return format_value(value)
    return value


class JsonWorkflowEncoder(JSONEncoder):
    """
    A custom JSON encoder for handling specific object types in workflow serialization.

    This encoder extends the default JSONEncoder to provide custom serialization for Enum, UUID,
    and datetime objects.
    """

    def default(self, obj: Any) -> Any:
        """
        Encode the given object into a JSON-serializable format.

        Args:
            obj (Any): The object to be encoded.

        Returns:
            Any: A JSON-serializable representation of the object.

        Raises:
            TypeError: If the object type is not handled by this encoder or the default encoder.
        """
        encoded_value = encode(obj)
        if encoded_value is obj:
            encoded_value = JSONEncoder.default(self, obj)

        return encoded_value


def format_value(
    value: Any,
    skip_format_types: set = None,
    force_format_types: set = None,
    for_tracing: bool = False,
    truncate_limit: int = TRUNCATE_LIST_LIMIT,
    **kwargs,
) -> Any:
    """Format a value for serialization.

    Args:
        value (Any): The value to format.
        skip_format_types (set, optional): Types to skip formatting.
        force_format_types (set, optional): Types to force formatting.
        for_tracing (bool, optional): Whether to format value regarding tracing standard.
        truncate_limit (int): The maximum allowed length for the value; if exceeded, the value will be truncated.
        **kwargs: Additional keyword arguments.

    Returns:
        Any: Formatted value.
    """
    if type(value) in _JSON_SCALAR_TYPES:
        return value

    if skip_format_types is None:
        skip_format_types = set()
    if force_format_types is None:
        force_format_types = set()

    truncate_metadata = {}
    if not isinstance(value, tuple(force_format_types)) and isinstance(
        value, tuple(skip_format_types)
    ):
        return value

    if isinstance(value, BytesIO):
        return getattr(value, "name", None) or encode_bytes(value.getvalue())
    if isinstance(value, bytes):
        return encode_bytes(value)

    path = kwargs.get("path", "")
    if isinstance(value, dict):
        formatted_dict = {}
        for k, v in value.items():
            if for_tracing and k in TRACING_REDACTED_KEYS:
                formatted_dict[k] = TRACING_REDACTED_PLACEHOLDER
                continue
            new_path = f"{path}.{k}" if path else k
            formatted_v = format_value(
                v,
                skip_format_types,
                force_format_types,
                for_tracing,
                path=new_path,
                truncate_limit=truncate_limit,
            )
            formatted_dict[k] = formatted_v
        return formatted_dict

    if (
        for_tracing
        and isinstance(value, list)
        and not isinstance(value, UntruncatedList)
        and len(value) > truncate_limit
    ):
        value = value[:truncate_limit]

    if isinstance(value, (list, tuple, set)):
        formatted_list = []
        for i, v in enumerate(value):
            new_path = f"{path}[{i}]"
            formatted_v = format_value(
                v,
                skip_format_types,
                force_format_types,
                for_tracing,
                path=new_path,
                truncate_limit=truncate_limit,
            )
            formatted_list.append(formatted_v)

        return type(value)(formatted_list)

    from dynamiq.runnables import RunnableResult

    try:
        from dynamiq.nodes.tools.python import PythonInputSchema
    except ImportError:
        python_input_schema_types = ()
    else:
        python_input_schema_types = (PythonInputSchema,)

    if isinstance(value, (RunnableResult, *python_input_schema_types)):
        formatted = value.to_dict(skip_format_types=skip_format_types, force_format_types=force_format_types)
        # `to_dict` formats its own members without `for_tracing`, so redaction has to be reapplied
        # to what it returns - a result carries the node input that may hold the credentials.
        return redact_tracing_keys(formatted) if for_tracing else formatted
    if isinstance(value, BaseModel):
        dict_kwargs = {"for_tracing": for_tracing} if for_tracing else {}
        if hasattr(value, "to_dict"):
            try:
                base_dict = value.to_dict(**dict_kwargs)
            except Exception:
                base_dict = value.to_dict()
        else:
            base_dict = value.model_dump()

        if for_tracing:
            base_dict = redact_tracing_keys(base_dict)

        return base_dict
    if isinstance(value, Exception):
        recoverable = bool(kwargs.get("recoverable"))
        return {
            "message": f"{str(value)}",
            "type": type(value).__name__,
            "recoverable": recoverable,
        }, truncate_metadata
    if callable(value):
        return f"func: {getattr(value, '__name__', str(value))}"

    try:
        return RootModel[type(value)](value).model_dump()
    except PydanticUserError:
        return str(value)


def deep_merge(source: dict, destination: dict) -> dict:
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
                result[key] = deep_merge(value, result[key])
            elif isinstance(value, list) and isinstance(result[key], list):
                result[key] = result[key] + value
            else:
                result[key] = value
        else:
            result[key] = value
    return result


def is_called_from_async_context() -> bool:
    """
    Attempt to detect if the function is being called from an async context.

    Returns:
        bool: True if called from an async context, False otherwise
    """
    try:
        asyncio.get_running_loop()
        frame = inspect.currentframe()
        while frame:
            if frame.f_code.co_flags & inspect.CO_COROUTINE:
                return True
            frame = frame.f_back
        return False
    except Exception:
        return False


def is_coroutine_function(func: Any) -> bool:
    """
    Whether calling ``func`` returns a coroutine, answered as ``asyncio.iscoroutinefunction`` did.

    ``inspect.iscoroutinefunction`` misses callables marked only with asyncio's ``_is_coroutine`` flag, such as
    Cython-compiled ``async def`` methods. ``asyncio.iscoroutinefunction`` also accepts those, but it is deprecated
    from Python 3.14, so this keeps its answer without calling it.

    Args:
        func (Any): Callable to check.

    Returns:
        bool: True if calling ``func`` returns a coroutine.
    """
    marker = getattr(asyncio.coroutines, "_is_coroutine", None)
    return inspect.iscoroutinefunction(func) or (marker is not None and getattr(func, "_is_coroutine", None) is marker)


def clear_annotation(annotation: Any) -> Any:
    """
    Returns the first non-None type if the annotation allows multiple types;
    otherwise, returns the annotation itself.

    Args:
        annotation (Any): Provided annotation.

    Returns:
        Any: Cleared annotation.
    """
    if get_origin(annotation) in (Union, UnionType):
        first_non_none = next((t for t in get_args(annotation) if t is not NoneType), None)
        return first_non_none
    return annotation


def orjson_encode(obj: Any) -> Any:
    """
    orjson-compatible default function that replicates dynamiq JsonWorkflowEncoder behavior.
    """
    encoded_value = encode(value=obj)
    if encoded_value is obj:
        try:
            formatted_value, _ = format_value(obj)
            return formatted_value
        except Exception:
            return str(obj)
    else:
        return encoded_value
