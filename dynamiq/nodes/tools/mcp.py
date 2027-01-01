import asyncio
import base64
import binascii
import hashlib
import io
import json
import keyword
import mimetypes
import os
import re
import threading
import time
import weakref
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import field
from enum import Enum
from types import GenericAlias
from typing import Any, ForwardRef, Literal, Union
from urllib.parse import unquote, urlparse, urlsplit

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, create_model, model_validator

from dynamiq.checkpoints.types import RunPausedException
from dynamiq.connections import MCPSse, MCPStdio, MCPStreamableHTTP
from dynamiq.connections.connections import merge_mcp_http_headers
from dynamiq.executors.context import ContextAwareThreadPoolExecutor
from dynamiq.nodes import NodeGroup
from dynamiq.nodes.agents.exceptions import ToolExecutionException
from dynamiq.nodes.agents.hooks.core import current_hook_ctx, current_tool_call_id, sanitize_tool_name
from dynamiq.nodes.node import ConnectionNode, Node, _execution_deadline, ensure_config
from dynamiq.nodes.tools.human_feedback import (
    Answer,
    HFStreamingInputEventMessageData,
    HFStreamingOutputEventMessageData,
    HumanFeedbackAction,
    Question,
    QuestionOption,
    answers_an_elicitation,
)
from dynamiq.nodes.tools.utils import sanitize_filename
from dynamiq.runnables import RunnableConfig
from dynamiq.types.cancellation import CanceledException, check_cancellation
from dynamiq.types.mocking import MockConfig
from dynamiq.types.streaming import (
    InputStreamingTimeoutError,
    StreamingConfig,
    StreamingEntitySource,
    StreamingEventMessage,
)
from dynamiq.utils import is_called_from_async_context
from dynamiq.utils.files import MAX_TOOL_RESULT_FILES
from dynamiq.utils.logger import logger

try:  # Python 3.11+ exposes ExceptionGroup as a builtin
    from builtins import BaseExceptionGroup
except ImportError:  # Python 3.10 relies on the backport (a transitive dependency of anyio/mcp)
    from exceptiongroup import BaseExceptionGroup


def flatten_exception_group(exc: BaseException) -> list[BaseException]:
    """Recursively flatten a (possibly nested) ExceptionGroup into its leaf exceptions."""
    if isinstance(exc, BaseExceptionGroup):
        return [leaf for sub in exc.exceptions for leaf in flatten_exception_group(sub)]
    return [exc]


def format_exception(exc: BaseException) -> str:
    """Render an exception as a readable string, unwrapping anyio/asyncio TaskGroup ExceptionGroups.

    The MCP client runs its transports inside anyio task groups, so transport failures surface as an
    ExceptionGroup whose ``str()`` is the opaque "unhandled errors in a TaskGroup (N sub-exceptions)".
    This unwraps the group to its leaf errors so the real cause is visible in logs and tool errors.
    """
    leaves = flatten_exception_group(exc)
    return "; ".join(f"{type(leaf).__name__}: {leaf}" for leaf in leaves)


NONE_TYPE = type(None)

JSON_SCHEMA_TYPE_MAPPING: dict[str, Any] = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
    "object": dict[str, Any],
    "array": list[Any],
    "null": NONE_TYPE,
}

# Names that cannot be used directly as Pydantic field names: they shadow BaseModel
# attributes/methods (e.g. model_config, model_dump, schema, copy) and either break
# create_model or silently override model internals.
RESERVED_FIELD_NAMES = frozenset(dir(BaseModel))


def is_safe_field_name(name: str) -> bool:
    """Whether a JSON Schema property name can be used as-is as a Pydantic field name."""
    return name.isidentifier() and not keyword.iskeyword(name) and name not in RESERVED_FIELD_NAMES


def make_safe_field_name(name: str, used: set[str]) -> str:
    """Derive a unique, valid Python field name for an unsafe JSON Schema property name."""
    candidate = "".join(char if char.isalnum() else "_" for char in name).strip("_")
    if not candidate or candidate[0].isdigit() or not is_safe_field_name(candidate):
        candidate = f"field_{candidate}".rstrip("_")
    base = candidate
    index = 1
    while candidate in used:
        candidate = f"{base}_{index}"
        index += 1
    return candidate


def rename_keys_recursive(data: dict[str, Any] | list[Any], key_map: dict[str, str]) -> Any:
    """
    Recursively renames keys in a nested dictionary based on a provided key mapping.
    """
    if isinstance(data, dict):
        return {key_map.get(key, key): rename_keys_recursive(value, key_map) for key, value in data.items()}
    elif isinstance(data, list):
        return [rename_keys_recursive(item, key_map) for item in data]
    return data


def extract_text_from_mcp_content(content: list[Any]) -> str:
    """Join the text of the TextContent blocks in an MCP result's content list."""
    return "\n".join(block.text for block in content if getattr(block, "type", None) == "text")


# Python's own table: the host's MIME database would give the same file another extension on another machine.
_MIME_TYPES = mimetypes.MimeTypes()
# A MIME type as RFC 6838 writes one, lowercased: a type and a subtype, each a letter or digit and up to 126 more.
_MIME_TYPE = re.compile(r"[a-z0-9][a-z0-9!#$&^_.+-]{0,126}/[a-z0-9][a-z0-9!#$&^_.+-]{0,126}")
# A result's files are decoded in memory, each beside its base64: one may hold 32 MiB, and all of them 64 MiB.
_MAX_FILE_BYTES = 32 << 20
_MAX_RESULT_BYTES = 64 << 20
# The longest a tool's folder is: as long as a function name may be.
_MAX_FOLDER_CHARS = 64
# The most the model reads of each detail of a resource link: its name, its URI and its MIME type.
_MAX_LINK_DETAIL_CHARS = 200


def _content_type(mime_type: str | None, name: str) -> str:
    """A resource's MIME type, lowercased and without its parameters. One that does not read as type/subtype counts
    as none: the file's name decides, else application/octet-stream."""
    mime_type = (mime_type or "").split(";", 1)[0].strip().lower()
    if _MIME_TYPE.fullmatch(mime_type):
        return mime_type
    return _MIME_TYPES.guess_type(name)[0] or "application/octet-stream"


def _extension(mime_type: str) -> str:
    """A file extension for a MIME type: the table's, else its subtype's letters and digits, else .bin."""
    known = _MIME_TYPES.guess_extension(mime_type)
    if known:
        return known
    subtype = mime_type.partition("/")[2].split("+", 1)[0].removeprefix("x-")
    letters = re.sub(r"[^a-z0-9]", "", subtype)
    return f".{letters}" if letters else ".bin"


def _uri_file_name(uri: Any) -> str:
    """The last path segment of a URI, URL-decoded, as the base name ``sanitize_filename`` keeps of it."""
    segment = unquote(urlsplit(str(uri)).path.rsplit("/", 1)[-1])
    return sanitize_filename(re.split(r"[/\\]", segment)[-1])


def _decoded_size(data: str) -> int:
    """How many bytes base64 holds, read from its length alone."""
    return len(data) * 3 // 4 - data[-2:].count("=")


def _decode(data: str) -> bytes | None:
    """The bytes of strict base64, whitespace aside; None for anything else."""
    try:
        return base64.b64decode(re.sub(r"\s+", "", data), validate=True)
    except (binascii.Error, ValueError):
        return None


def _one_line(value: Any) -> str:
    """A server's words as the model reads them within a line: each run of whitespace one space, and cut."""
    return " ".join(str(value).split())[:_MAX_LINK_DETAIL_CHARS]


def _text_of(block: Any) -> str | None:
    """What the model reads of a block that carries no file: its text, a text resource's, or a resource link."""
    kind = getattr(block, "type", None)
    if kind == "text":
        return block.text
    if kind == "resource":
        return getattr(block.resource, "text", None)
    if kind == "resource_link":
        size = f"{block.size} bytes" if block.size is not None else None
        details = [_one_line(detail) for detail in (block.uri, block.mimeType, size) if detail is not None]
        return f"Linked resource {_one_line(block.name)}: " + ", ".join(detail for detail in details if detail)
    return None


def _named_file(raw: bytes, mime_type: str | None, name: str, folder: str, number: int, taken: set[str]) -> io.BytesIO:
    """A file for the files channel, in its tool's folder. Unnamed, it is named by the tool and its place among the
    result's files; a name taken already gets that place as a suffix, or the next one free."""
    content_type = _content_type(mime_type, name)
    stem, extension = os.path.splitext(name) if name else (f"{folder}-{number}", _extension(content_type))
    path, suffix = f"mcp/{folder}/{stem}{extension}", number
    while path in taken:
        path = f"mcp/{folder}/{stem}-{suffix}{extension}"
        suffix += 1
    taken.add(path)
    file = io.BytesIO(raw)
    file.name = path
    file.content_type = content_type
    return file


def read_mcp_content(content: list[Any], tool_name: str) -> tuple[str, list[io.BytesIO], list[dict[str, Any]]]:
    """Read an MCP result's content blocks.

    Returns the text for the model (text blocks, text resources and a line for each resource link), the
    images, audio and blob resources as files, and the blocks dumped as JSON values (a run's trace is written
    as JSON) with each file's base64 replaced by its size. The files reach the events as files; the dump, which
    ``raw_response`` keeps, holds no second copy of their bytes.

    The files go in a folder of the tool's own, ``mcp/<tool>/``, never at the root of the workspace, where a
    server could name a file the shell or Python runs; a blob resource is named by the last segment of its URI.
    A file past 32 MiB, one that would take the result's files past 64 MiB, and one whose base64 is not valid
    are left out undecoded, and the text says so. A result keeps its first 100 files: those after them are left out
    undecoded too, and the text counts them.
    """
    folder = sanitize_tool_name(tool_name)[:_MAX_FOLDER_CHARS] or "mcp"
    texts: list[str] = []
    files: list[io.BytesIO] = []
    dumped: list[dict[str, Any]] = []
    taken: set[str] = set()
    total = left_out = 0
    for index, block in enumerate(content, start=1):
        dump = block.model_dump(mode="json", exclude_none=True)
        dumped.append(dump)
        kind = getattr(block, "type", None)
        resource = getattr(block, "resource", None)
        if kind in ("image", "audio"):
            holder, key, mime_type, name = dump, "data", block.mimeType, ""
        elif kind == "resource" and getattr(resource, "blob", None) is not None:
            holder, key, mime_type, name = dump["resource"], "blob", resource.mimeType, _uri_file_name(resource.uri)
        else:
            text = _text_of(block)
            if text is not None:
                texts.append(text)
            continue
        size = _decoded_size(holder[key])
        if len(files) >= MAX_TOOL_RESULT_FILES:
            holder[key] = f"<{size} bytes, left out>"
            left_out += 1
            continue
        if size > _MAX_FILE_BYTES or total + size > _MAX_RESULT_BYTES:
            holder[key] = f"<{size} bytes, too large>"
            texts.append(
                f"Content {index} ({kind}) is {size} bytes, past what a result may carry "
                f"({_MAX_FILE_BYTES >> 20} MiB a file, {_MAX_RESULT_BYTES >> 20} MiB in all), and was left out."
            )
            continue
        raw = _decode(holder[key])
        holder[key] = "<not valid base64>" if raw is None else f"<{len(raw)} bytes>"
        if raw is None:
            texts.append(f"Content {index} ({kind}) is not valid base64 and was left out.")
            continue
        total += len(raw)
        files.append(_named_file(raw, mime_type, name, folder, len(files) + 1, taken))
    if left_out:
        more = "1 more file was" if left_out == 1 else f"{left_out:,} more files were"
        texts.append(f"{more} left out, past the {MAX_TOOL_RESULT_FILES} files a result may carry.")
    return "\n".join(texts), files, dumped


def get_json_schema_definitions(schema: dict[str, Any]) -> dict[str, Any]:
    definitions: dict[str, Any] = {}
    for key in ("$defs", "definitions"):
        value = schema.get(key)
        if isinstance(value, dict):
            definitions.update(value)
    return definitions


def make_model_name(name: str | None, fallback: str = "MCPToolSchema") -> str:
    if not name:
        return fallback
    parts = [part for part in "".join(char if char.isalnum() else " " for char in name).title().split() if part]
    model_name = "".join(parts)
    if not model_name or model_name[0].isdigit():
        return fallback
    return model_name


def get_union_type(types: list[Any]) -> Any:
    unique_types = []
    for type_ in types:
        if type_ not in unique_types:
            unique_types.append(type_)
    if not unique_types:
        return Any
    if len(unique_types) == 1:
        return unique_types[0]
    return Union[tuple(unique_types)]


def get_literal_type(values: list[Any]) -> Any:
    return Literal[tuple(values)]


def get_list_annotation(item_type: Any) -> Any:
    return GenericAlias(list, (item_type,))


def get_dict_annotation(value_type: Any) -> Any:
    return GenericAlias(dict, (str, value_type))


def resolve_json_schema_ref(ref: str, definitions: dict[str, Any]) -> dict[str, Any]:
    prefix = "#/$defs/"
    definitions_prefix = "#/definitions/"
    if ref.startswith(prefix):
        value = definitions.get(ref.removeprefix(prefix))
        return value if isinstance(value, dict) else {}
    if ref.startswith(definitions_prefix):
        value = definitions.get(ref.removeprefix(definitions_prefix))
        return value if isinstance(value, dict) else {}
    return {}


class _SchemaModelBuilder:
    """Builds a Pydantic model from an MCP tool's JSON Schema, with support for recursive ``$ref``s.

    Object schemas are memoized by their canonical content, so a cyclic reference (direct, mutual,
    or via ``allOf``) resolves to a shared model through a forward reference that is later completed
    with ``model_rebuild``. The resolution namespace is assembled here rather than read from
    ``sys.modules``, so it cannot suffer the cross-tool clobbering that previously surfaced as
    ``name 'Optional' is not defined``.
    """

    def __init__(self, definitions: dict[str, Any]) -> None:
        self._definitions = definitions
        self._models_by_key: dict[str, type[BaseModel]] = {}
        self._name_by_key: dict[str, str] = {}
        self._building: set[str] = set()
        self._namespace: dict[str, Any] = {}
        self._used_names: set[str] = set()

    @staticmethod
    def _schema_key(schema: dict[str, Any]) -> str:
        return json.dumps(schema, sort_keys=True, default=str)

    def _unique_name(self, hint: str) -> str:
        name = make_model_name(hint)
        candidate = name
        index = 1
        while candidate in self._used_names:
            candidate = f"{name}{index}"
            index += 1
        self._used_names.add(candidate)
        return candidate

    def _merge_all_of(self, members: list[Any]) -> dict[str, Any]:
        """Shallow-merge the subschemas of an ``allOf`` into a single schema dict (intersection)."""
        merged: dict[str, Any] = {}
        merged_properties: dict[str, Any] = {}
        merged_required: list[Any] = []
        for member in members:
            if not isinstance(member, dict):
                continue
            ref = member.get("$ref")
            if isinstance(ref, str):
                member = resolve_json_schema_ref(ref, self._definitions)
            properties = member.get("properties")
            if isinstance(properties, dict):
                merged_properties.update(properties)
            required = member.get("required")
            if isinstance(required, list):
                merged_required.extend(required)
            for key, value in member.items():
                if key not in ("properties", "required", "$ref", "allOf"):
                    merged.setdefault(key, value)
        if merged_properties:
            merged["properties"] = merged_properties
            merged["type"] = "object"
        if merged_required:
            merged["required"] = merged_required
        return merged

    def _type_for(self, prop: dict[str, Any], name: str) -> Any:
        ref = prop.get("$ref")
        if isinstance(ref, str):
            resolved = resolve_json_schema_ref(ref, self._definitions)
            if not resolved:
                logger.warning(f"MCP tool schema: could not resolve $ref '{ref}'; falling back to a permissive type.")
                return Any
            prop = resolved

        enum_values = prop.get("enum")
        if isinstance(enum_values, list) and enum_values:
            return get_literal_type(enum_values)

        schema_all_of = prop.get("allOf")
        if isinstance(schema_all_of, list) and schema_all_of:
            return self._type_for(self._merge_all_of(schema_all_of), name)

        schema_options = prop.get("anyOf") or prop.get("oneOf")
        if isinstance(schema_options, list):
            return get_union_type([self._type_for(o, name) for o in schema_options if isinstance(o, dict)])

        schema_type = prop.get("type")
        if isinstance(schema_type, list):
            return get_union_type(
                [self._type_for({**prop, "type": type_}, name) for type_ in schema_type if isinstance(type_, str)]
            )

        if schema_type == "object" or prop.get("properties"):
            if prop.get("properties"):
                return self._object_model(prop, name)
            additional_props = prop.get("additionalProperties")
            if isinstance(additional_props, dict):
                return get_dict_annotation(self._type_for(additional_props, f"{name}Value"))
            return dict[str, Any]

        if schema_type == "array":
            items = prop.get("items", {})
            item_schema = items if isinstance(items, dict) else {}
            return get_list_annotation(self._type_for(item_schema, f"{name}Item"))

        return JSON_SCHEMA_TYPE_MAPPING.get(schema_type, Any)

    def _object_model(self, schema: dict[str, Any], name_hint: str) -> Any:
        definitions = get_json_schema_definitions(schema)
        if definitions:
            self._definitions = {**self._definitions, **definitions}

        key = self._schema_key(schema)
        if key in self._models_by_key:
            return self._models_by_key[key]
        if key in self._building:
            return ForwardRef(self._name_by_key[key])  # close the cycle with a forward reference

        title = schema.get("title")
        model_name = self._unique_name(title if isinstance(title, str) else name_hint)
        return self._register(schema, key, model_name)

    def _register(self, schema: dict[str, Any], key: str, model_name: str) -> type[BaseModel]:
        self._name_by_key[key] = model_name
        self._used_names.add(model_name)
        self._building.add(key)
        model = self._build_model(schema, model_name)
        self._building.discard(key)
        self._models_by_key[key] = model
        self._namespace[model_name] = model
        return model

    def _build_model(self, schema: dict[str, Any], model_name: str) -> type[BaseModel]:
        required = schema.get("required", [])
        required_fields = set(required if isinstance(required, list) else [])
        properties = schema.get("properties", {})
        if not isinstance(properties, dict):
            properties = {}

        fields: dict[str, tuple[Any, Any]] = {}
        used_field_names: set[str] = set()
        for name, prop in properties.items():
            if not isinstance(prop, dict):
                continue
            field_type = self._type_for(prop, name)
            default = ... if name in required_fields else prop.get("default", None)
            if name not in required_fields:
                field_type = get_union_type([field_type, NONE_TYPE])

            raw_description = prop.get("description")
            description = raw_description if isinstance(raw_description, str) else None
            enum_values = prop.get("enum")
            if isinstance(enum_values, list) and enum_values:
                enum_description = f" Allowed values: {', '.join(map(str, enum_values))}."
                description = (description or "").rstrip() + enum_description

            if is_safe_field_name(name) and name not in used_field_names:
                field_name = name
                alias = None
            else:
                field_name = make_safe_field_name(name, used_field_names)
                alias = name
            used_field_names.add(field_name)

            fields[field_name] = (field_type, Field(default, description=description, alias=alias))

        return create_model(
            model_name,
            __config__=ConfigDict(populate_by_name=True, protected_namespaces=()),
            **fields,
        )

    def _resolve_to_object_schema(self, schema: dict[str, Any]) -> dict[str, Any]:
        """Follow a root-level $ref / allOf chain to the effective object schema with properties."""
        seen: set[str] = set()
        while isinstance(schema, dict) and not schema.get("properties"):
            ref = schema.get("$ref")
            if isinstance(ref, str) and ref not in seen:
                seen.add(ref)
                schema = resolve_json_schema_ref(ref, self._definitions)
                continue
            all_of = schema.get("allOf")
            if isinstance(all_of, list) and all_of:
                schema = self._merge_all_of(all_of)
                continue
            break
        return schema

    def build(self, schema_dict: dict[str, Any], model_name: str) -> type[BaseModel]:
        self._definitions = {**self._definitions, **get_json_schema_definitions(schema_dict)}
        # A root defined purely through $ref/allOf composition is resolved to its object schema so its
        # properties are not lost. The root keeps its requested name; nested models derive theirs.
        root_schema = self._resolve_to_object_schema(schema_dict)
        root = self._register(root_schema, self._schema_key(root_schema), model_name)
        # Complete every forward reference (recursive models) against the namespace built above.
        for model in self._namespace.values():
            model.model_rebuild(force=True, _types_namespace=self._namespace)
        return root


def resolve_root_object_schema(
    schema_dict: dict[str, Any], definitions: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Resolve a root defined purely through $ref/allOf composition to the object schema it stands for.

    This is the same resolution `create_input_schema_from_json_schema` applies before building the
    model, exposed for callers that need to inspect or rewrite the properties the model is built
    from. The result carries no `$defs` of its own, so pass the original definitions alongside it.
    """
    builder = _SchemaModelBuilder(dict(definitions or {}))
    builder._definitions = {**builder._definitions, **get_json_schema_definitions(schema_dict)}
    return builder._resolve_to_object_schema(schema_dict)


MCP_HTTP_HEADERS_FIELD = "mcp_http_headers"
MCP_HTTP_HEADERS_EXTRA_KEY = "is_mcp_http_headers"
MCP_HTTP_HEADERS_SCHEMA_EXTRA = {"is_accessible_to_agent": False, MCP_HTTP_HEADERS_EXTRA_KEY: True}


def is_mcp_http_headers_field(field: Any) -> bool:
    """True when this is Dynamiq's hidden per-call HTTP header field, not a tool argument."""
    extra = getattr(field, "json_schema_extra", None)
    return isinstance(extra, dict) and extra.get(MCP_HTTP_HEADERS_EXTRA_KEY) is True


def split_mcp_http_headers(input_data: BaseModel) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Split Dynamiq HTTP headers off the payload that will be sent as MCP tool arguments.

    Only the arguments the caller set are sent. An optional argument left out stays absent rather
    than going out as ``null``, which servers that validate their input schema reject.
    """
    input_dict = input_data.model_dump(by_alias=True, exclude_unset=True)
    field = type(input_data).model_fields.get(MCP_HTTP_HEADERS_FIELD)
    if field is None or not is_mcp_http_headers_field(field):
        return input_dict, None
    headers = input_dict.pop(MCP_HTTP_HEADERS_FIELD, None)
    return input_dict, headers or None


def attach_mcp_http_headers_field(model: type[BaseModel]) -> type[BaseModel]:
    """Add a hidden ``mcp_http_headers`` field unless the MCP tool already declares that name."""
    if MCP_HTTP_HEADERS_FIELD in model.model_fields:
        return model
    return create_model(
        model.__name__,
        __base__=model,
        mcp_http_headers=(
            dict[str, Any] | None,
            Field(
                default=None,
                description="HTTP headers for this MCP request. Not forwarded as a tool argument.",
                json_schema_extra=dict(MCP_HTTP_HEADERS_SCHEMA_EXTRA),
            ),
        ),
    )


MCP_ELICITATION_FIELD = "mcp_elicitation_enabled"
MCP_ELICITATION_EXTRA_KEY = "is_mcp_elicitation_enabled"
MCP_ELICITATION_SCHEMA_EXTRA = {"is_accessible_to_agent": False, MCP_ELICITATION_EXTRA_KEY: True}


def is_mcp_elicitation_field(field: Any) -> bool:
    """True when this is Dynamiq's hidden per-call elicitation switch, not a tool argument."""
    extra = getattr(field, "json_schema_extra", None)
    return isinstance(extra, dict) and extra.get(MCP_ELICITATION_EXTRA_KEY) is True


def split_mcp_call_settings(input_data: BaseModel) -> tuple[dict[str, Any], dict[str, Any] | None, bool | None]:
    """Split Dynamiq's per-call settings off the payload that will be sent as MCP tool arguments.

    Returns the arguments, the HTTP headers, and whether this call may ask the person (``None`` when the
    caller left it to the tool's ``elicitation_enabled``).
    """
    input_dict, headers = split_mcp_http_headers(input_data)
    field = type(input_data).model_fields.get(MCP_ELICITATION_FIELD)
    if field is None or not is_mcp_elicitation_field(field):
        return input_dict, headers, None
    return input_dict, headers, input_dict.pop(MCP_ELICITATION_FIELD, None)


def attach_mcp_elicitation_field(model: type[BaseModel]) -> type[BaseModel]:
    """Add a hidden ``mcp_elicitation_enabled`` field unless the MCP tool already declares that name."""
    if MCP_ELICITATION_FIELD in model.model_fields:
        return model
    return create_model(
        model.__name__,
        __base__=model,
        mcp_elicitation_enabled=(
            bool | None,
            Field(
                default=None,
                description=(
                    "Whether this call may ask the person to answer what the MCP server asks (elicitation). "
                    "Overrides the tool's elicitation_enabled for one call. Not forwarded as a tool argument."
                ),
                json_schema_extra=dict(MCP_ELICITATION_SCHEMA_EXTRA),
            ),
        ),
    )


def create_input_schema_from_json_schema(
    schema_dict: dict[str, Any], model_name: str = "MCPToolSchema", definitions: dict[str, Any] | None = None
) -> type[BaseModel]:
    """Create a Pydantic input-schema model from an MCP tool's JSON Schema.

    The builder is shared with non-MCP tools (Composio builds its schemas here too), so the
    hidden ``mcp_http_headers`` field is attached by ``MCPTool.get_input_schema`` instead of
    here: only MCP tools have a transport that honours it.
    """
    return _SchemaModelBuilder(dict(definitions or {})).build(schema_dict, model_name)


class ServerMetadata(BaseModel):
    id: str | None = None
    name: str | None = None
    description: str | None = None

    model_config = ConfigDict(extra="allow")


ELICITATION_ENABLED_DESCRIPTION = (
    "Ask the person to answer what the MCP server asks before it acts (form elicitation), such as an approval. A call "
    "then goes out as a 2026-07-28 request that declares form elicitation, which needs a streamable HTTP server of "
    "that revision. Each form is put to the person on the run's input stream (the agent's, or the tool's own), and "
    "the call is sent again with their answer. A run without an input stream calls as before."
)
CLIENT_NAME_DESCRIPTION = (
    "The name this client gives the MCP server. A server may show it to the person, as Google Workspace's servers do "
    "in an approval question. The MCP SDK's default when unset."
)

# The revision in which every request carries its client's capabilities. A stateless server forgets what an
# initialize handshake declared, so only a call that declares form elicitation itself is asked to wait for a person.
STATELESS_PROTOCOL_VERSION = "2026-07-28"
# Rounds of answers one call may take before it is given up, so a server that keeps asking never holds a run.
MAX_ELICITATION_ROUNDS = 3
INPUT_REQUIRED = "input_required"
ELICITATION_CREATE = "elicitation/create"
# A header value MCP carries Base64-encoded between these markers, when it is not plain visible ASCII.
HEADER_BASE64_PREFIX = "=?base64?"
HEADER_BASE64_SUFFIX = "?="


class ElicitationAction(str, Enum):
    """How the client answers an elicitation: with the form's content, or without any."""

    ACCEPT = "accept"
    DECLINE = "decline"
    CANCEL = "cancel"


class StatelessCallResult(BaseModel):
    """A ``tools/call`` result of the 2026-07-28 revision: the call's result, or a request for input first.

    With ``input_required`` the server ran nothing: it asks for ``inputRequests`` and takes the call again with
    the answers and ``requestState`` (multi round-trip requests). Other fields are those of ``CallToolResult``.
    """

    model_config = ConfigDict(extra="allow")

    resultType: Literal["complete", "input_required"] = "complete"
    inputRequests: dict[str, Any] | None = None
    requestState: str | None = None

    def call_tool_result(self) -> Any:
        """The complete result as the SDK's ``CallToolResult``."""
        from mcp.types import CallToolResult  # deferred: the MCP SDK loads a web server stack, which takes 0.3 s

        return CallToolResult.model_validate(self.model_dump(exclude={"resultType", "inputRequests", "requestState"}))


class MCPElicitationQuestion(Question):
    """A question an MCP server asks through elicitation, put to the person as the server words it.

    The server decides how many choices it offers, so the two to four of an agent's own questions do not apply.
    """

    @model_validator(mode="after")
    def validate_options(self):
        if not self.options:
            raise ValueError("A question of an MCP server needs at least one choice.")
        return self


class MCPElicitationChoice(BaseModel):
    """One choice the server offers: the value it takes back, and its label, shown to the person as it is."""

    value: str
    label: str


class MCPElicitationServer(BaseModel):
    """The MCP server that asks: the node that lists its tools, and the host it answers on."""

    id: str | None = None
    name: str | None = None
    host: str | None = None


class MCPElicitation(BaseModel):
    """What a client needs to show a server's questions as the server's: who asks, for which tool, and the value
    behind each label, by question id."""

    server: MCPElicitationServer
    tool: str
    choices: dict[str, list[MCPElicitationChoice]]


class MCPElicitationEventMessageData(HFStreamingOutputEventMessageData):
    """A human-feedback question an MCP server asks. ``request_id`` stays the same for the same question of the same
    call, also when the call runs again after a resume."""

    questions: list[MCPElicitationQuestion]
    request_id: str
    elicitation: MCPElicitation


class MCPElicitationEventMessage(StreamingEventMessage):
    data: MCPElicitationEventMessageData


class FormField(BaseModel):
    """A single-select field of a form elicitation, with its choices as the server labels them."""

    name: str
    title: str | None = None
    choices: list[MCPElicitationChoice]


def read_form_fields(requested_schema: Any) -> list[FormField] | None:
    """The fields of a form elicitation's ``requestedSchema``, each a single choice among labelled values.

    Returns ``None`` when the form cannot be put to a person as choices: a field that takes text, a number, a
    boolean or several values, a value that is not text, or two choices with one label.
    """
    properties = requested_schema.get("properties") if isinstance(requested_schema, dict) else None
    if not isinstance(properties, dict) or not properties:
        return None
    fields = []
    for name, schema in properties.items():
        if not isinstance(schema, dict):
            return None
        if isinstance(schema.get("enum"), list):
            values = schema["enum"]
            names = schema.get("enumNames")
            labels = names if isinstance(names, list) and len(names) == len(values) else values
        elif isinstance(schema.get("oneOf"), list):
            values = [option.get("const") if isinstance(option, dict) else None for option in schema["oneOf"]]
            labels = [
                option.get("title", option.get("const")) if isinstance(option, dict) else None
                for option in schema["oneOf"]
            ]
        else:
            return None
        all_text = all(isinstance(item, str) for item in [*values, *labels])
        if not values or not all_text or len(set(labels)) != len(labels):
            return None
        title = schema.get("title")
        fields.append(
            FormField(
                name=name,
                title=title if isinstance(title, str) else None,
                choices=[MCPElicitationChoice(value=value, label=label) for value, label in zip(values, labels)],
            )
        )
    return fields


def form_answer(fields: list[tuple[str, FormField]], answers: list[Answer]) -> dict[str, Any]:
    """The elicitation result for the person's answers to a form's questions, given as ``(question id, field)``.

    Only one of the labels offered, picked for every field, accepts the form, with the value behind each label.
    Anything else (no answer, words of their own, a label that was not offered) cancels it, which a server takes
    as a refusal: an action nobody chose never runs.
    """
    by_question = {answer.question_id: answer for answer in answers}
    content = {}
    for question_id, form_field in fields:
        answer = by_question.get(question_id)
        if answer is None or answer.custom_text or len(answer.selected) != 1:
            return {"action": ElicitationAction.CANCEL.value}
        value = next((choice.value for choice in form_field.choices if choice.label == answer.selected[0]), None)
        if value is None:
            return {"action": ElicitationAction.CANCEL.value}
        content[form_field.name] = value
    return {"action": ElicitationAction.ACCEPT.value, "content": content}


# The agent owns these answers so a fresh tool instance can continue a paused call. Standalone calls
# have no checkpointed call ID and must always ask for themselves.
current_mcp_answers: ContextVar[dict[str, dict[str, Any]] | None] = ContextVar("mcp_answers", default=None)


def elicitation_request_id(*parts: Any) -> str:
    """An id that is the same for the same question of the same call, as when the call runs again after a resume,
    and differs once anything the person is shown or the call would do differs."""
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


def mcp_header_value(value: str) -> str:
    """The value as an MCP header carries it: as it is when it is plain visible ASCII, else Base64-encoded between the
    sentinel markers, as is a plain value that looks encoded."""
    plain = value == value.strip() and all(" " <= char <= "~" for char in value)
    if plain and not (value.startswith(HEADER_BASE64_PREFIX) and value.endswith(HEADER_BASE64_SUFFIX)):
        return value
    return f"{HEADER_BASE64_PREFIX}{base64.b64encode(value.encode()).decode()}{HEADER_BASE64_SUFFIX}"


def stop_unless_still_wanted(config: RunnableConfig) -> None:
    """Raise when the call should not act on the person's answer any more: the run was canceled, or the node running
    the call timed out while the person decided and its run went on without it."""
    check_cancellation(config)
    deadline = _execution_deadline.get()
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("The tool timed out while the person decided, so their answer was not acted on.")


def refused_unread(error: BaseException) -> bool:
    """Whether an MCP server turned a request away before reading it: an HTTP 4xx, or the SDK's ``Session
    terminated`` for a 404. A server older than 2026-07-28 does so with a call that opens no session."""
    import httpx  # deferred, as the MCP SDK is
    from mcp.shared.exceptions import McpError  # deferred: the MCP SDK loads a web server stack

    if isinstance(error, BaseExceptionGroup):
        return bool(error.exceptions) and all(refused_unread(inner) for inner in error.exceptions)
    if isinstance(error, httpx.HTTPStatusError):
        return 400 <= error.response.status_code < 500
    return isinstance(error, McpError) and error.error.message == "Session terminated"


def mcp_client_info(client_name: str | None) -> Any:
    """The ``Implementation`` an MCP server is told this client is, or ``None`` for the MCP SDK's default."""
    if client_name is None:
        return None
    from mcp.client.session import DEFAULT_CLIENT_INFO  # deferred: the MCP SDK loads a web server stack

    return DEFAULT_CLIENT_INFO.model_copy(update={"name": client_name})


def input_stream_of(node: Node, config: RunnableConfig) -> StreamingConfig | None:
    """The node's streaming config for this run when it takes input, else ``None``."""
    streaming = getattr(config.nodes_override.get(node.id), "streaming", None) or node.streaming
    return streaming if streaming.input_streaming_enabled else None


class _ReplyData(HFStreamingInputEventMessageData):
    model_config = ConfigDict(extra="allow")


class _Reply(StreamingEventMessage):
    """Any reply on a run's input stream, read with every field it came with, so that one for another call can be
    put back on the stream as it came."""

    model_config = ConfigDict(extra="allow")
    data: _ReplyData


class HeldAnswers:
    """Answers read off a run's input stream by a call that waits for another answer, kept for the call they
    answer. Calls of one run share the stream: across a pause, the answer to one call's question may come while
    another call waits on it. Safe for concurrent use."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._answers: dict[str, list[Answer]] = {}

    def hold(self, answers: list[Answer]) -> None:
        with self._lock:
            for answer in answers:
                self._answers[answer.question_id] = answers

    def take(self, question_ids: set[str]) -> list[Answer] | None:
        """The answers held for any of these questions, which are then held no more; ``None`` when there are none."""
        with self._lock:
            answers = next((self._answers[key] for key in question_ids if key in self._answers), None)
            for answer in answers or []:
                self._answers.pop(answer.question_id, None)
            return answers


_held_answers: "weakref.WeakKeyDictionary[Any, HeldAnswers]" = weakref.WeakKeyDictionary()
_held_answers_guard = threading.Lock()


def held_answers_of(queue: Any) -> HeldAnswers:
    """The answers held for the calls that wait on this input queue, which is one run's."""
    with _held_answers_guard:
        held = _held_answers.get(queue)
        if held is None:
            held = _held_answers[queue] = HeldAnswers()
        return held


@contextmanager
def one_request_at_a_time(config: RunnableConfig, until: Callable[[], bool] | None = None) -> Iterator[bool]:
    """Hold the run's approval lock, which the agent's hook approvals take too, so two calls never put their
    questions to the person at once. Yields whether the turn came: waiting for it ends early, without it, once
    ``until`` holds. A waiting call still notices cancellation."""
    ctx = current_hook_ctx.get()
    if ctx is None:
        yield True
        return
    while not ctx.approval_lock.acquire(timeout=0.5):
        check_cancellation(config)
        if until is not None and until():
            yield False
            return
    try:
        yield True
    finally:
        ctx.approval_lock.release()


class MCPTool(ConnectionNode):
    """
    A tool that interacts with the MCP server, enabling execution of specific server-side functions.

    Attributes:
      group (Literal[NodeGroup.TOOLS]): Node group.
      name (str): Node name.
      description (str): Node description.
      input_schema (ClassVar[type[BaseModel]]): The schema that defines the expected structure of tool's input.
      connection (MCPSse | MCPStdio | MCPStreamableHTTP): Connection module for the MCP server.
      server_metadata (ServerMetadata): Server metadata for tracing.

    Per-run HTTP headers can be passed via agent ``tool_params`` on the hidden
    ``mcp_http_headers`` field. They are sent on the HTTP connection and are not forwarded as
    MCP tool arguments. The hidden ``mcp_elicitation_enabled`` field likewise turns
    ``elicitation_enabled`` on or off for one run, such as one nobody watches.
    """

    group: Literal[NodeGroup.TOOLS] = NodeGroup.TOOLS
    name: str
    _owner_server: "MCPServer | None" = PrivateAttr(default=None)

    description: str
    input_schema: type[BaseModel]
    json_input_schema: dict[str, Any]
    connection: MCPSse | MCPStdio | MCPStreamableHTTP
    server_metadata: ServerMetadata = field(default_factory=dict)
    elicitation_enabled: bool = Field(default=False, description=ELICITATION_ENABLED_DESCRIPTION)
    client_name: str | None = Field(default=None, description=CLIENT_NAME_DESCRIPTION)

    def __init__(self, json_input_schema: dict[str, Any], **kwargs):
        """
        Initializes the MCP tool with a given input schema and additional parameters.

        Args:
            input_schema (dict[str, Any]): JSON schema to define input fields.
            **kwargs
        """
        input_schema = MCPTool.get_input_schema(json_input_schema)
        json_input_schema = rename_keys_recursive(json_input_schema, {"type": "type_"})
        super().__init__(input_schema=input_schema, json_input_schema=json_input_schema, **kwargs)

    @property
    def to_dict_exclude_tracing_params(self) -> dict[str, bool]:
        return super().to_dict_exclude_tracing_params | {"json_input_schema": True, "server_metadata": True}

    @property
    def to_dict_exclude_params(self):
        parent_dict = super().to_dict_exclude_params.copy()
        parent_dict.update(
            {
                "input_schema": True,
            }
        )
        return parent_dict

    @staticmethod
    def get_input_schema(schema_dict) -> type[BaseModel]:
        """
        Creates an input schema based on provided MCP schema.

        Args:
            schema_dict (dict[str, Any]): A JSON schema dictionary describing the tool's expected input.
        """
        schema_dict = rename_keys_recursive(schema_dict, {"type_": "type"})
        return attach_mcp_elicitation_field(
            attach_mcp_http_headers_field(
                create_input_schema_from_json_schema(
                    schema_dict,
                    "MCPToolSchema",
                )
            )
        )

    @property
    def mock_config(self) -> MockConfig:
        """Fall back to the owning server's mock.

        ``MCPServer`` is a discovery wrapper whose ``execute`` is disabled, so a mock set on it
        can only take effect through the tools it discovered. Reading it here rather than
        copying it at discovery time means a mock configured after discovery still applies.

        A tool's own mock wins on payload but not on ``locked``: the pin says this server must
        never fire, and authoring an output for one of its tools is not opting out of that.
        """
        owner_mock = getattr(self._owner_server, "mock", None)
        if owner_mock is None or not owner_mock.enabled:
            return self.mock
        if not self.mock.enabled:
            return owner_mock
        if owner_mock.locked and not self.mock.locked:
            return self.mock.model_copy(update={"locked": True})
        return self.mock

    @property
    def mock_identity(self) -> tuple[set[str], set[str]]:
        """Also answer to the owning server, so it can be excluded by the name on the canvas.

        Tool names are discovered at runtime; the server is the node the operator actually
        configured, so `exclude_ids={server.id}` has to reach the tools it owns. A tool that runs
        in its server's place (``resolve_mcp_node``) also answers to the id it was listed under.
        """
        ids, names = super().mock_identity
        ids = ids | {self.authored_id}
        if self._owner_server is not None:
            ids = ids | {self._owner_server.id}
            if self._owner_server.name:
                names = names | {self._owner_server.name}
        return ids, names

    def execute(self, input_data: BaseModel, config: RunnableConfig | None = None, **kwargs) -> dict[str, Any]:
        """
        Executes the MCP tool synchronously with the provided input.

        Args:
            input_data (BaseModel): Input data for the tool execution.
            config (RunnableConfig, optional): Configuration for the runnable, including callbacks.
            **kwargs: Additional arguments passed to the execution context.

        Returns:
            dict[str, Any]: A dictionary containing the tool's output.
        """
        return asyncio.run(self.execute_async(input_data, config, **kwargs))

    async def execute_async(
        self, input_data: BaseModel, config: RunnableConfig | None = None, **kwargs
    ) -> dict[str, Any]:
        """
        Executes the MCP tool asynchronously.

        Args:
            input_data (BaseModel): Input data for the tool execution.

        Returns:
            dict[str, Any]: A dictionary containing the tool's output.
        """
        config = ensure_config(config)
        self.run_on_node_execute_run(config.callbacks, **kwargs)
        check_cancellation(config)

        input_dict, http_headers, elicitation_enabled = split_mcp_call_settings(input_data)
        asker = self._elicitation_asker(config, elicitation_enabled)

        asked = False
        try:
            if asker is None:
                result = await self._call(input_dict, http_headers)
            else:
                result, asked = await self._call_asking(input_dict, http_headers, asker, config, **kwargs)
        except (ToolExecutionException, InputStreamingTimeoutError, CanceledException, RunPausedException):
            # A wait for the person that runs out pauses the run, and the agent replays this call when it resumes.
            raise
        except Exception as e:
            error = format_exception(e)
            logger.error(f"Tool {self.name} - {self.id}: failed to get results. Error: {error}")
            sent_as = (
                " The call went out as an MCP 2026-07-28 request, as elicitation_enabled asks, which a server that "
                "does not speak that revision refuses."
                if asker is not None
                else ""
            )
            failure = ToolExecutionException(
                f"Tool '{self.name}' failed to call tool from the MCP server."
                f"Error: {error}.{sent_as} Please analyze the error and take appropriate action.",
                recoverable=True,
            )
            failure.retryable = getattr(e, "retryable", True)
            raise failure

        if result.isError:
            error_text = extract_text_from_mcp_content(result.content)
            failure = ToolExecutionException(
                f"Tool '{self.name}' returned an error from the MCP server: "
                f"{error_text or 'unknown error'}. Please analyze the error and take appropriate action.",
                recoverable=True,
            )
            # Trying again would ask the person again what they just answered.
            failure.retryable = not asked
            raise failure

        raw_response = result.model_dump(mode="json", exclude_none=True)
        if not self.is_optimized_for_agents:
            return {"content": raw_response}

        text, files, raw_response["content"] = read_mcp_content(result.content, self.name)
        content = result.structuredContent if result.structuredContent is not None else text
        output = {"content": content, "raw_response": raw_response}
        if files:
            output["files"] = files
        return output

    async def _call(self, arguments: dict[str, Any], headers: dict[str, Any] | None) -> Any:
        """Call the tool on a session opened with the initialize handshake, as revisions before 2026-07-28 do."""
        from mcp import ClientSession  # deferred: the MCP SDK loads a web server stack, which takes 0.3 s

        async with self.connection.connect(headers=headers) as streams:
            read, write = streams[:2]
            async with ClientSession(read, write, client_info=mcp_client_info(self.client_name)) as session:
                await session.initialize()
                return await session.call_tool(self.name, arguments)

    def _elicitation_asker(self, config: RunnableConfig, enabled_for_call: bool | None) -> Node | None:
        """The node whose input stream carries this call's questions to the person: the tool's own, else the one the
        agent's approvals go out on. ``None`` when the call asks nobody and goes out as before."""
        if not (self.elicitation_enabled if enabled_for_call is None else enabled_for_call):
            return None
        if not isinstance(self.connection, MCPStreamableHTTP):
            logger.warning(
                f"Tool {self.name} - {self.id}: elicitation needs a streamable HTTP server; calling without."
            )
            return None
        ctx = current_hook_ctx.get()
        for node in (self, ctx.approver if ctx is not None else None):
            if node is not None and input_stream_of(node, config) is not None:
                return node
        logger.warning(f"Tool {self.name} - {self.id}: no input stream to ask the person on; calling without asking.")
        return None

    async def _call_asking(
        self,
        arguments: dict[str, Any],
        headers: dict[str, Any] | None,
        asker: Node,
        config: RunnableConfig,
        **kwargs,
    ) -> tuple[Any, bool]:
        """Call the tool as a 2026-07-28 request that declares form elicitation. While the server asks for input
        instead of answering, put its questions to the person and send the same call again with their answers and
        the server's ``requestState`` (multi round-trip requests). Nothing is held open while the person decides.

        Returns the result, and whether the person was asked. Once they were, nothing this raises is retried, as a
        retry would ask them again.
        """
        request_state = None
        input_responses = None
        asked = False
        try:
            for round_number in range(MAX_ELICITATION_ROUNDS + 1):
                try:
                    result = await self._call_stateless(
                        arguments, headers, request_state, input_responses, round_number
                    )
                except Exception as error:
                    if round_number or not refused_unread(error):
                        raise
                    # A server older than 2026-07-28 wants a session: call it as before, without asking.
                    logger.warning(
                        f"Tool {self.name} - {self.id}: the server refused a 2026-07-28 request; calling without "
                        f"asking. Error: {format_exception(error)}"
                    )
                    return await self._call(arguments, headers), False
                if result.resultType != INPUT_REQUIRED:
                    return result.call_tool_result(), asked
                if round_number == MAX_ELICITATION_ROUNDS:
                    break
                requests = result.inputRequests or {}
                self._refuse_input_not_given(requests)
                input_responses, asked_now = await self._answer_input_requests(
                    requests, arguments, round_number, asker, config, **kwargs
                )
                asked = asked or asked_now
                if asked_now:
                    stop_unless_still_wanted(config)
                request_state = result.requestState
                input_responses = input_responses or None
            raise ToolExecutionException(
                f"Tool '{self.name}': the MCP server kept asking for input after {MAX_ELICITATION_ROUNDS} answers, "
                "so the call was given up.",
                recoverable=True,
            )
        except Exception as error:
            if asked:
                error.retryable = False
            raise

    async def _call_stateless(
        self,
        arguments: dict[str, Any],
        headers: dict[str, Any] | None,
        request_state: str | None,
        input_responses: dict[str, Any] | None,
        round_number: int,
    ) -> StatelessCallResult:
        """One 2026-07-28 ``tools/call``: no handshake, the protocol version and the capabilities in the request's
        ``_meta`` and headers. ``requestState`` goes back exactly as the server gave it, and only when it gave one."""
        from mcp import ClientSession  # deferred: the MCP SDK loads a web server stack, which takes 0.3 s
        from mcp import types as mcp_types  # deferred, as above
        from mcp.client.session import DEFAULT_CLIENT_INFO  # deferred, as above

        client_info = mcp_client_info(self.client_name) or DEFAULT_CLIENT_INFO
        params: dict[str, Any] = {
            "name": self.name,
            "arguments": arguments,
            "_meta": {
                "io.modelcontextprotocol/protocolVersion": STATELESS_PROTOCOL_VERSION,
                "io.modelcontextprotocol/clientInfo": client_info.model_dump(exclude_none=True),
                "io.modelcontextprotocol/clientCapabilities": {"elicitation": {"form": {}}},
            },
        }
        if request_state is not None:
            params["requestState"] = request_state
        if input_responses is not None:
            params["inputResponses"] = input_responses
        request = mcp_types.ClientRequest(
            mcp_types.CallToolRequest(params=mcp_types.CallToolRequestParams.model_validate(params))
        )
        protocol_headers = {
            "MCP-Protocol-Version": STATELESS_PROTOCOL_VERSION,
            "Mcp-Method": "tools/call",
            "Mcp-Name": mcp_header_value(self.name),
        }
        async with self.connection.connect(headers=merge_mcp_http_headers(headers, protocol_headers)) as streams:
            read, write = streams[:2]
            async with ClientSession(read, write) as session:
                # A retry is a request of its own and must not reuse the id of the one before it, which a new
                # session would give it again: mcp 1.x numbers a session's requests from its counter.
                session._request_id = round_number
                return await session.send_request(request, StatelessCallResult)

    def _refuse_input_not_given(self, requests: dict[str, Any]) -> None:
        """Refuse, before anyone is asked, a call whose server asks for anything but form elicitation: the call
        declares form elicitation alone, so a server may not ask it for more."""
        for request in requests.values():
            method = request.get("method") if isinstance(request, dict) else None
            if method != ELICITATION_CREATE:
                raise ToolExecutionException(
                    f"Tool '{self.name}': the MCP server asked for {method!r}, which this client does not give, "
                    "so the call was not made.",
                    recoverable=True,
                )

    async def _answer_input_requests(
        self,
        requests: dict[str, Any],
        arguments: dict[str, Any],
        round_number: int,
        asker: Node,
        config: RunnableConfig,
        **kwargs,
    ) -> tuple[dict[str, Any], bool]:
        """This client's answers to what the server asks, under the server's keys, and whether the person was asked."""
        answers = {}
        asked = False
        for key, request in requests.items():
            answers[key], asked_now = await self._answer_input_request(
                key, request, arguments, round_number, asker, config, **kwargs
            )
            asked = asked or asked_now
        return answers, asked

    async def _answer_input_request(
        self,
        request_key: str,
        /,
        request: dict[str, Any],
        arguments: dict[str, Any],
        round_number: int,
        asker: Node,
        config: RunnableConfig,
        **kwargs,
    ) -> tuple[dict[str, Any], bool]:
        """Put one form the server asks to the person. Returns their answer as an elicitation result, and whether they
        were asked: a form that is not a choice among labels is declined without asking anyone."""
        params = request.get("params") if isinstance(request.get("params"), dict) else {}
        schema = params.get("requestedSchema")
        fields = read_form_fields(schema) if params.get("mode", "form") == "form" else None
        if fields is None:
            logger.warning(f"Tool {self.name} - {self.id}: declined what the MCP server asks: it is not a choice.")
            return {"action": ElicitationAction.DECLINE.value}, False
        message = params.get("message") if isinstance(params.get("message"), str) else ""
        server = self._elicitation_server()
        # The agent keeps the call ID on resume. Within one round the server can ask identical forms under
        # different keys, each of which needs its own answer.
        request_id = elicitation_request_id(
            current_tool_call_id.get(),
            round_number,
            request_key,
            server.model_dump(),
            self.name,
            arguments,
            message,
            schema,
        )
        saved = current_mcp_answers.get()
        if saved is not None and request_id in saved:
            # A replay still acts on the person's answer, so the same cancellation and retry rules apply.
            return saved[request_id], True
        fields_by_question = [(f"{request_id}:{form_field.name}", form_field) for form_field in fields]
        questions = [
            MCPElicitationQuestion(
                id=question_id,
                question=form_field.title or form_field.name,
                options=[QuestionOption(label=choice.label) for choice in form_field.choices],
                allow_custom_answer=False,
            )
            for question_id, form_field in fields_by_question
        ]
        elicitation = MCPElicitation(
            server=server,
            tool=self.name,
            choices={question_id: form_field.choices for question_id, form_field in fields_by_question},
        )
        answers = await asyncio.to_thread(
            self._ask_person, asker, config, message, questions, request_id, elicitation, **kwargs
        )
        answer = form_answer(fields_by_question, answers)
        if saved is not None:
            saved[request_id] = answer
        logger.info("MCP form %s answered with %s", request_id, answer["action"])
        return answer, True

    def _elicitation_server(self) -> MCPElicitationServer:
        """The server that asks, as a client shows it: the node that listed this tool, and the host it answers on."""
        owner = self._owner_server
        metadata = self.server_metadata
        if isinstance(metadata, dict):  # the field defaults to a plain dict
            metadata = ServerMetadata(**metadata)
        url = getattr(self.connection, "url", None)
        return MCPElicitationServer(
            id=owner.id if owner is not None else metadata.id,
            name=owner.name if owner is not None else metadata.name,
            host=urlparse(url).hostname if url else None,
        )

    def _ask_person(
        self,
        asker: Node,
        config: RunnableConfig,
        message: str,
        questions: list[MCPElicitationQuestion],
        request_id: str,
        elicitation: MCPElicitation,
        **kwargs,
    ) -> list[Answer]:
        """Put the server's questions to the person on the asker's input stream and wait for the answers to them.

        An answer to another call's question is kept for that call (``HeldAnswers``). A wait that runs out raises
        ``InputStreamingTimeoutError``, which pauses the run; on resume the agent replays the call, the server asks
        the same again, and an answer given to it meanwhile is taken. A stream that ends gives no answers, which
        cancels the form.
        """
        streaming = input_stream_of(asker, config)
        event = MCPElicitationEventMessage(
            wf_run_id=config.run_id,
            entity_id=asker.id,
            data=MCPElicitationEventMessageData(
                prompt=message,
                action=HumanFeedbackAction.ASK,
                questions=questions,
                request_id=request_id,
                elicitation=elicitation,
            ),
            event=streaming.event,
            source=StreamingEntitySource(id=self.id, name=self.name, group=self.group, type=self.type),
        )
        asked = {question.id for question in questions}
        held = held_answers_of(streaming.input_queue)
        taken: list[list[Answer]] = []

        def answered_meanwhile() -> bool:
            answers = held.take(asked)
            if answers is not None:
                taken.append(answers)
            return answers is not None

        with one_request_at_a_time(config, until=answered_meanwhile) as turn:
            # The answer to a question asked before a pause may already have been read off the stream by another
            # call's wait; it is not asked again.
            if not turn or answered_meanwhile():
                return taken[0]
            with asker._input_queue_turn(config, until=answered_meanwhile) as queue_turn:
                # A Map's items share the queue: the answer may have been read off it while this call waited its turn.
                if not queue_turn:
                    return taken[0]
                asker.run_on_node_execute_stream(config.callbacks, event=event, **kwargs)
                # Replies to other calls, such as an approval or a human feedback tool's answers, after a resume;
                # put back on the stream for their calls once this one has its answer.
                others: list[str] = []
                try:
                    while True:
                        try:
                            reply = asker.get_input_streaming_event(
                                event_msg_type=_Reply, event=streaming.event, config=config, others=others
                            )
                        except InputStreamingTimeoutError as e:
                            # A retry of the call would ask again; the run's pause is what waits for the answer.
                            e.retryable = False
                            raise
                        except ValueError as e:
                            logger.warning(f"Tool {self.name} - {self.id}: no answer to request {request_id}: {e}")
                            return []
                        answers = reply.data.answers or []
                        if any(answer.question_id in asked for answer in answers):
                            return answers
                        if answers_an_elicitation(answers):
                            held.hold(answers)
                        else:
                            others.append(reply.model_dump_json(exclude_unset=True))
                finally:
                    for reply in others:
                        streaming.input_queue.put(reply)


class MCPServer(ConnectionNode):
    """
    A tool that manages connections to MCP servers and initializes MCP tools.

    Attributes:
      group (Literal[NodeGroup.TOOLS]): Node group.
      name (str): Node name.
      description (str): Node description.
      connection (MCPSse | MCPStdio | MCPStreamableHTTP): Connection module for the MCP server.
      include_tools (list[str]): Names of tools to include. If empty, all tools are included.
      exclude_tools (list[str]): Names of tools to exclude.
      discover_per_run (bool): List tools at the start of each agent run, with that run's
        ``mcp_http_headers``, instead of once when the agent is built.
      discovery_required (bool): Whether a failure to list the server's tools, for any reason, fails the
        agent. When False, the agent goes on without this server's tools.
      _mcp_tools (dict[str, MCPTool]): Internal dict of initialized MCP tools.
    """

    group: Literal[NodeGroup.TOOLS] = NodeGroup.TOOLS
    name: str = "mcp"
    description: str = """Model Context Server integration for
    dynamic tool discovery and external service connectivity.

Key Capabilities:
- Dynamic tool discovery and initialization from MCP servers
- Support for multiple connection types (SSE, stdio, HTTP streaming)
- Automatic schema generation from MCP tool definitions
- Tool filtering and selection with include/exclude lists

Usage Strategy:
- Integrate with external services via MCP protocol
- Access remote tools and APIs through standardized interface
- Build distributed tool ecosystems across services
- Extend workflow capabilities with external service tools
"""  # noqa: E501
    connection: MCPSse | MCPStdio | MCPStreamableHTTP

    include_tools: list[str] = field(default_factory=list)
    exclude_tools: list[str] = field(default_factory=list)
    discover_per_run: bool = Field(
        default=False,
        description=(
            "List the server's tools at the start of every agent run, sending that run's mcp_http_headers "
            "from tool_params, instead of once when the agent is built. For servers that list different "
            "tools to different callers."
        ),
    )
    discovery_required: bool = Field(
        default=True,
        description=(
            "When False, a failure to list the server's tools is logged as a warning and the agent goes on "
            "without them, instead of failing. A listing that neither fails nor answers is still waited for."
        ),
    )
    elicitation_enabled: bool = Field(default=False, description=ELICITATION_ENABLED_DESCRIPTION)
    client_name: str | None = Field(default=None, description=CLIENT_NAME_DESCRIPTION)
    _mcp_tools: dict[str, MCPTool] = PrivateAttr(default_factory=dict)

    async def initialize_tools(self, headers: dict[str, Any] | None = None):
        """
        Initializes the MCP tool list from the client session.

        Args:
            headers: HTTP headers for this session, merged over the connection's own.

        Returns:
            None
        """
        self._mcp_tools.update(await self._list_tools(headers))

    async def _list_tools(self, headers: dict[str, Any] | None = None) -> dict[str, MCPTool]:
        """Lists the server's tools over one session, following every page of tools/list."""
        from mcp import ClientSession  # deferred: the MCP SDK loads a web server stack, which takes 0.3 s
        from mcp.types import PaginatedRequestParams

        discovered: dict[str, MCPTool] = {}
        try:
            # Without headers this is the same connect() call as before, so build-time discovery is unchanged.
            transport = self.connection.connect(headers=headers) if headers else self.connection.connect()
            async with transport as result:
                read, write = result[:2]
                async with ClientSession(read, write, client_info=mcp_client_info(self.client_name)) as session:
                    await session.initialize()
                    page = await session.list_tools()
                    tools = list(page.tools)
                    seen_cursors: set[str] = set()
                    while page.nextCursor:
                        if page.nextCursor in seen_cursors:
                            # A server that hands back a cursor it already gave would be paged forever.
                            logger.warning(f"Tool {self.name}: MCP server repeated a tools/list cursor; stopping.")
                            break
                        seen_cursors.add(page.nextCursor)
                        page = await session.list_tools(params=PaginatedRequestParams(cursor=page.nextCursor))
                        tools.extend(page.tools)
                    for tool in tools:
                        mcp_tool = MCPTool(
                            name=tool.name,
                            description=tool.description or "MCP Tool",
                            json_input_schema=tool.inputSchema,
                            connection=self.connection,
                            server_metadata=ServerMetadata(id=self.id, name=self.name, description=self.description),
                            is_optimized_for_agents=self.is_optimized_for_agents,
                            elicitation_enabled=self.elicitation_enabled,
                            client_name=self.client_name,
                        )
                        mcp_tool._owner_server = self
                        discovered[tool.name] = mcp_tool

            logger.info(f"Tool {self.name}: {len(discovered)} MCP tools initialized from a server.")
        except Exception as e:
            error = format_exception(e)
            if self.mock.is_pinned:
                # Discovery runs at agent construction, before any RunnableConfig exists, so this
                # cannot ask whether *this run* will mock the server. Only a pinned mock
                # (enabled and locked) is guaranteed to survive every run-level policy, so only a
                # pinned server's tools can never be needed for real. An enabled-but-unlocked mock
                # is still turned off by MockPolicy.NONE or an exclusion, and swallowing the
                # transport failure there would leave that run silently tool-less.
                # The cost is fidelity, not safety: without discovery there are no tool schemas,
                # so the agent will not see this server's tools this run.
                logger.warning(
                    f"Tool {self.name} - {self.id}: mocked MCP server is unreachable; continuing without "
                    f"its tools. The agent will not see this server's tools this run. Error: {error}"
                )
                return discovered
            if not self.discovery_required:
                # A listing that failed part-way is left out whole rather than offered as an arbitrary subset.
                logger.warning(
                    f"Tool {self.name} - {self.id}: failed to initialize session; continuing without its tools "
                    f"because discovery_required is off. Error: {error}"
                )
                return {}
            logger.error(f"Tool {self.name} - {self.id}: failed to initialize session. Error: {error}")
            raise ToolExecutionException(f"Tool {self.name} - {self.id}: failed to initialize session. Error: {error}")
        return discovered

    def get_mcp_tools(self, select_all: bool = False) -> list[MCPTool]:
        """
        Synchronously fetches and initializes MCP tools if not already available.

        Args:
            select_all (bool): If True, returns all tools regardless of filtering.

        Returns:
            list[MCPTool]: A list of initialized MCPTool instances.
        """
        if is_called_from_async_context():
            with ContextAwareThreadPoolExecutor() as executor:
                future = executor.submit(lambda: asyncio.run(self.get_mcp_tools_async(select_all=select_all)))
                return future.result()
        return asyncio.run(self.get_mcp_tools_async(select_all=select_all))

    async def get_mcp_tools_async(self, select_all: bool = False) -> list[MCPTool]:
        """
        Asynchronously fetches and initializes MCP tools if not already available.

        Args:
            select_all (bool): If True, returns all tools regardless of filtering.

        Returns:
            list[MCPTool]: A list of initialized MCPTool instances.
        """
        if not self._mcp_tools:
            await self.initialize_tools()

        return self._select_tools(self._mcp_tools, select_all)

    def get_run_tools(self, headers: dict[str, Any] | None = None) -> list[MCPTool]:
        """
        Synchronously lists the tools for one agent run. See ``get_run_tools_async``.
        """
        if is_called_from_async_context():
            with ContextAwareThreadPoolExecutor() as executor:
                future = executor.submit(lambda: asyncio.run(self.get_run_tools_async(headers)))
                return future.result()
        return asyncio.run(self.get_run_tools_async(headers))

    async def get_run_tools_async(self, headers: dict[str, Any] | None = None) -> list[MCPTool]:
        """
        Lists the tools for one agent run over a session that carries that run's headers.

        The result is not cached on the server, so runs with different headers (different callers)
        each get the tools the server lists for them.

        Args:
            headers: The run's ``mcp_http_headers``, merged over the connection's own headers.

        Returns:
            list[MCPTool]: The listed tools after ``include_tools`` and ``exclude_tools``.
        """
        return self._select_tools(await self._list_tools(headers))

    def _select_tools(self, tools: dict[str, MCPTool], select_all: bool = False) -> list[MCPTool]:
        """Applies ``include_tools`` and ``exclude_tools`` by a tool's name as listed or as agents offer it."""
        if select_all or not self.include_tools and not self.exclude_tools:
            return list(tools.values())

        def listed(names: list[str], name: str) -> bool:
            return name in names or sanitize_tool_name(name) in names

        if self.include_tools:
            return [v for k, v in tools.items() if listed(self.include_tools, k) and not listed(self.exclude_tools, k)]

        return [v for k, v in tools.items() if not listed(self.exclude_tools, k)]

    def execute(self, **kwargs):
        """
        Disabled for the MCP server. Use `get_mcp_tools()` to access individual tools.

        Raises:
            NotImplementedError: Always, because this method is not supported.
        """
        raise NotImplementedError("Use `get_mcp_tools()` to access individual tool instances.")


def resolve_mcp_node(node):
    """Resolve an MCPServer wrapper to its single runnable MCPTool, which runs in the server's place.

    An MCPServer is a discovery wrapper whose execute() is disabled, so operators that wrap and
    run a single child node (e.g. Map) must resolve it to the individual tool first. The tool is
    listed under an id of its own, while the server is the node its caller configured, so the
    tool runs under the server's id and on its streaming: an input stream given for the server,
    which a question of the server goes out on and its reply comes back to, is the tool's. The
    tool still answers to the id it was listed under where a run excludes nodes from mocks.
    Non-MCPServer nodes pass through unchanged.

    Args:
        node: The wrapped node to resolve.

    Returns:
        The runnable node: a copy of the MCPServer's single MCPTool under the server's id and on its
        streaming, or node itself otherwise.

    Raises:
        ValueError: If the MCPServer does not resolve to exactly one tool.
    """
    if not isinstance(node, MCPServer):
        return node

    tools = node.get_mcp_tools()
    if len(tools) == 1:
        (listed,) = tools
        tool = listed.model_copy(update={"id": node.id, "streaming": node.streaming})
        tool._authored_id = listed.authored_id
        return tool

    selected = ", ".join(tool.name for tool in tools) or "none"
    raise ValueError(
        f"MCP server '{node.name}' resolved to {len(tools)} tools ({selected}); operators run one node "
        f"per item, so select exactly one tool via `include_tools` to use it inside an operator."
    )
