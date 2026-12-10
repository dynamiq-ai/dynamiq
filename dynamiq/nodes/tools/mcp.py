import asyncio
import base64
import binascii
import io
import json
import keyword
import mimetypes
import os
import re
from dataclasses import field
from types import GenericAlias
from typing import Any, ForwardRef, Literal, Union
from urllib.parse import unquote, urlsplit

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, create_model

from dynamiq.connections import MCPSse, MCPStdio, MCPStreamableHTTP
from dynamiq.executors.context import ContextAwareThreadPoolExecutor
from dynamiq.nodes import NodeGroup
from dynamiq.nodes.agents.exceptions import ToolExecutionException
from dynamiq.nodes.agents.hooks.core import sanitize_tool_name
from dynamiq.nodes.node import ConnectionNode, ensure_config
from dynamiq.nodes.tools.utils import sanitize_filename
from dynamiq.runnables import RunnableConfig
from dynamiq.types.cancellation import check_cancellation
from dynamiq.types.mocking import MockConfig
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
    MCP tool arguments.
    """

    group: Literal[NodeGroup.TOOLS] = NodeGroup.TOOLS
    name: str
    _owner_server: "MCPServer | None" = PrivateAttr(default=None)

    description: str
    input_schema: type[BaseModel]
    json_input_schema: dict[str, Any]
    connection: MCPSse | MCPStdio | MCPStreamableHTTP
    server_metadata: ServerMetadata = field(default_factory=dict)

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
        return attach_mcp_http_headers_field(
            create_input_schema_from_json_schema(
                schema_dict,
                "MCPToolSchema",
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
        configured, so `exclude_ids={server.id}` has to reach the tools it owns.
        """
        ids, names = super().mock_identity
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
        from mcp import ClientSession  # deferred: the MCP SDK loads a web server stack, which takes 0.3 s

        config = ensure_config(config)
        self.run_on_node_execute_run(config.callbacks, **kwargs)
        check_cancellation(config)

        input_dict, http_headers = split_mcp_http_headers(input_data)

        try:
            async with self.connection.connect(headers=http_headers) as result:
                read, write = result[:2]
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    result = await session.call_tool(self.name, input_dict)
        except Exception as e:
            error = format_exception(e)
            logger.error(f"Tool {self.name} - {self.id}: failed to get results. Error: {error}")
            raise ToolExecutionException(
                f"Tool '{self.name}' failed to call tool from the MCP server."
                f"Error: {error}. Please analyze the error and take appropriate action.",
                recoverable=True,
            )

        if result.isError:
            error_text = extract_text_from_mcp_content(result.content)
            raise ToolExecutionException(
                f"Tool '{self.name}' returned an error from the MCP server: "
                f"{error_text or 'unknown error'}. Please analyze the error and take appropriate action.",
                recoverable=True,
            )

        raw_response = result.model_dump(mode="json", exclude_none=True)
        if not self.is_optimized_for_agents:
            return {"content": raw_response}

        text, files, raw_response["content"] = read_mcp_content(result.content, self.name)
        content = result.structuredContent if result.structuredContent is not None else text
        output = {"content": content, "raw_response": raw_response}
        if files:
            output["files"] = files
        return output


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
                async with ClientSession(read, write) as session:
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
    """Resolve an MCPServer wrapper to its single runnable MCPTool.

    An MCPServer is a discovery wrapper whose execute() is disabled, so operators that wrap and
    run a single child node (e.g. Map) must resolve it to the individual tool first. Non-MCPServer
    nodes pass through unchanged.

    Args:
        node: The wrapped node to resolve.

    Returns:
        The runnable node: the single MCPTool for an MCPServer, or node itself otherwise.

    Raises:
        ValueError: If the MCPServer does not resolve to exactly one tool.
    """
    if not isinstance(node, MCPServer):
        return node

    tools = node.get_mcp_tools()
    if len(tools) == 1:
        return tools[0]

    selected = ", ".join(tool.name for tool in tools) or "none"
    raise ValueError(
        f"MCP server '{node.name}' resolved to {len(tools)} tools ({selected}); operators run one node "
        f"per item, so select exactly one tool via `include_tools` to use it inside an operator."
    )
