"""Schema generation for Agent function calling and structured output modes."""

import types
from collections.abc import Callable, Sequence
from enum import Enum
from typing import Any, Literal, Union, get_args, get_origin

from pydantic import BaseModel
from pydantic_core import PydanticUndefined

from dynamiq.nodes.node import Node
from dynamiq.nodes.tools.agent_tool import SubAgentTool

TYPE_MAPPING = {
    int: "integer",
    float: "number",
    bool: "boolean",
    str: "string",
    dict: "object",
}

# The function-calling thought is a label for the activity log, not an explanation. Claude 5-family models refuse to
# reply (stop reason `refusal`, `content_filter` through OpenAI-compatible APIs) to a request that reads as extracting
# their reasoning, and earlier tool calls that explain why they were made read that way once a long tool result
# follows them and the model's thinking is not sent back with them. The thought of the other inference modes is part
# of the reply rather than a tool input, and was not refused with its explanation wording in the same runs.
THOUGHT_DESCRIPTION_TOOL_CALL = (
    'A few words for the activity log on what this call does, such as "Searching for the latest exchange rate".'
)
THOUGHT_DESCRIPTION_FINAL_ANSWER = (
    'A few words for the activity log on what the answer covers, such as "Comparing the three quotes".'
)
THOUGHT_DESCRIPTION_PLAN_NEXT_ACTION = (
    "One or two sentences explaining the action: for a tool, why you are calling it and what you expect back; "
    "for finish, which findings or tool results support the answer."
)

FINAL_ANSWER_FUNCTION_SCHEMA = {
    "type": "function",
    "function": {
        "name": "provide_final_answer",
        "description": (
            "Call this function when you can answer the initial request, or when there is no request at all."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "thought": {
                    "type": "string",
                    "description": THOUGHT_DESCRIPTION_FINAL_ANSWER,
                },
                "answer": {"type": "string", "description": "Answer on initial request."},
                "output_files": {
                    "type": "string",
                    "description": "Optional comma-separated file paths to return.",
                },
            },
            "required": ["thought", "answer"],
            "additionalProperties": False,
        },
    },
}


def unwrap_response_format(response_format: dict | type[BaseModel]) -> dict:
    """Return a raw JSON-schema object for use inside another schema.

    Accepts either a pydantic BaseModel subclass or a dict. For dicts we
    strip the ``{"type": "json_schema", "json_schema": {"schema": ...}}``
    wrapper that callers may pass (matching litellm's response_format shape).
    """
    if isinstance(response_format, type) and issubclass(response_format, BaseModel):
        return _basemodel_to_schema(response_format)

    if isinstance(response_format, dict):
        if response_format.get("type") == "json_schema" and "json_schema" in response_format:
            inner = response_format["json_schema"]
            if isinstance(inner, dict) and "schema" in inner:
                return inner["schema"]
            return inner
        return response_format

    raise TypeError(f"Unsupported response_format type: {type(response_format).__name__}")


def build_final_answer_function_schema(response_format: dict | type[BaseModel] | None) -> dict:
    """Return ``FINAL_ANSWER_FUNCTION_SCHEMA``, optionally with the ``answer``
    property replaced by a user-provided schema.

    When ``response_format`` is ``None`` the original schema is returned
    unchanged so default behaviour is preserved.
    """
    if response_format is None:
        return FINAL_ANSWER_FUNCTION_SCHEMA

    answer_schema = dict(unwrap_response_format(response_format))
    # References such as "#/$defs/Item" resolve from the document root, which is no longer the answer schema once it
    # is nested under "answer": its definitions move to the root of the parameters.
    definitions = {key: answer_schema.pop(key) for key in ("$defs", "definitions") if key in answer_schema}

    parameters = {
        "type": "object",
        "properties": {
            "thought": {
                "type": "string",
                "description": THOUGHT_DESCRIPTION_FINAL_ANSWER,
            },
            "answer": answer_schema,
            "output_files": {
                "type": "string",
                "description": "Optional comma-separated file paths to return.",
            },
        },
        "required": ["thought", "answer"],
        "additionalProperties": False,
        **definitions,
    }

    return {
        "type": "function",
        "function": {
            "name": "provide_final_answer",
            "description": (
                "Call this function when you can answer the initial request, or when there is no request at all."
            ),
            "parameters": parameters,
        },
    }


PRIORITY_FIELDS = ("brief",)

# OpenAI rejects a longer function description.
MAX_FUNCTION_DESCRIPTION_LENGTH = 1024
DESCRIPTION_CONTINUED = " (continued in the system prompt)"


def split_function_description(description: str | None) -> tuple[str, str]:
    """Split a tool description into the part a function schema accepts and the rest, which is empty when it fits.

    The cut falls on a line break, or a space, so neither part starts or ends mid-word.
    """
    text = description or ""
    if len(text) <= MAX_FUNCTION_DESCRIPTION_LENGTH:
        return text, ""
    limit = MAX_FUNCTION_DESCRIPTION_LENGTH - len(DESCRIPTION_CONTINUED)
    cut = text.rfind("\n", 0, limit)
    if cut < limit // 2:
        cut = text.rfind(" ", 0, limit)
    if cut <= 0:
        cut = limit
    return text[:cut].rstrip() + DESCRIPTION_CONTINUED, text[cut:].strip()


def function_description_overflow(
    tools: list[Node], sanitize_tool_name: Callable[[str], str], *, offered_names: Sequence[str] | None = None
) -> str:
    """The rest of each tool description too long for its function schema, for the system prompt."""
    lines = []
    for tool, tool_name in zip(tools, _tool_names(tools, sanitize_tool_name, offered_names)):
        _, rest = split_function_description(tool.description)
        if rest:
            lines.append(f"- {tool_name} (continued): {rest}")
    return "\n".join(lines)


def _is_accessible_to_agent(field: Any) -> bool:
    """True unless the field is marked ``is_accessible_to_agent=False``.

    Applied to nested model fields as well as top-level ones: this renderer walks
    ``model_fields`` rather than generating JSON schema, so a field left out of the
    schema by other means is still described here unless the flag is honoured.
    """
    return not field.json_schema_extra or field.json_schema_extra.get("is_accessible_to_agent", True)


def _holds_many_files(annotation: Any) -> bool:
    """Whether a stored-file field can hold more than one file."""
    members = get_args(annotation) if get_origin(annotation) in (Union, types.UnionType) else (annotation,)
    return any((get_origin(member) or member) in (list, tuple, set, dict) for member in members)


def _reorder_fields(fields: dict) -> list[tuple[str, Any]]:
    """Reorder fields so that priority fields (e.g. brief) come first."""
    priority = [(k, v) for k, v in fields.items() if k in PRIORITY_FIELDS]
    rest = [(k, v) for k, v in fields.items() if k not in PRIORITY_FIELDS]
    return priority + rest


def _tool_names(
    tools: list[Node], sanitize_tool_name: Callable[[str], str], offered_names: Sequence[str] | None
) -> list[str]:
    """The name each tool is offered under: ``offered_names`` when given (one per tool), else its sanitized name."""
    if offered_names is None:
        return [sanitize_tool_name(tool.name) for tool in tools]
    if len(offered_names) != len(tools):
        raise ValueError(f"Got {len(offered_names)} offered names for {len(tools)} tools.")
    return list(offered_names)


def generate_input_formats(
    tools: list[Node], sanitize_tool_name: Callable[[str], str], *, offered_names: Sequence[str] | None = None
) -> str:
    """
    Generate formatted input descriptions for each tool.

    Args:
        tools: List of tools to generate input formats for
        sanitize_tool_name: Function to sanitize tool names
        offered_names: The name the model is offered each tool under, in the order of ``tools``. Defaults to
            ``sanitize_tool_name(tool.name)``.

    Returns:
        Formatted string describing input parameters for each tool
    """
    input_formats = []
    for tool, tool_name in zip(tools, _tool_names(tools, sanitize_tool_name, offered_names)):
        params = []
        for name, field in _reorder_fields(tool.resolved_input_schema.model_fields):
            if _is_accessible_to_agent(field):
                args = get_args(field.annotation)
                # Checked before the union branch: a stored-file field accepts whatever the tool
                # needs at execution (bytes, BytesIO, a mapping), but the LLM only ever names files.
                # The arity still has to match, or the model sends a list to a field holding one file.
                if field.json_schema_extra and field.json_schema_extra.get("map_from_storage", False):
                    type_str = "tuple[str, ...]" if _holds_many_files(field.annotation) else "str"
                elif (
                    get_origin(field.annotation) in (Union, types.UnionType)
                    and (non_null := [a for a in get_args(field.annotation) if a is not type(None)])
                    and len(non_null) == 1
                    and get_origin(non_null[0]) is list
                    and get_args(non_null[0])
                    and hasattr(get_args(non_null[0])[0], "model_fields")
                ):
                    nested_fields = [
                        f"{fn}: {getattr(fi.annotation, '__name__', str(fi.annotation))}"
                        + (f" - {fi.description}" if fi.description else "")
                        for fn, fi in get_args(non_null[0])[0].model_fields.items()
                        if _is_accessible_to_agent(fi)
                    ]
                    type_str = f"list[{{{', '.join(nested_fields)}}}, ...] | None"
                elif get_origin(field.annotation) in (Union, types.UnionType):
                    type_str = str(field.annotation)
                elif args and hasattr(args[0], "model_fields") and get_origin(field.annotation) is list:
                    nested_fields = [
                        f"{fn}: {getattr(fi.annotation, '__name__', str(fi.annotation))}"
                        + (f" - {fi.description}" if fi.description else "")
                        for fn, fi in args[0].model_fields.items()
                        if _is_accessible_to_agent(fi)
                    ]
                    type_str = f"list[{{{', '.join(nested_fields)}}}, ...]"
                else:
                    type_str = getattr(field.annotation, "__name__", str(field.annotation))

                description = field.description or "No description"
                if not field.is_required() and field.default is not PydanticUndefined and field.default is not None:
                    description += f" (default: {field.default})"
                params.append(f"{name} ({type_str}): {description}")
        if params:
            input_formats.append(f" - {tool_name}\n \t* " + "\n\t* ".join(params))
    return "\n".join(input_formats)


def generate_structured_output_schemas(
    tools: list[Node],
    sanitize_tool_name: Callable[[str], str],
    delegation_allowed: bool,
    *,
    offered_names: Sequence[str] | None = None,
) -> dict:
    """
    Generate schema for structured output mode.

    Args:
        tools: List of tools to generate schema for
        sanitize_tool_name: Function to sanitize tool names
        delegation_allowed: Whether delegation is allowed
        offered_names: The name the model is offered each tool under, in the order of ``tools``. Defaults to
            ``sanitize_tool_name(tool.name)``.

    Returns:
        Dictionary containing the structured output schema
    """
    tool_names = _tool_names(tools, sanitize_tool_name, offered_names)

    action_input_description = "Input for chosen action."

    if delegation_allowed and any(isinstance(tool, SubAgentTool) for tool in tools):
        action_input_description += (
            ' For agent tools, include {"input": "<subtask>", "delegate_final": true} '
            "to return that agent's response directly as the final answer."
        )

    schema = {
        "type": "json_schema",
        "json_schema": {
            "name": "plan_next_action",
            "strict": True,
            "schema": {
                "type": "object",
                "required": ["thought", "action", "action_input", "output_files"],
                "properties": {
                    "thought": {
                        "type": "string",
                        "description": THOUGHT_DESCRIPTION_PLAN_NEXT_ACTION,
                    },
                    "action": {
                        "type": "string",
                        "description": f"Next action to make (choose from [{', '.join([*tool_names, 'finish'])}]).",
                        **({"enum": [*tool_names, "finish"]} if tool_names else {}),
                    },
                    "action_input": {
                        "type": "string",
                        "description": action_input_description,
                    },
                    "output_files": {
                        "type": "string",
                        "description": (
                            "Comma-separated file paths to return when action is finish. Empty string otherwise."
                        ),
                    },
                },
                "additionalProperties": False,
            },
        },
    }

    return schema


def filter_format_type(param_annotation: Any) -> list[str]:
    """
    Filters proper type for a function calling schema.

    Args:
        param_annotation: Parameter annotation

    Returns:
        List of parameter types that describe provided annotation
    """
    if get_origin(param_annotation) in (Union, types.UnionType):
        return get_args(param_annotation)

    return [param_annotation]


def _resolve_type_schema(param: Any, _seen: set | None = None) -> dict[str, Any] | None:
    """Return a JSON Schema fragment for a single type.

    ``BaseModel`` subclasses are expanded into proper object schemas with
    ``properties`` so the LLM produces correctly structured output.
    Generic ``dict`` types become bare ``{"type": "object"}``.

    Per-provider transforms (in ``BaseLLM`` subclasses) decide whether
    ``strict`` is engaged for a given schema and provider.
    """
    if param is type(None):
        return {"type": "null"}

    if param_type := TYPE_MAPPING.get(param):
        return {"type": param_type}

    if isinstance(param, type) and issubclass(param, Enum):
        element_type = TYPE_MAPPING.get(
            filter_format_type(type(list(param.__members__.values())[0].value))[0],
            "string",
        )
        return {"type": element_type, "enum": [m.value for m in param.__members__.values()]}

    origin = get_origin(param)

    if origin in (Union, types.UnionType):
        args = [a for a in get_args(param) if a is not type(None)]
        resolved_variants: list[dict[str, Any]] = []
        for arg in args:
            resolved = _resolve_type_schema(arg, _seen)
            if resolved is not None and resolved not in resolved_variants:
                resolved_variants.append(resolved)
        if len(resolved_variants) == 1:
            return resolved_variants[0]
        if len(resolved_variants) > 1:
            return {"anyOf": resolved_variants}
        return {"type": "string"}

    if origin is Literal:
        values = list(get_args(param))
        lit_type = type(values[0]) if values else str
        return {"type": TYPE_MAPPING.get(lit_type, "string"), "enum": values}

    if origin is list:
        inner_args = get_args(param)
        if not inner_args:
            return {"type": "array", "items": {"type": "string"}}
        inner_schema = _resolve_type_schema(inner_args[0], _seen)
        return {"type": "array", "items": inner_schema or {"type": "string"}}

    if origin is dict:
        return {"type": "object"}

    if isinstance(param, type) and issubclass(param, BaseModel):
        if _seen is None:
            _seen = set()
        if param in _seen:
            # A recursive model (a filter tree, nested blocks) is described one level deep; below that
            # it takes any object, so one such tool cannot stop the agent from building.
            return {"type": "object"}
        _seen.add(param)
        result = _basemodel_to_schema(param, _seen)
        _seen.discard(param)
        return result

    return None


def _basemodel_to_schema(model: type[BaseModel], _seen: set | None = None) -> dict[str, Any]:
    """Build an object schema from a Pydantic model with explicit properties.

    Only fields without defaults are listed in ``required``.  When all fields
    are required ``additionalProperties`` is set to ``False`` so the schema
    can satisfy OpenAI strict-mode constraints.
    """
    properties: dict[str, Any] = {}
    required_fields: list[str] = []
    for name, field in model.model_fields.items():
        if not _is_accessible_to_agent(field):
            continue
        schema = _resolve_type_schema(field.annotation, _seen)
        if schema is None:
            schema = {"type": "string"}
        if _is_nullable(field.annotation):
            if "type" in schema:
                current_type = schema["type"]
                if isinstance(current_type, list):
                    if "null" not in current_type:
                        schema = {**schema, "type": [*current_type, "null"]}
                elif current_type != "null":
                    schema = {**schema, "type": [current_type, "null"]}
            elif "anyOf" in schema and {"type": "null"} not in schema["anyOf"]:
                schema = {**schema, "anyOf": [*schema["anyOf"], {"type": "null"}]}
        if field.description:
            schema = {**schema, "description": field.description}
        _apply_field_constraints(schema, field)
        properties[name] = schema
        if field.is_required():
            required_fields.append(name)
    result: dict[str, Any] = {
        "type": "object",
        "properties": properties,
    }
    if len(required_fields) == len(properties):
        result["required"] = list(properties.keys())
        result["additionalProperties"] = False
    elif required_fields:
        result["required"] = required_fields
    return result


def _apply_field_constraints(prop_schema: dict[str, Any], field: Any) -> None:
    """Copy common Pydantic numeric/length bounds onto a JSON Schema property dict."""
    meta_map = (
        ("min_length", "minLength"),
        ("max_length", "maxLength"),
        ("ge", "minimum"),
        ("le", "maximum"),
        ("gt", "exclusiveMinimum"),
        ("lt", "exclusiveMaximum"),
    )
    prop_type = prop_schema.get("type")
    is_array = prop_type == "array" or (isinstance(prop_type, list) and "array" in prop_type)
    for constraint in getattr(field, "metadata", None) or ():
        for py_attr, json_key in meta_map:
            val = getattr(constraint, py_attr, None)
            if val is not None:
                if is_array and py_attr == "min_length":
                    prop_schema["minItems"] = val
                elif is_array and py_attr == "max_length":
                    prop_schema["maxItems"] = val
                else:
                    prop_schema[json_key] = val


def _is_nullable(annotation: Any) -> bool:
    """Return True if the annotation is a Union that includes NoneType."""
    origin = get_origin(annotation)
    if origin in (Union, types.UnionType):
        return type(None) in get_args(annotation)
    return False


def generate_property_schema(properties: dict, name: str, field: Any) -> None:
    """
    Generate property schema for a field in function calling mode.

    Args:
        properties: Dictionary to store the generated property schema
        name: Name of the property
        field: Field object containing metadata
    """
    if not _is_accessible_to_agent(field):
        return

    description = field.description or "No description."
    if not field.is_required() and field.default is not PydanticUndefined and field.default is not None:
        description += f" Defaults to: {field.default}."

    # Stored-file fields accept bytes/BytesIO/mappings at runtime, while the LLM only ever names files.
    if field.json_schema_extra and field.json_schema_extra.get("map_from_storage", False):
        if _holds_many_files(field.annotation):
            properties[name] = {"description": description, "type": "array", "items": {"type": "string"}}
        else:
            properties[name] = {"description": description, "type": "string"}
        if _is_nullable(field.annotation):
            cur = properties[name]["type"]
            properties[name]["type"] = [cur, "null"]
        return

    params = filter_format_type(field.annotation)
    nullable = _is_nullable(field.annotation)

    properties[name] = {"description": description}
    non_null_params = [p for p in params if p is not type(None)]
    resolved_variants: list[dict[str, Any]] = []
    for p in non_null_params:
        s = _resolve_type_schema(p)
        if s is not None and s != {"type": "null"} and s not in resolved_variants:
            resolved_variants.append(s)

    if len(resolved_variants) == 1:
        properties[name].update(resolved_variants[0])
    elif len(resolved_variants) > 1:
        properties[name]["anyOf"] = resolved_variants
    elif any(p is Any or p is object for p in params):
        # An untyped parameter (an MCP property without a "type", with a "const" or an unresolved "$ref"
        # becomes Any) still takes a value; advertised as "null" alone, it could never be set. Other types
        # without a JSON Schema equivalent (BytesIO, bytes, dates) keep the schema they always had.
        properties[name]["type"] = "string"
    elif type(None) in params:
        properties[name]["type"] = "null"
    else:
        properties[name]["type"] = "string"

    _apply_field_constraints(properties[name], field)

    if nullable:
        if "type" in properties[name]:
            current_type = properties[name]["type"]
            if isinstance(current_type, list):
                if "null" not in current_type:
                    properties[name]["type"] = current_type + ["null"]
            elif current_type != "null":
                properties[name]["type"] = [current_type, "null"]
        elif "anyOf" in properties[name] and {"type": "null"} not in properties[name]["anyOf"]:
            properties[name]["anyOf"] = [*properties[name]["anyOf"], {"type": "null"}]


def generate_function_calling_schemas(
    tools: list[Node],
    delegation_allowed: bool,
    sanitize_tool_name: Callable[[str], str],
    response_format: dict | type[BaseModel] | None = None,
    *,
    offered_names: Sequence[str] | None = None,
) -> list[dict]:
    """
    Generate schemas for function calling mode.

    Args:
        tools: List of tools to generate schemas for
        delegation_allowed: Whether delegation is allowed
        sanitize_tool_name: Function to sanitize tool names
        response_format: Optional user-provided schema. When set, the
            ``provide_final_answer`` function's ``answer`` property is
            replaced with this schema so the LLM returns structured data
            directly as part of the final answer function call.
        offered_names: The function name of each tool, in the order of ``tools``. Defaults to
            ``sanitize_tool_name(tool.name)``.

    Returns:
        List of function calling schemas for all tools
    """
    schemas = [build_final_answer_function_schema(response_format)]

    for tool, tool_name in zip(tools, _tool_names(tools, sanitize_tool_name, offered_names)):
        properties = {}
        required_fields = []
        model_fields = tool.resolved_input_schema.model_fields
        allows_extra = getattr(tool.resolved_input_schema, "model_config", {}).get("extra") == "allow"
        if model_fields:
            for name, field in model_fields.items():
                generate_property_schema(properties, name, field)
                if field.is_required() and name in properties:
                    required_fields.append(name)

            if isinstance(tool, SubAgentTool) and delegation_allowed:
                properties["delegate_final"] = {
                    "type": "boolean",
                    "description": (
                        "Set to true to return the sub-agent's response verbatim " "as the parent agent's final output."
                    ),
                }

            # Flat-args: prepend `thought` so it streams first and the model sees it before tool params.
            properties = {
                "thought": {"type": "string", "description": THOUGHT_DESCRIPTION_TOOL_CALL},
                **properties,
            }
            # Only genuinely-required fields are required here. Strict mode (which
            # promotes every property to ``required``) is applied per-provider in
            # ``BaseLLM.transform_tool_schemas``, not at generation time.
            required = list(dict.fromkeys(["thought", *required_fields]))

            schema = {
                "type": "function",
                "function": {
                    "name": tool_name,
                    "description": split_function_description(tool.description)[0],
                    "parameters": {
                        "type": "object",
                        "properties": properties,
                        "additionalProperties": allows_extra,
                        "required": required,
                    },
                },
            }
        else:
            # `extra="allow"` tools (e.g. generic Python) take arbitrary params:
            # keep the object open and non-strict so the model can pass them as
            # top-level siblings of `thought`. Real zero-param tools stay closed.
            schema = {
                "type": "function",
                "function": {
                    "name": tool_name,
                    "description": split_function_description(tool.description)[0],
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "thought": {
                                "type": "string",
                                "description": THOUGHT_DESCRIPTION_TOOL_CALL,
                            },
                        },
                        "additionalProperties": allows_extra,
                        "required": ["thought"],
                    },
                },
            }

        schemas.append(schema)

    return schemas
