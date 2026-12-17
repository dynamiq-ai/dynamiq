import base64
import html
import io
import json
import re
import threading
from collections.abc import Callable, Iterable
from datetime import datetime
from typing import Any, Sequence

import filetype
from lxml import etree as LET  # nosec: B410
from pydantic import BaseModel, ConfigDict, Field, field_serializer, model_validator

from dynamiq.checkpoints.types import RunPausedException
from dynamiq.nodes.agents.exceptions import JSONParsingError, ParsingError, TagNotFoundError, XMLParsingError
from dynamiq.prompts import (
    Message,
    MessageRole,
    VisionMessage,
    VisionMessageFileContent,
    VisionMessageFileData,
    VisionMessageImageContent,
    VisionMessageImageURL,
    VisionMessageTextContent,
)
from dynamiq.sandboxes.base import TOOL_OUTPUT_FOLDER
from dynamiq.storages.file.base import FileInfo, StorageError
from dynamiq.storages.file.in_memory import InMemoryFileStore
from dynamiq.utils.logger import logger
from dynamiq.utils.utils import CHARS_PER_TOKEN, generate_uuid

TOOL_MAX_TOKENS = 64000

# How many of the files of one tool call the model is told by name.
TOOL_FILES_NAMED = 20


class ToolOutputSandboxPersistenceConfig(BaseModel):
    """Configuration for persisting large tool outputs to sandbox files.

    ``enabled`` also lets an agent keep the whole of an output longer than it shows the model in its workspace.
    """

    enabled: bool = True
    dump_threshold_chars: int = 7000
    preview_chars: int = 7000
    sandbox_tool_output_dir: str = "/home/user/.tools"


def extract_message_text(message: Message | VisionMessage) -> str:
    """Extract plain text from a Message or VisionMessage."""
    if isinstance(message, Message):
        return message.content
    text_parts = [c.text for c in message.content if isinstance(c, VisionMessageTextContent)]
    return " ".join(text_parts) if text_parts else "Image input"


def convert_bytesio_to_file_info(bytesio_obj: io.BytesIO, key: str, index: int = None) -> FileInfo:
    """Convert a BytesIO object to a FileInfo object with base64 encoded content."""
    content_bytes = bytesio_obj.getvalue()

    encoded = base64.b64encode(content_bytes).decode("utf-8")

    name = getattr(bytesio_obj, "name", f"file_{key}" if index is None else f"file_{key}_{index}")
    path = getattr(bytesio_obj, "path", f"/{name}" if not name.startswith("/") else name)
    content_type = getattr(bytesio_obj, "content_type", "unknown")
    description = getattr(bytesio_obj, "description", "")
    size = getattr(bytesio_obj, "size", len(content_bytes))
    created_at = getattr(bytesio_obj, "created_at", None)

    file_info_kwargs: dict[str, Any] = {
        "content": encoded,
        "path": path,
        "name": name,
        "content_type": content_type,
        "metadata": {"description": description},
        "size": size,
    }
    if created_at is not None:
        file_info_kwargs["created_at"] = created_at

    return FileInfo(**file_info_kwargs)


class FileMappedInput(BaseModel):
    """Structure for storing file mapped inputs."""

    input: Any
    files: list[io.BytesIO]
    model_config = ConfigDict(arbitrary_types_allowed=True)

    @field_serializer("files")
    def serialize_files(self, files: list[io.BytesIO]) -> list[str]:
        return [getattr(file, "name", f"file_{i}") for i, file in enumerate(files)]


def first_xml_output_block(text: str) -> str:
    """Return only the first ``<output>...</output>`` block (the XML turn boundary).

    ``</output>`` is the agent's stop sequence, but the API strips ``stop`` for reasoning models
    (o-series / gpt-5), so they can run past it and emit a second ``<output>`` block that fabricates
    an ``<answer>`` before the tool ran. Keeping only the first block enforces that boundary
    client-side. Used by both the parse path (``Agent._first_output_block``) and the live stream
    (``AgentStreamingParserCallback``) so there is one definition of the boundary.

    Free-form tag content (``action_input``/``thought``/``answer``/``output_files``) is treated as
    opaque so a ``</output>`` inside code, JSON or a filename is not mistaken for the boundary.
    Returns ``text`` unchanged when no closing ``</output>`` is present.
    """
    opaque_tags = ("action_input", "thought", "answer", "output_files")
    closing = "</output>"
    i, n = 0, len(text)
    while i < n:
        matched = False
        for tag in opaque_tags:
            open_tag = f"<{tag}"
            # Match <tag>, <tag ...> or <tag/>, but not <tagx>; guard against end-of-string.
            if text.startswith(open_tag, i) and (i + len(open_tag) >= n or text[i + len(open_tag)] in " >/"):
                close = f"</{tag}>"
                ci = text.find(close, i)
                i = ci + len(close) if ci != -1 else n
                matched = True
                break
        if matched:
            continue
        if text.startswith(closing, i):
            return text[: i + len(closing)]
        i += 1
    return text


_XML_ACTION_RE = re.compile(r"<action>(.*?)(?=</action>|<answer>|</output>|$)", re.DOTALL)
_XML_ANSWER_ELEMENT_RE = re.compile(r"<answer>.*?(?:</answer>|$)", re.DOTALL)
_XML_FREE_TEXT_ELEMENT_RE = re.compile(r"<(thought|action_input)>.*?(?:</\1>|$)", re.DOTALL)


def _xml_reply_structure(text: str) -> str:
    """``text`` with its ``<thought>`` and ``<action_input>`` elements blanked out, every offset kept.

    Those elements hold free text, reasoning or a tool's input, that may itself mention ``<action>`` or
    ``<answer>``; only the tags outside them say what the reply does.
    """
    return _XML_FREE_TEXT_ELEMENT_RE.sub(lambda match: " " * len(match.group(0)), text)


def _xml_tool_action(structure: str, is_tool: Callable[[str], bool]) -> re.Match | None:
    """The first ``<action>`` in a reply's structure that names a tool.

    Models fill in ``<action>None</action>``, or leave the template's empty tags, next to their answer, and
    prose can mention the tag. None of those makes the reply a tool call.
    """
    return next((action for action in _XML_ACTION_RE.finditer(structure) if is_tool(action.group(1))), None)


def xml_reply_has_action(text: str, is_tool: Callable[[str], bool]) -> bool:
    """Whether an XML reply calls a tool, ignoring tags mentioned inside its thought or tool input."""
    return _xml_tool_action(_xml_reply_structure(text), is_tool) is not None


def xml_reply_has_answer(text: str) -> bool:
    """Whether an XML reply has an ``<answer>`` of its own, not one mentioned inside its thought or tool input."""
    return bool(_XML_ANSWER_ELEMENT_RE.search(_xml_reply_structure(text)))


def drop_answer_after_xml_action(text: str, is_tool: Callable[[str], bool]) -> str:
    """The reply without an ``<answer>`` written after its tool call in the same block.

    Such an answer was written before the tool's result existed, so the action is what the step does.
    A reply whose answer comes first, or that calls no tool, is returned unchanged, and so are tags
    mentioned inside the thought or the tool input.
    """
    structure = _xml_reply_structure(text)
    action = _xml_tool_action(structure, is_tool)
    answer = _XML_ANSWER_ELEMENT_RE.search(structure)
    if not action or not answer or answer.start() < action.start():
        return text
    return text[: answer.start()] + text[answer.end() :]


class XMLParser:
    """
    Utility class for parsing XML-like output, often generated by LLMs.
    Prioritizes lxml for robustness, with fallbacks for common issues.
    """

    DEFAULT_PRESERVE_TAGS = ["answer", "thought"]

    @staticmethod
    def _clean_content(text: str) -> str:
        """
        Cleans the input string to remove common LLM artifacts and isolate XML.

        Args:
            text (str): The input string to be cleaned

        Returns:
            str: Cleaned string containing only the XML content
        """
        if not isinstance(text, str):
            return ""

        cleaned = text.strip()

        if cleaned.startswith("```") and cleaned.endswith("```"):
            cleaned = re.sub(r"^```.*?\n", "", cleaned)
            cleaned = re.sub(r"\n```$", "", cleaned)

        xml_matches = list(re.finditer(r"<(\w+)\b[^>]*>.*?</\1>", cleaned, re.DOTALL))
        if xml_matches:
            for match in reversed(xml_matches):
                candidate = match.group(0)
                if "<answer" in candidate:
                    cleaned = candidate
                    break
            else:
                if len(xml_matches) > 1:
                    cleaned = cleaned[xml_matches[0].start():xml_matches[-1].end()]
                else:
                    cleaned = xml_matches[-1].group(0)

        return cleaned

    @staticmethod
    def extract_content_with_regex_fallback(text: str, tag_name: str) -> str | None:
        """
        Extract tag content using regex as a fallback when XML parsing fails.
        Works with both complete and incomplete tags.

        Args:
            text (str): The XML-like text to extract content from
            tag_name (str): The name of the tag to extract content from

        Returns:
            str | None: The extracted content if found, None otherwise
        """
        complete_pattern = f"<{tag_name}[^>]*>(.*?)</{tag_name}>"
        complete_match = re.search(complete_pattern, text, re.DOTALL)

        if complete_match:
            content = complete_match.group(1).strip()
            if content:
                return content
            return None

        incomplete_pattern = f"<{tag_name}[^>]*>(.*?)(?=<(?!/{tag_name})|$)"
        incomplete_match = re.search(incomplete_pattern, text, re.DOTALL)

        if incomplete_match:
            content = incomplete_match.group(1).strip()
            if content:
                return content

        return None

    @staticmethod
    def preprocess_xml_content(
        text: str, required_tags: Sequence[str] = None, optional_tags: Sequence[str] = None
    ) -> dict[str, tuple[str, str]]:
        """
        Extract raw content for all tags that need special handling before parsing.
        Filters tags based on required and optional tags if provided.

        Args:
            text (str): The XML-like text to preprocess
            required_tags (Sequence[str], optional): List of tags that must be present
            optional_tags (Sequence[str], optional): List of tags that may be present

        Returns:
            dict[str, tuple[str, str]]: Dictionary mapping tag names to (modified_text, raw_content) tuples
        """
        extracted_contents = {}
        tags_to_process = set(XMLParser.DEFAULT_PRESERVE_TAGS)

        if required_tags:
            tags_to_process.update(required_tags)
        if optional_tags:
            tags_to_process.update(optional_tags)

        text = XMLParser._escape_unbalanced_reserved_tags(text, tags_to_process)

        def first_opening(tag: str) -> int:
            match = re.search(rf"<{re.escape(tag)}[\s>]", text)
            return match.start() if match else len(text)

        # Outer tags first: a tag opened earlier encloses the ones inside it (an <answer> quoted in an
        # <action_input>), which its placeholder then hides instead of them being cut out of its content.
        for tag in sorted(tags_to_process, key=lambda tag: (first_opening(tag), tag)):
            content = XMLParser.extract_content_with_regex_fallback(text, tag)
            if content:
                tag_pattern = f"<{tag}[^>]*>.*?</{tag}>"
                modified_text = re.sub(tag_pattern, f"<{tag}>CONTENT_PLACEHOLDER_{tag}</{tag}>", text, flags=re.DOTALL)
                extracted_contents[tag] = (modified_text, content)
                text = modified_text

        return extracted_contents

    @staticmethod
    def _escape_unbalanced_reserved_tags(text: str, tags: Sequence[str]) -> str:
        """Escape reserved-tag tokens that appear in prose instead of well-formed XML."""

        if not text:
            return text

        reserved = set(tags)
        token_pattern = re.compile(r"</?([A-Za-z_][\w\-]*)\b[^>]*>")
        stack: list[tuple[str, int, int]] = []
        spans_to_escape: list[tuple[int, int]] = []

        for match in token_pattern.finditer(text):
            tag = match.group(1)
            if tag not in reserved:
                continue

            token = match.group(0)
            is_closing = token.startswith("</")

            if not is_closing:
                stack.append((tag, match.start(), match.end()))
                continue

            if stack and stack[-1][0] == tag:
                stack.pop()
                continue

            found_matching_open = any(open_tag == tag for open_tag, _, _ in stack)
            if found_matching_open:
                while stack and stack[-1][0] != tag:
                    _, open_start, open_end = stack.pop()
                    spans_to_escape.append((open_start, open_end))
                if stack and stack[-1][0] == tag:
                    stack.pop()
            else:
                spans_to_escape.append((match.start(), match.end()))

        for _, open_start, open_end in stack:
            spans_to_escape.append((open_start, open_end))

        if not spans_to_escape:
            return text

        for start, end in sorted(spans_to_escape, reverse=True):
            token = text[start:end]
            escaped = token.replace("<", "&lt;").replace(">", "&gt;")
            text = text[:start] + escaped + text[end:]

        return text

    @staticmethod
    def _parse_with_lxml(cleaned_text: str) -> LET._Element | None:
        """
        Attempts to parse the cleaned text using lxml with recovery.

        Args:
            cleaned_text (str): The cleaned XML text to parse

        Returns:
            LET._Element | None: The parsed XML element if successful, None otherwise
        """
        if not cleaned_text:
            return None
        try:
            tags_to_check = ["thought", "answer", "action", "action_input", "output"]
            fixed_text = cleaned_text

            for tag in tags_to_check:
                opening_count = len(re.findall(f"<{tag}[^>]*>", fixed_text))
                closing_count = len(re.findall(f"</{tag}>", fixed_text))

                if opening_count > closing_count:
                    logger.debug(f"XMLParser: Adding missing </{tag}> tags")
                    if tag == "output":
                        fixed_text += f"</{tag}>"
                    else:
                        pos = fixed_text.find(f"<{tag}")
                        if pos >= 0:
                            next_tag_pos = fixed_text.find("<", pos + 1)
                            if next_tag_pos > 0 and f"</{tag}>" not in fixed_text[pos:next_tag_pos]:
                                fixed_text = fixed_text[:next_tag_pos] + f"</{tag}>" + fixed_text[next_tag_pos:]

            parser = LET.XMLParser(recover=True, encoding="utf-8")
            root = LET.fromstring(fixed_text.encode("utf-8"), parser=parser)  # nosec: B320
            return root
        except LET.XMLSyntaxError as e:
            logger.warning(f"XMLParser: lxml parsing failed with recovery: {e}. Content: {cleaned_text[:200]}...")
            return None
        except Exception as e:
            logger.error(f"XMLParser: Unexpected error during parsing: {e}. Content: {cleaned_text[:200]}...")
            return None

    @staticmethod
    def _extract_data_lxml(
        root: LET._Element,
        required_tags: Sequence[str],
        optional_tags: Sequence[str] = None,
        preserve_format_tags: Sequence[str] = None,
    ) -> dict[str, str]:
        """
        Extracts text content from specified tags using XPath.

        Args:
            root (LET._Element): The root XML element to extract data from
            required_tags (Sequence[str]): Tags that must be present in the output
            optional_tags (Sequence[str], optional): Tags to extract if present
            preserve_format_tags (Sequence[str], optional): Tags where original formatting should be preserved

        Returns:
            dict[str, str]: Dictionary mapping tag names to their extracted content

        Raises:
            TagNotFoundError: If a required tag is missing or empty
        """
        data = {}
        optional_tags = optional_tags or []
        preserve_format_tags = list(preserve_format_tags or [])

        for tag in XMLParser.DEFAULT_PRESERVE_TAGS:
            if tag not in preserve_format_tags:
                preserve_format_tags.append(tag)

        all_tags = list(required_tags) + list(optional_tags)

        for tag in all_tags:
            tag_content = None
            element_found = False
            elements = root.xpath(f".//{tag}")
            if elements:
                element_found = True
                for elem in elements:
                    if tag in preserve_format_tags:
                        xml_content = LET.tostring(elem, encoding="unicode", method="xml")
                        tag_pattern = re.compile(f"<{tag}[^>]*>(.*?)</{tag}>", re.DOTALL)
                        match = tag_pattern.search(xml_content)
                        text = match.group(1) if match else ""
                    else:
                        text = "".join(elem.itertext()).strip()

                    if not text and tag in required_tags:
                        raise TagNotFoundError(f"Required tag <{tag}> found but contains no text content.")

                    if text:
                        if text.startswith("CONTENT_PLACEHOLDER_"):
                            continue
                        tag_content = text
                        break

            if not element_found:
                try:
                    if root.getparent() is not None:
                        parent_elements = root.xpath(f"../{tag}")
                        if parent_elements:
                            element_found = True
                            for elem in parent_elements:
                                text_parent_child = "".join(elem.itertext()).strip()
                                if text_parent_child:
                                    tag_content = text_parent_child
                                    break
                except (AttributeError, Exception) as e:
                    logger.debug(f"XMLParser: Error checking parent for tag '{tag}': {e}")
                    pass

            if tag_content is not None:
                data[tag] = tag_content
            elif element_found and tag in required_tags and tag_content is None:
                raise TagNotFoundError(f"Required tag <{tag}> found but contains no text content.")
            elif not element_found and tag in required_tags:
                raise TagNotFoundError(
                    f"Required tag <{tag}> not found in the XML structure "
                    f"relative to the parsed root element ('{root.tag}') or its parent."
                )

        missing_required_after_all = [tag for tag in required_tags if tag not in data]
        if missing_required_after_all:
            raise TagNotFoundError(f"Required tags missing after extraction: {', '.join(missing_required_after_all)}")

        return data

    @staticmethod
    def _repair_json_newlines_in_strings(text: str) -> str:
        """
        Replace literal newlines inside double-quoted JSON string values with
        the escape sequence \\n so that json.loads can parse LLM output that
        used real line breaks instead of escaped newlines.
        """
        result = []
        i = 0
        in_double_quote = False
        escape_next = False
        while i < len(text):
            c = text[i]
            if escape_next:
                result.append(c)
                escape_next = False
                i += 1
                continue
            if c == "\\" and in_double_quote:
                escape_next = True
                result.append(c)
                i += 1
                continue
            if c == '"' and not escape_next:
                in_double_quote = not in_double_quote
                result.append(c)
                i += 1
                continue
            if in_double_quote and c in ("\r", "\n"):
                result.append("\\n")
                if c == "\r" and i + 1 < len(text) and text[i + 1] == "\n":
                    i += 1
                i += 1
                continue
            result.append(c)
            i += 1
        return "".join(result)

    @staticmethod
    def _unescape_html_in_json_values(obj: Any) -> Any:
        """Recursively unescape &lt; &gt; &amp; in string values so tool inputs get real < > &."""
        if isinstance(obj, str):
            return html.unescape(obj)
        if isinstance(obj, dict):
            return {k: XMLParser._unescape_html_in_json_values(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [XMLParser._unescape_html_in_json_values(v) for v in obj]
        return obj

    @staticmethod
    def _parse_json_fields(data: dict[str, str], json_fields: Sequence[str]) -> dict[str, Any]:
        """
        Parses specified fields in the data dictionary as JSON.

        Args:
            data (dict[str, str]): Dictionary of extracted tag contents
            json_fields (Sequence[str]): List of field names to parse as JSON

        Returns:
            dict[str, Any]: Dictionary with specified fields parsed as JSON objects

        Raises:
            JSONParsingError: If a JSON field cannot be parsed correctly
        """
        parsed_data = data.copy()
        for field in json_fields:
            if field in parsed_data:
                json_string = re.sub(r"^```(?:json)?\s*|```$", "", parsed_data[field].strip())
                try:
                    try:
                        parsed_data[field] = json.loads(json_string)
                    except json.JSONDecodeError:
                        repaired = XMLParser._repair_json_newlines_in_strings(json_string)
                        parsed_data[field] = json.loads(repaired)
                    parsed_data[field] = XMLParser._unescape_html_in_json_values(parsed_data[field])
                except json.JSONDecodeError as e:
                    error_message = (
                        f"Failed to parse JSON content for field '{field}'. "
                        f"Error: {e}. Original content: '{parsed_data[field][:100]}...'"
                    )
                    guidance = (
                        " Ensure the value is valid JSON with double quotes for keys and strings, "
                        'and proper escaping for special characters (e.g., \\n for newlines, \\" for quotes).'
                    )
                    raise JSONParsingError(error_message + guidance)
                except Exception as e:
                    raise JSONParsingError(f"Unexpected error parsing JSON for field '{field}': {e}")
        return parsed_data

    @staticmethod
    def parse(
        text: str,
        required_tags: Sequence[str],
        optional_tags: Sequence[str] = None,
        json_fields: Sequence[str] = None,
        preserve_format_tags: Sequence[str] = None,
        attempt_wrap: bool = True,
    ) -> dict[str, Any]:
        """
        Parse XML-like text to extract structured data from specified tags.

        This function employs a multi-stage parsing strategy:
        1. First cleans and preprocesses the input text
        2. Attempts extraction using regex for tags needing special handling
        3. Tries robust XML parsing with lxml (with auto-repair capabilities)
        4. Falls back to regex extraction for any remaining tags
        5. Processes JSON fields if specified

        Each stage has fallback mechanisms to handle various edge cases commonly
        seen in LLM-generated XML, including malformed tags, missing closing tags,
        and inconsistent formatting.

        Args:
            text (str): The XML-like text to parse
            required_tags (Sequence[str]): Tags that must be present in the output
            optional_tags (Sequence[str], optional): Tags to extract if present
            json_fields (Sequence[str], optional): Fields to parse as JSON objects
            preserve_format_tags (Sequence[str], optional): Tags where original formatting
                                                           should be preserved
            attempt_wrap (bool, optional): Whether to try wrapping content in a root tag
                                          if initial parsing fails

        Returns:
            dict[str, Any]: Dictionary mapping tag names to their extracted content

        Raises:
            ParsingError: If the input is empty or invalid
            TagNotFoundError: If a required tag is missing or empty
            JSONParsingError: If a JSON field cannot be parsed
        """
        optional_tags = optional_tags or []
        json_fields = json_fields or []
        preserve_format_tags = list(preserve_format_tags or [])

        required_optional_set = set(required_tags) | set(optional_tags)

        for tag in XMLParser.DEFAULT_PRESERVE_TAGS:
            if tag not in preserve_format_tags:
                preserve_format_tags.append(tag)
        cleaned_text = XMLParser._clean_content(text)
        if not cleaned_text:
            if text and text.strip():
                cleaned_text = text.strip()
            else:
                if required_tags:
                    raise ParsingError("Input text is empty or became empty after cleaning.")
                else:
                    return {}

        tags_to_process = set(XMLParser.DEFAULT_PRESERVE_TAGS)
        if required_tags:
            tags_to_process.update(required_tags)
        if optional_tags:
            tags_to_process.update(optional_tags)

        extracted_contents = XMLParser.preprocess_xml_content(cleaned_text, required_tags, optional_tags)

        modified_text = cleaned_text
        if extracted_contents:
            for tag, (tag_modified_text, _) in extracted_contents.items():
                modified_text = tag_modified_text

        result = {}
        for tag, (_, content) in extracted_contents.items():
            if tag in required_optional_set:
                result[tag] = content

        remaining_required = [tag for tag in required_tags if tag not in result]
        remaining_optional = [tag for tag in optional_tags if tag not in result]

        try:
            root = XMLParser._parse_with_lxml(modified_text)

            if root is None and attempt_wrap:
                wrapped_text = f"<root>{modified_text}</root>"
                root = XMLParser._parse_with_lxml(wrapped_text)

            if root is not None and (remaining_required or remaining_optional):
                xml_data = XMLParser._extract_data_lxml(
                    root, remaining_required, remaining_optional, preserve_format_tags
                )
                result.update(xml_data)
                remaining_required = [tag for tag in remaining_required if tag not in result]
                remaining_optional = [tag for tag in remaining_optional if tag not in result]
        except TagNotFoundError as e:
            logger.debug(
                "XMLParser: lxml extraction missing tag (will retry via fallback): %s",
                e,
            )
        except Exception as e:
            logger.warning(f"XMLParser: XML parsing failed: {e}")

        for tag in remaining_required:
            content = XMLParser.extract_content_with_regex_fallback(text, tag)
            if content:
                result[tag] = content
            else:
                empty_tag_pattern = f"<{tag}[^>]*>\\s*</{tag}>"
                if re.search(empty_tag_pattern, text):
                    raise TagNotFoundError(f"Required tag <{tag}> found but contains no text content.")
                else:
                    raise TagNotFoundError(f"Required tag <{tag}> not found even with fallback methods")

        for tag in remaining_optional:
            content = XMLParser.extract_content_with_regex_fallback(text, tag)
            if content:
                result[tag] = content

        if result:
            result = XMLParser._restore_placeholder_mentions(result, tags_to_process)

        if json_fields and result:
            result = XMLParser._parse_json_fields(result, json_fields)

        return result

    @staticmethod
    def _restore_placeholder_mentions(data: dict[str, Any], tags: Sequence[str]) -> dict[str, Any]:
        """Replace placeholder artifacts with escaped tag mentions."""

        restored = {}
        for key, value in data.items():
            if isinstance(value, str):
                for tag in tags:
                    placeholder = f"<{tag}>CONTENT_PLACEHOLDER_{tag}</{tag}>"
                    if placeholder in value:
                        value = value.replace(placeholder, f"&lt;{tag}&gt;")
                    # Escape any remaining raw occurrences of reserved tags
                    value = value.replace(f"<{tag}>", f"&lt;{tag}&gt;")
                    value = value.replace(f"</{tag}>", f"&lt;/{tag}&gt;")
                restored[key] = value
            else:
                restored[key] = value

        return restored

    @staticmethod
    def extract_first_tag_lxml(text: str, tags: Sequence[str]) -> str | None:
        """
        Extracts the text content of the first tag found from the list using lxml.
        Useful for simple cases like extracting just the final answer.

        Args:
            text (str): The XML-like text to extract content from
            tags (Sequence[str]): Ordered list of tags to look for

        Returns:
            str | None: Content of the first found tag, or None if no tags are found
        """
        cleaned_text = XMLParser._clean_content(text)
        if not cleaned_text:
            return None

        root = XMLParser._parse_with_lxml(cleaned_text)

        if root is None:
            wrapped_text = f"<root>{cleaned_text}</root>"
            root = XMLParser._parse_with_lxml(wrapped_text)

        if root is None:
            logger.warning(f"XMLParser: extract_first_tag_lxml failed to parse: {cleaned_text[:200]}...")
            return None

        for tag in tags:
            elements = root.xpath(f".//{tag}")
            if elements:
                for elem in elements:
                    content = "".join(elem.itertext()).strip()
                    if content:
                        return content
        return None

    @staticmethod
    def extract_first_tag_regex(text: str, tags: Sequence[str]) -> str | None:
        """
        Fallback method: Extracts the text content of the first tag found using regex.
        Less reliable than lxml, use only when lxml fails completely.

        Args:
            text (str): The XML-like text to extract content from
            tags (Sequence[str]): Ordered list of tags to look for

        Returns:
            str | None: Content of the first found tag, or None if no tags are found
        """
        if not isinstance(text, str):
            return None

        for tag in tags:
            match = re.search(f"<{tag}\\b[^>]*>(.*?)</{tag}>", text, re.DOTALL | re.IGNORECASE)
            if match:
                content = match.group(1).strip()
                if content:
                    return content
        return None

    @staticmethod
    def parse_unified_xml_format(text: str) -> dict[str, Any]:
        """
        Parse XML content using a unified structure for both tool calls and final answers.

        Args:
            text (str): The XML content to parse

        Returns:
            dict: A dictionary containing parsed data with the following structure:
                For tool calls:
                {
                    "is_final": False,
                    "thought": "extracted thought text",
                    "tools": [
                        {"name": "tool name", "input": parsed_json_input},
                        {"name": "tool name", "input": parsed_json_input},
                        ...
                    ]
                }

                For final answer:
                {
                    "is_final": True,
                    "thought": "extracted thought text",
                    "answer": "final answer text"
                }

        Raises:
            XMLParsingError: If the XML cannot be parsed
            TagNotFoundError: If required tags are missing
        """
        try:
            cleaned_text = XMLParser._clean_content(text)
            if not cleaned_text:
                raise XMLParsingError("Empty or invalid XML content")

            try:
                parsed_data = XMLParser.parse(cleaned_text, required_tags=["thought", "answer"], optional_tags=["o"])
                return {"is_final": True, "thought": parsed_data.get("thought"), "answer": parsed_data.get("answer")}
            except TagNotFoundError:
                pass

            root = XMLParser._parse_with_lxml(cleaned_text)
            if root is None:

                wrapped_text = f"<root>{cleaned_text}</root>"
                root = XMLParser._parse_with_lxml(wrapped_text)

            if root is None:
                raise XMLParsingError("Failed to parse XML content with lxml")

            thought_elems = root.xpath(".//thought")
            if not thought_elems:
                raise TagNotFoundError("Required tag <thought> not found")

            thought = "".join(thought_elems[0].itertext()).strip()

            tool_calls_elem = None
            for tag_name in ["tool_calls", "tools"]:
                elems = root.xpath(f".//{tag_name}")
                if elems:
                    tool_calls_elem = elems[0]
                    break

            if tool_calls_elem is None:
                raise TagNotFoundError("Required tag <tool_calls> or <tools> not found")

            tools = []
            for tool_elem in tool_calls_elem.xpath(".//tool"):

                name_elem = None
                for name_tag in ["n", "name", "tool_name"]:
                    name_elems = tool_elem.xpath(f".//{name_tag}")
                    if name_elems:
                        name_elem = name_elems[0]
                        break

                if name_elem is None:
                    continue

                input_elem = None
                for input_tag in ["input", "tool_input"]:
                    input_elems = tool_elem.xpath(f".//{input_tag}")
                    if input_elems:
                        input_elem = input_elems[0]
                        break

                if input_elem is None:
                    continue

                tool_name = "".join(name_elem.itertext()).strip()
                input_json_str = "".join(input_elem.itertext()).strip()

                try:

                    input_json_str = re.sub(r"^```(?:json)?\s*|```$", "", input_json_str.strip())
                    tool_input = json.loads(input_json_str)
                except json.JSONDecodeError as e:
                    logger.warning(f"Failed to parse JSON for tool {tool_name}: {e}")
                    continue

                tools.append({"name": tool_name, "input": tool_input})

            if not tools:
                raise TagNotFoundError("No valid tool elements found with both name and input tags")

            return {"is_final": False, "thought": thought, "tools": tools}

        except (XMLParsingError, TagNotFoundError):
            raise
        except Exception as e:
            raise XMLParsingError(f"Error parsing XML: {str(e)}")


def create_message_from_input(input_data: dict) -> Message | VisionMessage:
    """
    Create appropriate message type based on input data,
    automatically detecting and handling images and videos from either the
    dedicated images/videos fields or the generic files field.

    Args:
        input_data (dict): Input data dictionary containing:
            - 'input': Text input string
            - 'images': List of image data (URLs, bytes, or BytesIO objects)
            - 'videos': List of video data (URLs, bytes, or BytesIO objects)
            - 'files': List of file data (bytes or BytesIO objects)

    Returns:
        Message or VisionMessage: Appropriate message type for the input

    Note:
        Video content is only useful to models that accept native video input
        (e.g. Gemini). Check the target LLM's `is_video_input_supported` before
        relying on it; this function builds the content block regardless.
    """
    text_input = input_data.get("input", "")
    images = input_data.get("images", []) or []
    videos = input_data.get("videos", []) or []
    files = input_data.get("files", []) or []

    if not isinstance(images, list):
        images = [images]
    else:
        images = list(images)

    if not isinstance(videos, list):
        videos = [videos]
    else:
        videos = list(videos)

    declared_images, images = images, []
    for item in declared_images:
        (videos if not isinstance(item, str) and is_video_file(item) else images).append(item)

    declared_videos, videos = videos, []
    for item in declared_videos:
        (images if not isinstance(item, str) and is_image_file(item) else videos).append(item)

    for file in files:
        if is_image_file(file):
            logger.debug(f"File detected as image, adding to vision processing: {getattr(file, 'name', 'unnamed')}")
            images.append(file)
        elif is_video_file(file):
            logger.debug(f"File detected as video, adding to vision processing: {getattr(file, 'name', 'unnamed')}")
            videos.append(file)

    if not images and not videos:
        return Message(role=MessageRole.USER, content=text_input)

    content = []

    if text_input:
        content.append(VisionMessageTextContent(text=text_input))

    for image in images:
        try:
            content.append(VisionMessageImageContent(image_url=VisionMessageImageURL(url=media_url(image))))
        except Exception as e:
            logger.error(f"Error processing image: {str(e)}")

    for video in videos:
        try:
            video_url = media_url(video, VIDEO_URL_PREFIXES)
            content.append(VisionMessageFileContent(file=VisionMessageFileData(file_data=video_url)))
        except Exception as e:
            logger.error(f"Error processing video: {str(e)}")

    return VisionMessage(content=content, role=MessageRole.USER)


def is_image_file(file) -> bool:
    """
    Determine if a file is an image by examining its content

    Args:
        file: File-like object or bytes

    Returns:
        bool: True if the file is an image, False otherwise
    """
    try:
        if isinstance(file, io.BytesIO):
            pos = file.tell()
            file.seek(0)
            file_bytes = file.read(32)
            file.seek(pos)
        elif isinstance(file, bytes):
            file_bytes = file[:32]
        else:
            return False

        signatures = {
            b"\xff\xd8\xff": "jpg/jpeg",
            b"\x89PNG\r\n\x1a\n": "png",
            b"GIF87a": "gif",
            b"GIF89a": "gif",
            b"MM\x00*": "tiff",  # TIFF (big endian)
            b"II*\x00": "tiff",  # TIFF (little endian)
            b"BM": "bmp",
        }

        for sig, fmt in signatures.items():
            if file_bytes.startswith(sig):
                return True

        # RIFF is a generic container (WebP, AVI, WAV, ...); the real format is a 4-byte
        # tag at offset 8, so only RIFF/WEBP should be treated as an image here.
        if file_bytes.startswith(b"RIFF") and file_bytes[8:12] == b"WEBP":
            return True

        if isinstance(file, io.BytesIO):
            pos = file.tell()
            file.seek(0)
            mime = filetype.guess_mime(file.read(4096))
            file.seek(pos)
            return mime is not None and mime.startswith("image/")
        elif isinstance(file, bytes):
            mime = filetype.guess_mime(file)
            return mime is not None and mime.startswith("image/")

        return False
    except Exception as e:
        logger.error(f"Error checking if file is an image: {str(e)}")
        return False


def is_video_file(file) -> bool:
    """
    Determine if a file is a video by examining its content.

    Args:
        file: File-like object or bytes

    Returns:
        bool: True if the file is a video, False otherwise
    """
    try:
        if isinstance(file, io.BytesIO):
            pos = file.tell()
            file.seek(0)
            file_bytes = file.read(4096)
            file.seek(pos)
        elif isinstance(file, bytes):
            file_bytes = file[:4096]
        else:
            return False

        mime = filetype.guess_mime(file_bytes)
        return mime is not None and mime.startswith("video/")
    except Exception as e:
        logger.error(f"Error checking if file is a video: {str(e)}")
        return False


def bytes_to_data_url(image_bytes: bytes) -> str:
    """
    Convert image bytes to a data URL

    Args:
        image_bytes (bytes): Raw image bytes

    Returns:
        str: Data URL string (format: data:image/jpeg;base64,...)
    """
    try:
        mime_type = filetype.guess_mime(image_bytes)
        if not mime_type:
            if image_bytes[:2] == b"\xff\xd8":
                mime_type = "image/jpeg"
            elif image_bytes[:8] == b"\x89PNG\r\n\x1a\n":
                mime_type = "image/png"
            elif image_bytes[:6] in (b"GIF87a", b"GIF89a"):
                mime_type = "image/gif"
            else:
                mime_type = "application/octet-stream"

        encoded = base64.b64encode(image_bytes).decode("utf-8")
        return f"data:{mime_type};base64,{encoded}"
    except Exception as e:
        logger.error(f"Error converting image to data URL: {str(e)}")
        raise ValueError(f"Failed to convert image to data URL: {str(e)}")


# The strings an image or a video may be: URLs the model's provider fetches, a video's from Cloud Storage too, and
# data URLs. Any other string, a local path among them, is refused and never read: the agent's process may serve
# other tenants, and its files, such as /proc/self/environ, are not a run's to send its model.
IMAGE_URL_PREFIXES = ("data:", "http://", "https://")
VIDEO_URL_PREFIXES = (*IMAGE_URL_PREFIXES, "gs://")


def media_url(media: str | bytes | io.BytesIO, url_prefixes: tuple[str, ...] = IMAGE_URL_PREFIXES) -> str:
    """Return the URL a model is given for an image or a video: a URL as it stands, or the bytes as a data URL.

    Raises:
        ValueError: For a string that is no such URL, such as a local path, which is never read.
    """
    if isinstance(media, str):
        if not media.startswith(url_prefixes):
            raise ValueError(
                f"{media[:200]!r} is not a URL. Give an image or a video as an http(s) or data: URL, as bytes or as "
                "a file object: a local path is not read."
            )
        return media
    return bytes_to_data_url(media.getvalue() if isinstance(media, io.BytesIO) else media)


def decode_text_payload(value: bytes | bytearray) -> str | None:
    """The text a byte string holds, or ``None`` when it is genuinely binary.

    Tools hand back `bytes` for both: `HttpApiCall` leaves as bytes any body it does not read as JSON,
    so HTML, XML, JSON under another label and a JSON-labelled body that does not parse arrive this
    way and the model has to be able to read them. A NUL byte or a failed UTF-8 decode is what
    separates those from audio, images and archives.
    """
    try:
        text = bytes(value).decode("utf-8")
    except UnicodeDecodeError:
        return None
    return None if "\x00" in text else text


def describe_binary(value: bytes | bytearray) -> str:
    """Stand-in for binary a tool returned (audio, images, archives).

    The model cannot read bytes, and rendering them with ``str()`` spends thousands of tokens on
    escape sequences. The file itself still reaches the agent through the tool's ``files`` output.
    """
    return f"<{len(value)} bytes of binary data>"


def summarize_binary_tool_output(output: dict) -> str:
    """One line describing binary a tool produced, for the agent's observation.

    Names the file the tool returned, because that is what the model needs to refer to it later
    (to attach it, to hand it to another tool, to tell the user where it is).
    """
    content = output.get("content") or b""
    mime_type = output.get("mime_type")
    files = output.get("files") or []
    name = next((getattr(file, "name", None) for file in files if getattr(file, "name", None)), None)

    produced = f"{mime_type} ({len(content)} bytes)" if mime_type else f"{len(content)} bytes of binary data"
    if name:
        return f"Produced {produced}, returned as file '{name}'."
    return f"Produced {produced}."


def tool_output_text(output: dict) -> str:
    """What the model reads of a tool's output, whole: its content as text, or a line naming the binary it holds."""
    content = output.get("content")
    if isinstance(content, (bytes, bytearray)) and not decode_text_payload(content):
        return summarize_binary_tool_output(output)
    return process_tool_output_for_agent(content=content, truncate=False)


def told_file_names(names: Sequence[str], left_out: int = 0, why: str = "") -> str:
    """The files of one tool call as the model is told them: the first ``TOOL_FILES_NAMED`` by name, then how many
    more there are, so a call that returns thousands of files does not fill the model's context with their names.

    ``left_out`` counts the files the agent left out of the result, which have no name here: the count told holds
    them with the names cut, so the model reads one total, and ``why`` says why they were left out, with how many
    they are when names were cut too.
    """
    cut = max(len(names) - TOOL_FILES_NAMED, 0)
    named = ", ".join(names[:TOOL_FILES_NAMED])
    if not cut + left_out:
        return named
    told = f"{named} and {cut + left_out:,} more" if named else f"{left_out:,} more"
    if left_out and why:
        told += f" ({left_out:,} of them as {why})" if cut else f" ({why})"
    return told


def _json_fallback(value: Any) -> str:
    """Render what ``json.dumps`` refuses, so one binary field cannot fail a whole tool result."""
    if isinstance(value, (bytes, bytearray)):
        return decode_text_payload(value) or describe_binary(value)
    return str(value)


def _dump_for_agent(value: Any) -> str:
    """``value`` as indented JSON with its text as written, except a lone surrogate, which no UTF-8 request to the
    model can carry: it keeps its ``\\u`` escape, as an SMS cut inside an emoji parses to one."""
    text = json.dumps(value, indent=2, default=_json_fallback, ensure_ascii=False)
    return text if text.isascii() else text.encode("utf-8", "backslashreplace").decode("utf-8")


def process_tool_output_for_agent(content: Any, max_tokens: int = TOOL_MAX_TOKENS, truncate: bool = True) -> str:
    """
    Process tool output for agent consumption.

    This function converts various types of tool outputs into a string representation.
    It handles dictionaries (with or without a 'content' key), lists, tuples, and other
    types by converting them to a string. If the resulting string exceeds the maximum
    allowed length, it truncates the content.

    Args:
        content: The output from tool execution, which can be of various types.
        max_tokens: Maximum allowed token count for the content. The effective character
            limit is computed as max_tokens * CHARS_PER_TOKEN (assuming ~4 characters per token).
        truncate: Whether to truncate the content if it exceeds the maximum length.

    Returns:
        A processed string suitable for agent consumption.
    """
    if not isinstance(content, str):
        if isinstance(content, (bytes, bytearray)):
            content = decode_text_payload(content) or describe_binary(content)
        elif isinstance(content, dict):
            filtered_content = {k: v for k, v in content.items() if k != "files"}

            if "content" in filtered_content:
                inner_content = filtered_content["content"]
                if isinstance(inner_content, str):
                    content = inner_content
                elif isinstance(inner_content, (bytes, bytearray)):
                    content = decode_text_payload(inner_content) or describe_binary(inner_content)
                else:
                    content = _dump_for_agent(inner_content)
            else:
                content = _dump_for_agent(filtered_content) if filtered_content else ""
        elif isinstance(content, (list, tuple)):
            content = "\n".join(str(item) for item in content)
        else:
            content = str(content)

    # Template braces (`{{ .Values.image }}`) stay verbatim: observations are static messages, never
    # rendered as templates, and the model may write what it read back to a file.
    max_len_in_char: int = max_tokens * CHARS_PER_TOKEN

    if len(content) > max_len_in_char and truncate:
        half_length: int = (max_len_in_char - 100) // 2
        truncation_message: str = "\n...[Content truncated]...\n"
        content = content[:half_length] + truncation_message + content[-half_length:]

    return content


def normalize_tool_segment(value: str, fallback: str = "default", max_length: int = 80) -> str:
    """
    Normalize arbitrary text into a safe path/file name.

    Args:
        value (str): Text to normalize.
        fallback (str): Value to return if normalization yields empty string.
        max_length (int): Maximum length of the normalized segment.

    Returns:
        str: Normalized string for path/file name or fallback.
    """
    raw = (value or "").strip()
    camel_split = re.sub(r"([a-z0-9])([A-Z])", r"\1-\2", raw)
    normalized = re.sub(r"[^a-z0-9]+", "-", camel_split.lower()).strip("-")
    if not normalized:
        normalized = fallback
    return normalized[:max_length].strip("-") or fallback


def infer_tool_action_segment(tool_input: dict | str | None) -> str:
    """
    Infer an action segment (subdirectory) from tool input payload.

    Args:
        tool_input (dict | str | None): The tool input which may include 'action' or 'command'.

    Returns:
        str: Inferred action segment derived from the input.
    """
    if isinstance(tool_input, dict):
        action_value = tool_input.get("action")
        if isinstance(action_value, str) and action_value.strip():
            return normalize_tool_segment(action_value, fallback="default")

        command_value = tool_input.get("command")
        if isinstance(command_value, str) and command_value.strip():
            parts = [p for p in command_value.strip().split() if p][:3]
            return normalize_tool_segment("-".join(parts), fallback="default")

    if isinstance(tool_input, str) and tool_input.strip():
        parts = [p for p in tool_input.strip().split() if p][:3]
        return normalize_tool_segment("-".join(parts), fallback="default")

    return "default"


def infer_tool_file_context_segment(tool_name: str, tool_input: dict | str | None) -> str:
    """
    Infer a concise context segment for output file names.
    Args:
        tool_name (str): The name of the tool.
        tool_input (dict | str | None): Tool input that may contain context.

    Returns:
        str: Normalized context segment for filename or tool name.
    """
    text_candidates: list[str] = []
    if isinstance(tool_input, dict):
        for key in ("command", "query", "path", "url", "input", "prompt", "text"):
            value = tool_input.get(key)
            if isinstance(value, str) and value.strip():
                text_candidates.append(value)
    elif isinstance(tool_input, str) and tool_input.strip():
        text_candidates.append(tool_input)

    for candidate in text_candidates:
        token_match = re.search(r"\b[a-z0-9]+(?:-[a-z0-9]+)+\b", candidate.lower())
        if token_match:
            return normalize_tool_segment(f"{token_match.group(0)}-tools", fallback=normalize_tool_segment(tool_name))

    if text_candidates:
        words = re.findall(r"[a-z0-9]+", text_candidates[0].lower())
        if words:
            return normalize_tool_segment("-".join(words[-3:]), fallback=normalize_tool_segment(tool_name))

    return normalize_tool_segment(tool_name)


# An in-memory file store holds what it keeps in the agent's process for as long as the agent lives, so the outputs
# kept whole there are capped: a tool that returns a large body on every call must not grow the process without bound.
KEPT_OUTPUT_MAX_BYTES = 8 * 1024 * 1024
KEPT_OUTPUTS_MAX_BYTES = 64 * 1024 * 1024


class KeptOutputs:
    """Keeps the whole of the tool outputs an agent cuts in its in-memory file store, which it spills to in the store's
    place: no output past ``KEPT_OUTPUT_MAX_BYTES``, which is refused and so cut as when nothing can keep it, and
    ``KEPT_OUTPUTS_MAX_BYTES`` of them together at most, the oldest dropped first to make room for a new one.

    Only the run that cut an output reads it, by the path the cut names, so the agent drops them when its next run
    starts.
    """

    def __init__(self, backend: InMemoryFileStore):
        self.backend = backend
        # The size of each output kept, by path, oldest first.
        self._sizes: dict[str, int] = {}
        self._lock = threading.Lock()

    def store(
        self,
        file_path: str,
        content: str,
        content_type: str | None = None,
        metadata: dict[str, Any] | None = None,
        overwrite: bool = False,
    ) -> FileInfo:
        """Keep ``content`` at ``file_path``, as ``FileStore.store`` does.

        Raises:
            StorageError: ``content`` is past ``KEPT_OUTPUT_MAX_BYTES``.
        """
        data = content.encode("utf-8")
        if len(data) > KEPT_OUTPUT_MAX_BYTES:
            raise StorageError(
                f"{len(data)} bytes, past the {KEPT_OUTPUT_MAX_BYTES} an output kept in memory may hold",
                operation="store",
                path=file_path,
            )
        with self._lock:
            # One output fits within the cap by itself, so this ends before every output is dropped.
            while sum(self._sizes.values()) + len(data) > KEPT_OUTPUTS_MAX_BYTES:
                oldest = next(iter(self._sizes))
                del self._sizes[oldest]
                self.backend.delete(oldest)
            stored = self.backend.store(
                file_path=file_path, content=data, content_type=content_type, metadata=metadata, overwrite=overwrite
            )
            self._sizes[file_path] = len(data)
            return stored

    def adopt(self, paths: Iterable[str]) -> None:
        """Count the outputs the store holds at ``paths`` among those kept, as a resumed run keeps the ones the run it
        resumes kept; the next output kept makes room for itself."""
        with self._lock:
            for path in paths:
                self._sizes[path] = len(self.backend.retrieve(path))

    def drop(self) -> None:
        """Delete every output kept."""
        with self._lock:
            for path in self._sizes:
                self.backend.delete(path)
            self._sizes.clear()


def _spill_tool_output(
    prepared: str, tool_name: str, call_id: str | None, workspace: Any, max_chars: int
) -> str | None:
    """Keep the whole of an output longer than ``max_chars`` in the workspace, and show its head and tail.

    Args:
        prepared: The output, as the model would read it.
        tool_name: The tool that returned it.
        call_id: The call that returned it; the file is named after it.
        workspace: The agent's sandbox or file store.
        max_chars: How many characters the model is shown, the note naming the file included.

    Returns:
        The head and the tail of the output around a note naming the file that holds all of it, or None when it
        could not be saved.
    """
    tool_segment = normalize_tool_segment(tool_name, fallback="tool")
    call_segment = normalize_tool_segment(call_id or generate_uuid(), fallback="call")
    file_path = f"{TOOL_OUTPUT_FOLDER}/{tool_segment}/{call_segment}.txt"
    try:
        stored = workspace.store(
            file_path=file_path,
            content=prepared,
            content_type="text/plain",
            metadata={"source": "agent_tool_output", "tool_name": tool_name},
            overwrite=True,
        )
    except RunPausedException:
        raise
    except Exception as exc:
        # The error's text, not the error: a handler that keeps log records would keep the frames its traceback holds,
        # and with them the output.
        logger.warning(f"Failed to keep the whole output of tool {tool_name} at {file_path}: {exc}")
        return None

    total = len(prepared)
    note = "\n...[Showing {shown} of {total} characters; the whole output is in {path}]...\n"
    # The note says how much is shown, which depends on its own length: sized with the total, it is never too short.
    half = max(0, max_chars - len(note.format(shown=total, total=total, path=stored.path))) // 2
    return prepared[:half] + note.format(shown=2 * half, total=total, path=stored.path) + prepared[total - half :]


def _cut_tool_output(
    prepared: str,
    tool_name: str,
    *,
    max_tokens: int,
    spill_to: Any | None,
    call_id: str | None,
    spill_enabled: bool,
) -> str:
    """The output as the model is shown it: whole, or past its limit cut to its head and tail, whose whole is kept
    in ``spill_to`` when there is one."""
    max_chars = max_tokens * CHARS_PER_TOKEN
    if spill_enabled and spill_to is not None and len(prepared) > max_chars:
        spilled = _spill_tool_output(prepared, tool_name, call_id, spill_to, max_chars)
        if spilled is not None:
            return spilled
    return process_tool_output_for_agent(content=prepared, max_tokens=max_tokens, truncate=True)


def process_tool_output_with_sandbox_persistence(
    content: Any,
    tool_name: str,
    tool_input: dict | str | None,
    sandbox: Any | None = None,
    *,
    save_tool_output_to_sandbox: bool = False,
    sandbox_persistence_config: ToolOutputSandboxPersistenceConfig | None = None,
    max_tokens: int = TOOL_MAX_TOKENS,
    truncate: bool = True,
    spill_to: Any | None = None,
    call_id: str | None = None,
) -> str:
    """
    Process tool output and persist large payloads to sandbox files when available.

    If the processed output exceeds a threshold, the full content is stored in the given sandbox
    and a preview is returned. Otherwise an output longer than ``max_tokens`` allows is kept whole in
    ``spill_to`` and the model is shown its head and tail, with a note naming the file.

    Args:
        content (Any): Tool output, any type.
        tool_name (str): The tool's name.
        tool_input (dict | str | None): Tool input context.
        sandbox (Any | None): Optional sandbox object with 'store' method.
        save_tool_output_to_sandbox (bool): Whether this tool output should be persisted in sandbox
            if available.
        sandbox_persistence_config (ToolOutputSandboxPersistenceConfig | None): Persistence behavior config.
        max_tokens (int): Max allowed tokens for returned string.
        truncate (bool): Whether to truncate if over threshold and no sandbox persistence.
        spill_to (Any | None): The agent's sandbox or file store, to keep the whole of an output that is cut;
            None cuts it as before.
        call_id (str | None): The tool call that returned the output, which names the file that keeps it.

    Returns:
        str: Content, possibly a preview and sandbox path if large.
    """
    config = sandbox_persistence_config or ToolOutputSandboxPersistenceConfig()
    prepared = process_tool_output_for_agent(content=content, max_tokens=max_tokens, truncate=False)

    # Do not replace output with a sandbox summary if truncate is False.
    if not truncate:
        return prepared

    if (
        len(prepared) <= config.dump_threshold_chars
        or not config.enabled
        or not save_tool_output_to_sandbox
        or sandbox is None
    ):
        return _cut_tool_output(
            prepared,
            tool_name,
            max_tokens=max_tokens,
            spill_to=spill_to,
            call_id=call_id,
            spill_enabled=config.enabled,
        )

    tool_segment = normalize_tool_segment(tool_name, fallback="tool")
    action_segment = infer_tool_action_segment(tool_input)
    context_segment = infer_tool_file_context_segment(tool_name=tool_name, tool_input=tool_input)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    file_name = f"{timestamp}_{context_segment}.txt"
    target_path = f"{config.sandbox_tool_output_dir}/{tool_segment}/{action_segment}/{file_name}"

    try:
        sandbox.store(
            file_path=target_path,
            content=prepared,
            content_type="text/plain",
            metadata={"source": "agent_tool_output", "tool_name": tool_name, "action": action_segment},
            overwrite=True,
        )
    except Exception as exc:
        logger.warning("Failed to persist large tool output to sandbox at %s: %s", target_path, exc)
        return process_tool_output_for_agent(content=prepared, max_tokens=max_tokens, truncate=truncate)

    if config.preview_chars <= 0:
        preview_result = f"Tool output saved to: {target_path}"
    else:
        preview = prepared[: config.preview_chars]
        preview_result = f"Tool output saved to: {target_path}\n\nTool output preview:\n{preview}"
    return process_tool_output_for_agent(content=preview_result, max_tokens=max_tokens, truncate=truncate)


class ToolCacheEntry(BaseModel):
    """Key of an entry in the tool result cache the agent no longer keeps; kept so imports still work."""

    action: str
    action_input: dict | str

    model_config = ConfigDict(frozen=True)

    @model_validator(mode="before")
    @classmethod
    def convert_to_str(cls, data):
        if isinstance(data, dict):
            data["action_input"] = json.dumps(data.get("action_input"), sort_keys=True)
        return data


class SummarizationConfig(BaseModel):
    """Configuration for agent history summarization.

    Attributes:
        enabled (bool): Whether summarization is enabled. Defaults to False.
        max_token_context_length (int | None): Maximum number of tokens in prompt after
          which summarization will be applied. Defaults to None.
        context_usage_ratio (float): Relative percentage of tokens in prompt after which summarization will be applied.
        max_preserved_tokens (int): Maximum total tokens for preserved messages.
          When splitting history, recent messages are kept only up to this token budget.
          Defaults to 10000.
        token_budget_ratio (float): Fraction of the LLM context window used for input
          messages during summarization. The remainder is reserved for the summarization
          prompt and generated output. Defaults to 0.75.
    """

    model_config = ConfigDict(extra="ignore")

    enabled: bool = False
    max_token_context_length: int | None = None
    context_usage_ratio: float = Field(default=0.8, gt=0, le=1)
    max_preserved_tokens: int = Field(default=10000, ge=0)
    token_budget_ratio: float = Field(default=0.75, gt=0, lt=1)
