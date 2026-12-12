import enum
import json
import re
from pathlib import PurePath
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator

from dynamiq.components.splitters.base import IdStrategy, LengthUnit
from dynamiq.components.splitters.code import CodeParser, CodeSplitterComponent
from dynamiq.components.splitters.html import HTMLHeaderSplitterComponent, HTMLSectionSplitterComponent
from dynamiq.components.splitters.json import RecursiveJsonSplitterComponent
from dynamiq.components.splitters.language import Language
from dynamiq.components.splitters.markdown_header import MarkdownHeaderSplitterComponent
from dynamiq.components.splitters.recursive_character import RecursiveCharacterSplitterComponent
from dynamiq.types import Document, DocumentContentNormalization, DocumentType
from dynamiq.utils.file_types import FileType
from dynamiq.utils.logger import logger


class AutoSplitterStrategy(str, enum.Enum):
    """Available splitter strategies for automatic document routing."""

    RECURSIVE_CHARACTER = "recursive_character"
    MARKDOWN_HEADER = "markdown_header"
    HTML_HEADER = "html_header"
    HTML_SECTION = "html_section"
    JSON = "json"
    CODE = "code"


class AutoSplitterRule(BaseModel):
    """Serializable rule used by :class:`AutoSplitterComponent` to select a splitter."""

    strategy: AutoSplitterStrategy
    file_types: list[str] = Field(default_factory=list)
    extensions: list[str] = Field(default_factory=list)
    content_types: list[str] = Field(default_factory=list)
    metadata: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def normalize_rule_values(self) -> "AutoSplitterRule":
        self.file_types = [_normalize_token(value) for value in self.file_types]
        self.extensions = [_normalize_extension(value) for value in self.extensions]
        self.content_types = [_normalize_token(value) for value in self.content_types]
        self.metadata = {key: _normalize_token(value) for key, value in self.metadata.items()}
        return self


def _default_rules() -> list[AutoSplitterRule]:
    return [
        AutoSplitterRule(
            strategy=AutoSplitterStrategy.JSON,
            file_types=["json"],
            extensions=["json"],
            content_types=["application/json", "text/json"],
        ),
        AutoSplitterRule(
            strategy=AutoSplitterStrategy.CODE,
            extensions=[
                "c",
                "cc",
                "cpp",
                "cs",
                "go",
                "java",
                "js",
                "jsx",
                "kt",
                "kts",
                "lua",
                "php",
                "proto",
                "py",
                "rb",
                "rs",
                "scala",
                "sol",
                "swift",
                "ts",
                "tsx",
            ],
        ),
        AutoSplitterRule(
            strategy=AutoSplitterStrategy.HTML_SECTION,
            file_types=["html"],
            content_types=["text/html", "application/xhtml+xml"],
        ),
        AutoSplitterRule(
            strategy=AutoSplitterStrategy.MARKDOWN_HEADER,
            file_types=["markdown"],
            extensions=["md", "markdown", "mdx"],
            content_types=["text/markdown", "text/x-markdown"],
        ),
    ]


class AutoSplitterComponent(BaseModel):
    """Routes each input document to a structure-aware splitter when possible.

    The component expects already-converted :class:`Document` objects. It uses
    explicit metadata first, then file/content metadata, then lightweight content
    sniffing. Documents that cannot be classified use ``fallback_strategy``.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    EXPLICIT_STRATEGY_METADATA_KEYS: ClassVar[tuple[str, ...]] = (
        "splitter_strategy",
        "splitter",
        "document_splitter",
    )

    chunk_size: int = Field(default=4000, gt=0)
    chunk_overlap: int = Field(default=200, ge=0)
    length_unit: LengthUnit = LengthUnit.CHARS
    keep_separator: bool = False
    strip_whitespace: bool = True
    add_start_index: bool = True
    add_chunk_index: bool = True
    merge_short_chunks: bool = True
    parent_chunk_size: int | None = None
    parent_chunk_overlap: int | None = None
    id_strategy: IdStrategy = IdStrategy.UUID

    rules: list[AutoSplitterRule] = Field(default_factory=_default_rules)
    fallback_strategy: AutoSplitterStrategy = AutoSplitterStrategy.RECURSIVE_CHARACTER
    fallback_on_error: bool = True
    infer_from_content: bool = True
    add_splitter_metadata: bool = True
    splitter_metadata_key: str = "splitter_strategy"
    refine_structured_chunks: bool = True
    repair_flattened_markdown: bool = True
    flattened_markdown_max_heading_level: int = Field(default=4, ge=1, le=6)

    json_max_chunk_size: int = Field(default=2000, gt=0)
    json_min_chunk_size: int | None = None
    json_convert_lists: bool = False

    markdown_headers_to_split_on: list[tuple[str, str]] | None = None
    markdown_strip_headers: bool = False
    markdown_return_each_line: bool = False

    html_headers_to_split_on: list[tuple[str, str]] | None = None
    html_return_each_element: bool = False
    html_xpath_filter: str | None = None

    code_parser: CodeParser = CodeParser.REGEX
    code_default_language: Language = Language.PYTHON

    _splitter_cache: dict[tuple[Any, ...], Any] = PrivateAttr(default_factory=dict)

    @model_validator(mode="after")
    def validate_config(self) -> "AutoSplitterComponent":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size.")
        if self.parent_chunk_size is not None and self.parent_chunk_size < self.chunk_size:
            raise ValueError("parent_chunk_size must be >= chunk_size when set.")
        if self.parent_chunk_overlap is None:
            self.parent_chunk_overlap = self.chunk_overlap
        return self

    def run(self, documents: list[Document]) -> dict[str, list[Document]]:
        if not isinstance(documents, list):
            raise TypeError("AutoSplitter expects a list of Documents as input.")
        if any(not isinstance(document, Document) for document in documents):
            raise TypeError("AutoSplitter expects a list of Documents as input.")

        split_documents: list[Document] = []
        for document in documents:
            if document.content is None:
                raise ValueError(f"AutoSplitter requires text content; document ID {document.id} has none.")
            split_documents.extend(self._split_document(document))

        logger.debug(f"AutoSplitter: split {len(documents)} documents into {len(split_documents)} chunks.")
        return {"documents": split_documents}

    def _split_document(self, document: Document) -> list[Document]:
        strategy, explicit = self._select_strategy(document)
        working_document = self._prepare_document(document, strategy)
        try:
            chunks = self._run_strategy(strategy, working_document)
        except Exception as exc:
            if explicit or not self.fallback_on_error or strategy == self.fallback_strategy:
                raise
            logger.warning(
                "AutoSplitter strategy %s failed for document %s; falling back to %s. Error: %s",
                strategy.value,
                document.id,
                self.fallback_strategy.value,
                exc,
            )
            strategy = self.fallback_strategy
            working_document = document
            chunks = self._run_strategy(strategy, working_document)
        else:
            if (
                not explicit
                and strategy != self.fallback_strategy
                and self._drops_text(strategy, working_document, chunks)
            ):
                logger.warning(
                    "AutoSplitter strategy %s leaves text of document %s out of every chunk; falling back to %s.",
                    strategy.value,
                    document.id,
                    self.fallback_strategy.value,
                )
                strategy = self.fallback_strategy
                working_document = document
                chunks = self._run_strategy(strategy, working_document)

        if self.refine_structured_chunks and strategy in {
            AutoSplitterStrategy.MARKDOWN_HEADER,
            AutoSplitterStrategy.HTML_HEADER,
            AutoSplitterStrategy.HTML_SECTION,
        }:
            chunks = self._refine_structured_chunks(working_document, chunks)

        if self.add_splitter_metadata:
            for chunk in chunks:
                metadata = dict(chunk.metadata or {})
                metadata[self.splitter_metadata_key] = strategy.value
                chunk.metadata = metadata
        return chunks

    def _run_strategy(self, strategy: AutoSplitterStrategy, document: Document) -> list[Document]:
        return self._get_splitter(strategy, document).run(documents=[document])["documents"]

    def _drops_text(self, strategy: AutoSplitterStrategy, document: Document, chunks: list[Document]) -> bool:
        """Whether a Markdown split left words of the document out of every chunk's content and header metadata.

        A heading followed by another heading of its level, or by the end of the document, has no chunk to carry it.
        """
        if strategy != AutoSplitterStrategy.MARKDOWN_HEADER:
            return False
        header_keys = [key for _, key in self._get_splitter(strategy, document).headers_to_split_on]
        placed_words: set[str] = set()
        for chunk in chunks:
            placed_words.update(_words(chunk.content))
            for key in header_keys:
                if (header := (chunk.metadata or {}).get(key)) is not None:
                    placed_words.update(_words(str(header)))
        return not _words(document.content) <= placed_words

    def _prepare_document(self, document: Document, strategy: AutoSplitterStrategy) -> Document:
        if not self.repair_flattened_markdown or strategy != AutoSplitterStrategy.MARKDOWN_HEADER:
            return document

        repaired_content = _repair_flattened_markdown(
            document.content,
            max_heading_level=self.flattened_markdown_max_heading_level,
        )
        if repaired_content == document.content:
            return document

        metadata = dict(document.metadata or {})
        metadata["content_normalization"] = DocumentContentNormalization.FLATTENED_MARKDOWN.value
        metadata["content_normalization_length_preserving"] = True
        return document.model_copy(update={"content": repaired_content, "metadata": metadata})

    def _refine_structured_chunks(self, source: Document, chunks: list[Document]) -> list[Document]:
        """Recursively split oversized sections without discarding their structural metadata."""
        recursive_splitter = self._get_splitter(AutoSplitterStrategy.RECURSIVE_CHARACTER, source)
        refined: list[Document] = []
        search_position = 0
        for chunk in chunks:
            section_start, section_end = _find_content_span(source.content, chunk.content, search_position)
            if section_start >= 0:
                search_position = section_end
            if recursive_splitter._length(chunk.content) <= self.chunk_size:
                refined.append(chunk)
                continue

            child_chunks = recursive_splitter.run(documents=[chunk])["documents"]
            child_search_position = section_start
            for child in child_chunks:
                metadata = dict(child.metadata or {})
                metadata["source_id"] = source.id
                child_start, _ = _find_content_span(
                    source.content,
                    child.content,
                    child_search_position,
                    section_end,
                )
                if section_start >= 0 and child_start >= 0 and "start_index" in metadata:
                    metadata["start_index"] = child_start
                    child_search_position = child_start + 1
                else:
                    metadata.pop("start_index", None)
                child.metadata = metadata
            refined.extend(child_chunks)

        for chunk_index, chunk in enumerate(refined):
            metadata = dict(chunk.metadata or {})
            metadata["chunk_index"] = chunk_index
            chunk.metadata = metadata
        return refined

    def _select_strategy(self, document: Document) -> tuple[AutoSplitterStrategy, bool]:
        metadata = document.metadata or {}
        explicit_strategy = self._explicit_strategy(metadata)
        if explicit_strategy is not None:
            return explicit_strategy, True

        features = _DocumentFeatures.from_document(document)
        content = document.content or ""

        if features.content_type:
            if "html" in features.content_type:
                return AutoSplitterStrategy.HTML_SECTION, False
            if "json" in features.content_type:
                return AutoSplitterStrategy.JSON, False
            if "markdown" in features.content_type:
                return AutoSplitterStrategy.MARKDOWN_HEADER, False

        if features.file_type == "html":
            return AutoSplitterStrategy.HTML_SECTION, False
        if features.file_type == "json":
            return AutoSplitterStrategy.JSON, False
        if features.file_type == "markdown":
            return AutoSplitterStrategy.MARKDOWN_HEADER, False
        if features.file_type in _PLAIN_TEXT_FILE_TYPES:
            for rule in self.rules:
                if features.matches(rule):
                    return rule.strategy, False
            if features.extension == "json":
                return AutoSplitterStrategy.JSON, False
            if features.extension in {"md", "markdown", "mdx"}:
                return AutoSplitterStrategy.MARKDOWN_HEADER, False
            if features.extension in _EXTENSION_TO_LANGUAGE:
                return AutoSplitterStrategy.CODE, False
            return self.fallback_strategy, False

        if features.extension == "json":
            return AutoSplitterStrategy.JSON, False
        if features.extension in {"md", "markdown", "mdx"}:
            return AutoSplitterStrategy.MARKDOWN_HEADER, False
        if features.extension in _EXTENSION_TO_LANGUAGE:
            return AutoSplitterStrategy.CODE, False

        # A PDF or a presentation is never HTML, so a word in angle brackets is prose there. Its text is Markdown when
        # the Textract, Unstructured or LLM converters wrote it, but one line starting with "# " is more likely prose,
        # such as "# of seats", so Markdown takes two headings there.
        min_markdown_headings = 2 if features.is_plain_text_source else 1
        if self.infer_from_content and not features.is_non_html_source and _looks_like_html(content):
            return AutoSplitterStrategy.HTML_SECTION, False
        if self.infer_from_content and (
            _looks_like_markdown(content, min_headings=min_markdown_headings)
            or (self.repair_flattened_markdown and _looks_like_flattened_markdown(content))
        ):
            return AutoSplitterStrategy.MARKDOWN_HEADER, False
        if self.infer_from_content and _looks_like_json(content):
            return AutoSplitterStrategy.JSON, False

        for rule in self.rules:
            if features.matches(rule):
                return rule.strategy, False

        return self.fallback_strategy, False

    def _explicit_strategy(self, metadata: dict[str, Any]) -> AutoSplitterStrategy | None:
        for key in self.EXPLICIT_STRATEGY_METADATA_KEYS:
            if key not in metadata:
                continue
            strategy = _coerce_strategy(metadata[key])
            if strategy is None:
                raise ValueError(f"Unsupported splitter strategy in metadata['{key}']: {metadata[key]}")
            return strategy
        return None

    def _get_splitter(self, strategy: AutoSplitterStrategy, document: Document) -> Any:
        language = self._infer_code_language(document) if strategy == AutoSplitterStrategy.CODE else None
        cache_key = (strategy, language.value if language else None)
        if cache_key not in self._splitter_cache:
            self._splitter_cache[cache_key] = self._build_splitter(strategy, language)
        return self._splitter_cache[cache_key]

    def _build_splitter(self, strategy: AutoSplitterStrategy, language: Language | None = None) -> Any:
        if strategy == AutoSplitterStrategy.RECURSIVE_CHARACTER:
            return RecursiveCharacterSplitterComponent(**self._base_splitter_kwargs())
        if strategy == AutoSplitterStrategy.MARKDOWN_HEADER:
            return MarkdownHeaderSplitterComponent(
                headers_to_split_on=self.markdown_headers_to_split_on,
                strip_headers=self.markdown_strip_headers,
                return_each_line=self.markdown_return_each_line,
            )
        if strategy == AutoSplitterStrategy.HTML_HEADER:
            return HTMLHeaderSplitterComponent(
                headers_to_split_on=self.html_headers_to_split_on,
                return_each_element=self.html_return_each_element,
            )
        if strategy == AutoSplitterStrategy.HTML_SECTION:
            return HTMLSectionSplitterComponent(
                headers_to_split_on=self.html_headers_to_split_on,
                return_each_element=self.html_return_each_element,
                xpath_filter=self.html_xpath_filter,
            )
        if strategy == AutoSplitterStrategy.JSON:
            return RecursiveJsonSplitterComponent(
                max_chunk_size=self.json_max_chunk_size,
                min_chunk_size=self.json_min_chunk_size,
                convert_lists=self.json_convert_lists,
            )
        if strategy == AutoSplitterStrategy.CODE:
            return CodeSplitterComponent(
                language=language or self.code_default_language,
                parser=self.code_parser,
                keep_separator=True,
                **self._base_splitter_kwargs(exclude_keep_separator=True),
            )
        raise ValueError(f"Unsupported splitter strategy: {strategy}")

    def _base_splitter_kwargs(self, exclude_keep_separator: bool = False) -> dict[str, Any]:
        kwargs = {
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "length_unit": self.length_unit,
            "strip_whitespace": self.strip_whitespace,
            "add_start_index": self.add_start_index,
            "add_chunk_index": self.add_chunk_index,
            "merge_short_chunks": self.merge_short_chunks,
            "parent_chunk_size": self.parent_chunk_size,
            "parent_chunk_overlap": self.parent_chunk_overlap,
            "id_strategy": self.id_strategy,
        }
        if not exclude_keep_separator:
            kwargs["keep_separator"] = self.keep_separator
        return kwargs

    def _infer_code_language(self, document: Document) -> Language:
        features = _DocumentFeatures.from_document(document)
        if features.extension in _EXTENSION_TO_LANGUAGE:
            return _EXTENSION_TO_LANGUAGE[features.extension]
        language = (document.metadata or {}).get("language")
        if language:
            try:
                return Language(str(language).lower())
            except ValueError:
                logger.debug("Unsupported code language metadata value: %s", language)
        return self.code_default_language


class _DocumentFeatures(BaseModel):
    file_type: str | None = None
    extension: str | None = None
    content_type: str | None = None
    source_file_type: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def is_plain_text_source(self) -> bool:
        return self.extension in _PLAIN_TEXT_SOURCE_EXTENSIONS or self.source_file_type in _PLAIN_TEXT_SOURCE_TYPES

    @property
    def is_non_html_source(self) -> bool:
        return (
            self.is_plain_text_source
            or self.extension in _MARKDOWN_SOURCE_EXTENSIONS
            or self.source_file_type in _MARKDOWN_SOURCE_TYPES
        )

    @classmethod
    def from_document(cls, document: Document) -> "_DocumentFeatures":
        metadata = document.metadata or {}
        file_path = metadata.get("file_path") or metadata.get("source") or metadata.get("filename")
        extension = metadata.get("extension") or metadata.get("file_extension")
        if not extension and file_path:
            suffix = PurePath(str(file_path)).suffix
            extension = suffix[1:] if suffix.startswith(".") else suffix

        file_type = metadata.get("file_type") or metadata.get("document_type") or metadata.get("type")
        content_type = metadata.get("content_type") or metadata.get("mime_type") or metadata.get("mimetype")
        source_file_type = metadata.get("source_file_type")

        return cls(
            file_type=_normalize_token(file_type) if file_type else None,
            extension=_normalize_extension(extension) if extension else None,
            content_type=_normalize_token(content_type) if content_type else None,
            source_file_type=_normalize_token(source_file_type) if source_file_type else None,
            metadata=metadata,
        )

    def matches(self, rule: AutoSplitterRule) -> bool:
        has_conditions = False

        if rule.file_types:
            has_conditions = True
            if self.file_type not in rule.file_types:
                return False

        if rule.extensions:
            has_conditions = True
            if self.extension not in rule.extensions:
                return False

        if rule.content_types:
            has_conditions = True
            if self.content_type is None:
                return False
            if not any(
                self.content_type == value or self.content_type.startswith(f"{value};") for value in rule.content_types
            ):
                return False

        if rule.metadata:
            has_conditions = True
            for key, expected in rule.metadata.items():
                actual = self.metadata.get(key)
                if actual is None or _normalize_token(actual) != expected:
                    return False

        return has_conditions


_STRATEGY_ALIASES = {
    "recursive": AutoSplitterStrategy.RECURSIVE_CHARACTER,
    "recursive_character": AutoSplitterStrategy.RECURSIVE_CHARACTER,
    "recursivecharactersplitter": AutoSplitterStrategy.RECURSIVE_CHARACTER,
    "markdown": AutoSplitterStrategy.MARKDOWN_HEADER,
    "markdown_header": AutoSplitterStrategy.MARKDOWN_HEADER,
    "markdownheadersplitter": AutoSplitterStrategy.MARKDOWN_HEADER,
    "html": AutoSplitterStrategy.HTML_SECTION,
    "html_header": AutoSplitterStrategy.HTML_HEADER,
    "htmlheadersplitter": AutoSplitterStrategy.HTML_HEADER,
    "html_section": AutoSplitterStrategy.HTML_SECTION,
    "htmlsectionsplitter": AutoSplitterStrategy.HTML_SECTION,
    "json": AutoSplitterStrategy.JSON,
    "recursive_json": AutoSplitterStrategy.JSON,
    "recursivejsonsplitter": AutoSplitterStrategy.JSON,
    "code": AutoSplitterStrategy.CODE,
    "codesplitter": AutoSplitterStrategy.CODE,
}

_PLAIN_TEXT_FILE_TYPES = {"csv", "text", DocumentType.TABLE.value, DocumentType.TABLE_ROW.value}

# Sources by file extension, or by the source_file_type MultiFileTypeConverter stamps. The PDF and presentation
# converters emit plain text; the document and spreadsheet converters emit Markdown; none of them emits HTML.
_PLAIN_TEXT_SOURCE_EXTENSIONS = {"odp", "pdf", "ppt", "pptx"}
_PLAIN_TEXT_SOURCE_TYPES = {FileType.PDF.value, FileType.PRESENTATION.value, FileType.PPTX_PRESENTATION.value}
_MARKDOWN_SOURCE_EXTENSIONS = {"csv", "doc", "docx", "ods", "odt", "rtf", "tsv", "xls", "xlsm", "xlsx"}
_MARKDOWN_SOURCE_TYPES = {FileType.DOCUMENT.value, FileType.DOCX_DOCUMENT.value, FileType.SPREADSHEET.value}

_HTML_ELEMENTS = frozenset(
    {
        "a", "abbr", "acronym", "address", "applet", "area", "article", "aside", "audio", "b", "base", "basefont",
        "bdi", "bdo", "bgsound", "big", "blink", "blockquote", "body", "br", "button", "canvas", "caption", "center",
        "cite", "code", "col", "colgroup", "data", "datalist", "dd", "del", "details", "dfn", "dialog", "dir", "div",
        "dl", "dt", "em", "embed", "fieldset", "figcaption", "figure", "font", "footer", "form", "frame", "frameset",
        "h1", "h2", "h3", "h4", "h5", "h6", "head", "header", "hgroup", "hr", "html", "i", "iframe", "image", "img",
        "input", "ins", "isindex", "kbd", "keygen", "label", "legend", "li", "link", "listing", "main", "map", "mark",
        "marquee", "math", "menu", "menuitem", "meta", "meter", "multicol", "nav", "nextid", "nobr", "noembed",
        "noframes", "noscript", "object", "ol", "optgroup", "option", "output", "p", "param", "picture", "plaintext",
        "pre", "progress", "q", "rb", "rp", "rt", "rtc", "ruby", "s", "samp", "script", "search", "section", "select",
        "slot", "small", "source", "spacer", "span", "strike", "strong", "style", "sub", "summary", "sup", "svg",
        "table", "tbody", "td", "template", "textarea", "tfoot", "th", "thead", "time", "title", "tr", "track", "tt",
        "u", "ul", "var", "video", "wbr", "xmp",
    }
)  # fmt: skip
_HTML_DOCUMENT_TAG = re.compile(r"<(?:!doctype\s+html|html|head|body)\b", re.IGNORECASE)
_HTML_BLOCK_TAG = re.compile(
    r"<(/?)(article|aside|blockquote|dd|div|dl|dt|footer|h[1-6]|header|li|main|nav|ol|p|pre|section|table|td|th|tr|ul)"
    r"\b[^<>]*>",
    re.IGNORECASE,
)
_MIN_BALANCED_HTML_BLOCKS = 3
_TAG_NAME = re.compile(r"</?([A-Za-z][\w:.-]*)")
# Comments and elements whose content is not HTML elements, so a "<" inside them opens no tag.
_OPAQUE_HTML_START = re.compile(r"<!--|<(script|style|textarea|title|xmp|svg|math)\b", re.IGNORECASE)

_EXTENSION_TO_LANGUAGE = {
    "c": Language.C,
    "cc": Language.CPP,
    "cpp": Language.CPP,
    "cs": Language.CSHARP,
    "go": Language.GO,
    "java": Language.JAVA,
    "js": Language.JS,
    "jsx": Language.JS,
    "kt": Language.KOTLIN,
    "kts": Language.KOTLIN,
    "lua": Language.LUA,
    "php": Language.PHP,
    "proto": Language.PROTO,
    "py": Language.PYTHON,
    "rb": Language.RUBY,
    "rs": Language.RUST,
    "scala": Language.SCALA,
    "sol": Language.SOL,
    "swift": Language.SWIFT,
    "ts": Language.TS,
    "tsx": Language.TS,
}


def _find_content_span(source: str, content: str, start: int = 0, end: int | None = None) -> tuple[int, int]:
    """Locate splitter output while allowing Markdown-removed blank lines."""
    search_end = len(source) if end is None else end
    exact_start = source.find(content, start, search_end)
    if exact_start >= 0:
        return exact_start, exact_start + len(content)
    if "\n" not in content:
        return -1, -1

    # Whitespace-only lines are left to the possessive gap, so each line can match only one way. A gap that could
    # also give way to a whitespace-only line of the content backtracks exponentially on a run of such lines.
    lines = [line for line in content.split("\n") if line.strip()]
    if not lines:
        return -1, -1
    blank_lines = r"\n(?:[^\S\n]*\n)*+"
    pattern = blank_lines.join(re.escape(line) for line in lines)
    match = re.search(pattern, source[start:search_end])
    if match is None:
        return -1, -1
    return start + match.start(), start + match.end()


def _coerce_strategy(value: Any) -> AutoSplitterStrategy | None:
    if isinstance(value, AutoSplitterStrategy):
        return value
    normalized = _normalize_token(value).replace("-", "_").replace(" ", "_")
    try:
        return AutoSplitterStrategy(normalized)
    except ValueError:
        return _STRATEGY_ALIASES.get(normalized)


def _normalize_token(value: Any) -> str:
    return str(value).strip().lower()


def _normalize_extension(value: Any) -> str:
    return _normalize_token(value).lstrip(".")


def _looks_like_html(text: str) -> bool:
    """Whether the text is an HTML document or fragment that the HTML parser can split without losing words.

    A tag name in prose, such as "<div>" or "<user>", is not enough: the text needs an html, head or body tag or a
    doctype, or several block elements that are opened and closed. Text with a tag that is not an HTML element, such
    as "<install_dir>" or the "<y and y>" of "x<y and y>z", is not routed either, since the parser would drop it.
    """
    sample = text[:4000]
    if _HTML_DOCUMENT_TAG.search(sample) is None and _balanced_html_blocks(sample) < _MIN_BALANCED_HTML_BLOCKS:
        return False
    return all(
        name in _HTML_ELEMENTS or "-" in name or ":" in name
        for name in (match.group(1).lower() for match in _TAG_NAME.finditer(_without_opaque_html(text)))
    )


def _balanced_html_blocks(text: str) -> int:
    opened: dict[str, int] = {}
    closed: dict[str, int] = {}
    for match in _HTML_BLOCK_TAG.finditer(text):
        counts = closed if match.group(1) else opened
        name = match.group(2).lower()
        counts[name] = counts.get(name, 0) + 1
    return sum(min(count, closed.get(name, 0)) for name, count in opened.items())


def _without_opaque_html(text: str) -> str:
    """Drop comments and the content of script, style and similar elements, which may hold a "<" that opens no tag."""
    parts: list[str] = []
    position = 0
    while (start := _OPAQUE_HTML_START.search(text, position)) is not None:
        parts.append(text[position : start.start()])
        element = start.group(1)
        end_pattern = r"-->" if element is None else rf"</{re.escape(element)}\s*>"
        end = re.compile(end_pattern, re.IGNORECASE).search(text, start.end())
        if end is None:
            return "".join(parts)
        position = end.end()
    parts.append(text[position:])
    return "".join(parts)


def _words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text))


def _looks_like_markdown(text: str, min_headings: int = 1) -> bool:
    return len(re.findall(r"(?m)^\s{0,3}#{1,6}\s+\S", text[:4000])) >= min_headings


def _looks_like_flattened_markdown(text: str) -> bool:
    if text.count("\n") > 1:
        return False
    return len(re.findall(r"(?<=\S)[ \t]+#{1,6}[ \t]+\S", text[:4000])) >= 2


def _looks_like_json(text: str) -> bool:
    stripped = text.strip()
    if not stripped or stripped[0] not in "[{":
        return False
    try:
        json.loads(stripped)
    except json.JSONDecodeError:
        return False
    return True


def _repair_flattened_markdown(text: str, max_heading_level: int = 4) -> str:
    """Restore line starts before inline Markdown headings in flattened documents."""
    if text.count("\n") > 1:
        return text

    return re.sub(
        rf"(?<=\S)[ \t]+(?=#{{1,{max_heading_level}}}[ \t]+\S)",
        lambda match: "\n" + match.group(0)[1:],
        text,
    )
