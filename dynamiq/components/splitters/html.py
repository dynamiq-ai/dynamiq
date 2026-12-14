from copy import deepcopy
from importlib.util import find_spec
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, model_validator

from dynamiq.types import Document
from dynamiq.utils.lazy_imports import optional_dependency_error
from dynamiq.utils.logger import logger


class HTMLHeaderSplitterComponent(BaseModel):
    """Splits HTML content on header tags (``h1``..``h6``), keeping a header-path in metadata."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    DEFAULT_HEADERS_TO_SPLIT_ON: ClassVar[list[tuple[str, str]]] = [
        ("h1", "h1"),
        ("h2", "h2"),
        ("h3", "h3"),
        ("h4", "h4"),
    ]

    headers_to_split_on: list[tuple[str, str]] | None = None
    return_each_element: bool = False

    @model_validator(mode="after")
    def set_default_headers(self) -> "HTMLHeaderSplitterComponent":
        if self.headers_to_split_on is None:
            self.headers_to_split_on = list(self.DEFAULT_HEADERS_TO_SPLIT_ON)
        return self

    def run(self, documents: list[Document]) -> dict[str, list[Document]]:
        if not isinstance(documents, list):
            raise TypeError("HTMLHeaderSplitter expects a list of Documents as input.")
        results: list[Document] = []
        for doc in documents:
            if doc.content is None:
                raise ValueError(f"HTMLHeaderSplitter requires text content; document ID {doc.id} has none.")
            for chunk in self.split_text(doc.content):
                metadata = deepcopy(doc.metadata) if doc.metadata else {}
                metadata["source_id"] = doc.id
                metadata.update(chunk["metadata"])
                results.append(Document(content=chunk["content"], metadata=metadata))
        logger.debug(f"HTMLHeaderSplitter: split {len(documents)} documents into {len(results)} chunks.")
        return {"documents": results}

    def split_text(self, text: str) -> list[dict[str, Any]]:
        try:
            from bs4 import BeautifulSoup
            from bs4.element import Comment, Declaration, Doctype, ProcessingInstruction, Tag
        except ImportError as e:
            if optional_error := optional_dependency_error(e, type(self).__name__.removesuffix("Component")):
                raise optional_error from e
            raise

        soup = BeautifulSoup(text, "lxml" if _has_lxml() else "html.parser")

        header_tags = {tag for tag, _ in self.headers_to_split_on}
        header_levels_by_key = {metadata_key: int(tag[1:]) for tag, metadata_key in self.headers_to_split_on}

        chunks: list[dict[str, Any]] = []
        active_headers: dict[str, str] = {}
        buffer_lines: list[str] = []
        # Text of the current line: the inline content of one block element, joined as the page shows it.
        line_parts: list[str] = []
        line_block: Any = None
        line_preformatted = False

        def end_line() -> None:
            nonlocal line_parts
            raw_line = "".join(line_parts)
            line_parts = []
            line = raw_line.strip("\n").rstrip() if line_preformatted else " ".join(raw_line.split())
            if not line.strip():
                return
            if self.return_each_element:
                chunks.append({"content": line, "metadata": dict(active_headers)})
            else:
                buffer_lines.append(line)

        def flush() -> None:
            content = "\n".join(line for line in buffer_lines if line.strip())
            if content.strip():
                chunks.append({"content": content, "metadata": dict(active_headers)})

        for element in soup.body.descendants if soup.body else soup.descendants:
            # Skipped in the walk: removing each from the tree takes time that grows with the number of its siblings.
            if isinstance(element, Comment) or any(parent.name in _NON_CONTENT_ELEMENTS for parent in element.parents):
                continue
            if isinstance(element, Tag):
                if element.name in _NON_CONTENT_ELEMENTS:
                    continue
                if element.name in header_tags:
                    end_line()
                    if buffer_lines:
                        flush()
                        buffer_lines = []
                    level = int(element.name[1:])
                    for metadata_key in list(active_headers):
                        if header_levels_by_key[metadata_key] >= level:
                            active_headers.pop(metadata_key, None)
                    _, metadata_key = next(pair for pair in self.headers_to_split_on if pair[0] == element.name)
                    active_headers[metadata_key] = " ".join(element.get_text().split())
                elif element.name == "br" or element.name in _BLOCK_ELEMENTS:
                    end_line()
                continue
            if isinstance(element, (Declaration, Doctype, ProcessingInstruction)):
                continue
            if any(parent.name in header_tags for parent in element.parents):
                continue
            block = next((parent for parent in element.parents if parent.name in _BLOCK_ELEMENTS), None)
            if block is not line_block:
                end_line()
                line_block = block
                line_preformatted = any(parent.name in _PREFORMATTED_ELEMENTS for parent in element.parents)
            line_parts.append(str(element))
        end_line()
        if buffer_lines:
            flush()
        return chunks


class HTMLSectionSplitterComponent(HTMLHeaderSplitterComponent):
    """Variant that returns one chunk per HTML section, mirroring LangChain's ``HTMLSectionSplitter``."""

    xpath_filter: str | None = None

    def split_text(self, text: str) -> list[dict[str, Any]]:
        if not self.xpath_filter:
            return super().split_text(text)

        try:
            from lxml import etree, html  # nosec B410
        except ImportError as exc:
            raise ImportError("HTMLSectionSplitter xpath_filter requires the 'lxml' package.") from exc

        try:
            tree = html.fromstring(text)
            selected = tree.xpath(self.xpath_filter)
        except etree.XPathError as exc:
            raise ValueError(f"Invalid xpath_filter: {self.xpath_filter}") from exc

        scoped_html: list[str] = []
        for item in selected:
            if hasattr(item, "tag"):
                scoped_html.append(html.tostring(item, encoding="unicode"))
            elif item is not None:
                scoped_html.append(str(item))
        if not scoped_html:
            return []

        return super().split_text("\n".join(scoped_html))


# Code, styles and fallbacks for scripting or templating, which a reader of the page does not see as its text.
_NON_CONTENT_ELEMENTS = frozenset({"noscript", "script", "style", "template"})
# Elements that start a new line of text; the text of the inline elements between them forms one line.
_BLOCK_ELEMENTS = frozenset(
    {
        "address", "article", "aside", "blockquote", "body", "caption", "center", "dd", "details", "dialog", "dir",
        "div", "dl", "dt", "fieldset", "figcaption", "figure", "footer", "form", "frameset", "h1", "h2", "h3", "h4",
        "h5", "h6", "header", "hgroup", "hr", "html", "legend", "li", "main", "menu", "nav", "noframes", "ol",
        "option", "p", "pre", "section", "summary", "table", "tbody", "td", "tfoot", "th", "thead", "tr", "ul",
    }
)  # fmt: skip
# Elements whose whitespace, such as the indentation of code, is part of their text.
_PREFORMATTED_ELEMENTS = frozenset({"listing", "pre", "textarea", "xmp"})


def _has_lxml() -> bool:
    return find_spec("lxml") is not None
