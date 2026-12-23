import codecs
import html as html_module
import html.parser
import re
from io import BytesIO
from pathlib import Path
from typing import Any, Literal

from lxml import etree  # nosec
from lxml import html as lxml_html  # nosec

from dynamiq.components.converters.base import BaseConverter, FileSkippedError
from dynamiq.components.converters.utils import build_source_metadata, get_filename_for_bytesio
from dynamiq.types import Document, DocumentCreationMode
from dynamiq.utils.logger import logger

UNICODE_BOMS_WITH_NULL_BYTES = (
    b"\xff\xfe",
    b"\xfe\xff",
    b"\xff\xfe\x00\x00",
    b"\x00\x00\xfe\xff",
)
UNICODE_BOMS = (*UNICODE_BOMS_WITH_NULL_BYTES, codecs.BOM_UTF8)
ENCODING_DECLARATION_PATTERN = re.compile(rb"<meta\b[^>]*charset|<\?xml\b[^>]*encoding", re.IGNORECASE)
# Markup whose text is not markup to the parser, so a "<meta charset" inside it declares nothing.
NON_MARKUP_PATTERN = re.compile(rb"<!--.*?-->|<(script|style)\b.*?</\1\s*>", re.IGNORECASE | re.DOTALL)
BODY_START_PATTERN = re.compile(rb"<body\b", re.IGNORECASE)
BLOCK_TAGS = (
    "address",
    "article",
    "aside",
    "dd",
    "details",
    "dl",
    "dt",
    "fieldset",
    "figcaption",
    "figure",
    "footer",
    "form",
    "header",
    "main",
    "nav",
    "section",
    "summary",
)
# Elements that break the line, so the words on either side of them inside a table cell stay apart.
CELL_BREAK_TAGS = {
    *BLOCK_TAGS,
    *(f"h{level}" for level in range(1, 7)),
    "blockquote",
    "br",
    "div",
    "hr",
    "li",
    "ol",
    "p",
    "pre",
    "table",
    "td",
    "th",
    "tr",
    "ul",
}
# The HTML standard caps colspan at 1000; a larger value would only pad the row with empty cells.
MAX_COLSPAN = 1000


class HTMLConverter(BaseConverter):
    """
    A component for converting HTML files to Documents using lxml.

    Initializes the object with the configuration for converting documents using
    lxml HTML parser.

    Args:
        document_creation_mode (Literal["one-doc-per-file"], optional):
            Determines how to create Documents from the HTML content. Currently only supports:
            - `"one-doc-per-file"`: Creates one Document per file.
                All content is converted to markdown format.
            Defaults to `"one-doc-per-file"`.

    Usage example:
        ```python
        from dynamiq.components.converters.html import HTMLConverter

        converter = HTMLConverter()
        documents = converter.run(paths=["a/file/path.html", "a/directory/path"])["documents"]
        ```
    """

    document_creation_mode: Literal[DocumentCreationMode.ONE_DOC_PER_FILE] = DocumentCreationMode.ONE_DOC_PER_FILE

    def _process_file(self, file: Path | BytesIO, metadata: dict[str, Any]) -> list[Any]:
        """
        Process a file and return a list of Documents.

        Args:
            file: Path to a file or BytesIO object
            metadata: Metadata to attach to the documents

        Returns:
            List of Documents
        """
        if isinstance(file, BytesIO):
            filepath = get_filename_for_bytesio(file)
        else:
            filepath = str(file)

        # Read the file content as bytes; decoding is delegated to lxml (see _parse_html_content)
        if isinstance(file, BytesIO):
            file.seek(0)
            html_content = file.read()
        else:
            with open(file, "rb") as f:
                html_content = f.read()

        try:
            elements = self._parse_html_content(html_content)
        except etree.ParserError as e:
            # libxml2 finds no element in a page that is empty or holds only whitespace or comments.
            raise FileSkippedError(f"HTML file '{filepath}' contains no extractable content.") from e

        return self._create_documents(
            filepath=filepath,
            elements=elements,
            document_creation_mode=self.document_creation_mode,
            metadata=metadata,
        )

    def _parse_html_content(self, html_content: bytes) -> lxml_html.HtmlElement:
        """
        Parse HTML content using lxml.

        Args:
            html_content: HTML content to parse

        Returns:
            lxml HTML element
        """
        if b"\x00" in html_content and not html_content.startswith(UNICODE_BOMS_WITH_NULL_BYTES):
            raise ValueError("File content is binary, not HTML")

        parser = None
        if not html_content.startswith(UNICODE_BOMS) and not self._declares_encoding(html_content):
            # Without a BOM or a declaration libxml2 reads the bytes as Latin-1, which garbles UTF-8 text.
            html_content = self._decode_undeclared(html_content).encode("utf-8")
            parser = lxml_html.HTMLParser(encoding="utf-8")

        try:
            # Bytes input lets lxml resolve the charset and encoding declaration itself;
            # a str input makes it reject pages starting with <?xml ... encoding=...?>.
            return lxml_html.fromstring(html_content, parser=parser)
        except etree.ParserError:
            cleaned = self._clean_html(html_content.decode("utf-8", errors="replace"))
            return lxml_html.fromstring(cleaned)

    @staticmethod
    def _declares_encoding(html_content: bytes) -> bool:
        """Whether the page's head declares an encoding; text in scripts, styles, comments and the body does not."""
        markup = NON_MARKUP_PATTERN.sub(b"", html_content)
        body_start = BODY_START_PATTERN.search(markup)
        head = markup[: body_start.start()] if body_start else markup
        return ENCODING_DECLARATION_PATTERN.search(head) is not None

    @staticmethod
    def _decode_undeclared(html_content: bytes) -> str:
        """Decode a page that names no encoding: UTF-8 when the bytes are valid UTF-8, else Windows-1252."""
        try:
            return html_content.decode("utf-8")
        except UnicodeDecodeError:
            # Windows-1252 is what browsers assume for Western pages and a superset of Latin-1.
            text = html_content.decode("cp1252", errors="replace")
            if "\ufffd" in text:
                logger.warning("HTML content is neither UTF-8 nor Windows-1252; undecodable bytes were replaced.")
            return text

    @staticmethod
    def _clean_html(html_content: str) -> str:
        """
        Clean malformed HTML.

        Args:
            html_content: HTML content to clean

        Returns:
            Cleaned HTML content
        """
        parser = html.parser.HTMLParser()
        try:
            return parser.unescape(html_content)
        except AttributeError:
            # Python 3.9 removed HTMLParser.unescape.
            return html_module.unescape(html_content)

    def _create_documents(
        self,
        filepath: str,
        elements: lxml_html.HtmlElement,
        document_creation_mode: DocumentCreationMode,
        metadata: dict[str, Any],
        **kwargs,
    ) -> list[Document]:
        """
        Create Documents from the HTML elements.
        """
        if document_creation_mode != DocumentCreationMode.ONE_DOC_PER_FILE:
            raise ValueError("HTMLConverter only supports one-doc-per-file mode")

        markdown_content = self._convert_to_markdown(elements)

        markdown_content = re.sub(r"\n{4,}", "\n\n", markdown_content)
        markdown_content = markdown_content.strip()
        if not markdown_content:
            raise FileSkippedError(f"HTML file '{filepath}' contains no extractable content.")

        metadata = build_source_metadata(metadata, filepath)

        return [Document(content=markdown_content, metadata=metadata)]

    def _convert_to_markdown(self, element: lxml_html.HtmlElement) -> str:
        """
        Convert HTML element to Markdown.

        Args:
            element: lxml HTML element

        Returns:
            Markdown string
        """
        markdown = MarkdownConverter()
        return markdown.convert_element(element)


class MarkdownConverter:
    """Helper class to convert HTML elements to Markdown format"""

    def __init__(self):
        self.tag_handlers = {
            "h1": self.handle_heading,
            "h2": self.handle_heading,
            "h3": self.handle_heading,
            "h4": self.handle_heading,
            "h5": self.handle_heading,
            "h6": self.handle_heading,
            "p": self.handle_paragraph,
            "a": self.handle_link,
            "img": self.handle_image,
            "strong": self.handle_strong,
            "b": self.handle_strong,
            "em": self.handle_emphasis,
            "i": self.handle_emphasis,
            "code": self.handle_code,
            "pre": self.handle_preformatted,
            "ul": self.handle_unordered_list,
            "ol": self.handle_ordered_list,
            "menu": self.handle_unordered_list,
            "li": self.handle_list_item,
            "br": self.handle_linebreak,
            "hr": self.handle_horizontal_rule,
            "table": self.handle_table,
            "tr": self.handle_table_row,
            "th": self.handle_table_cell,
            "td": self.handle_table_cell,
            "blockquote": self.handle_blockquote,
            "div": self.handle_block,
            "span": self.handle_inline,
            **{tag: self.handle_block for tag in BLOCK_TAGS},
        }

        self.list_state = []
        self.in_table = False
        self.table_headers = []
        self.table_rows = []
        self.current_row = []

    def convert_element(self, element: lxml_html.HtmlElement | str, parent_tag=None) -> str:
        """Convert an HTML element to Markdown recursively"""
        if element is None:
            return ""

        if isinstance(element, str) or element.tag == "text":
            text = element if isinstance(element, str) else element.text_content().strip()
            if text and parent_tag not in ["pre", "code"]:
                text = " ".join(text.split())
            return text

        tag = element.tag

        if tag is etree.Comment or tag in ["script", "style"]:
            return ""

        if tag == "html" or tag == "body" or tag == "document":
            return self.handle_document(element)

        if tag in self.tag_handlers:
            return self.tag_handlers[tag](element)

        return self.process_children(element)

    def process_children(self, element: lxml_html.HtmlElement, add_linebreaks=False) -> str:
        """Process all children of an element and join their markdown"""
        result = []

        if element.text and element.text.strip():
            result.append(element.text)

        for child in element:
            child_md = self.convert_element(child)
            if child_md:
                result.append(child_md)
            if child.tail:
                result.append(child.tail if child.tail.strip() else None)

        if add_linebreaks:
            return "\n".join([r for r in result if r and r.strip()])
        return self._join_inline(result)

    @staticmethod
    def _join_inline(parts: list[str | None]) -> str:
        """Join inline markdown, where None marks whitespace in the source that separates two words."""
        joined = ""
        pending_space = False
        for part in parts:
            if part is None:
                pending_space = bool(joined)
                continue
            if pending_space and not joined[-1].isspace() and not part[0].isspace():
                joined += " "
            pending_space = False
            joined += part
        return joined

    def handle_document(self, element: lxml_html.HtmlElement) -> str:
        """Handle document element (html or body)"""
        return self.process_children(element, True)

    def handle_heading(self, element: lxml_html.HtmlElement) -> str:
        """Handle heading elements (h1-h6)"""
        level = int(element.tag[1])
        content = element.text_content().strip()
        return f"\n\n{'#' * level} {content}\n\n"

    def handle_paragraph(self, element: lxml_html.HtmlElement) -> str:
        """Handle paragraph elements"""
        content = element.text or ""

        for child in element:
            content += self.convert_element(child)

            if child.tail:
                content += child.tail

        if not content.strip():
            return ""

        return f"\n\n{content}\n\n"

    def handle_link(self, element: lxml_html.HtmlElement) -> str:
        """Handle anchor elements"""
        href = element.get("href", "")
        content = element.text_content() or href

        if href.startswith("#"):
            anchor = href[1:]
            return f"[{content}](#{anchor})"

        return f"[{content}]({href})"

    def handle_image(self, element: lxml_html.HtmlElement) -> str:
        """Handle image elements"""
        src = element.get("src", "")
        alt = element.get("alt", "")
        title = element.get("title", "")
        if title:
            return f'![{alt}]({src} "{title}")'
        return f"![{alt}]({src})"

    def handle_strong(self, element: lxml_html.HtmlElement) -> str:
        """Handle strong/bold elements"""
        content = element.text_content().strip()
        return f"**{content}**"

    def handle_emphasis(self, element: lxml_html.HtmlElement) -> str:
        """Handle emphasis/italic elements"""
        content = element.text_content().strip()
        return f"*{content}*"

    def handle_code(self, element: lxml_html.HtmlElement) -> str:
        """Handle inline code elements"""
        if element.getparent() is not None and element.getparent().tag == "pre":
            return element.text_content()

        content = element.text_content()
        return f"`{content}`"

    def handle_preformatted(self, element: lxml_html.HtmlElement) -> str:
        """Handle preformatted code blocks"""
        code_element = element.find("code")
        if code_element is not None:
            content = code_element.text_content()
            language = ""
            for cls in code_element.get("class", "").split():
                if cls.startswith("language-"):
                    language = cls[9:]
                    break
            return f"\n```{language}\n{content}\n```\n"

        content = element.text_content()
        return f"\n```\n{content}\n```\n"

    def handle_unordered_list(self, element: lxml_html.HtmlElement) -> str:
        """Handle unordered list elements"""
        self.list_state.append({"type": "ul", "index": 0})
        content = self.process_children(element, True)
        self.list_state.pop()
        return f"\n{content}\n"

    def handle_ordered_list(self, element: lxml_html.HtmlElement) -> str:
        """Handle ordered list elements"""
        start = element.get("start", "1")
        try:
            start = int(start)
        except ValueError:
            start = 1

        self.list_state.append({"type": "ol", "index": start - 1})
        content = self.process_children(element, True)
        self.list_state.pop()
        return f"\n{content}\n"

    def handle_list_item(self, element: lxml_html.HtmlElement) -> str:
        """Handle list item elements"""
        if not self.list_state:
            # Browsers show an <li> outside a list as a bullet, so it is converted as a list of one item.
            self.list_state.append({"type": "ul", "index": 0})
            content = self.handle_list_item(element)
            self.list_state.pop()
            return f"\n{content}\n"

        if self.list_state[-1]["type"] == "ol":
            self.list_state[-1]["index"] += 1

        indent = "  " * (len(self.list_state) - 1)
        if self.list_state[-1]["type"] == "ul":
            bullet = "*"
        else:
            bullet = f"{self.list_state[-1]['index']}."

        content = element.text or ""

        for child in element:
            content += self.convert_element(child)

            if child.tail:
                content += child.tail

        return f"{indent}{bullet} {content}"

    def handle_linebreak(self, element: lxml_html.HtmlElement) -> str:
        """Handle line break elements"""
        return "\n"

    def handle_horizontal_rule(self, element: lxml_html.HtmlElement) -> str:
        """Handle horizontal rule elements"""
        return "\n\n---\n\n"

    def handle_table(self, element: lxml_html.HtmlElement) -> str:
        """Handle table elements"""
        self.in_table = True
        self.table_headers = []
        self.table_rows = []

        self.process_children(element)

        rows = [row for row in self.table_rows if any(row)]
        if not self.table_headers and rows:
            self.table_headers, rows = rows[0], rows[1:]

        if not self.table_headers:
            self.in_table = False
            return ""

        # The table ends at its last column that holds text: a cell written to span "all" columns, such as
        # colspan="100", must not widen every row.
        width = max(
            max((index + 1 for index, cell in enumerate(row) if cell), default=0) for row in [self.table_headers, *rows]
        )
        if width == 0:
            self.in_table = False
            return ""
        header = self.table_headers[:width] + [""] * (width - len(self.table_headers))
        result = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * width) + " |"]
        for row in rows:
            result.append("| " + " | ".join(row[:width] + [""] * (width - len(row))) + " |")

        self.in_table = False
        return "\n\n" + "\n".join(result) + "\n\n"

    def handle_table_row(self, element: lxml_html.HtmlElement) -> str:
        """Handle table row elements"""
        if not self.in_table:
            return ""

        self.current_row = []
        self.process_children(element)

        if element.findall("th") and not element.findall("td") and not self.table_headers:
            self.table_headers = self.current_row
        else:
            self.table_rows.append(self.current_row)

        return ""

    def handle_table_cell(self, element: lxml_html.HtmlElement) -> str:
        """Handle table cell elements"""
        if not self.in_table:
            return ""

        content = " ".join(self._cell_text(element).split())
        self.current_row.append(content.replace("|", "\\|"))
        # A cell spanning several columns keeps the cells after it under their own headers.
        self.current_row.extend([""] * (self._colspan(element) - 1))
        return ""

    @classmethod
    def _cell_text(cls, element: lxml_html.HtmlElement) -> str:
        """Return the text of a cell, separating the text of block elements and line breaks with spaces."""
        is_break = element.tag in CELL_BREAK_TAGS
        parts = [" "] if is_break else []
        if element.text and element.tag not in ("script", "style"):
            parts.append(element.text)
        for child in element:
            if isinstance(child.tag, str):
                parts.append(cls._cell_text(child))
            if child.tail:
                parts.append(child.tail)
        if is_break:
            parts.append(" ")
        return "".join(parts)

    @staticmethod
    def _colspan(element: lxml_html.HtmlElement) -> int:
        try:
            return min(max(int(element.get("colspan", "1")), 1), MAX_COLSPAN)
        except ValueError:
            return 1

    def handle_blockquote(self, element: lxml_html.HtmlElement) -> str:
        """Handle blockquote elements"""
        content = element.text_content()
        lines = content.split("\n")
        quoted_lines = [f"> {line}" if line.strip() else ">" for line in lines]
        return "\n\n" + "\n".join(quoted_lines) + "\n\n"

    def handle_block(self, element: lxml_html.HtmlElement) -> str:
        """Handle block-level elements like div"""
        content = self.process_children(element)
        return f"\n\n{content}\n\n"

    def handle_inline(self, element: lxml_html.HtmlElement) -> str:
        """Handle inline elements like span"""
        return self.process_children(element)
