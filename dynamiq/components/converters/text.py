import codecs
from io import BytesIO
from pathlib import Path
from typing import Any, Literal

from charset_normalizer import CharsetMatch, from_bytes

from dynamiq.components.converters.base import BaseConverter, FileSkippedError
from dynamiq.components.converters.utils import build_source_metadata, get_filename_for_bytesio
from dynamiq.types import Document, DocumentCreationMode
from dynamiq.utils.logger import logger

# Order matters: the UTF-32 BOMs start with the UTF-16 ones, so they must be matched first.
_BOM_ENCODINGS: list[tuple[bytes, str]] = [
    (codecs.BOM_UTF32_LE, "utf-32"),
    (codecs.BOM_UTF32_BE, "utf-32"),
    (codecs.BOM_UTF16_LE, "utf-16"),
    (codecs.BOM_UTF16_BE, "utf-16"),
    (codecs.BOM_UTF8, "utf-8-sig"),
]


# Windows and Excel save Western European text in Windows-1252, which charset_normalizer often scores no better than,
# or below, code pages that decode the same bytes to other letters (cp1250, cp1257, cp775).
WINDOWS_1252 = "cp1252"
# DOS, classic Mac OS, EBCDIC and HP code pages, which few files written today use.
_RARELY_USED_CODE_PAGES = frozenset(
    {
        "cp037",
        "cp273",
        "cp424",
        "cp437",
        "cp500",
        "cp720",
        "cp737",
        "cp775",
        "cp850",
        "cp852",
        "cp855",
        "cp856",
        "cp857",
        "cp858",
        "cp860",
        "cp861",
        "cp862",
        "cp863",
        "cp864",
        "cp865",
        "cp866",
        "cp869",
        "cp875",
        "cp1006",
        "cp1026",
        "cp1125",
        "cp1140",
        "hp_roman8",
        "mac_cyrillic",
        "mac_greek",
        "mac_iceland",
        "mac_latin2",
        "mac_roman",
        "mac_turkish",
    }
)


def _decodes_as(match: CharsetMatch, encoding: str) -> bool:
    return encoding == match.encoding or encoding in match.could_be_from_charset


def _windows_1252_is_likeliest(data: bytes, matches: list[CharsetMatch], best: CharsetMatch) -> bool:
    """Whether Windows-1252 decodes the bytes as well as charset_normalizer's best match.

    Windows-1252 has to decode them with no more chaos than any other encoding still in common use. When the best match
    is itself in common use, Windows-1252 also has to be as coherent: charset_normalizer then chose that code page on
    language evidence, such as Turkish letters that Windows-1252 would turn into Icelandic ones.
    """
    if not any(_decodes_as(match, WINDOWS_1252) for match in matches):
        # charset_normalizer stops early once multi-byte encodings look plausible, so it may not have tried cp1252.
        matches = [*matches, *from_bytes(data, cp_isolation=[WINDOWS_1252])]
    contenders = [match for match in matches if match.encoding not in _RARELY_USED_CODE_PAGES] or matches
    lowest_chaos = min(match.chaos for match in contenders)
    windows_1252 = [match for match in contenders if match.chaos <= lowest_chaos and _decodes_as(match, WINDOWS_1252)]
    if not windows_1252:
        return False
    if best.encoding in _RARELY_USED_CODE_PAGES:
        return True
    return max(match.coherence for match in windows_1252) >= best.coherence


def detect_encoding(data: bytes) -> str:
    """
    Detect the encoding of the data using charset_normalizer.
    Windows-1252 wins a tie with the other encodings in common use, unless their language evidence is stronger.
    If detection fails, fallback to "utf-8".
    """
    try:
        result = from_bytes(data)
        best = result.best()

        if best and best.encoding:
            encoding = WINDOWS_1252 if _windows_1252_is_likeliest(data, list(result), best) else best.encoding

            try:
                data.decode(encoding)
                return encoding
            except UnicodeDecodeError:
                logger.debug(f"Detected encoding '{encoding}' failed to decode. Falling back...")

        else:
            logger.debug("Encoding detection returned None. Falling back...")

    except Exception as e:
        logger.debug(f"Encoding detection error: {e}. Falling back...")

    return "utf-8"


def detect_text_encoding(data: bytes, complete: bool = False) -> str:
    """
    Choose the encoding of text: the one its BOM names, then UTF-8 when the bytes are valid UTF-8,
    then charset detection.

    Args:
        data: The text's bytes, or the first of them.
        complete: Whether the bytes are the whole text. Unless they are, a character cut off at
            their end does not rule out UTF-8.
    """
    for bom, encoding in _BOM_ENCODINGS:
        if data.startswith(bom):
            return encoding

    # UTF-16 or UTF-32 text without a BOM is valid UTF-8 when its characters are ASCII, but then most bytes are NUL.
    if data.count(b"\x00") * 4 < len(data):
        try:
            codecs.getincrementaldecoder("utf-8")().decode(data, final=complete)
            return "utf-8"
        except UnicodeDecodeError:
            pass
    return detect_encoding(data)


def decode_text_bytes(data: bytes, source: str | None = None) -> str:
    """
    Decode raw bytes to text in the encoding ``detect_text_encoding`` chooses, replacing
    the bytes that do not decode and dropping NUL characters. Always returns a string.

    Args:
        data: The bytes to decode.
        source: The file the bytes come from, named in the warning logged when bytes are replaced.
    """
    encoding = detect_text_encoding(data, complete=True)
    try:
        text = data.decode(encoding)
    except UnicodeDecodeError:
        logger.warning(f"{source or 'Text'} is not valid {encoding}; undecodable bytes were replaced with U+FFFD.")
        text = data.decode(encoding, errors="replace")
    # NUL is not a text character, and stores such as PostgreSQL reject text that holds it.
    return text.replace("\x00", "")


class TextFileConverter(BaseConverter):
    """
    A component for converting text files to Documents using the text file converter.

    Initializes the object with the configuration for converting documents using
    the text file converter.

    Args:
        document_creation_mode (Literal["one-doc-per-file"], optional):
            Determines how to create Documents from the text file content. Currently only supports:
            - `"one-doc-per-file"`: Creates one Document per file.
                All content is converted to markdown format.
            Defaults to `"one-doc-per-file"`.

    Usage example:
        ```python
        from dynamiq.components.converters.txt import TextFileConverter

        converter = TextFileConverter()
        documents = converter.run(paths=["a/file/path.txt", "a/directory/path"])["documents"]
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
            file.seek(0)
            data = file.read()
        else:
            filepath = str(file)
            with open(file, "rb") as f:
                data = f.read()

        content = decode_text_bytes(data, source=filepath)

        return self._create_documents(
            filepath=filepath,
            content=content,
            document_creation_mode=self.document_creation_mode,
            metadata=metadata,
        )

    def _create_documents(
        self,
        filepath: str,
        content: str,
        document_creation_mode: DocumentCreationMode,
        metadata: dict[str, Any],
        **kwargs,
    ) -> list[Document]:
        """
        Create Documents from the text content.
        """
        if document_creation_mode != DocumentCreationMode.ONE_DOC_PER_FILE:
            raise ValueError("TextFileConverter only supports one-doc-per-file mode")

        content = content.strip()
        if not content:
            raise FileSkippedError(f"Text file '{filepath}' contains no extractable content.")

        metadata = build_source_metadata(metadata, filepath)

        docs = [Document(content=content, metadata=metadata)]
        return docs

    def _detect_encoding(self, data: bytes) -> str:
        """
        Detect the encoding of the data using charset_normalizer.
        If detection fails, fallback to "utf-8".
        """
        return detect_encoding(data)
