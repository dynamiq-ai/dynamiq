import copy
import enum
import re
from io import BytesIO
from pathlib import Path
from typing import Any, Literal, Mapping

from pypdf import PageObject, PdfReader
from pypdf.errors import DependencyError, FileNotDecryptedError, PyPdfError
from pypdf.generic import NullObject, PdfObject

from dynamiq.components.converters.base import BaseConverter, FileSkippedError
from dynamiq.components.converters.utils import build_source_metadata, get_filename_for_bytesio
from dynamiq.types import Document, DocumentCreationMode
from dynamiq.utils.logger import logger

# pypdf reports a damaged file or page with its own errors and with built-in ones such as ValueError.
PDF_READ_ERRORS = (
    PyPdfError,
    DependencyError,
    ValueError,
    TypeError,
    KeyError,
    IndexError,
    AttributeError,
    AssertionError,
    NotImplementedError,
    ZeroDivisionError,
)


class ExtractionMode(str, enum.Enum):
    PLAIN = "plain"
    LAYOUT = "layout"


class PyPDFFileConverter(BaseConverter):
    document_creation_mode: Literal[DocumentCreationMode.ONE_DOC_PER_FILE, DocumentCreationMode.ONE_DOC_PER_PAGE] = (
        DocumentCreationMode.ONE_DOC_PER_FILE
    )
    extraction_mode: ExtractionMode = ExtractionMode.PLAIN

    """
    A component for converting files to Documents using the PyPDFReader (hosted or running locally).

          Initializes the object with the configuration for converting documents using
          the PyPDF.

          Args:
          document_creation_mode (Literal["one-doc-per-file", "one-doc-per-page", "one-doc-per-element"], optional):
              Determines how to create Documents from the elements returned by PdfReader. Options are:
              - `"one-doc-per-file"`: Creates one Document per file.
                  All elements are concatenated into one text field.
              - `"one-doc-per-page"`: Creates one Document per page.
                  All elements on a page are concatenated into one text field.
              Defaults to `"one-doc-per-file"`.
          extraction_mode(ExtractionMode): Type of text extraction format.

        Usage example:
            ```python
            from dynamiq.components.converters.pypdf.file_converter import PyPdfFileConverter

            converter = PyPdfFileConverter()
            documents = converter.run(paths=["a/file/path.pdf", "a/directory/path"])["documents"]
            ```
    """

    def __init__(self, *args, **kwargs):
        super().__init__(**kwargs)

    def _process_file(self, file: Path | BytesIO, metadata: dict[str, Any]) -> list[Any]:
        """
        Process a single file and create documents.

        Args:
            file (Union[Path, BytesIO]): The file to process.
            metadata (Dict[str, Any]): Metadata to attach to the documents.

        Returns:
            List[Any]: A list of created documents.

        Raises:
            ValueError: If the file object doesn't have a name and its extension can't be guessed.
            TypeError: If the file argument is neither a Path nor a BytesIO object.
        """
        if isinstance(file, Path):
            file_path = str(file)
            elements = self._partition_file_into_elements(file_path)
        elif isinstance(file, BytesIO):
            file_path = get_filename_for_bytesio(file)
            elements = self._partition_file_into_elements(file)
        else:
            raise TypeError("Expected a Path object or a BytesIO object.")
        return self._create_documents(
            filepath=file_path,
            elements=elements,
            document_creation_mode=self.document_creation_mode,
            metadata=metadata,
        )

    @staticmethod
    def _partition_file_into_elements(
        file: str | BytesIO,
    ) -> PdfReader:
        """
        Partition a file into elements using the PyPDFReader.

        Args:
            file (str | BytesIO): The path to the file, or the file, to partition.

        Returns:
            PdfReader: PdfReader object with elements extracted from the file.

        Raises:
            FileSkippedError: If PyPDF cannot read the file.
        """
        try:
            return PdfReader(file)
        except Exception as e:
            raise FileSkippedError(f"PDF file '{getattr(file, 'name', file)}' could not be read: {e}") from e

    def _create_documents(
        self,
        filepath: str,
        elements: PdfReader,
        document_creation_mode: DocumentCreationMode,
        metadata: dict[str, Any],
        **kwargs,
    ) -> list[Document]:
        """
        Create Documents from the elements returned by PyPDF.
        """
        document_metadata = build_source_metadata(metadata, filepath)
        try:
            document_metadata.update(self._normalize_pdf_metadata(elements.metadata))
            page_texts, unreadable_pages = self._read_page_texts(elements, filepath)
        except FileNotDecryptedError as e:
            raise FileSkippedError(f"PDF file '{filepath}' is encrypted with a password; decrypt it first.") from e
        except PDF_READ_ERRORS as e:
            raise FileSkippedError(f"PDF file '{filepath}' could not be read: {e}") from e

        if document_creation_mode == DocumentCreationMode.ONE_DOC_PER_FILE:
            text = "\n".join(page_text for _, page_text in page_texts)
            if not text.strip():
                raise FileSkippedError(self._no_text_message(filepath, unreadable_pages))
            return [Document(content=text, metadata=document_metadata)]

        if document_creation_mode == DocumentCreationMode.ONE_DOC_PER_PAGE:
            documents = []
            for page_number, text in page_texts:
                # A blank or image-only page has nothing to index; the other pages keep their PDF page numbers.
                if not text.strip():
                    continue
                page_metadata = copy.deepcopy(document_metadata)
                page_metadata["page_number"] = page_number
                documents.append(Document(content=text, metadata=page_metadata))
            if not documents:
                raise FileSkippedError(self._no_text_message(filepath, unreadable_pages))
            return documents

        return []

    def _read_page_texts(self, elements: PdfReader, filepath: str) -> tuple[list[tuple[int, str]], list[int]]:
        """Return the number and text of each page pypdf can read, and the numbers of the pages it cannot."""
        page_texts: list[tuple[int, str]] = []
        unreadable_pages: list[int] = []
        for page_number, page in enumerate(elements.pages, start=1):
            try:
                page_texts.append((page_number, self._page_text(page)))
            except FileNotDecryptedError:
                raise
            except PDF_READ_ERRORS as e:
                # One malformed page must not cost the text of every other page.
                logger.warning(f"PyPDF converter could not read page {page_number} of PDF file '{filepath}': {e}")
                unreadable_pages.append(page_number)
        return page_texts, unreadable_pages

    def _page_text(self, page: PageObject) -> str:
        # A font can map a glyph, often a ligature such as "fi", to U+0000; stores such as PostgreSQL reject NUL.
        return str(page.extract_text(extraction_mode=self.extraction_mode)).replace("\x00", "")

    @staticmethod
    def _no_text_message(filepath: str, unreadable_pages: list[int]) -> str:
        message = f"PDF file '{filepath}' contains no extractable text."
        if unreadable_pages:
            message += f" PyPDF could not read pages {', '.join(map(str, unreadable_pages))}."
        return message + (
            " Pages that are blank or hold only images, as in a scanned document, need an OCR or LLM converter."
        )

    @classmethod
    def _normalize_pdf_metadata(cls, metadata: Mapping[str, Any] | None) -> dict[str, str]:
        """Namespace PDF Info keys as safe, predictable document metadata keys, with text values."""
        normalized: dict[str, str] = {}
        for raw_key, raw_value in (metadata or {}).items():
            value = cls._pdf_metadata_text(raw_value)
            if value is None:
                continue
            key = str(raw_key).lstrip("/")
            key = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", key)
            key = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", key)
            key = re.sub(r"[^A-Za-z0-9]+", "_", key).strip("_").lower()
            base_key = f"pdf_{key or 'metadata'}"
            normalized_key = base_key
            suffix = 2
            while normalized_key in normalized:
                normalized_key = f"{base_key}_{suffix}"
                suffix += 1
            normalized[normalized_key] = value
        return normalized

    @classmethod
    def _pdf_metadata_text(cls, value: Any) -> str | None:
        """Return a PDF Info value as text that metadata stores and tracing can serialize."""
        # pypdf returns Info values as it finds them: indirect references, and byte strings it could not decode.
        if isinstance(value, PdfObject):
            value = value.get_object()
        if value is None or isinstance(value, NullObject):
            return None
        if isinstance(value, bytes):
            data = value.replace(b"\x00", b"")
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError:
                text = data.hex()
        elif isinstance(value, list):
            text = ", ".join(item for item in map(cls._pdf_metadata_text, value) if item is not None)
        else:
            text = str(value)
        # PostgreSQL rejects NUL in text and JSON values.
        return text.replace("\x00", "")
