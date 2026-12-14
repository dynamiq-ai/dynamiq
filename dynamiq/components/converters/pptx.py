import copy
from io import BytesIO
from pathlib import Path
from typing import Any, Literal

from pptx import Presentation
from pptx.shapes.graphfrm import GraphicFrame
from pptx.shapes.group import GroupShape

from dynamiq.components.converters.base import BaseConverter, FileSkippedError
from dynamiq.components.converters.utils import build_source_metadata, get_filename_for_bytesio
from dynamiq.types import Document, DocumentCreationMode


class PPTXConverter(BaseConverter):
    """
    A component for converting files to Documents using the pptx library.

          Initializes the object with the configuration for converting documents using
          the python-pptx.

          Args:
          document_creation_mode (Literal["one-doc-per-file", "one-doc-per-page", "one-doc-per-element"], optional):
              Determines how to create Documents from the elements of presentation. Options are:
              - `"one-doc-per-file"`: Creates one Document per file.
                  All elements are concatenated into one text field.
              - `"one-doc-per-page"`: Creates one Document per page.
                  All elements on a page are concatenated into one text field.
              Defaults to `"one-doc-per-file"`.
          extraction_mode(ExtractionMode): Type of text extraction format.

        Usage example:
            ```python
            from dynamiq.components.converters.pptx import PPTXConverter

            converter = PPTXConverter()
            documents = converter.run(paths=["a/file/path.pptx", "a/directory/path"])["documents"]
            ```
    """

    document_creation_mode: Literal[DocumentCreationMode.ONE_DOC_PER_FILE, DocumentCreationMode.ONE_DOC_PER_PAGE] = (
        DocumentCreationMode.ONE_DOC_PER_FILE
    )

    def _process_file(self, file: Path | BytesIO, metadata: dict[str, Any]) -> list[Any]:
        """
        Process a single presentation and create documents.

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
            with open(file, "rb") as upload_file:
                file_content = BytesIO(upload_file.read())
                file_path = upload_file.name
        elif isinstance(file, BytesIO):
            file_path = get_filename_for_bytesio(file)
            file_content = file
        else:
            raise TypeError("Expected a Path object or a BytesIO object.")
        elements = Presentation(file_content)
        return self._create_documents(
            filepath=file_path,
            elements=elements,
            document_creation_mode=self.document_creation_mode,
            metadata=metadata,
        )

    def _create_documents(
        self,
        filepath: str,
        elements: Any,
        document_creation_mode: DocumentCreationMode,
        metadata: dict[str, Any],
        **kwargs
    ) -> list[Document]:
        """
        Create Documents from the elements of the presentation.
        """
        docs = []
        if document_creation_mode == DocumentCreationMode.ONE_DOC_PER_FILE:
            text_all_slides = "\n".join(self._shapes_text(slide.shapes) for slide in elements.slides)
            if not text_all_slides.strip():
                raise FileSkippedError(self._no_text_message(filepath))
            metadata = build_source_metadata(metadata, filepath)
            docs = [Document(content=text_all_slides, metadata=metadata)]

        elif document_creation_mode == DocumentCreationMode.ONE_DOC_PER_PAGE:
            texts_per_page = [self._shapes_text(slide.shapes) for slide in elements.slides]
            metadata = build_source_metadata(metadata, filepath)

            docs = []
            for page_number, text in enumerate(texts_per_page, start=1):
                # A slide without text has nothing to index; the other slides keep their slide numbers.
                if not text.strip():
                    continue
                page_metadata = copy.deepcopy(metadata)
                page_metadata["page_number"] = page_number
                docs.append(Document(content=text, metadata=page_metadata))
            if not docs:
                raise FileSkippedError(self._no_text_message(filepath))

        return docs

    @staticmethod
    def _no_text_message(filepath: str) -> str:
        return (
            f"PPTX file '{filepath}' contains no extractable text. Its slides are empty or hold only pictures; "
            "convert it with an OCR or LLM converter."
        )

    @classmethod
    def _shapes_text(cls, shapes) -> str:
        """Join the text of the shapes, rendering tables as Markdown and including the shapes inside groups."""
        texts = []
        for shape in shapes:
            if isinstance(shape, GroupShape):
                text = cls._shapes_text(shape.shapes)
            elif isinstance(shape, GraphicFrame) and shape.has_table:
                text = cls._table_markdown(shape.table)
            else:
                text = getattr(shape, "text", "")
            if text:
                texts.append(text)
        return "\n".join(texts)

    @staticmethod
    def _table_markdown(table) -> str:
        """Render a table as Markdown, with its first row as the header."""
        lines = [
            "| " + " | ".join(cell.text.strip().replace("|", "\\|").replace("\n", "<br>") for cell in row.cells) + " |"
            for row in table.rows
        ]
        lines.insert(1, "| " + " | ".join(["---"] * len(table.columns)) + " |")
        return "\n".join(lines)
