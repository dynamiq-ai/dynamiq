import csv
import enum
from io import BytesIO, StringIO, TextIOWrapper
from typing import IO, Any, ClassVar, Iterable, Iterator, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from dynamiq.components.converters.base import FileSkippedError
from dynamiq.components.converters.text import detect_text_encoding
from dynamiq.components.converters.utils import build_source_metadata, normalize_table_headers
from dynamiq.nodes.node import Node, NodeGroup, RunnableConfig, ensure_config
from dynamiq.types import DocumentType
from dynamiq.types.cancellation import check_cancellation
from dynamiq.utils.logger import logger

# Rows are streamed, so the encoding is chosen from the start of the file.
ENCODING_SAMPLE_SIZE = 1024 * 1024


class CSVDocumentCreationMode(str, enum.Enum):
    """Supported document boundaries for delimited files."""

    ONE_DOC_PER_ROW = "one-doc-per-row"
    ONE_DOC_PER_FILE = "one-doc-per-file"


class CSVConverterInputSchema(BaseModel):
    """
    Schema defining the input parameters for CSV file conversion.

    This model validates and structures the input configuration for converting CSV files
    into a standardized document format. It ensures that either file paths or file objects
    are provided, along with the necessary column specifications.

    Attributes:
        file_paths (list[str] | None): List of paths to CSV files on the filesystem.
        files (list[BytesIO | bytes] | None): List of file objects or bytes containing CSV data.
        delimiter (str): Character used to separate fields in the CSV files. Defaults to comma.
        content_column (str): Name of the column to use as the main document content.
        metadata_columns (list[str] | None): Column names to extract as metadata for each document.
    """

    file_paths: list[str] | None = Field(
        default=None, description="List of CSV file paths. Either file_paths or files must be provided."
    )
    files: list[BytesIO | bytes] | None = Field(
        default=None, description="List of file objects or bytes representing CSV files."
    )
    delimiter: str | None = Field(
        default=None,
        description="Delimiter used in the CSV files. If not provided, the Node's configured delimiter is used."
    )
    content_column: str | None = Field(
        default=None, description="Name of the column that will be used as the document's main content."
    )
    metadata_columns: list[str] | None = Field(
        default=None,
        description="Optional list of column names to extract as metadata for each document. Can be None.",
    )
    metadata: dict | list | None = Field(
        default=None,
        description="External metadata to be merged with metadata extracted from CSV rows."
    )
    document_creation_mode: CSVDocumentCreationMode | None = Field(
        default=None,
        description="Override the node's CSV document creation mode for this run.",
    )

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @model_validator(mode="after")
    def validate_source(self):
        file_paths, files = self.file_paths, self.files
        if not file_paths and not files:
            raise ValueError("Either `file_paths` or `files` must be provided.")
        return self


class CSVConverter(Node):
    """
    A Node that converts CSV files into a standardized document format.

    The converter can create a self-describing document per row or preserve the
    complete file as plain text. Setting ``content_column`` retains the legacy
    selected-column row behavior.

    Attributes:
        name (str): Display name of the node.
        group (NodeGroup.CONVERTERS): Node group classification.
        delimiter (str | None): Character used to separate fields in the CSV files. Defaults to comma.
        content_column (str | None): Name of the column to use as the main document content.
        metadata_columns (list[str] | None): Column names to extract as metadata for each document.
        input_schema (type[CSVConverterInputSchema]): Schema for validating input parameters.
    """

    name: str = "csv-file-converter"
    group: Literal[NodeGroup.CONVERTERS] = NodeGroup.CONVERTERS
    delimiter: str | None = Field(default=",", description="Delimiter used in the CSV files.")
    document_creation_mode: CSVDocumentCreationMode = Field(
        default=CSVDocumentCreationMode.ONE_DOC_PER_ROW,
        description="Create one self-describing document per row or preserve the whole file as plain text.",
    )
    content_column: str | None = Field(
        default=None,
        description="Column used as content. When omitted, every row is rendered as header-value text.",
    )
    metadata_columns: list[str] | None = Field(
        default=None,
        description="Optional list of column names to extract as metadata for each document. Can be None.",
    )
    input_schema: ClassVar[type[CSVConverterInputSchema]] = CSVConverterInputSchema

    def execute(
        self, input_data: CSVConverterInputSchema, config: RunnableConfig | None = None, **kwargs
    ) -> dict[str, list[Any]]:
        """
        Executes the CSV conversion process.

        Processes one or more CSV files according to the input configuration,
        converting each row into a document with specified content and metadata.
        If some files fail to process but at least one succeeds, logs errors and continues.
        If all files fail, raises the last encountered error.

        Args:
            input_data (CSVConverterInputSchema): Validated input parameters for the conversion.
            config (RunnableConfig | None): Optional runtime configuration.
            **kwargs: Additional keyword arguments passed to execution callbacks.

        Returns:
            dict[str, list[Any]]: Dictionary containing the list of processed documents
                under the 'documents' key.

        Raises:
            Exception: If there are errors reading or processing the CSV files.
        """
        config = ensure_config(config)
        self.run_on_node_execute_run(config.callbacks, **kwargs)

        all_documents = []
        last_error = None
        success_count = 0
        total_files = len(input_data.file_paths or []) + len(input_data.files or [])
        delimiter = input_data.delimiter or self.delimiter or ","
        content_column = input_data.content_column or self.content_column
        metadata_columns = input_data.metadata_columns or self.metadata_columns
        document_creation_mode = input_data.document_creation_mode or self.document_creation_mode
        source_index = 0

        if input_data.file_paths:
            for path in input_data.file_paths:
                check_cancellation(config)
                try:
                    with open(path, "rb") as binary_file:
                        csv_file = self._open_text_stream(binary_file)
                        external_metadata = self._metadata_for_source(input_data.metadata, source_index, total_files)
                        # A file that fails part-way contributes none of its rows.
                        file_documents = list(
                            self._process_stream(
                                self._clean_lines(csv_file, path),
                                path,
                                delimiter,
                                document_creation_mode,
                                content_column,
                                metadata_columns,
                                external_metadata,
                            )
                        )
                    all_documents.extend(file_documents)
                    success_count += 1
                except Exception as e:
                    logger.error(f"Error processing file {path}: {str(e)}")
                    last_error = e
                finally:
                    source_index += 1

        if input_data.files:
            for file_obj in input_data.files:
                check_cancellation(config)
                source_name = getattr(file_obj, "name", "in-memory file")
                try:
                    if isinstance(file_obj, bytes):
                        file_obj = BytesIO(file_obj)

                    external_metadata = self._metadata_for_source(input_data.metadata, source_index, total_files)
                    text_stream = self._open_text_stream(file_obj)
                    try:
                        file_documents = list(
                            self._process_stream(
                                self._clean_lines(text_stream, source_name),
                                source_name,
                                delimiter,
                                document_creation_mode,
                                content_column,
                                metadata_columns,
                                external_metadata,
                            )
                        )
                    finally:
                        text_stream.detach()
                    all_documents.extend(file_documents)
                    success_count += 1
                except Exception as e:
                    logger.error(f"Error processing file {source_name}: {str(e)}")
                    last_error = e
                finally:
                    source_index += 1

        if success_count == 0 and last_error is not None:
            raise last_error

        if success_count < total_files:
            logger.warning(f"Processed {success_count} out of {total_files} files successfully")

        if not all_documents:
            raise FileSkippedError(
                "No documents were created from the provided inputs. Please check your files and try again."
            )

        return {"documents": all_documents}

    @staticmethod
    def _open_text_stream(binary_file: IO[bytes]) -> TextIOWrapper:
        """Wrap a binary file in a text stream, in the encoding its first bytes suggest."""
        binary_file.seek(0)
        sample = binary_file.read(ENCODING_SAMPLE_SIZE)
        complete = len(sample) < ENCODING_SAMPLE_SIZE
        if not complete and (cut := sample.rfind(b"\n")) > 0:
            # A sample cut inside a multi-byte character can make detection pick a wrong encoding for the whole file,
            # so it ends after its last line break, with the NUL that follows it in UTF-16 little-endian text.
            end = cut + 1 + (sample[cut + 1 : cut + 2] == b"\x00")
            sample = sample[:end]
        encoding = detect_text_encoding(sample, complete=complete)
        binary_file.seek(0)
        return TextIOWrapper(binary_file, encoding=encoding, errors="replace", newline="")

    @staticmethod
    def _clean_lines(stream: Iterable[str], source: str) -> Iterator[str]:
        """Yield the lines of a stream without NUL characters, logging once if some bytes could not be decoded."""
        warned = False
        for line in stream:
            if not warned and "\ufffd" in line:
                logger.warning(f"{source} has bytes that could not be decoded; they were replaced with U+FFFD.")
                warned = True
            # NUL is not a text character, and stores such as PostgreSQL reject text that holds it.
            yield line.replace("\x00", "")

    def _process_stream(
        self,
        stream: Iterable[str],
        source: str,
        delimiter: str,
        document_creation_mode: CSVDocumentCreationMode,
        content_column: str | None,
        metadata_columns: list[str] | None,
        external_metadata: dict | None,
    ) -> Iterator[dict]:
        if document_creation_mode == CSVDocumentCreationMode.ONE_DOC_PER_FILE:
            content = "".join(stream).strip()
            if not content:
                return

            # Plain-text mode must preserve malformed or non-strict delimited input.
            # Parse tolerantly only to provide the logical data-row count metadata.
            try:
                row_count = max(0, sum(1 for _ in csv.reader(StringIO(content), delimiter=delimiter)) - 1)
            except csv.Error:
                row_count = max(0, len(content.splitlines()) - 1)

            metadata = self._build_metadata(source, external_metadata)
            metadata.update(
                {
                    "content_type": self._content_type(source, delimiter),
                    "document_type": DocumentType.TABLE.value,
                    "row_count": row_count,
                }
            )
            yield {"content": content, "metadata": metadata}
            return

        reader = csv.reader(stream, delimiter=delimiter, strict=True)
        yield from self._process_reader(
            reader,
            source,
            content_column,
            metadata_columns,
            external_metadata,
            content_type=self._content_type(source, delimiter),
        )

    def _process_reader(
        self,
        reader: Iterator[list[str]],
        source: str,
        content_column: str | None,
        metadata_columns: list[str] | None,
        external_metadata: dict | None,
        content_type: str = "text/csv",
    ) -> Iterator[dict]:
        if content_column:
            yield from self._process_named_rows(reader, source, content_column, metadata_columns, external_metadata)
            return
        yield from self._process_all_columns(reader, source, external_metadata, content_type)

    def _process_named_rows(
        self,
        reader: Iterator[list[str]],
        source: str,
        content_column: str,
        metadata_columns: list[str] | None,
        external_metadata: dict | None,
    ) -> Iterator[dict]:
        try:
            headers = next(reader)
        except StopIteration:
            return
        dict_reader = (self._map_named_row(headers, row) for row in reader)
        yield from self._process_rows_generator(
            dict_reader, source, content_column, metadata_columns, external_metadata
        )

    @staticmethod
    def _map_named_row(headers: list[str], row: list[str]) -> dict[str | None, str | list[str] | None]:
        """Map a parsed row with the same ragged-row semantics as ``csv.DictReader``."""
        mapped_row: dict[str | None, str | list[str] | None] = dict(zip(headers, row))
        if len(row) > len(headers):
            mapped_row[None] = row[len(headers) :]
        elif len(row) < len(headers):
            mapped_row.update(dict.fromkeys(headers[len(row) :]))
        return mapped_row

    def _process_all_columns(
        self,
        reader: Iterator[list[str]],
        source: str,
        external_metadata: dict | None,
        content_type: str = "text/csv",
    ) -> Iterator[dict]:
        try:
            raw_headers = next(reader)
        except StopIteration:
            return

        for row_number, row in enumerate(reader, start=2):
            width = max(len(raw_headers), len(row))
            headers = normalize_table_headers(raw_headers, width)
            padded = row + [""] * (width - len(row))
            fields = [f"{headers[index]}: {value}" for index, value in enumerate(padded) if value.strip()]
            if not fields:
                continue
            metadata = self._build_metadata(source, external_metadata)
            metadata.update(
                {
                    "content_type": content_type,
                    "document_type": DocumentType.TABLE_ROW.value,
                    "row_number": row_number,
                }
            )
            yield {"content": "\n".join(fields), "metadata": metadata}

    @staticmethod
    def _content_type(source: str, delimiter: str) -> str:
        return "text/tab-separated-values" if delimiter == "\t" or source.lower().endswith(".tsv") else "text/csv"

    @staticmethod
    def _metadata_for_source(metadata: dict | list | None, index: int, total: int) -> dict | None:
        if metadata is None or isinstance(metadata, dict):
            return metadata
        if len(metadata) != total:
            raise ValueError(f"The metadata list length [{len(metadata)}] must match the file count [{total}].")
        return metadata[index]

    @staticmethod
    def _build_metadata(source: str, external_metadata: dict | None) -> dict:
        return build_source_metadata(external_metadata, source)

    def _process_rows_generator(
        self,
        reader: Iterator[dict[str | None, str | list[str] | None]],
        source: str,
        content_column: str,
        metadata_columns: list[str] | None,
        external_metadata: dict | list | None,

    ) -> Iterator[dict]:
        """
        Processes CSV rows into structured document dictionaries in a streaming fashion.

        This method reads CSV rows one by one from the given DictReader, extracts the
        specified content and metadata columns, and yields each row as a dictionary
        with 'content' and 'metadata' fields.

        Args:
            reader (csv.DictReader): The CSV DictReader from which rows are read.
            source (str): The source identifier for the CSV data, e.g., a file path
                or name for in-memory data.
            content_column (str): The name of the column containing the main document content.
            metadata_columns (list[str]|None): Column names to include as metadata in the
                resulting document dictionary.
            external_metadata (dict | list | None): External metadata to merge with CSV metadata.
                If a key exists in both, the CSV metadata will override the external metadata.


        Yields:
            dict: A document dictionary with two keys:
                - 'content': The content extracted from the specified `content_column`.
                - 'metadata': A dict containing merged metadata from CSV and external sources,
                  plus a 'file_path' key identifying the file or in-memory data source.

        Raises:
            KeyError: If the specified `content_column` is not present in a row of the CSV.
        """
        metadata_columns = metadata_columns or []
        for index, row in enumerate(reader):
            if content_column not in row:
                raise KeyError(
                    f"Content column '{content_column}' not found in CSV " f"(source: {source}) at row {index}"
                )

            content = row[content_column]
            if not isinstance(content, str) or not content.strip():
                continue

            merged_metadata = self._build_metadata(source, external_metadata)
            merged_metadata.update({col: row[col] for col in metadata_columns if col in row})
            merged_metadata["row_number"] = index + 2

            yield {
                "content": content,
                "metadata": merged_metadata,
            }
