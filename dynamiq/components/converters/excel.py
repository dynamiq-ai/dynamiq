import copy
import csv
import re
from datetime import datetime, time
from decimal import Decimal, InvalidOperation
from io import BytesIO, StringIO
from pathlib import Path
from typing import Any, Literal

from openpyxl import load_workbook
from openpyxl.cell.read_only import EmptyCell, ReadOnlyCell
from openpyxl.worksheet._read_only import ReadOnlyWorksheet

from dynamiq.components.converters.base import BaseConverter, FileSkippedError
from dynamiq.components.converters.text import decode_text_bytes, detect_text_encoding
from dynamiq.components.converters.utils import build_source_metadata, get_filename_for_bytesio, normalize_table_headers
from dynamiq.types import Document, DocumentCreationMode, DocumentType

# openpyxl reads workbooks with macros (.xlsm) and templates (.xltx, .xltm) as it reads .xlsx.
SUPPORTED_EXCEL_EXTENSIONS = {".csv", ".tsv", ".xlsm", ".xlsx", ".xltm", ".xltx"}
# Excel writes ";" in locales whose decimal separator is ",", and "\t" for its text export.
CANDIDATE_DELIMITERS = (",", ";", "\t")
DELIMITER_SAMPLE_SIZE = 64 * 1024
# The number formats whose percent sign, thousands separators or currency symbol a cell's text keeps, as in 0.0%,
# #,##0.00, "$"#,##0, \$#,##0 or [$€-407]#,##0.00.
DISPLAYED_NUMBER_FORMAT_PATTERN = re.compile(
    r'(?:"(?P<quoted_symbol>[^"]*)"|\[\$(?P<bracketed_symbol>[^\]-]*)[^\]]*\]|\\(?P<escaped_symbol>.)'
    r"|(?P<plain_symbol>[$€£¥]))?\s*"
    r"(?P<grouping>#,##)?0(?:\.(?P<decimals>0+))?(?:\s?(?P<percent>%))?(?:_.|\s)*"
)
CURRENCY_SYMBOL_GROUPS = ("quoted_symbol", "bracketed_symbol", "escaped_symbol", "plain_symbol")
DelimitedDocumentCreationMode = Literal[
    DocumentCreationMode.ONE_DOC_PER_FILE,
    DocumentCreationMode.ONE_DOC_PER_ROW,
]
WorkbookDocumentCreationMode = Literal[
    DocumentCreationMode.ONE_DOC_PER_FILE,
    DocumentCreationMode.ONE_DOC_PER_SHEET,
    DocumentCreationMode.ONE_DOC_PER_ROW,
]


class ExcelFileConverter(BaseConverter):
    """
    A component for converting spreadsheet files (xlsx, xlsm, xltx, xltm, csv, tsv) to Documents.

    Excel workbooks are read with openpyxl and every sheet is rendered as a markdown
    table (one section per sheet). CSV/TSV files are parsed with the stdlib csv module
    and rendered as a single markdown table.

    Args:
        document_creation_mode (Literal["one-doc-per-file"], optional):
            Determines how to create Documents from the spreadsheet content. Currently only
            supports:
            - `"one-doc-per-file"`: Creates one Document per file.
            Defaults to `"one-doc-per-file"`.

    Usage example:
        ```python
        from dynamiq.components.converters.excel import ExcelFileConverter

        converter = ExcelFileConverter()
        documents = converter.run(file_paths=["a/file/path.xlsx"])["documents"]
        ```
    """

    document_creation_mode: Literal[DocumentCreationMode.ONE_DOC_PER_FILE] = DocumentCreationMode.ONE_DOC_PER_FILE
    delimited_document_creation_mode: DelimitedDocumentCreationMode = DocumentCreationMode.ONE_DOC_PER_FILE
    workbook_document_creation_mode: WorkbookDocumentCreationMode = DocumentCreationMode.ONE_DOC_PER_FILE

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
            file.seek(0)
        else:
            filepath = str(file)
            with open(file, "rb") as f:
                data = f.read()

        extension = Path(filepath).suffix.lower()
        if extension and extension not in SUPPORTED_EXCEL_EXTENSIONS:
            supported_extensions = ", ".join(sorted(SUPPORTED_EXCEL_EXTENSIONS))
            raise ValueError(
                f"Unsupported spreadsheet extension '{extension}'. "
                f"ExcelFileConverter supports: {supported_extensions}."
            )

        if extension in {".csv", ".tsv"}:
            delimiter = "\t" if extension == ".tsv" else self._sniff_delimiter(self._delimiter_sample(data)) or ","
            documents = self._create_delimited_documents(data, filepath, metadata, delimiter)
        else:
            delimiter = None if extension else self._detect_delimiter(data)
            if delimiter:
                documents = self._create_delimited_documents(data, filepath, metadata, delimiter)
            else:
                documents = self._create_workbook_documents(data, filepath, metadata)

        if not documents:
            raise FileSkippedError(f"Spreadsheet file '{filepath}' contains no extractable content.")
        return documents

    def _create_delimited_documents(
        self,
        data: bytes,
        filepath: str,
        metadata: dict[str, Any],
        delimiter: str,
    ) -> list[Document]:
        content_type = "text/tab-separated-values" if delimiter == "\t" else "text/csv"
        if self.delimited_document_creation_mode == DocumentCreationMode.ONE_DOC_PER_ROW:
            return self._create_delimited_row_documents(
                filepath=filepath,
                rows=self._read_delimited_rows(data, delimiter=delimiter, source=filepath),
                metadata=metadata,
                content_type=content_type,
            )
        return self._create_documents(
            filepath=filepath,
            content=self._convert_delimited(data, delimiter=delimiter, source=filepath),
            document_creation_mode=self.document_creation_mode,
            metadata=metadata,
        )

    def _create_workbook_documents(
        self,
        data: bytes,
        filepath: str,
        metadata: dict[str, Any],
    ) -> list[Document]:
        creators = {
            DocumentCreationMode.ONE_DOC_PER_ROW: self._create_workbook_row_documents,
            DocumentCreationMode.ONE_DOC_PER_SHEET: self._create_workbook_sheet_documents,
        }
        creator = creators.get(self.workbook_document_creation_mode)
        if creator:
            return creator(data, filepath, metadata)
        return self._create_documents(
            filepath=filepath,
            content=self._convert_workbook(data),
            document_creation_mode=self.document_creation_mode,
            metadata=metadata,
        )

    def _convert_workbook(self, data: bytes) -> str:
        """Convert an Excel workbook to markdown, one table section per sheet."""
        workbook = load_workbook(BytesIO(data), read_only=True, data_only=True)
        try:
            sections = []
            for worksheet in workbook.worksheets:
                rows = self._sheet_rows(worksheet)
                table = self._to_markdown_table(rows)
                if table:
                    sections.append(f"## {worksheet.title}\n\n{table}" if len(workbook.worksheets) > 1 else table)
            return "\n\n".join(sections)
        finally:
            workbook.close()

    @classmethod
    def _sheet_rows(cls, worksheet: ReadOnlyWorksheet) -> list[list[str]]:
        """Return the text of the cells of a sheet, row by row."""
        # A read-only sheet only reads the used range its file declares, which some exporters write as A1 alone.
        worksheet.reset_dimensions()
        return [[cls._cell_text(cell) for cell in row] for row in worksheet.iter_rows()]

    @staticmethod
    def _cell_text(cell: ReadOnlyCell | EmptyCell) -> str:
        """Return a cell value as text, formatted as Excel displays it but with every digit the cell stores."""
        value = cell.value
        if value is None:
            return ""
        if isinstance(value, datetime):
            # openpyxl reads a date cell as a datetime at midnight.
            return value.date().isoformat() if value.time() == time() else str(value)
        if isinstance(value, bool) or not isinstance(value, int | float):
            return str(value)

        # Only the first section of a format applies to positive numbers; negative ones keep their minus sign.
        number_format = DISPLAYED_NUMBER_FORMAT_PATTERN.fullmatch((cell.number_format or "").split(";")[0])
        symbol = number_format and next(filter(None, map(number_format.group, CURRENCY_SYMBOL_GROUPS)), "")
        if not number_format or not (number_format["percent"] or number_format["grouping"] or symbol):
            # 15 significant digits, as Excel shows, without the noise of binary floating point.
            return f"{value:.15g}" if isinstance(value, float) else str(value)

        number = Decimal(f"{value:.15g}") * (100 if number_format["percent"] else 1)
        # A format with fewer decimals than the value would round away what the cell holds, such as 5.74% shown as 5.7%,
        # so the text keeps the format's decimals or the value's, whichever are more.
        exponent = number.normalize().as_tuple().exponent
        decimals = max(len(number_format["decimals"] or ""), -exponent if isinstance(exponent, int) else 0)
        try:
            number = number.quantize(Decimal(1).scaleb(-decimals))
        except InvalidOperation:
            # Beyond the 28 digits of Decimal's context, such as a 1E+30 placeholder.
            return f"{value:.15g}"
        sign = "-" if number < 0 else ""
        digits = format(abs(number), ",f" if number_format["grouping"] else "f")
        return f"{sign}{symbol}{digits}{number_format['percent'] or ''}"

    def _convert_delimited(self, data: bytes, delimiter: str, source: str | None = None) -> str:
        """Convert CSV/TSV content to a markdown table."""
        return self._to_markdown_table(self._read_delimited_rows(data, delimiter, source))

    @classmethod
    def _create_workbook_row_documents(
        cls,
        data: bytes,
        filepath: str,
        metadata: dict[str, Any],
    ) -> list[Document]:
        workbook = load_workbook(BytesIO(data), read_only=True, data_only=True)
        try:
            documents: list[Document] = []
            for worksheet in workbook.worksheets:
                indexed_rows = [
                    (row_number, row)
                    for row_number, row in enumerate(cls._sheet_rows(worksheet), start=1)
                    if any(cell.strip() for cell in row)
                ]
                if len(indexed_rows) < 2:
                    continue

                _, raw_headers = indexed_rows[0]
                data_rows = indexed_rows[1:]
                width = max(len(raw_headers), *(len(row) for _, row in data_rows))
                headers = normalize_table_headers(raw_headers, width)
                for row_number, row in data_rows:
                    padded = row + [""] * (width - len(row))
                    fields = [f"{headers[index]}: {value}" for index, value in enumerate(padded) if value.strip()]
                    if not fields:
                        continue
                    row_metadata = cls._spreadsheet_metadata(
                        metadata,
                        filepath,
                        worksheet.title,
                        document_type=DocumentType.TABLE_ROW,
                    )
                    row_metadata["row_number"] = row_number
                    documents.append(
                        Document(content=f"Sheet: {worksheet.title}\n" + "\n".join(fields), metadata=row_metadata)
                    )
            return documents
        finally:
            workbook.close()

    @classmethod
    def _create_workbook_sheet_documents(
        cls,
        data: bytes,
        filepath: str,
        metadata: dict[str, Any],
    ) -> list[Document]:
        workbook = load_workbook(BytesIO(data), read_only=True, data_only=True)
        try:
            documents: list[Document] = []
            for worksheet in workbook.worksheets:
                rows = cls._sheet_rows(worksheet)
                content = cls._to_markdown_table(rows)
                if not content:
                    continue
                sheet_metadata = cls._spreadsheet_metadata(
                    metadata,
                    filepath,
                    worksheet.title,
                    document_type=DocumentType.TABLE,
                )
                sheet_metadata["row_count"] = max(
                    0, len([row for row in rows if any(cell.strip() for cell in row)]) - 1
                )
                documents.append(Document(content=content, metadata=sheet_metadata))
            return documents
        finally:
            workbook.close()

    @classmethod
    def _spreadsheet_metadata(
        cls,
        metadata: dict[str, Any],
        filepath: str,
        sheet_name: str,
        document_type: DocumentType,
    ) -> dict[str, Any]:
        result = build_source_metadata(metadata, filepath)
        result["sheet_name"] = sheet_name
        result["document_type"] = document_type.value
        result.setdefault("content_type", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        return result

    @staticmethod
    def _read_delimited_rows(data: bytes, delimiter: str, source: str | None = None) -> list[list[str]]:
        """Decode a delimited file and return logical rows, including multiline cells."""
        text = decode_text_bytes(data, source)
        return list(csv.reader(StringIO(text), delimiter=delimiter))

    @classmethod
    def _create_delimited_row_documents(
        cls,
        filepath: str,
        rows: list[list[str]],
        metadata: dict[str, Any],
        content_type: str,
    ) -> list[Document]:
        """Create one self-describing document per CSV/TSV row.

        Column labels are repeated in the embedded text so a retrieved row remains
        understandable without its original table or a CSV-specific system prompt.
        """
        indexed_rows = [
            (row_number, row) for row_number, row in enumerate(rows, start=1) if any(cell.strip() for cell in row)
        ]
        if len(indexed_rows) < 2:
            return []

        _, header = indexed_rows[0]
        data_rows = indexed_rows[1:]
        width = max(len(header), *(len(row) for _, row in data_rows))
        headers = normalize_table_headers(header, width)
        source_metadata = build_source_metadata(metadata, filepath)
        source_metadata.setdefault("content_type", content_type)
        source_metadata.setdefault("document_type", DocumentType.TABLE_ROW.value)

        documents: list[Document] = []
        for row_number, row in data_rows:
            padded = row + [""] * (width - len(row))
            fields = [f"{headers[index]}: {value}" for index, value in enumerate(padded) if value.strip()]
            if not fields:
                continue
            row_metadata = copy.deepcopy(source_metadata)
            row_metadata["row_number"] = row_number
            documents.append(Document(content="\n".join(fields), metadata=row_metadata))
        return documents

    @classmethod
    def _detect_delimiter(cls, data: bytes) -> str | None:
        """Detect extensionless CSV/TSV content without treating binary workbooks as text."""
        if b"\x00" in data[:8192]:
            return None
        return cls._sniff_delimiter(cls._delimiter_sample(data))

    @staticmethod
    def _delimiter_sample(data: bytes) -> str:
        """Decode the start of a delimited file, enough to find its delimiter."""
        sample = data[:DELIMITER_SAMPLE_SIZE]
        # A character cut off at the end of the sample does not matter for finding the delimiter.
        return sample.decode(detect_text_encoding(sample), errors="ignore")

    @staticmethod
    def _sniff_delimiter(text: str) -> str | None:
        """Return the delimiter that splits the first lines into the same number of columns, if any does."""
        lines = [line for line in text.splitlines() if line.strip()]
        if len(lines) < 2:
            return None

        sample = "\n".join(lines[:10])
        best_delimiter, best_consistency = None, 0.0
        for delimiter in CANDIDATE_DELIMITERS:
            rows = list(csv.reader(StringIO(sample), delimiter=delimiter))
            rows = [row for row in rows if any(cell.strip() for cell in row)]
            if len(rows) < 2:
                continue

            widths = [len(row) for row in rows]
            most_common_width = max(set(widths), key=widths.count)
            consistency = widths.count(most_common_width) / len(widths)
            if most_common_width >= 2 and consistency >= 0.8 and consistency > best_consistency:
                best_delimiter, best_consistency = delimiter, consistency

        return best_delimiter

    @staticmethod
    def _to_markdown_table(rows: list[list[str]]) -> str:
        """Render rows as a markdown table, treating the first row as the header."""
        rows = [row for row in rows if any(cell.strip() for cell in row)]
        if not rows:
            return ""

        width = max(len(row) for row in rows)

        def render_row(row: list[str]) -> str:
            padded = row + [""] * (width - len(row))
            cells = [cell.replace("|", "\\|").replace("\n", " ") for cell in padded]
            return "| " + " | ".join(cells) + " |"

        lines = [render_row(rows[0]), "| " + " | ".join(["---"] * width) + " |"]
        lines.extend(render_row(row) for row in rows[1:])
        return "\n".join(lines)

    def _create_documents(
        self,
        filepath: str,
        content: str,
        document_creation_mode: DocumentCreationMode,
        metadata: dict[str, Any],
        **kwargs,
    ) -> list[Document]:
        """
        Create Documents from the spreadsheet content.
        """
        if document_creation_mode != DocumentCreationMode.ONE_DOC_PER_FILE:
            raise ValueError("ExcelFileConverter only supports one-doc-per-file mode")

        if not content.strip():
            raise FileSkippedError(f"Spreadsheet file '{filepath}' contains no extractable content.")

        metadata = build_source_metadata(metadata, filepath)

        return [Document(content=content.strip(), metadata=metadata)]
