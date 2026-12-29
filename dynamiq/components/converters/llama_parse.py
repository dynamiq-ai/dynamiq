import copy
import re
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from enum import Enum
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeAlias

from pydantic import ConfigDict, Field

from dynamiq.components.converters.base import BaseConverter, FileSkippedError
from dynamiq.components.converters.utils import build_source_metadata, get_filename_for_bytesio
from dynamiq.connections import LlamaCloud as LlamaCloudConnection
from dynamiq.types import Document, DocumentCreationMode
from dynamiq.utils.logger import logger

if TYPE_CHECKING:
    from llama_cloud import LlamaCloud as LlamaCloudClient

FILE_PURPOSE = "parse"

# The longest wait between two cancellation checks while a job runs.
CANCELLATION_CHECK_INTERVAL_SECONDS = 0.5

# By default a job completes with up to 5% of its pages missing. The service refuses 0, so this is below one page in
# the longest document it takes, 10,000 pages.
ALLOWED_PAGE_FAILURE_RATIO = 0.00001

MAX_ERROR_LENGTH = 500
URL_PATTERN = re.compile(r"https?://\S+")

LlamaParseCreationMode: TypeAlias = Literal[
    DocumentCreationMode.ONE_DOC_PER_FILE,
    DocumentCreationMode.ONE_DOC_PER_PAGE,
]


class LlamaParseTier(str, Enum):
    """The parsing quality, from the cheapest to the most capable."""

    FAST = "fast"
    COST_EFFECTIVE = "cost_effective"
    AGENTIC = "agentic"
    AGENTIC_PLUS = "agentic_plus"


class LlamaParseJobStatus(str, Enum):
    """The states a LlamaParse job ends in; in any other state it is still running."""

    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


TERMINAL_STATUSES = frozenset(status.value for status in LlamaParseJobStatus)


class LlamaParseError(Exception):
    """Raised when a LlamaParse request or job fails."""


class LlamaParseFileConverter(BaseConverter):
    """
    A component that converts documents to Markdown using LlamaParse.

    Each file is uploaded to LlamaCloud and parsed by a job there. Once the result is read, or the run fails, the job
    and the uploaded file are deleted. The `fast` tier returns plain text instead of Markdown.

    An empty file, or one that holds no text, is skipped, and the other files are still converted. A page that fails to
    parse fails the run, so that no page goes missing unnoticed.

    Usage example:
        ```python
        from dynamiq.components.converters.llama_parse import LlamaParseFileConverter
        from dynamiq.connections import LlamaCloud

        converter = LlamaParseFileConverter(connection=LlamaCloud(), tier="agentic")
        documents = converter.run(file_paths=["a/file/path.pdf"])["documents"]
        ```
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    connection: LlamaCloudConnection = Field(
        default_factory=LlamaCloudConnection,
        description="Connection to the LlamaCloud API. Its URL selects the region that processes the files.",
    )
    client: Any | None = Field(
        default=None,
        exclude=True,
        description="An already initialized LlamaCloud client. Built from the connection when absent.",
    )
    tier: LlamaParseTier = Field(
        default=LlamaParseTier.COST_EFFECTIVE,
        description="Parsing tier. Higher tiers read complex layouts better and cost more. `fast` returns plain text.",
    )
    version: str = Field(
        default="latest",
        min_length=1,
        description="Version of the tier: `latest`, or one of that tier's own dated versions, for stable results.",
    )
    document_creation_mode: LlamaParseCreationMode = Field(
        default=DocumentCreationMode.ONE_DOC_PER_FILE,
        description="Create one document per file, with its pages joined, or one per page.",
    )
    page_separator: str = Field(
        default="\n\n",
        description="Separator inserted between pages in one-doc-per-file mode.",
    )
    headers_and_footers_enabled: bool = Field(
        default=True,
        description=(
            "Keep page headers and footers in the Markdown. LlamaParse can take a short first line for a header, so "
            "leaving them out can lose text. The `fast` tier always keeps them."
        ),
    )
    cache_enabled: bool = Field(
        default=False,
        description="Let LlamaCloud answer from its cache when the same file was parsed recently.",
    )
    delete_after_parse_enabled: bool = Field(
        default=True,
        description="Delete the uploaded file and the parse job from LlamaCloud after each file.",
    )
    poll_interval_seconds: float = Field(
        default=2.0,
        gt=0,
        description="Seconds between two checks of a running job.",
    )
    max_poll_seconds: float = Field(
        default=540.0,
        gt=0,
        description="Seconds to wait for a job to end before it is cancelled and the conversion fails.",
    )
    check_cancelled: Callable[[], None] | None = Field(
        default=None,
        exclude=True,
        description="Called while a file is converted; raises to stop the run.",
    )

    @property
    def llama_cloud_client(self) -> "LlamaCloudClient":
        """The LlamaCloud client, initialized from the connection on first use."""
        if self.client is None:
            self.client = self.connection.connect()
        return self.client

    def _process_file(self, file: Path | BytesIO | bytes, metadata: dict[str, Any]) -> list[Document]:
        """
        Parse a single file and create documents.

        Args:
            file (Path | BytesIO | bytes): The file to process.
            metadata (dict[str, Any]): Metadata to attach to the documents.

        Returns:
            list[Document]: The created documents.

        Raises:
            FileSkippedError: If the file is empty, of a type that cannot be told, or holds no text.
            LlamaParseError: If a request or the parse job fails, or the job does not end in time.
            TypeError: If the file argument is not a Path, a BytesIO object or bytes.
        """
        file_path, content = self._read_file(file)
        if not content:
            raise FileSkippedError(f"File '{file_path}' is empty.")

        job_id, pages = self._parse(filename=Path(file_path).name, content=content)

        return self._create_documents(
            filepath=file_path,
            elements=pages,
            document_creation_mode=self.document_creation_mode,
            metadata=metadata,
            job_id=job_id,
        )

    @staticmethod
    def _read_file(file: Path | BytesIO | bytes) -> tuple[str, bytes]:
        """Return the name and the content of a file."""
        if isinstance(file, Path):
            return str(file), file.read_bytes()

        if isinstance(file, bytes):
            file = BytesIO(file)
        if not isinstance(file, BytesIO):
            raise TypeError("Expected a Path object, a BytesIO object or bytes.")

        content = file.getvalue()
        if not content:
            return str(getattr(file, "name", None) or "<unnamed>"), content

        file.seek(0)
        try:
            return str(get_filename_for_bytesio(file)), content
        except ValueError as e:
            raise FileSkippedError(str(e)) from e

    def _parse(self, filename: str, content: bytes) -> tuple[str, list[tuple[int, str]]]:
        """
        Upload a file, parse it and remove it from LlamaCloud again.

        Returns:
            tuple[str, list[tuple[int, str]]]: The job id, and the number and content of each page, in page order.
        """
        client = self.llama_cloud_client
        self._check_cancelled()

        with self._api_errors("upload the file"):
            file_id = client.files.create(file=(filename, content), purpose=FILE_PURPOSE).id

        job_id: str | None = None
        job_ended = False
        try:
            self._check_cancelled()
            with self._api_errors("start the parse job"):
                job_id = client.parsing.create(
                    file_id=file_id,
                    tier=self.tier.value,
                    version=self.version,
                    disable_cache=not self.cache_enabled,
                    processing_control={
                        "job_failure_conditions": {"allowed_page_failure_ratio": ALLOWED_PAGE_FAILURE_RATIO}
                    },
                ).id

            job = self._wait_for_job(client, job_id)
            job_ended = True
            if job.status != LlamaParseJobStatus.COMPLETED.value:
                reason = self._safe_text(job.error_message) if job.error_message else "no reason given"
                raise LlamaParseError(f"LlamaParse job {job_id} ended as {job.status}: {reason}")

            return job_id, self._read_pages(client, job_id)
        finally:
            self._clean_up(client, file_id=file_id, job_id=job_id, job_ended=job_ended)

    def _wait_for_job(self, client: "LlamaCloudClient", job_id: str) -> Any:
        """Poll a job until it ends, and return it."""
        deadline = time.monotonic() + self.max_poll_seconds
        while True:
            self._check_cancelled()
            with self._api_errors(f"read the status of job {job_id}"):
                job = client.parsing.get(job_id).job
            if job.status in TERMINAL_STATUSES:
                return job

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise LlamaParseError(
                    f"LlamaParse job {job_id} did not finish within {self.max_poll_seconds} seconds "
                    f"(last status: {job.status})."
                )
            self._sleep(min(self.poll_interval_seconds, remaining))

    def _sleep(self, seconds: float) -> None:
        """Sleep in short steps, so that a cancelled run stops before the next poll."""
        wake_at = time.monotonic() + seconds
        while (remaining := wake_at - time.monotonic()) > 0:
            time.sleep(min(remaining, CANCELLATION_CHECK_INTERVAL_SECONDS))
            self._check_cancelled()

    def _read_pages(self, client: "LlamaCloudClient", job_id: str) -> list[tuple[int, str]]:
        """Return the number and content of each page of a completed job, in page order."""
        # The fast tier does not produce Markdown.
        output = "text" if self.tier == LlamaParseTier.FAST else "markdown"
        with self._api_errors(f"read the result of job {job_id}"):
            result = getattr(client.parsing.get(job_id, expand=[output]), output)

        if result is None or not result.pages:
            raise LlamaParseError(f"LlamaParse job {job_id} completed without returning any pages.")

        # Only Markdown pages report whether they were parsed.
        failed_pages = sorted(page.page_number for page in result.pages if getattr(page, "success", True) is False)
        if failed_pages:
            raise LlamaParseError(
                f"LlamaParse job {job_id} could not parse pages {', '.join(map(str, failed_pages))} "
                f"of {len(result.pages)}."
            )

        # Stores such as PostgreSQL reject NUL characters.
        pages = [(page.page_number, self._page_content(page, output).replace("\x00", "")) for page in result.pages]
        return sorted(pages, key=lambda page: page[0])

    def _page_content(self, page: Any, output: str) -> str:
        """Return the content of a page, with the header and footer that LlamaParse keeps apart from its Markdown."""
        content = getattr(page, output) or ""
        if not self.headers_and_footers_enabled:
            return content
        parts = [getattr(page, "header", None), content, getattr(page, "footer", None)]
        return "\n\n".join(part for part in parts if part and part.strip())

    def _clean_up(self, client: "LlamaCloudClient", file_id: str, job_id: str | None, job_ended: bool) -> None:
        """Stop a job that still runs and delete the job and the file, whatever happened before."""
        if job_id and not job_ended:
            # Fails when the job ended in the meantime, and it can still be deleted then.
            self._clean_up_step(f"cancel job {job_id}", client.parsing.cancel, job_id)

        if not self.delete_after_parse_enabled:
            return
        if job_id:
            self._clean_up_step(f"delete job {job_id}", client.parsing.delete, job_id)
        self._clean_up_step(f"delete file {file_id}", client.files.delete, file_id)

    def _clean_up_step(self, action: str, request: Callable[[str], Any], resource_id: str) -> None:
        """Run one cleanup request, logging a failure so that it hides neither the result nor the original error."""
        # Import in runtime to save memory
        from llama_cloud import LlamaCloudError, NotFoundError

        try:
            request(resource_id)
        except NotFoundError:
            logger.debug(f"LlamaParse converter had nothing to do to {action}: it no longer exists.")
        except LlamaCloudError as e:
            logger.warning(f"LlamaParse converter could not {action}: {self._error_text(e)}")

    def _check_cancelled(self) -> None:
        if self.check_cancelled is not None:
            self.check_cancelled()

    @contextmanager
    def _api_errors(self, action: str) -> Iterator[None]:
        """Turn an SDK error into a LlamaParseError that says what failed."""
        # Import in runtime to save memory
        from llama_cloud import LlamaCloudError

        try:
            yield
        except LlamaCloudError as e:
            # The SDK's message holds the raw response body, which a chained traceback would write to the logs.
            raise LlamaParseError(f"LlamaParse could not {action}: {self._error_text(e)}") from None

    def _error_text(self, error: Exception) -> str:
        """Describe an SDK error by its status and the service's message, without the rest of the response body."""
        status_code = getattr(error, "status_code", None)
        if status_code is None:
            return self._safe_text(str(error))

        body = getattr(error, "body", None)
        detail = (body.get("detail") or body.get("message")) if isinstance(body, dict) else None
        if isinstance(detail, list):
            # A validation error lists each invalid field along with the value sent for it; leave the values out.
            detail = "; ".join(
                f"{'.'.join(map(str, item.get('loc') or []))}: {item['msg']}".removeprefix(": ")
                for item in detail
                if isinstance(item, dict) and item.get("msg")
            )
        text = f"HTTP {status_code}"
        return f"{text}: {self._safe_text(detail)}" if isinstance(detail, str) and detail else text

    def _safe_text(self, text: str) -> str:
        """Shorten a message from the service, and remove links, which can be signed, and the API key."""
        text = URL_PATTERN.sub("<url>", text)
        api_key = getattr(self.client, "api_key", None)
        if api_key and isinstance(api_key, str):
            text = text.replace(api_key, "<api key>")
        return text[:MAX_ERROR_LENGTH]

    def _create_documents(
        self,
        filepath: str,
        elements: list[tuple[int, str]],
        document_creation_mode: DocumentCreationMode,
        metadata: dict[str, Any],
        **kwargs,
    ) -> list[Document]:
        """
        Create Documents from the pages of a parsed file.

        Args:
            filepath (str): The path of the processed file.
            elements (list[tuple[int, str]]): The number and content of each page, in page order.
            document_creation_mode (DocumentCreationMode): How to group pages into Documents.
            metadata (dict[str, Any]): Metadata to attach to the documents.
            **kwargs: `job_id`, the id of the job that parsed the file.

        Returns:
            list[Document]: The created Documents.

        Raises:
            FileSkippedError: If no page holds any text.
        """
        if not any(content.strip() for _, content in elements):
            raise FileSkippedError(f"LlamaParse found no text in file '{filepath}'.")

        document_metadata = build_source_metadata(metadata, filepath)
        document_metadata["llama_parse_job_id"] = kwargs["job_id"]
        document_metadata["llama_parse_tier"] = self.tier.value
        document_metadata["llama_parse_version"] = self.version
        document_metadata["llama_parse_pages"] = len(elements)

        if document_creation_mode == DocumentCreationMode.ONE_DOC_PER_PAGE:
            documents = []
            for page_number, content in elements:
                # A blank page has nothing to index; the other pages keep their page numbers.
                if not content.strip():
                    continue
                page_metadata = copy.deepcopy(document_metadata)
                page_metadata["page_number"] = page_number
                documents.append(Document(content=content, metadata=page_metadata))
            return documents

        content = self.page_separator.join(content for _, content in elements)
        return [Document(content=content, metadata=document_metadata)]
