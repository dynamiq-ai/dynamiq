from io import BytesIO
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from dynamiq.components.converters.llama_parse import LlamaParseCreationMode
from dynamiq.components.converters.llama_parse import LlamaParseFileConverter as LlamaParseFileConverterComponent
from dynamiq.components.converters.llama_parse import LlamaParseTier
from dynamiq.connections import LlamaCloud
from dynamiq.connections.managers import ConnectionManager
from dynamiq.nodes.node import ConnectionNode, ErrorHandling, NodeGroup, ensure_config
from dynamiq.runnables import RunnableConfig
from dynamiq.types import DocumentCreationMode
from dynamiq.types.cancellation import check_cancellation
from dynamiq.utils.logger import logger


class LlamaParseFileConverterInputSchema(BaseModel):
    file_paths: list[str] | None = Field(default=None, description="Parameter to provide path to files.")
    files: list[BytesIO | bytes] | None = Field(default=None, description="Parameter to provide files.")
    metadata: dict[str, Any] | list[dict[str, Any]] | None = Field(
        default=None, description="Parameter to provide metadata."
    )

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @model_validator(mode="after")
    def validate_file_source(self):
        """Validate that either `file_paths` or `files` is specified"""
        if not self.file_paths and not self.files:
            raise ValueError("Either `file_paths` or `files` must be provided.")
        return self


class LlamaParseFileConverter(ConnectionNode):
    """
    A node that converts documents to Markdown using LlamaParse.

    It reads PDFs, scans, images and Office files. The fast tier returns plain text; the other tiers return
    Markdown. By default the uploaded file and the parse job are deleted from LlamaCloud after each file.
    """

    group: Literal[NodeGroup.CONVERTERS] = NodeGroup.CONVERTERS
    name: str = "llama-parse-file-converter"
    description: str = "Convert documents, scans and images to Markdown using LlamaParse."
    error_handling: ErrorHandling = Field(
        default_factory=lambda: ErrorHandling(timeout_seconds=600.0),
        description="Default execution timeout. Set timeout_seconds to None to disable.",
    )
    connection: LlamaCloud = Field(
        default_factory=LlamaCloud,
        description="Connection to the LlamaCloud API. Supplies the API key and the region.",
    )
    tier: LlamaParseTier = Field(
        default=LlamaParseTier.COST_EFFECTIVE,
        description=(
            "Parsing tier, from cheapest to most accurate: fast (plain text only), cost_effective, agentic, "
            "agentic_plus."
        ),
    )
    version: str = Field(
        default="latest",
        min_length=1,
        description=(
            "Version of the tier: latest, or one of that tier's own dated versions to keep results stable. "
            "LlamaParse refuses a date that belongs to another tier."
        ),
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
            "leaving them out can lose text. The fast tier always keeps them."
        ),
    )
    cache_enabled: bool = Field(
        default=False,
        description="Let LlamaParse reuse an earlier result for the same file and options.",
    )
    delete_after_parse_enabled: bool = Field(
        default=True,
        description="Delete the uploaded file and the parse job from LlamaCloud after each file.",
    )
    poll_interval_seconds: float = Field(default=2.0, gt=0, description="Seconds between checks of the parse job.")
    max_poll_seconds: float = Field(
        default=540.0,
        gt=0,
        description=(
            "Longest time to wait for one file's parse job, in seconds. Keep it below the node's timeout, so that "
            "a job that takes too long is cancelled and deleted."
        ),
    )
    file_converter: LlamaParseFileConverterComponent | None = None
    input_schema: ClassVar[type[LlamaParseFileConverterInputSchema]] = LlamaParseFileConverterInputSchema

    @property
    def to_dict_exclude_params(self):
        return super().to_dict_exclude_params | {"file_converter": True}

    def init_components(self, connection_manager: ConnectionManager | None = None):
        """
        Initialize the components of the LlamaParseFileConverter.

        Args:
            connection_manager (ConnectionManager, optional): The connection manager to use.
                Defaults to a new ConnectionManager instance.
        """
        connection_manager = connection_manager or ConnectionManager()
        super().init_components(connection_manager)
        if self.file_converter is None:
            self.file_converter = LlamaParseFileConverterComponent(
                connection=self.connection,
                client=self.client,
                tier=self.tier,
                version=self.version,
                document_creation_mode=self.document_creation_mode,
                page_separator=self.page_separator,
                headers_and_footers_enabled=self.headers_and_footers_enabled,
                cache_enabled=self.cache_enabled,
                delete_after_parse_enabled=self.delete_after_parse_enabled,
                poll_interval_seconds=self.poll_interval_seconds,
                max_poll_seconds=self.max_poll_seconds,
            )

    def execute(
        self, input_data: LlamaParseFileConverterInputSchema, config: RunnableConfig | None = None, **kwargs
    ) -> dict[str, list[Any]]:
        """
        Execute the LlamaParseFileConverter to convert files to Documents.

        Args:
            input_data (LlamaParseFileConverterInputSchema): An instance containing
                'file_paths', 'files', and/or 'metadata'.
            config (RunnableConfig): Optional configuration for the execution.
            **kwargs: Additional keyword arguments.

        Returns:
            dict[str, list[Any]]: Dictionary with 'documents' key containing a list of converted Documents.

        Example:
            input_data = {
                "file_paths": ["/path/to/file1.pdf"],
                "files": [BytesIO(b"file content")],
                "metadata": {"source": "user_upload"}
            }
        """
        config = ensure_config(config)
        self.run_on_node_execute_run(config.callbacks, **kwargs)

        # Concurrent runs of one node share its component, so each run gets a copy with its own cancellation
        # check. The client is passed again because ensure_client may have replaced it since init_components.
        file_converter = self.file_converter.model_copy(
            update={"client": self.client, "check_cancelled": lambda: check_cancellation(config)}
        )
        documents = file_converter.run(
            file_paths=input_data.file_paths,
            files=input_data.files,
            metadata=input_data.metadata,
        )["documents"]

        logger.debug(
            f"Converted {len(input_data.file_paths or [])} file paths and {len(input_data.files or [])} "
            f"file objects to {len(documents)} Documents."
        )

        return {"documents": documents}
