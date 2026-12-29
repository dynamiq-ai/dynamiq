import copy
import csv
import logging
import threading
from concurrent.futures import wait
from io import BytesIO
from pathlib import Path
from typing import Any, ClassVar, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from dynamiq.components.converters.base import FileSkippedError
from dynamiq.components.converters.llama_parse import LlamaParseTier
from dynamiq.components.converters.text import detect_text_encoding
from dynamiq.components.converters.utils import build_source_metadata
from dynamiq.connections.managers import ConnectionManager
from dynamiq.executors.context import ContextAwareThreadPoolExecutor
from dynamiq.nodes.converters.csv import CSVConverter
from dynamiq.nodes.converters.docx import DOCXFileConverter
from dynamiq.nodes.converters.excel import ExcelFileConverter
from dynamiq.nodes.converters.html import HTMLConverter
from dynamiq.nodes.converters.llama_parse import LlamaParseFileConverter
from dynamiq.nodes.converters.llm_text_extractor import LLMImageConverter, LLMPDFConverter
from dynamiq.nodes.converters.pptx import PPTXFileConverter
from dynamiq.nodes.converters.pypdf import PyPDFConverter
from dynamiq.nodes.converters.text import TextFileConverter
from dynamiq.nodes.extractors.extractors import EXTENSION_MAP, FileType, FileTypeExtractor, FileTypeExtractorInputSchema
from dynamiq.nodes.node import ErrorHandling, Node, NodeDependency, ensure_config
from dynamiq.nodes.types import NodeGroup
from dynamiq.runnables import RunnableConfig, RunnableStatus
from dynamiq.runnables.base import RunnableResultError
from dynamiq.types import Document, DocumentType
from dynamiq.types.cancellation import CanceledException, check_cancellation

logger = logging.getLogger(__name__)


DEFAULT_FILE_TYPE_TO_CONVERTER_CLASS_MAP = {
    FileType.PDF: PyPDFConverter,
    FileType.DOCUMENT: DOCXFileConverter,
    FileType.PRESENTATION: PPTXFileConverter,
    FileType.SPREADSHEET: ExcelFileConverter,
    FileType.HTML: HTMLConverter,
    FileType.TEXT: TextFileConverter,
    FileType.MARKDOWN: TextFileConverter,
}

FILE_TYPE_TO_SUPPORTED_CONVERTER_CLASS_MAP = {
    FileType.PDF: (PyPDFConverter, LLMPDFConverter, LlamaParseFileConverter),
    FileType.IMAGE: (LLMImageConverter, LlamaParseFileConverter),
    FileType.DOCUMENT: (DOCXFileConverter,),
    FileType.PRESENTATION: (PPTXFileConverter,),
    FileType.SPREADSHEET: (ExcelFileConverter,),
    FileType.HTML: (HTMLConverter,),
    FileType.TEXT: (TextFileConverter,),
    FileType.MARKDOWN: (TextFileConverter,),
}

DEFAULT_TIMEOUT_SECONDS = 600.0

# How often the main thread polls for cancellation while parallel conversions run.
_CANCELLATION_POLL_INTERVAL = 0.05

# The generic wording converters put before the per-file reasons when no file yielded a document.
_NO_DOCUMENTS_MESSAGE = "No documents were created from the provided inputs. Please check your files and try again."


class _SkippedAfterFailure(Exception):
    """A file not converted because an earlier file failed; never surfaced, as that earlier failure is raised first."""


class MultiFileTypeConverterInputSchema(BaseModel):
    """Schema for MultiFileConverter input data."""

    file_paths: list[str] = Field(default=None, description="Parameter to provide path to files.")
    files: list[BytesIO] = Field(default=None, description="Parameter to provide files.")
    metadata: dict | list[dict] = Field(default=None, description="Parameter to provide metadata.")

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @model_validator(mode="after")
    def validate_file_source(self):
        """Validate that either `file_paths` or `files` is specified"""
        if not self.file_paths and not self.files:
            raise ValueError("Either `file_paths` or `files` must be provided.")
        return self


class MultiFileTypeConverter(Node):
    """
    Multi-file-type document converter that routes documents to appropriate converters based on file type.

    This component uses the FileTypeExtractor to determine the document type and then
    routes it to the appropriate available converter:
        - LLMImageConverter
        - PyPDFConverter
        - LLMPDFConverter
        - LlamaParseFileConverter, for PDFs and images
        - DOCXFileConverter
        - PPTXFileConverter
        - ExcelFileConverter
        - HTMLConverter
        - A configured fallback converter for unsupported types or failed conversions
    """

    group: Literal[NodeGroup.CONVERTERS] = NodeGroup.CONVERTERS
    name: str = "multi-file-type-converter"
    description: str = "Meta converter that routes documents to appropriate converters based on file type."
    fallback_converter: Node | None = Field(
        default=None,
        description="Optional fallback converter for unsupported file types or failed conversions.",
    )
    file_type_extractor: FileTypeExtractor | None = None
    converters: list[Node] | None = None
    converter_mapping: dict[FileType, Node] | None = None
    extension_converter_mapping: dict[str, Node] | None = Field(default=None, exclude=True)
    error_handling: ErrorHandling = Field(
        default_factory=lambda: ErrorHandling(timeout_seconds=DEFAULT_TIMEOUT_SECONDS),
        description="Overall execution timeout for the whole batch. Sub-converters carry their own "
        "per-file timeouts. Set timeout_seconds to None to disable.",
    )
    max_workers: int | None = Field(
        default=None,
        description="Maximum number of files to convert concurrently. Defaults to None, which sizes the "
        "thread pool to the number of input files. When the surrounding RunnableConfig sets "
        "max_node_workers, that value is used as an upper bound.",
    )
    model_config = ConfigDict(arbitrary_types_allowed=True)
    input_schema: ClassVar[type[MultiFileTypeConverterInputSchema]] = MultiFileTypeConverterInputSchema

    def __init__(self, **kwargs):
        """
        Initializes the MultiFileTypeConverter with the given parameters and creates a default fallback converter.

        Args:
            **kwargs: Additional keyword arguments to be passed to the parent class constructor.
        """
        super().__init__(**kwargs)
        self._run_depends = []

    def reset_run_state(self):
        """
        Reset the intermediate steps (run_depends) of the node.
        """
        self._run_depends = []

    @property
    def to_dict_exclude_params(self):
        """
        Property to define which parameters should be excluded when converting the class instance to a dictionary.

        Returns:
            dict: A dictionary defining the parameters to exclude.
        """
        return super().to_dict_exclude_params | {
            "fallback_converter": True,
            "file_type_extractor": True,
            "converters": True,
            "converter_mapping": True,
            "extension_converter_mapping": True,
        }

    def to_dict(self, **kwargs) -> dict:
        """Converts the instance to a dictionary.

        Returns:
            dict: A dictionary representation of the instance.
        """
        data = super().to_dict(**kwargs)
        if self.fallback_converter:
            data["fallback_converter"] = self.fallback_converter.to_dict(**kwargs)
        if self.file_type_extractor:
            data["file_type_extractor"] = self.file_type_extractor.to_dict(**kwargs)
        if self.converters:
            data["converters"] = [converter.to_dict(**kwargs) for converter in self.converters]
        return data

    def init_components(self, connection_manager: ConnectionManager | None = None):
        """
        Initialize the components of the MultiFileTypeConverter.

        Args:
            connection_manager (ConnectionManager, optional): The connection manager to use.
                Defaults to a new ConnectionManager instance.
        """
        connection_manager = connection_manager or ConnectionManager()
        super().init_components(connection_manager)
        if self.file_type_extractor is None:
            self.file_type_extractor = FileTypeExtractor()

        if self.file_type_extractor.is_postponed_component_init:
            self.file_type_extractor.init_components(connection_manager)

        self._setup_converters()

        initialized_converters = set()
        configured_converters = list(self.converter_mapping.values()) + list(
            (self.extension_converter_mapping or {}).values()
        )
        for converter in configured_converters:
            if id(converter) not in initialized_converters:
                if converter.is_postponed_component_init:
                    converter.init_components(connection_manager)
                initialized_converters.add(id(converter))
                logger.info(f"Initialized converter: {converter.name}")

    def _setup_converters(self):
        """Setup internal converter components."""

        self.extension_converter_mapping = {}

        if not self.converters:
            self.converter_mapping = {
                file_type: converter_class()
                for file_type, converter_class in DEFAULT_FILE_TYPE_TO_CONVERTER_CLASS_MAP.items()
            }
        else:
            for converter in self.converters:
                if isinstance(converter, CSVConverter):
                    self.extension_converter_mapping.update({".csv": converter, ".tsv": converter})
            self._add_file_type_mapping(self.converters)

    def _add_file_type_mapping(self, converter_instances: list[Node]):
        """Create mapping from file types to converter instances from a list of converters."""

        self.converter_mapping = {}

        for converter_instance in converter_instances:
            supported_file_types = self._get_supported_file_types(converter_instance)

            for file_type in supported_file_types:
                if file_type not in self.converter_mapping:
                    self.converter_mapping[file_type] = converter_instance

        self._add_missing_default_converters()

        self._add_fallback_mapping()

    @staticmethod
    def _get_supported_file_types(converter_instance: Node) -> list[FileType]:
        """Return supported file types for a converter, resolving subclasses before their parents."""

        if isinstance(converter_instance, LLMPDFConverter):
            return [FileType.PDF]
        if isinstance(converter_instance, LLMImageConverter):
            return [FileType.IMAGE]

        return [
            file_type
            for file_type, supported_converter_classes in FILE_TYPE_TO_SUPPORTED_CONVERTER_CLASS_MAP.items()
            if isinstance(converter_instance, supported_converter_classes)
        ]

    def _add_missing_default_converters(self):
        """Instantiate default converters for standard file types that don't have converters yet."""

        for file_type, converter_class in DEFAULT_FILE_TYPE_TO_CONVERTER_CLASS_MAP.items():
            if file_type not in self.converter_mapping:
                default_converter = converter_class()
                self.converter_mapping[file_type] = default_converter

    def _add_fallback_mapping(self):
        """Setup fallback converter for file types that don't have specific converters from instances list."""

        file_types_without_converters = [
            file_type for file_type in EXTENSION_MAP.keys() if file_type not in self.converter_mapping
        ]

        if file_types_without_converters:
            if self.fallback_converter:
                for file_type in file_types_without_converters:
                    self.converter_mapping[file_type] = self.fallback_converter

    def execute(
        self, input_data: MultiFileTypeConverterInputSchema, config: RunnableConfig | None = None, **kwargs
    ) -> dict[str, Any]:
        """
        Convert documents by routing to appropriate converter based on file type.

        Args:
            input_data (MultiFileTypeConverterInputSchema): Input data containing files to convert.
            config (RunnableConfig, optional): Configuration for the runnable, including callbacks.
            **kwargs: Additional arguments passed to the execution context.

        Returns:
            dict[str, Any]: A dictionary containing the converted documents.
        """
        config = ensure_config(config)
        self.reset_run_state()
        self.run_on_node_execute_run(config.callbacks, **kwargs)
        kwargs = kwargs | {"parent_run_id": kwargs.get("run_id")}

        documents = self.process_files(
            file_paths=input_data.file_paths,
            files=input_data.files,
            metadata=input_data.metadata,
            config=config,
            **kwargs,
        )

        return {"documents": documents}

    def process_files(
        self,
        file_paths: list[str] | None = None,
        files: list[BytesIO] | None = None,
        metadata: dict[str, Any] | list[dict[str, Any]] | None = None,
        config: RunnableConfig = None,
        **kwargs,
    ) -> list[Document]:
        """
        Process the files, converting each one concurrently while preserving input order.

        Files originating from ``file_paths`` are processed first (in their resolved order),
        followed by files supplied directly via ``files``. Conversions run on a
        ``ContextAwareThreadPoolExecutor`` so contextvars (tracing, request ids) propagate to
        worker threads. Output ordering and error semantics match sequential processing: the
        documents are concatenated in input order, and the first failure is re-raised.
        """

        work_items = self._build_work_items(file_paths=file_paths, files=files, metadata=metadata, config=config)

        # Snapshot the inbound dependency chain so every per-file conversion starts from the
        # same base (the FileTypeExtractor / upstream node). Workers never mutate the shared
        # self._run_depends; they each return the dependency chain they produced.
        base_run_depends = list(self._run_depends)

        results = self._convert_work_items_parallel(work_items, base_run_depends, config, **kwargs)

        all_documents: list[Document] = []
        collected_run_depends: list[dict] = []
        skipped: list[str] = []
        for documents, run_depends, skip_reason in results:
            all_documents.extend(documents)
            collected_run_depends.extend(run_depends)
            if skip_reason:
                skipped.append(skip_reason)

        # Surface the union of every per-file converter as this node's dependency chain so
        # downstream tracing reflects all sub-converters that ran, not just the last one.
        if collected_run_depends:
            self._run_depends = collected_run_depends

        if len(all_documents) == 0:
            raise ValueError(" ".join([_NO_DOCUMENTS_MESSAGE, *skipped]))

        count_file_paths = len(file_paths) if file_paths else 0
        count_files = len(files) if files else 0

        logger.debug(
            f"Converted {count_file_paths} file paths and {count_files} file objects "
            f"to {len(all_documents)} Documents."
        )

        return all_documents

    def _build_work_items(
        self,
        file_paths: list[str] | None,
        files: list[BytesIO] | None,
        metadata: dict[str, Any] | list[dict[str, Any]] | None,
        config: RunnableConfig = None,
    ) -> list[tuple[BytesIO, str, dict]]:
        """Resolve all inputs into an ordered list of ``(file, filename, metadata)`` work items.

        File reading and path/directory resolution happen here (single-threaded) so that the
        parallel stage only performs the actual, independent per-file conversion work. Reading
        every input can be slow, so ``check_cancellation`` is polled per item to honor a cancel
        signal promptly during this prep phase.
        """
        work_items: list[tuple[BytesIO, str, dict]] = []

        if file_paths is not None:
            paths_obj = [Path(path) for path in file_paths]
            filepaths = [path for path in paths_obj if path.is_file()]
            filepaths_in_directories = [
                filepath for path in paths_obj if path.is_dir() for filepath in path.glob("*.*") if filepath.is_file()
            ]
            if filepaths_in_directories and isinstance(metadata, list):
                raise ValueError(
                    "If providing directories in the `file_paths` parameter, "
                    "`metadata` can only be a dictionary (metadata applied to every file), "
                    "and not a list. To specify different metadata for each file, "
                    "provide an explicit list of direct paths instead."
                )

            # Order-preserving de-duplication: keep the first occurrence of each path so that
            # documents map back to the input order and stay aligned with list-valued metadata.
            # (A plain set() would scramble both the output order and the metadata pairing.)
            all_filepaths = list(dict.fromkeys(filepaths + filepaths_in_directories))

            if not all_filepaths:
                raise FileNotFoundError(f"No files found in the provided paths: {file_paths}")

            meta_list = self._normalize_metadata(metadata, len(all_filepaths))

            for filepath, meta in zip(all_filepaths, meta_list):
                check_cancellation(config)
                with open(filepath, "rb") as f:
                    file_content = BytesIO(f.read())
                work_items.append((file_content, filepath.name, meta))

        if files is not None:
            meta_list = self._normalize_metadata(metadata, len(files))
            for i, (file, meta) in enumerate(zip(files, meta_list)):
                check_cancellation(config)
                filename = meta.get("filename") or getattr(file, "name", f"file_{i}")
                file_copy = BytesIO(file.getvalue())
                original_name = getattr(file, "name", None)
                if original_name is not None:
                    file_copy.name = original_name
                work_items.append((file_copy, filename, meta))

        return work_items

    def _convert_work_items_parallel(
        self,
        work_items: list[tuple[BytesIO, str, dict]],
        base_run_depends: list[dict],
        config: RunnableConfig,
        **kwargs,
    ) -> list[tuple[list, list[dict], str | None]]:
        """Convert work items concurrently, preserving input order and first-failure semantics.

        Returns a list aligned with ``work_items`` of ``(documents, run_depends, skip_reason)`` tuples.
        Results are collected in submission order and the first worker exception is re-raised,
        matching the sequential "fail on first error" behavior. The main thread polls for
        cancellation so a cancel signal stops pending files without waiting for the whole batch.
        """
        if not work_items:
            return []

        check_cancellation(config)

        # Single file: no need to spin up a thread pool.
        if len(work_items) == 1:
            file, filename, meta = work_items[0]
            return [self._convert_one(file, filename, meta, base_run_depends, config, **kwargs)]

        max_workers = self._resolve_max_workers(len(work_items), config)

        # The lowest index that failed. A worker skips any later file instead of starting it, so a failure stops the
        # files after it however soon the main thread sees it; earlier files still run, keeping the first error the
        # one sequential processing would raise.
        first_failure = len(work_items)
        failure_lock = threading.Lock()

        def convert(index: int, file: BytesIO, filename: str, meta: dict) -> tuple[list, list[dict], str | None]:
            nonlocal first_failure
            if index > first_failure:
                raise _SkippedAfterFailure(filename)
            try:
                return self._convert_one(file, filename, meta, base_run_depends, config, **kwargs)
            except Exception:
                with failure_lock:
                    first_failure = min(first_failure, index)
                raise

        executor = ContextAwareThreadPoolExecutor(max_workers=max_workers)
        try:
            futures = [
                executor.submit(convert, index, file, filename, meta)
                for index, (file, filename, meta) in enumerate(work_items)
            ]
            # Resolve futures in input order so the first surfaced error matches sequential
            # processing, while still polling for cancellation; ``finally`` cancels the unstarted
            # rest, so no later file is awaited or started once an earlier one fails.
            results = []
            for future in futures:
                while not future.done():
                    check_cancellation(config)
                    wait([future], timeout=_CANCELLATION_POLL_INTERVAL)
                results.append(future.result())
        except CanceledException:
            if config and getattr(config, "cancellation", None) and config.cancellation.token:
                config.cancellation.token.cancel()
            raise
        finally:
            # cancel_futures drops files that have not started; in-flight ones cannot be interrupted.
            executor.shutdown(wait=False, cancel_futures=True)

        return results

    def _resolve_max_workers(self, item_count: int, config: RunnableConfig | None) -> int:
        """Determine the thread-pool size, honoring the node's and RunnableConfig's limits."""
        max_workers = item_count if self.max_workers is None else self.max_workers
        config_limit = config.max_node_workers if config else None
        if config_limit:
            max_workers = min(max_workers, config_limit)
        return max(1, min(max_workers, item_count))

    @staticmethod
    def _clone_for_worker(node: Node) -> Node:
        """Clone a child node with a fresh id for per-file isolation.

        Beyond isolating mutable state, the fresh id keeps each file's sub-run distinct in
        tracing: reusing the original id makes every file's extractor/converter span share one
        node id, which collapses the run tree (a file's converter attaches to the wrong
        extractor, leaving some extractors with several converters and others with none).
        """
        clone = node.clone()
        clone.id = str(uuid4())
        return clone

    def _convert_one(
        self,
        file: BytesIO,
        filename: str,
        meta: dict,
        base_run_depends: list[dict],
        config: RunnableConfig,
        **kwargs,
    ) -> tuple[list, list[dict], str | None]:
        """Convert a single work item on a worker thread.

        Each call uses a private copy of ``base_run_depends`` so concurrent workers never race
        on shared state. Returns the produced documents alongside the dependency chain the
        sub-converters generated, which the caller folds back into ``self._run_depends``, and
        the reason the file was skipped, if it was.
        """
        check_cancellation(config)
        run_depends = list(base_run_depends)
        try:
            documents, run_depends = self._process_single_file(file, filename, meta, run_depends, config, **kwargs)
        except FileSkippedError as e:
            # Like the base converters: a file with nothing to extract fails the run only if no other file yields any.
            logger.warning(f"Skipped file {filename}: {str(e)}")
            return [], run_depends, str(e)
        except Exception as e:
            logger.error(f"Failed to process file {filename}: {str(e)}")
            raise
        return documents, run_depends, None

    def call_file_type_extractor(
        self,
        file_type_extractor: FileTypeExtractor,
        input_data: FileTypeExtractorInputSchema,
        run_depends: list[dict],
        config: RunnableConfig,
        **run_kwargs,
    ) -> tuple[dict, list[dict]]:
        """
        Call the file type extractor.

        Runs the per-worker ``file_type_extractor`` clone (never the shared
        ``self.file_type_extractor``) with the supplied ``run_depends`` chain (local to the file
        being processed) so it is safe to call from concurrent worker threads. Returns the
        extractor output along with the updated dependency chain.
        """
        file_type_extractor_result = file_type_extractor.run(
            input_data=input_data, config=config, run_depends=run_depends, **run_kwargs
        )
        run_depends = [NodeDependency(node=file_type_extractor).to_dict(for_tracing=True)]

        if file_type_extractor_result.status != RunnableStatus.SUCCESS:
            # A canceled sub-run surfaces as CanceledException (CANCELED), not a generic failure.
            check_cancellation(config)
            logger.error(
                f"Node {self.name} - {self.id}: FileTypeExtractor execution failed: "
                f"{file_type_extractor_result.error.to_dict()}"
            )
            raise ValueError("FileTypeExtractor execution failed")
        return file_type_extractor_result.output, run_depends

    def call_converter(
        self, converter: Node, input_data: dict, run_depends: list[dict], config: RunnableConfig, **run_kwargs
    ) -> tuple[dict, list[dict]]:
        """
        Call the converter.

        Runs the per-worker ``converter`` clone (never the shared mapped instance) with the
        supplied ``run_depends`` chain so it is safe to call concurrently. Returns the converter
        output along with the updated dependency chain.
        """
        converter_result = converter.run(input_data=input_data, config=config, run_depends=run_depends, **run_kwargs)
        run_depends = [NodeDependency(node=converter).to_dict(for_tracing=True)]

        converter_name = converter.name

        if converter_result.status != RunnableStatus.SUCCESS:
            check_cancellation(config)
            logger.error(
                f"Node {self.name} - {self.id}: {converter_name} execution failed: "
                f"{converter_result.error.to_dict()}"
            )
            reason = converter_result.error.message if converter_result.error else "unknown error"
            error_cls = FileSkippedError if self._is_skipped_file_error(converter_result.error) else ValueError
            raise error_cls(f"{converter_name} execution failed: {reason}")
        return converter_result.output, run_depends

    @staticmethod
    def _is_skipped_file_error(error: RunnableResultError | None) -> bool:
        """Whether a converter failed only because its file yielded no documents, not on a real error."""
        if error is None:
            return False
        return issubclass(error.type, FileSkippedError)

    def call_fallback_converter(
        self, fallback_converter: Node, input_data: dict, run_depends: list[dict], config: RunnableConfig, **run_kwargs
    ) -> tuple[dict, list[dict]]:
        """
        Call the fallback converter.

        Runs the per-worker ``fallback_converter`` clone (never the shared
        ``self.fallback_converter``) with the supplied ``run_depends`` chain so it is safe to call
        concurrently. Returns the fallback converter output along with the updated dependency chain.
        """
        fallback_converter_result = fallback_converter.run(
            input_data=input_data, config=config, run_depends=run_depends, **run_kwargs
        )
        run_depends = [NodeDependency(node=fallback_converter).to_dict(for_tracing=True)]

        fallback_converter_name = fallback_converter.name

        if fallback_converter_result.status != RunnableStatus.SUCCESS:
            check_cancellation(config)
            logger.error(
                f"Node {self.name} - {self.id}: {fallback_converter_name} execution failed: "
                f"{fallback_converter_result.error.to_dict()}"
            )
            reason = fallback_converter_result.error.message if fallback_converter_result.error else "unknown error"
            error_cls = FileSkippedError if self._is_skipped_file_error(fallback_converter_result.error) else ValueError
            raise error_cls(f"{fallback_converter_name} execution failed: {reason}")
        return fallback_converter_result.output, run_depends

    def _process_single_file(
        self, file: BytesIO, filename: str, metadata: dict, run_depends: list[dict], config: RunnableConfig, **kwargs
    ) -> tuple[list, list[dict]]:
        """
        Process a single file by routing to appropriate converter based on file type.

        Args:
            file: The file to convert
            filename: The filename for file type detection
            metadata: Metadata for the file
            run_depends: The dependency chain local to this file (never the shared
                ``self._run_depends``), so this method is safe to run concurrently.
            config: Runtime configuration
            **kwargs: Additional arguments

        Returns:
            tuple: ``(documents, run_depends)`` where documents is the list of documents from
                the conversion and run_depends is the dependency chain the sub-converters produced.
        """
        try:
            file_type_extractor = self._clone_for_worker(self.file_type_extractor)
            file_type_extractor_result, run_depends = self.call_file_type_extractor(
                file_type_extractor=file_type_extractor,
                input_data={"file": file, "filename": filename},
                run_depends=run_depends,
                config=config,
                **kwargs,
            )

            detected_type = file_type_extractor_result.get("type")
            logger.debug(f"Detected file type: {detected_type} for file: {filename}")

            converter_template = self._select_converter(file, filename, detected_type)
            if converter_template is not None:
                converter = self._clone_for_worker(converter_template)
                converter_name = converter.name

                try:
                    if not hasattr(file, "name"):
                        file.name = filename

                    converter_input = {"files": [file]}
                    if metadata:
                        converter_input["metadata"] = [metadata]
                    if isinstance(converter, CSVConverter):
                        converter_input["delimiter"] = self._detect_delimited_text_delimiter(file)

                    check_cancellation(config)
                    result, run_depends = self.call_converter(
                        converter=converter,
                        input_data=converter_input,
                        run_depends=run_depends,
                        config=config,
                        **kwargs,
                    )
                    logger.info(f"Successfully converted using {converter_name}")
                    documents = [
                        document if isinstance(document, Document) else Document(**document)
                        for document in result.get("documents", [])
                    ]
                    self._stamp_routing_metadata(documents, file, filename, detected_type, converter)
                    return documents, run_depends

                except CanceledException:
                    raise
                except Exception as e:
                    logger.warning(f"Failed to convert with {converter_name}: {str(e)}")
                    if self.fallback_converter:
                        return self._convert_with_fallback_converter(
                            file, filename, metadata, run_depends, config, first_error=e, **kwargs
                        )
                    else:
                        raise

            elif self.fallback_converter:
                return self._convert_with_fallback_converter(file, filename, metadata, run_depends, config, **kwargs)

            else:
                raise ValueError(f"Unsupported file type: {detected_type}")

        except CanceledException:
            raise
        except FileSkippedError as e:
            raise FileSkippedError(f"{filename}: {self._skip_reason(e)}") from e
        except Exception as e:
            error_msg = f"Failed to convert document {filename}: {str(e)}"
            logger.error(error_msg)
            raise ValueError(error_msg)

    @staticmethod
    def _skip_reason(error: FileSkippedError) -> str:
        """The converter's reason for skipping a file, without the generic no-documents wording around it."""
        message = str(error)
        _, _, reason = message.partition(_NO_DOCUMENTS_MESSAGE)
        return reason.strip() or message

    def _select_converter(self, file: BytesIO, filename: str, detected_type: FileType | None) -> Node | None:
        """Prefer extension-specific converters before the broader file-type mapping."""
        effective_name = getattr(file, "name", None) or filename
        extension = Path(str(effective_name)).suffix.lower()
        extension_converter = (self.extension_converter_mapping or {}).get(extension)
        if extension_converter is not None:
            return extension_converter

        if detected_type == FileType.SPREADSHEET and self.extension_converter_mapping:
            position = file.tell()
            file.seek(0)
            try:
                is_zip_container = file.read(2) == b"PK"
            finally:
                file.seek(position)
            if not is_zip_container:
                return next(iter(self.extension_converter_mapping.values()))

        return self.converter_mapping.get(detected_type) if detected_type else None

    @staticmethod
    def _detect_delimited_text_delimiter(file: BytesIO) -> str:
        """Detect the delimiter without consuming the shared upload stream."""
        position = file.tell()
        file.seek(0)
        try:
            data = file.read(8192)
            # UTF-16 text, such as Excel's "Unicode Text" export, read as UTF-8 hides its delimiters among NULs.
            sample = data.decode(detect_text_encoding(data), errors="replace").lstrip("\ufeff")
        finally:
            file.seek(position)
        try:
            return csv.Sniffer().sniff(sample, delimiters=",\t;|").delimiter
        except csv.Error:
            return ","

    @staticmethod
    def _stamp_routing_metadata(
        documents: list[Document],
        file: BytesIO,
        filename: str,
        detected_type: FileType | None,
        converter: Node,
    ) -> None:
        """Persist file detection so downstream splitters do not need to guess again."""
        effective_name = str(getattr(file, "name", None) or filename)
        extension = Path(effective_name).suffix.lower().lstrip(".")
        source_type = detected_type.value if isinstance(detected_type, FileType) else detected_type

        for document in documents:
            metadata = build_source_metadata(document.metadata, effective_name)
            metadata.setdefault("filename", effective_name)
            if extension:
                metadata.setdefault("extension", extension)
            metadata.setdefault(
                "file_type",
                MultiFileTypeConverter._converted_file_type(converter, source_type, metadata),
            )
            if source_type:
                metadata.setdefault("source_file_type", str(source_type))
            document.metadata = metadata

    @staticmethod
    def _converted_file_type(converter: Node, source_type: str | None, metadata: dict[str, Any]) -> str:
        """Describe converter output for downstream splitting, independently of its source format."""
        if isinstance(converter, CSVConverter):
            return "csv"
        if isinstance(converter, ExcelFileConverter):
            return "text" if metadata.get("document_type") == DocumentType.TABLE_ROW.value else "markdown"
        if isinstance(converter, LlamaParseFileConverter):
            return "text" if converter.tier == LlamaParseTier.FAST else "markdown"
        # The LLM converters transcribe pages and images as Markdown, so splitters can follow their headings.
        if isinstance(converter, (DOCXFileConverter, HTMLConverter, LLMPDFConverter, LLMImageConverter)):
            return "markdown"
        if isinstance(converter, TextFileConverter) and source_type == FileType.MARKDOWN.value:
            return "markdown"
        return "text"

    def _convert_with_fallback_converter(
        self,
        file: BytesIO,
        filename: str,
        metadata: dict,
        run_depends: list[dict],
        config: RunnableConfig,
        first_error: Exception | None = None,
        **kwargs,
    ) -> tuple[list, list[dict]]:
        """
        Try to convert using the fallback converter.

        Args:
            file: The file to convert
            filename: The filename
            metadata: Metadata for the file
            run_depends: The dependency chain local to this file.
            config: Runtime configuration
            first_error: Why the file's own converter failed, if one was tried
            **kwargs: Additional arguments

        Returns:
            tuple: ``(documents, run_depends)`` from the conversion.
        """
        try:
            logger.debug(f"Attempting conversion with fallback converter for {filename}")

            # The converter that gave up on the file may have read part of it.
            file.seek(0)
            converter_input = {"files": [file]}
            if metadata:
                converter_input["metadata"] = [metadata]

            fallback_converter = self._clone_for_worker(self.fallback_converter)
            check_cancellation(config)
            result, run_depends = self.call_fallback_converter(
                fallback_converter=fallback_converter,
                input_data=converter_input,
                run_depends=run_depends,
                config=config,
                **kwargs,
            )

            logger.info(
                f"Successfully converted using fallback converter: {fallback_converter.__class__.__name__}"
            )
            documents = [
                document if isinstance(document, Document) else Document(**document)
                for document in result.get("documents", [])
            ]
            self._stamp_routing_metadata(documents, file, filename, None, fallback_converter)
            return documents, run_depends

        except CanceledException:
            raise
        except Exception as e:
            logger.error(f"Fallback converter also failed: {str(e)}")
            # A file its own converter found nothing in is skipped, as it is without a fallback, when the fallback
            # cannot read it either; so is a file only the fallback tried and found nothing in.
            if isinstance(first_error, FileSkippedError) or (first_error is None and isinstance(e, FileSkippedError)):
                skips = [error for error in (first_error, e) if isinstance(error, FileSkippedError)]
                reasons = [self._skip_reason(error) for error in skips]
                if not isinstance(e, FileSkippedError):
                    reasons.append(f"The fallback converter failed: {e}")
                raise FileSkippedError(" ".join(reasons)) from e
            first = f"First error: {first_error}. " if first_error else ""
            raise ValueError(f"All conversion attempts failed. {first}Last error: {str(e)}")

    @staticmethod
    def _normalize_metadata(
        metadata: dict[str, Any] | list[dict[str, Any]] | None, sources_count: int
    ) -> list[dict[str, Any]]:
        """Normalizes metadata input for a converter.

        Given all possible values of the metadata input for a converter (None, dictionary, or list of
        dicts), ensures to return a list of dictionaries of the correct length for the converter to use.

        Args:
            metadata: The meta input of the converter, as-is. Can be None, a dictionary, or a list of
                dictionaries.
            sources_count: The number of sources the converter received.

        Returns:
            A list of dictionaries of the same length as the sources list.

        Raises:
            ValueError: If metadata is not None, a dictionary, or a list of dictionaries, or if the length
                of the metadata list doesn't match the number of sources.
        """
        if metadata is None:
            return [{} for _ in range(sources_count)]
        if isinstance(metadata, dict):
            return [copy.deepcopy(metadata) for _ in range(sources_count)]
        if isinstance(metadata, list):
            metadata_count = len(metadata)
            if sources_count != metadata_count:
                raise ValueError(
                    f"The length of the metadata list [{metadata_count}] "
                    f"must match the number of sources [{sources_count}]."
                )
            return metadata
        raise ValueError("metadata must be either None, a dictionary or a list of dictionaries.")
