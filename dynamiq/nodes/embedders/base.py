from typing import ClassVar, Literal

from pydantic import BaseModel, Field, field_validator

from dynamiq.components.embedders.base import BaseEmbedder
from dynamiq.nodes.node import ConnectionNode, NodeGroup, ensure_config
from dynamiq.runnables import RunnableConfig
from dynamiq.types import Document
from dynamiq.types.cancellation import check_cancellation
from dynamiq.utils.logger import logger
from dynamiq.utils.utils import TRUNCATE_EMBEDDINGS_LIMIT


class DocumentEmbedderInputSchema(BaseModel):
    documents: list[Document] = Field(..., description="Parameter to provide documents to find embeddings for.")

    @field_validator("documents")
    @classmethod
    def validate_document_content(cls, documents: list[Document]) -> list[Document]:
        for index, document in enumerate(documents):
            if not document.content.strip():
                raise ValueError(f"Document at index {index} has empty content.")
        return documents


class DocumentEmbedder(ConnectionNode):
    group: Literal[NodeGroup.EMBEDDERS] = NodeGroup.EMBEDDERS
    document_embedder: BaseEmbedder | None = None
    meta_fields_to_embed: list[str] = Field(
        default_factory=list,
        description="Metadata fields whose values are prepended to the content before embedding, e.g. ['title'] or "
        "a heading path; improves retrieval when chunks lack document context. Missing or empty values are skipped.",
    )
    embedding_separator: str = Field(
        default="\n",
        description="Separator placed between each metadata value from meta_fields_to_embed and the content.",
    )
    input_schema: ClassVar[type[DocumentEmbedderInputSchema]] = DocumentEmbedderInputSchema

    @property
    def to_dict_exclude_params(self):
        return super().to_dict_exclude_params | {"document_embedder": True}

    @property
    def document_text_params(self) -> dict:
        """Parameters that shape the text embedded for each document, for the provider's embedder component."""
        return {"meta_fields_to_embed": self.meta_fields_to_embed, "embedding_separator": self.embedding_separator}

    def execute(self, input_data: DocumentEmbedderInputSchema, config: RunnableConfig = None, **kwargs):
        """
        Executes the document embedding process.

        This method takes input documents, computes their embeddings, and returns the result.

        Args:
            input_data (DocumentEmbedderInputSchema): An instance containing the documents to embed.
            config (RunnableConfig, optional): Configuration for the execution. Defaults to None.
            **kwargs: Additional keyword arguments.

        Returns:
            The output from the document_embedder component, typically the computed embeddings.
        """
        config = ensure_config(config)
        check_cancellation(config)
        self.run_on_node_execute_run(config.callbacks, **kwargs)

        output = self.document_embedder.embed_documents(input_data.documents)
        logger.debug(f"{self.name} executed successfully.")

        return output

    async def execute_async(
        self, input_data: DocumentEmbedderInputSchema, config: RunnableConfig = None, **kwargs
    ):
        """Async mirror of :meth:`execute` — uses the component's async embed path."""
        config = ensure_config(config)
        check_cancellation(config)
        self.run_on_node_execute_run(config.callbacks, **kwargs)

        output = await self.document_embedder.embed_documents_async(input_data.documents)
        logger.debug(f"{self.name} executed successfully.")

        return output


class TextEmbedderInputSchema(BaseModel):
    query: str = Field(..., description="Parameter to provide query to find embeddings for.")

    @field_validator("query")
    @classmethod
    def validate_query(cls, query: str) -> str:
        if not query.strip():
            raise ValueError("Query must not be empty.")
        return query


class TextEmbeddingOutput(dict):
    """Dict-like output for text embedders with tracing-aware to_dict()."""

    query: str
    embedding: list[float]

    def to_dict(self, for_tracing: bool = False, truncate_limit: int = TRUNCATE_EMBEDDINGS_LIMIT, **kwargs) -> dict:
        data = dict(self)
        if for_tracing and isinstance(data.get("embedding"), list):
            if len(data["embedding"]) > truncate_limit:
                data["embedding"] = data["embedding"][:truncate_limit]
        return data


class TextEmbedder(ConnectionNode):
    group: Literal[NodeGroup.EMBEDDERS] = NodeGroup.EMBEDDERS
    text_embedder: BaseEmbedder | None = None
    input_schema: ClassVar[type[TextEmbedderInputSchema]] = TextEmbedderInputSchema

    @property
    def to_dict_exclude_params(self):
        return super().to_dict_exclude_params | {"text_embedder": True}

    def execute(self, input_data: TextEmbedderInputSchema, config: RunnableConfig = None, **kwargs):
        """
        Execute the text embedding process.

        This method takes text input data, computes its embeddings, and returns the result.

        Args:
            input_data (TextEmbedderInputSchema): The input data containing the query to embed.
            config (RunnableConfig, optional): Configuration for the execution. Defaults to None.
            **kwargs: Additional keyword arguments.

        Returns:
            dict: A dictionary containing the embedding and the original query.
        """
        config = ensure_config(config)
        check_cancellation(config)
        self.run_on_node_execute_run(config.callbacks, **kwargs)
        raw_output = self.text_embedder.embed_text(input_data.query)
        logger.debug(f"{self.name}: {raw_output['meta']}")
        result = TextEmbeddingOutput(
            embedding=raw_output["embedding"],
            query=input_data.query,
        )
        return result

    async def execute_async(
        self, input_data: TextEmbedderInputSchema, config: RunnableConfig = None, **kwargs
    ):
        """Async mirror of :meth:`execute` — uses the component's async embed path."""
        config = ensure_config(config)
        check_cancellation(config)
        self.run_on_node_execute_run(config.callbacks, **kwargs)
        raw_output = await self.text_embedder.embed_text_async(input_data.query)
        logger.debug(f"{self.name}: {raw_output['meta']}")
        result = TextEmbeddingOutput(
            embedding=raw_output["embedding"],
            query=input_data.query,
        )
        return result
