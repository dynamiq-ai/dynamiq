from pydantic import field_validator

from dynamiq.connections import PostgreSQL
from dynamiq.nodes.node import ensure_config
from dynamiq.nodes.writers.base import Writer, WriterInputSchema
from dynamiq.runnables import RunnableConfig
from dynamiq.storages.vector import PGVectorStore
from dynamiq.storages.vector.pgvector.pgvector import PGVectorStoreWriterParams
from dynamiq.types.cancellation import check_cancellation
from dynamiq.utils.logger import logger


class PGVectorDocumentWriter(Writer, PGVectorStoreWriterParams):
    """
    Document Writer Node using PGVector Vector Store.

    This class represents a node for writing documents to a PGVector Vector Store.

    Attributes:
        group (Literal[NodeGroup.WRITERS]): The group the node belongs to.
        name (str): The name of the node.
        connection (PostgreSQL | None): The PostgreSQL connection.
        vector_store (PGVectorStore | None): The PGVector Vector Store instance.
    """

    name: str = "pgvector-document-writer"
    connection: PostgreSQL | str | None = None
    # The node's other bases default this to "default", but an index name is unique in its schema, so a second
    # table's vector index was never created. Left unset, the store names the index after its table.
    index_name: str | None = None
    vector_store: PGVectorStore | None = None

    @field_validator("index_name", mode="before")
    @classmethod
    def ignore_saved_default_index_name(cls, value: str | None) -> str | None:
        """Read the "default" that workflows saved as unset.

        No index has that name: the node passed the store no index method, so the store built no vector index.
        """
        return None if value == "default" else value

    def to_dict(self, **kwargs) -> dict:
        """Converts the instance to a dictionary, leaving out an unset index_name."""
        data = super().to_dict(**kwargs)
        # Earlier versions require a string here and fail to load a workflow that holds null.
        if data.get("index_name") is None:
            data.pop("index_name", None)
        return data

    def __init__(self, **kwargs):
        """
        Initialize the PGVectorDocumentWriter.

        If neither vector_store nor connection is provided in kwargs, a default PostgreSQL connection is created.

        Args:
            **kwargs: Arbitrary keyword arguments.
        """
        if kwargs.get("vector_store") is None and kwargs.get("connection") is None:
            kwargs["connection"] = PostgreSQL()
        super().__init__(**kwargs)

    @property
    def vector_store_cls(self):
        return PGVectorStore

    @property
    def vector_store_params(self):
        return self.model_dump(include=set(PGVectorStoreWriterParams.model_fields)) | {
            "connection": self.connection,
            "client": self.client,
        }

    def execute(self, input_data: WriterInputSchema, config: RunnableConfig = None, **kwargs):
        """
        Execute the document writing operation.

        This method writes the input documents to the PGVector Vector Store.

        Args:
            input_data (WriterInputSchema): Input data containing the documents to be written.
            config (RunnableConfig, optional): Configuration for the execution.
            **kwargs: Additional keyword arguments.

        Returns:
            dict: A dictionary containing the count of upserted documents.
        """
        config = ensure_config(config)
        check_cancellation(config)
        self.run_on_node_execute_run(config.callbacks, **kwargs)

        documents = input_data.documents
        content_key = input_data.content_key
        embedding_key = input_data.embedding_key

        upserted_count = self.vector_store.write_documents(
            documents, content_key=content_key, embedding_key=embedding_key
        )
        logger.debug(f"Upserted {upserted_count} documents to PGVector Vector Store.")

        return {
            "upserted_count": upserted_count,
        }
