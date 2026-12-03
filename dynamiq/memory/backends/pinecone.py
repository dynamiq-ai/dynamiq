import uuid

from pydantic import ConfigDict, Field

from dynamiq.connections import Pinecone as PineconeConnection
from dynamiq.memory.backends.base import MemoryBackend
from dynamiq.nodes.embedders.base import DocumentEmbedder, DocumentEmbedderInputSchema
from dynamiq.prompts import Message
from dynamiq.storages.vector.exceptions import VectorStoreFilterException
from dynamiq.storages.vector.pinecone import PineconeSimilarityMetric, PineconeVectorStore
from dynamiq.storages.vector.pinecone.pinecone import PineconeIndexType
from dynamiq.types import Document
from dynamiq.utils import TruncationMethod, truncate_text_for_embedding

# Pinecone's query API rejects a top_k above this when metadata is returned (10,000
# without it). A filter-only query has no relevance order, so the page has to be this
# wide before we sort and trim.
_FILTER_ONLY_TOP_K = 1_000
# Statuses that a narrower page cannot fix.
_NON_RETRYABLE_STATUSES = frozenset({401, 403, 404})


def _is_retryable_page_error(error: Exception) -> bool:
    """Whether a failed filter-only query may succeed with a smaller top_k.

    A bad filter fails before the request is sent, and auth or missing-index errors
    come back the same for every page size, so retrying those only repeats the call.
    """
    if isinstance(error, (VectorStoreFilterException, ValueError, TypeError)):
        return False
    return getattr(error, "status", None) not in _NON_RETRYABLE_STATUSES


class PineconeError(Exception):
    """Base exception class for Pinecone-related errors."""

    pass


class Pinecone(MemoryBackend):
    """Pinecone memory backend implementation."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    name: str = "Pinecone"
    connection: PineconeConnection
    embedder: DocumentEmbedder
    index_type: PineconeIndexType
    index_name: str = Field(default="conversations")
    dimension: int = Field(default=1536)
    metric: PineconeSimilarityMetric = Field(default=PineconeSimilarityMetric.COSINE)
    create_if_not_exist: bool = Field(default=True)
    namespace: str = Field(default="default")
    cloud: str | None = Field(default=None)
    region: str | None = Field(default=None)
    environment: str | None = Field(default=None)
    pod_type: str | None = Field(default=None)
    pods: int = Field(default=1)
    vector_store: PineconeVectorStore | None = None
    message_truncation_enabled: bool = Field(
        default=True, description="Enable automatic message truncation for embeddings"
    )
    message_max_tokens: int = Field(default=6000, description="Maximum tokens for message content before truncation")
    message_truncation_method: TruncationMethod = Field(
        default=TruncationMethod.START, description="Method to use for message truncation"
    )

    @property
    def to_dict_exclude_params(self):
        """Define parameters to exclude when converting the class instance to a dictionary."""
        return super().to_dict_exclude_params | {
            "embedder": True,
            "vector_store": True,
            "connection": True,
        }

    def to_dict(self, include_secure_params: bool = False, for_tracing: bool = False, **kwargs) -> dict:
        """Converts the instance to a dictionary."""
        kwargs.pop("include_secure_params", None)
        data = super().to_dict(**kwargs)
        data["connection"] = self.connection.to_dict(for_tracing=for_tracing)
        data["embedder"] = self.embedder.to_dict(
            include_secure_params=include_secure_params, for_tracing=for_tracing, **kwargs
        )
        return data

    def model_post_init(self, __context) -> None:
        """Initialize the vector store after model initialization."""
        if not self.vector_store:
            self.vector_store = PineconeVectorStore(
                connection=self.connection,
                index_name=self.index_name,
                namespace=self.namespace,
                create_if_not_exist=self.create_if_not_exist,
                dimension=self.dimension,
                metric=self.metric,
                index_type=self.index_type,
                cloud=self.cloud,
                region=self.region,
                environment=self.environment,
                pod_type=self.pod_type,
                pods=self.pods,
            )

        if not self.vector_store._index:
            raise PineconeError("Failed to initialize Pinecone index")

        self.embedder.document_embedder.truncation_enabled = self.message_truncation_enabled
        self.embedder.document_embedder.max_input_tokens = self.message_max_tokens
        self.embedder.document_embedder.truncation_method = self.message_truncation_method

    def _message_to_document(self, message: Message) -> Document:
        """Converts a Message object to a Document object."""
        content = message.content
        metadata = {"role": message.role.value, **(message.metadata or {})}

        if self.message_truncation_enabled and content:
            original_length = len(content)
            truncated_content = truncate_text_for_embedding(
                text=content,
                max_tokens=self.message_max_tokens,
                truncation_method=self.message_truncation_method
            )

            if len(truncated_content) < original_length:
                content = truncated_content
                metadata["truncated"] = True
                metadata["original_length"] = original_length
                metadata["truncated_length"] = len(content)
                metadata["truncation_method"] = self.message_truncation_method.value

        return Document(
            id=str(uuid.uuid4()),
            content=content,
            metadata=metadata,
            embedding=None,
        )

    def _document_to_message(self, document: Document) -> Message:
        """Converts a Document object to a Message object."""
        metadata = dict(document.metadata)
        role = metadata.pop("role")
        return Message(content=document.content, role=role, metadata=metadata)

    def add(self, message: Message) -> None:
        """Stores a message in Pinecone."""
        try:
            document = self._message_to_document(message)
            embedding_result = self.embedder.execute(input_data=DocumentEmbedderInputSchema(documents=[document]))
            document_embedding = embedding_result.get("documents")[0].embedding
            document.embedding = document_embedding
            self.vector_store.write_documents([document])

        except Exception as e:
            raise PineconeError(f"Error adding message to Pinecone: {e}") from e

    def get_all(self, limit: int | None = None) -> list[Message]:
        """Retrieves all messages from Pinecone."""
        try:
            documents = self.vector_store.list_documents(include_embeddings=False)
            messages = [self._document_to_message(doc) for doc in documents]
            messages = sorted(messages, key=lambda msg: msg.metadata.get("timestamp", 0))
            if limit is not None and 0 < limit < len(messages):
                return messages[-limit:]
            return messages
        except Exception as e:
            raise PineconeError(f"Error retrieving messages from Pinecone: {e}") from e

    def _prepare_filters(self, filters: dict | None = None) -> dict | None:
        """Convert simple filters to Pinecone filter format. A list value matches any of its items."""
        if not filters:
            return None

        if "operator" in filters and ("conditions" in filters or "field" in filters):
            return filters

        if all(isinstance(v, (str, int, float, bool, list)) for v in filters.values()):
            conditions = []
            for key, value in filters.items():
                operator = "in" if isinstance(value, list) else "=="
                conditions.append({"field": key, "operator": operator, "value": value})
            return {"operator": "AND", "conditions": conditions}
        return filters

    def search(self, query: str | None = None, filters: dict | None = None, limit: int = 1000) -> list[Message]:
        """Searches for messages in Pinecone based on the query and/or filters."""
        # An empty list value matches nothing, as in InMemory and PostgreSQL.
        if filters and "operator" not in filters and any(isinstance(v, list) and not v for v in filters.values()):
            return []
        try:
            normalized_filters = self._prepare_filters(filters)

            if query:
                embedding_result = (
                    self.embedder.execute(
                        input_data=DocumentEmbedderInputSchema(
                            documents=[Document(id=str(uuid.uuid4()), content=query)]
                        )
                    )
                    .get("documents")[0]
                    .embedding
                )
                documents = self.vector_store._embedding_retrieval(
                    query_embedding=embedding_result,
                    namespace=self.namespace,
                    filters=normalized_filters,
                    top_k=limit,
                    exclude_document_embeddings=True,
                )
            elif normalized_filters:
                dummy_vector = [0.0] * self.vector_store.dimension
                # A zero vector scores every match alike, so Pinecone's order is arbitrary.
                # top_k=limit would drop messages before they can be ordered, and the newest
                # would never come back. Take the widest page the API allows, then keep the
                # most recent `limit`, oldest first, like get_all and InMemory.search.
                # Pinecone also caps the response size (4 MB), which a wide page of long messages
                # can exceed. On a failed query, retry with half the page, down to `limit`
                # (what this call asked for before), and raise only if that fails too. Errors a
                # smaller page cannot fix (bad filter, auth, missing index) are raised at once.
                # The page never exceeds _FILTER_ONLY_TOP_K, so a larger limit gets at most that.
                floor = min(limit, _FILTER_ONLY_TOP_K) if limit and limit > 0 else 1
                top_k = _FILTER_ONLY_TOP_K
                while True:
                    try:
                        documents = self.vector_store._embedding_retrieval(
                            query_embedding=dummy_vector,
                            namespace=self.namespace,
                            filters=normalized_filters,
                            top_k=top_k,
                            exclude_document_embeddings=True,
                        )
                        break
                    except Exception as e:
                        if top_k <= floor or not _is_retryable_page_error(e):
                            raise
                        top_k = max(top_k // 2, floor)
                documents = sorted(documents, key=lambda doc: (doc.metadata or {}).get("timestamp") or 0)
                if limit and limit > 0:
                    documents = documents[-limit:]
            else:
                return []

            return [self._document_to_message(doc) for doc in documents]
        except Exception as e:
            raise PineconeError(f"Error searching in Pinecone: {e}") from e

    def is_empty(self) -> bool:
        """Checks if the Pinecone index is empty."""
        try:
            return self.vector_store.count_documents() == 0
        except Exception as e:
            raise PineconeError(f"Error checking if Pinecone index is empty: {e}") from e

    def clear(self) -> None:
        """Clears the Pinecone index."""
        try:
            self.vector_store.delete_documents(delete_all=True)
        except Exception as e:
            raise PineconeError(f"Error clearing Pinecone index: {e}") from e
