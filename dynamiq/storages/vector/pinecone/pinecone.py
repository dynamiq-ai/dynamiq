import enum
import re
from copy import copy
from functools import partial
from typing import TYPE_CHECKING, Any, Optional

from pinecone.core.client.exceptions import NotFoundException
from pydantic import Field, field_validator

from dynamiq.connections import Pinecone
from dynamiq.nodes.dry_run import DryRunMixin
from dynamiq.storages.vector.base import BaseVectorStore, BaseVectorStoreParams, BaseWriterVectorStoreParams
from dynamiq.storages.vector.exceptions import VectorStoreException
from dynamiq.storages.vector.pinecone.filters import _normalize_filters
from dynamiq.storages.vector.utils import normalize_deletion_filters, raise_for_documents_without_embedding
from dynamiq.types import Document
from dynamiq.types.dry_run import DryRunConfig
from dynamiq.utils.env import get_env_var
from dynamiq.utils.logger import logger

if TYPE_CHECKING:
    from pinecone import Pinecone as PineconeClient


PINECONE_VALID_INDEX_NAME_PATTERN = re.compile(r"^[a-z](?:[a-z0-9]*(-[a-z0-9]+)*)?$")


def validate_pinecone_index_name(index_name: str) -> str:
    if not bool(PINECONE_VALID_INDEX_NAME_PATTERN.fullmatch(index_name)):
        msg = (
            f"Index name '{index_name}' is invalid. "
            f"It must match the pattern {PINECONE_VALID_INDEX_NAME_PATTERN.pattern}."
        )
        raise ValueError(msg)

    return index_name


class PineconeIndexType(str, enum.Enum):
    """Pinecone index deployment types."""

    SERVERLESS = "serverless"
    POD = "pod"


class PineconeSimilarityMetric(str, enum.Enum):
    """Supported Pinecone similarity metrics."""

    COSINE = "cosine"
    EUCLIDEAN = "euclidean"
    DOT_PRODUCT = "dotproduct"


class PineconeVectorStoreParams(BaseVectorStoreParams):
    namespace: str = "default"

    @field_validator("index_name")
    @classmethod
    def validate_index(cls, v):
        return validate_pinecone_index_name(v)


class PineconeWriterVectorStoreParams(PineconeVectorStoreParams, BaseWriterVectorStoreParams):
    batch_size: int = 100
    dimension: int = 1536
    metric: PineconeSimilarityMetric = PineconeSimilarityMetric.COSINE
    index_type: PineconeIndexType | None = None
    cloud: str | None = Field(default_factory=partial(get_env_var, "PINECONE_CLOUD"))
    region: str | None = Field(default_factory=partial(get_env_var, "PINECONE_REGION"))
    environment: str | None = Field(default_factory=partial(get_env_var, "PINECONE_ENVIRONMENT"))
    pod_type: str | None = Field(default_factory=partial(get_env_var, "PINECONE_POD_TYPE"))
    pods: int = 1


class PineconeVectorStore(BaseVectorStore, DryRunMixin):
    """Vector store using Pinecone."""

    def __init__(
        self,
        connection: Pinecone | None = None,
        client: Optional["PineconeClient"] = None,
        index_name: str = "default",
        namespace: str = "default",
        batch_size: int = 100,
        dimension: int = 1536,
        metric: PineconeSimilarityMetric = PineconeSimilarityMetric.COSINE,
        create_if_not_exist: bool = False,
        index_type: PineconeIndexType | None = None,
        cloud: str | None = None,
        region: str | None = None,
        environment: str | None = None,
        pod_type: str | None = None,
        pods: int = 1,
        content_key: str = "content",
        dry_run_config: DryRunConfig | None = None,
        **index_creation_kwargs,
    ):
        """
        Initialize a PineconeVectorStore instance.

        Args:
            connection (Optional[Pinecone]): Pinecone connection instance. Defaults to None.
            client (Optional[PineconeClient]): Pinecone client instance. Defaults to None.
            index_name (str): Name of the Pinecone index. Defaults to None.
            namespace (str): Namespace for the index. Defaults to 'default'.
            batch_size (int): Size of batches for operations. Defaults to 100.
            dimension (int): Number of dimensions for vectors. Defaults to 1536.
            metric (PineconeSimilarityMetric): Metric for calculating vector similarity. Defaults to 'cosine'.
            content_key (Optional[str]): The field used to store content in the storage. Defaults to 'content'.
            dry_run_config (Optional[DryRunConfig]): Configuration for dry run mode. Defaults to None.
            **index_creation_kwargs: Additional arguments for index creation.
        """
        super().__init__(dry_run_config=dry_run_config)

        self.client = client
        if self.client is None:
            if connection is None:
                connection = Pinecone()
            self.client = connection.connect()

        self.index_name = validate_pinecone_index_name(index_name)
        self.namespace = namespace
        self.index_type = index_type
        self.content_key = content_key

        self.create_if_not_exist = create_if_not_exist

        self.batch_size = batch_size

        self.metric = metric
        self.dimension = dimension
        self.cloud = cloud
        self.region = region
        self.environment = environment
        self.pod_type = pod_type
        self.pods = pods

        self.index_creation_kwargs = index_creation_kwargs

        self._spec = self._get_spec()
        # Earlier versions wrote this vector for documents without an embedding; reads still leave it out.
        self._dummy_vector = [-10.0] * dimension
        self._index = self.connect_to_index()
        logger.debug(f"PineconeVectorStore initialized with index {self.index_name} and namespace {self.namespace}.")

    def _get_spec(self):
        """
        Returns the serverless or pod specification for the Pinecone service.

        Returns:
            ServerlessSpec | PodSpec | None: The serverless or pod specification.
        """
        if self.index_type == PineconeIndexType.SERVERLESS:
            return self.serverless_spec
        elif self.index_type == PineconeIndexType.POD:
            return self.pod_spec

    @property
    def serverless_spec(self):
        """
        Returns the serverless specification for the Pinecone service.

        Returns:
            ServerlessSpec: The serverless specification.
        """
        # Import in runtime to save memory
        from pinecone import ServerlessSpec

        if self.cloud is None or self.region is None:
            raise ValueError("'cloud' and 'region' must be specified for 'serverless' index")
        return ServerlessSpec(cloud=self.cloud, region=self.region)

    @property
    def pod_spec(self):
        """
        Returns the pod specification for the Pinecone service.

        Returns:
            PodSpec: The pod specification.
        """
        # Import in runtime to save memory
        from pinecone import PodSpec

        if self.environment is None or self.pod_type is None:
            raise ValueError("'environment' and 'pod_type' must be specified for 'pod' index")

        return PodSpec(environment=self.environment, pod_type=self.pod_type, pods=self.pods)

    def connect_to_index(self):
        """
        Create or connect to an existing Pinecone index.

        Returns:
            The initialized Pinecone index object.
        """
        try:
            index = self.client.Index(name=self.index_name)
            return index
        except NotFoundException:
            if self.create_if_not_exist and self.index_type is not None:
                logger.debug(f"Index {self.index_name} does not exist. Creating a new index.")
                self.client.create_index(
                    name=self.index_name,
                    spec=self._spec,
                    dimension=self.dimension,
                    metric=self.metric.value,
                    **self.index_creation_kwargs,
                )
                self._track_collection(self.index_name)
                return self.client.Index(name=self.index_name)

            raise ValueError(
                f"Index {self.index_name} does not exist. "
                f"'create_if_not_exist' must be set to True and 'index_type' must be specified."
            )

    def _set_dimension(self, dimension: int):
        """
        Set the dimension for the index, with a warning if it differs from the actual dimension.

        Args:
            dimension (int): The desired dimension.

        Returns:
            int: The actual dimension of the index.
        """
        actual_dimension = self._index.describe_index_stats().get("dimension")
        if actual_dimension and actual_dimension != dimension:
            logger.warning(
                f"Dimension of index {self.index_name} is {actual_dimension}, but {dimension} was specified. "
                "The specified dimension will be ignored. "
                "If you need an index with a different dimension, please create a new one."
            )
        return actual_dimension or dimension

    def delete_index(self, index_name: str | None = None):
        """Delete the entire index.

        Args:
            index_name (str): Name of the index to delete.
        """
        try:
            index_to_delete = index_name or self.index_name

            if index_name and index_name != self.index_name:
                target_index = self.client.Index(name=index_name)
            else:
                target_index = self._index

            if self._namespace_exists(target_index):
                target_index.delete(delete_all=True, namespace=self.namespace)

            self.client.delete_index(name=index_to_delete)
            logger.info(f"Deleted index '{index_to_delete}'.")
        except Exception as e:
            logger.error(f"Failed to delete index '{index_to_delete}': {e}")
            raise

    def delete_collection(self, collection_name: str | None = None):
        """
        Delete a Pinecone collection (index).

        Args:
            collection_name (str | None): Name of the collection to delete. Defaults to None.
        """
        try:
            collection_to_delete = collection_name or self.index_name
            self.delete_index(index_name=collection_to_delete)
            logger.info(f"Deleted collection '{collection_to_delete}'.")
        except Exception as e:
            logger.error(f"Failed to delete index '{collection_name}': {e}")
            raise

    def delete_documents(self, document_ids: list[str] | None = None, delete_all: bool = False) -> None:
        """
        Delete documents from the Pinecone vector store.

        Args:
            document_ids (list[str]): List of document IDs to delete. Defaults to None.
            delete_all (bool): If True, delete all documents. Defaults to False.
        """
        if not self._namespace_exists():
            logger.debug(
                f"Namespace '{self.namespace}' does not exist in index '{self.index_name}'. "
                "Skipping deletion as there are no documents to delete."
            )
            return

        if delete_all and self._index is not None:
            self._index.delete(delete_all=True, namespace=self.namespace)
            self._index = self.connect_to_index()
        else:
            if not document_ids:
                logger.warning(
                    "No document IDs provided. No documents will be deleted."
                )
            else:
                self._index.delete(ids=document_ids, namespace=self.namespace)

    def delete_documents_by_filters(self, filters: dict[str, Any]) -> None:
        """
        Delete documents from the Pinecone vector store using filters.

        Args:
            filters (dict[str, Any]): Filters to select documents to delete.

        Raises:
            VectorStoreFilterException: If the filters select every document.
        """
        filters = _normalize_filters(normalize_deletion_filters(filters))
        if not self._namespace_exists():
            logger.debug(
                f"Namespace '{self.namespace}' does not exist in index '{self.index_name}'. "
                "Skipping deletion as there are no documents to delete."
            )
            return

        self._index.delete(filter=filters, namespace=self.namespace)

    def list_documents(self, include_embeddings: bool = False, content_key: str | None = None) -> list[Document]:
        """
        List documents in the Pinecone vector store.

        Args:
            include_embeddings (bool): Whether to include embeddings in the results. Defaults to False.
            content_key (Optional[str]): The field used to store content in the storage.

        Returns:
            list[Document]: List of Document objects retrieved.
        """

        all_documents = []
        for batch_doc_ids in self._index.list(namespace=self.namespace):
            response = self._index.fetch(ids=batch_doc_ids, namespace=self.namespace)

            documents = []
            for pinecone_doc in response["vectors"].values():
                content = pinecone_doc["metadata"].pop(content_key or self.content_key, "")

                embedding = None
                if include_embeddings and pinecone_doc["values"] != self._dummy_vector:
                    embedding = pinecone_doc["values"]

                doc = Document(
                    id=pinecone_doc["id"],
                    content=content,
                    metadata=pinecone_doc["metadata"],
                    embedding=embedding,
                    score=None,
                )
                documents.append(doc)

            all_documents.extend(documents)
        return all_documents

    def get_documents_by_id(
        self, ids: list[str], content_key: str | None = None, include_embeddings: bool = False
    ) -> list[Document]:
        """
        Fetch documents by their exact ids (not a similarity search).

        Args:
            ids (list[str]): The document ids to fetch.
            content_key (Optional[str]): The field used to store content in the storage.
            include_embeddings (bool): Whether to include document embeddings in the result.

        Returns:
            list[Document]: The documents whose ids were found. Missing ids are skipped.
        """
        if not ids:
            return []

        response = self._index.fetch(ids=list(ids), namespace=self.namespace)

        documents = []
        for pinecone_doc in response["vectors"].values():
            content = pinecone_doc["metadata"].pop(content_key or self.content_key, "")

            embedding = None
            if include_embeddings and pinecone_doc["values"] != self._dummy_vector:
                embedding = pinecone_doc["values"]

            documents.append(
                Document(
                    id=pinecone_doc["id"],
                    content=content,
                    metadata=pinecone_doc["metadata"],
                    embedding=embedding,
                    score=None,
                )
            )
        return documents

    def _namespace_exists(self, index=None) -> bool:
        """
        Check if the namespace exists in an index.

        Args:
            index: The index to check. If None, uses self._index.

        Returns:
            bool: True if the namespace exists, False otherwise.
        """
        index = index or self._index
        try:
            index_namespaces = index.describe_index_stats()["namespaces"]
            return self.namespace in index_namespaces
        except KeyError:
            return False

    def count_documents(self) -> int:
        """
        Count the number of documents in the store.

        Returns:
            int: The number of documents in the store.
        """
        try:
            count = self._index.describe_index_stats()["namespaces"][self.namespace][
                "vector_count"
            ]
        except KeyError:
            count = 0
        return count

    def write_documents(self, documents: list[Document], content_key: str | None = None) -> int:
        """
        Write documents to the Pinecone vector store.

        Args:
            documents (list[Document]): List of Document objects to write.
            content_key (Optional[str]): The field used to store content in the storage.

        Returns:
            int: Number of documents successfully written.

        Raises:
            ValueError: If documents are not of type Document, or a document has no embedding.
        """
        if len(documents) > 0 and not isinstance(documents[0], Document):
            msg = "param 'documents' must contain a list of objects of type Document"
            raise ValueError(msg)
        raise_for_documents_without_embedding(documents)

        self._track_documents([doc.id for doc in documents])

        documents_for_pinecone = self._convert_documents_to_pinecone_format(
            documents, content_key=content_key or self.content_key
        )

        result = self._index.upsert(
            vectors=documents_for_pinecone,
            namespace=self.namespace,
            batch_size=self.batch_size,
        )

        written_docs = result["upserted_count"]
        return written_docs

    def replace_document_metadata(self, document_ids: str | list[str], metadata: dict[str, Any]) -> None:
        """
        Replace the metadata of one or more documents with new metadata (full replacement).

        Pinecone flattens content into the stored metadata and its partial update cannot remove
        keys, so each vector is fetched (to keep its values and content) and re-upserted. The
        upsert overwrites the record's metadata entirely instead of merging.

        Args:
            document_ids (str | list[str]): The id, or list of ids, of the documents to update.
            metadata (dict[str, Any]): The new metadata that fully replaces the existing one.

        Raises:
            VectorStoreException: If any of the given ids does not exist.
        """
        ids = self._normalize_document_ids(document_ids)
        if not ids:
            return

        response = self._index.fetch(ids=ids, namespace=self.namespace)
        vectors = response["vectors"]
        missing = [_id for _id in ids if _id not in vectors]
        if missing:
            raise VectorStoreException(
                f"Documents {missing} not found in index '{self.index_name}' (namespace '{self.namespace}')"
            )

        documents = [
            Document(
                id=_id,
                content=(vectors[_id].get("metadata") or {}).get(self.content_key, ""),
                embedding=vectors[_id]["values"],
                metadata=metadata,
            )
            for _id in ids
        ]
        self.write_documents(documents)
        logger.debug(f"Replaced metadata for {len(documents)} document(s): {ids}.")

    def _convert_documents_to_pinecone_format(
        self,
        documents: list[Document],
        content_key: str | None = None,
    ) -> list[dict[str, Any]]:
        """
        Convert Document objects to Pinecone-compatible format.

        Args:
            documents (list[Document]): List of Document objects to convert.
            content_key (Optional[str]): The field used to store content in the storage.

        Returns:
            list[dict[str, Any]]: List of documents in Pinecone-compatible format.
        """
        documents_for_pinecone = []
        for document in documents:
            doc_for_pinecone = {
                "id": document.id,
                "values": copy(document.embedding),
                "metadata": dict(document.metadata or {}),
            }

            if document.content is not None:
                doc_for_pinecone["metadata"][content_key] = document.content

            documents_for_pinecone.append(doc_for_pinecone)
        return documents_for_pinecone

    def _embedding_retrieval(
        self,
        query_embedding: list[float],
        *,
        namespace: str | None = None,
        filters: dict[str, Any] | None = None,
        top_k: int = 10,
        exclude_document_embeddings: bool = True,
        content_key: str | None = None,
    ) -> list[Document]:
        """
        Retrieve documents similar to the given query embedding.

        Args:
            query_embedding (list[float]): The query embedding vector.
            namespace (str | None): The namespace to query. Defaults to None.
            filters (dict[str, Any] | None): Filters for the query. Defaults to None.
            top_k (int): Maximum number of documents to retrieve. Defaults to 10.
            exclude_document_embeddings (bool): Whether to exclude embeddings in results. Defaults to True.
            content_key (Optional[str]): The field used to store content in the storage.

        Returns:
            list[Document]: List of retrieved Document objects.

        Raises:
            ValueError: If query_embedding is empty or filter format is incorrect.
        """
        if not query_embedding:
            msg = "query_embedding must be a non-empty list of floats"
            raise ValueError(msg)

        filters = _normalize_filters(filters) if filters else None

        result = self._index.query(
            vector=query_embedding,
            top_k=top_k,
            namespace=namespace or self.namespace,
            filter=filters,
            include_values=not exclude_document_embeddings,
            include_metadata=True,
        )

        return self._convert_query_result_to_documents(result, content_key=content_key or self.content_key)

    def _convert_query_result_to_documents(
        self, query_result: dict[str, Any], content_key: str | None = None
    ) -> list[Document]:
        """
        Convert Pinecone query results to Document objects.

        Args:
            query_result (dict[str, Any]): The query result from Pinecone.
            content_key (Optional[str]): The field used to store content in the storage.

        Returns:
            list[Document]: List of Document objects created from the query result.
        """
        pinecone_docs = query_result["matches"]
        documents = []
        for pinecone_doc in pinecone_docs:
            content = pinecone_doc["metadata"].pop(content_key, "")

            embedding = None
            if pinecone_doc["values"] != self._dummy_vector:
                embedding = pinecone_doc["values"]

            doc = Document(
                id=pinecone_doc["id"],
                content=content,
                metadata=pinecone_doc["metadata"],
                embedding=embedding,
                score=pinecone_doc["score"],
            )
            documents.append(doc)

        return documents
