from enum import Enum
from typing import TYPE_CHECKING, Any, Optional

import numpy as np
from elasticsearch import NotFoundError
from elasticsearch.helpers import bulk

from dynamiq.connections import Elasticsearch
from dynamiq.nodes.dry_run import DryRunMixin
from dynamiq.storages.vector.base import BaseVectorStore, BaseVectorStoreParams, BaseWriterVectorStoreParams
from dynamiq.storages.vector.elasticsearch.filters import _normalize_filters
from dynamiq.storages.vector.exceptions import VectorStoreException
from dynamiq.storages.vector.policies import DuplicatePolicy
from dynamiq.storages.vector.utils import normalize_deletion_filters
from dynamiq.types import Document
from dynamiq.types.dry_run import DryRunConfig
from dynamiq.utils.logger import logger

if TYPE_CHECKING:
    from elasticsearch import Elasticsearch as ElasticsearchClient


class ElasticsearchSimilarityMetric(str, Enum):
    """Supported similarity metrics for Elasticsearch."""

    COSINE = "cosine"
    DOT_PRODUCT = "dot_product"
    L2 = "l2_norm"
    MAX_INNER_PRODUCT = "max_inner_product"


class ElasticsearchVectorStoreParams(BaseVectorStoreParams):
    """Parameters for Elasticsearch vector store.

    Attributes:
        index_name (str): Name of the index. Defaults to "default".
        content_key (str): Key for content field. Defaults to "content".
        dimension (int): Dimension of the vectors. Defaults to 1536.
        similarity (str): Similarity metric to use. Defaults to "cosine".
        embedding_key (str): Key for embedding field. Defaults to "embedding".
        batch_size (int): Batch size for writing operations. Defaults to 100.
    """
    similarity: ElasticsearchSimilarityMetric = ElasticsearchSimilarityMetric.COSINE
    embedding_key: str = "embedding"
    batch_size: int = 100


class ElasticsearchVectorStoreWriterParams(ElasticsearchVectorStoreParams, BaseWriterVectorStoreParams):
    """Parameters for Elasticsearch vector store writer."""
    dimension: int = 1536


class ElasticsearchVectorStore(BaseVectorStore, DryRunMixin):
    """Vector store using Elasticsearch for dense vector search."""

    def __init__(
        self,
        connection: Elasticsearch | None = None,
        client: Optional["ElasticsearchClient"] | None = None,
        index_name: str = "default",
        dimension: int = 1536,
        similarity: ElasticsearchSimilarityMetric = ElasticsearchSimilarityMetric.COSINE,
        create_if_not_exist: bool = False,
        content_key: str = "content",
        embedding_key: str = "embedding",
        batch_size: int = 100,
        index_settings: dict | None = None,
        mapping_settings: dict | None = None,
        dry_run_config: DryRunConfig | None = None,
    ):
        """
        Initialize ElasticsearchVectorStore.

        Args:
            connection (Optional[Elasticsearch]): Elasticsearch connection. Defaults to None.
            client (Optional[ElasticsearchClient]): Elasticsearch client. Defaults to None.
            index_name (str): Name of the index. Defaults to "default".
            dimension (int): Dimension of vectors. Defaults to 1536.
            similarity (ElasticsearchSimilarityMetric): Similarity metric.
                        Defaults to ElasticsearchSimilarityMetric.COSINE.
            create_if_not_exist (bool): Whether to create the index if it does not exist. Defaults to False.
            content_key (str): Key for content field. Defaults to "content".
            embedding_key (str): Key for embedding field. Defaults to "embedding".
            batch_size (int): Batch size for write operations. Defaults to 100.
            index_settings (Optional[dict]): Custom index settings. Defaults to None.
            mapping_settings (Optional[dict]): Custom mapping settings. Defaults to None.
            dry_run_config (Optional[DryRunConfig]): Configuration for dry run mode. Defaults to None.
        """
        super().__init__(dry_run_config=dry_run_config)

        self._owns_client = client is None
        if client is None:
            if connection is None:
                connection = Elasticsearch()
            self.client = connection.connect()
        else:
            self.client = client

        self.index_name = index_name
        self.dimension = dimension
        self.similarity = similarity
        self.content_key = content_key
        self.embedding_key = embedding_key
        self.batch_size = batch_size
        self.index_settings = index_settings or {}
        self.mapping_settings = mapping_settings or {}

        if not self.client.indices.exists(index=self.index_name):
            if create_if_not_exist:
                logger.info(f"Index {self.index_name} does not exist. Creating a new index.")
                self._create_index_if_not_exists()
                self._track_collection(self.index_name)
            else:
                raise ValueError(
                    f"Index {self.index_name} does not exist. Set 'create_if_not_exist' to True to create it."
                )
        else:
            logger.info(f"Collection {self.index_name} already exists. Skipping creation.")

        logger.debug(f"ElasticsearchVectorStore initialized with index: {self.index_name}")

    def _create_index_if_not_exists(self) -> None:
        """Create the index if it doesn't exist."""
        mapping = {
            "mappings": {
                "properties": {
                    self.content_key: {"type": "text"},
                    "metadata": {"type": "object"},
                    self.embedding_key: {
                        "type": "dense_vector",
                        "dims": self.dimension,
                        "index": True,
                        "similarity": self.similarity,
                    },
                }
            }
        }

        if self.mapping_settings:
            mapping["mappings"].update(self.mapping_settings)

        if self.index_settings:
            mapping["settings"] = self.index_settings

        self.client.indices.create(index=self.index_name, body=mapping)

    def delete_collection(self, collection_name: str | None = None) -> None:
        """
        Delete the collection in the database.

        Args:
            collection_name (str | None): Name of the collection to delete.
        """
        try:
            collection_to_delete = collection_name or self.index_name
            self.client.indices.delete(index=collection_to_delete)
            logger.info(f"Deleted collection '{collection_to_delete}'.")
        except Exception as e:
            logger.error(f"Failed to delete collection '{collection_to_delete}': {e}")
            raise

    def _handle_duplicate_documents(
        self, documents: list[Document], policy: DuplicatePolicy = DuplicatePolicy.FAIL
    ) -> list[Document]:
        """
        Handle duplicate documents based on policy.

        Args:
            documents (list[Document]): List of documents to check for duplicates.
            policy (DuplicatePolicy): Policy for handling duplicates. Defaults to DuplicatePolicy.FAIL.

        Returns:
            list[Document]: List of documents after applying the specified policy.

        Raises:
            VectorStoreException: If duplicates are found and the policy is set to FAIL.
        """
        if policy == DuplicatePolicy.OVERWRITE:
            return documents

        unique_docs = {}
        for doc in documents:
            if doc.id in unique_docs:
                logger.warning(f"Duplicate document ID found: {doc.id}")
            unique_docs[doc.id] = doc

        if policy in {DuplicatePolicy.SKIP, DuplicatePolicy.FAIL}:
            existing_ids = set()
            for doc_id in unique_docs.keys():
                try:
                    self.retrieve_document_by_file_id(file_id=doc_id)
                    existing_ids.add(doc_id)
                except NotFoundError:
                    pass

            if policy == DuplicatePolicy.FAIL and existing_ids:
                raise VectorStoreException(f"Documents with IDs {existing_ids} already exist")

            return [doc for doc in documents if doc.id not in existing_ids]

        return list(unique_docs.values())

    def write_documents(
        self,
        documents: list[Document],
        policy: DuplicatePolicy = DuplicatePolicy.FAIL,
        batch_size: int | None = None,
        content_key: str | None = None,
        embedding_key: str | None = None,
    ) -> int:
        """
        Write documents to Elasticsearch.

        Args:
            documents (list[Document]): List of documents to write.
            policy (DuplicatePolicy): Policy for handling duplicate documents. Defaults to DuplicatePolicy.FAIL.
            batch_size (Optional[int]): Size of batches for bulk operations. Defaults to None.
            content_key (Optional[str]): The field used to store content in the storage. Defaults to None.
            embedding_key (Optional[str]): The field used to store embeddings in the storage. Defaults to None.

        Returns:
            int: Number of documents successfully written.

        Raises:
            ValueError: If the provided documents are invalid.
            VectorStoreException: If duplicates are found when using the FAIL policy.
        """
        if not documents:
            return 0

        if not isinstance(documents[0], Document):
            raise ValueError("Documents must be of type Document")

        documents = self._handle_duplicate_documents(documents, policy)
        if not documents:
            return 0

        batch_size = batch_size or self.batch_size
        content_key = content_key or self.content_key
        embedding_key = embedding_key or self.embedding_key
        total_written = 0

        for i in range(0, len(documents), batch_size):
            batch = documents[i : i + batch_size]
            operations = []
            for doc in batch:
                operations.extend(
                    [
                        {"index": {"_index": self.index_name, "_id": doc.id}},
                        {
                            content_key: doc.content,
                            "metadata": doc.metadata,
                            embedding_key: doc.embedding,
                        },
                    ]
                )
                self._track_documents([doc.id for doc in batch])

            if operations:
                result = self.client.bulk(operations=operations, refresh=True)
                total_written += sum(
                    item.get("index", {}).get("_shards", {}).get("successful", 0)
                    for item in result.raw.get("items", [])
                )

        return total_written

    def _scale_score(self, score: float, similarity: ElasticsearchSimilarityMetric) -> float:
        """
        Scale the score based on the similarity metric.

        Args:
            score (float): Raw score from Elasticsearch.
            similarity (ElasticsearchSimilarityMetric): Similarity metric used.

        Returns:
            float: Scaled score between 0 and 1, depending on the similarity metric used.
        """
        if similarity == ElasticsearchSimilarityMetric.COSINE:
            # Elasticsearch cosine scores are between -1 and 1
            return (score + 1) / 2
        elif similarity == ElasticsearchSimilarityMetric.DOT_PRODUCT:
            # Normalize dot product using sigmoid
            return float(1 / (1 + np.exp(-score / 100)))
        else:  # L2
            # L2 distance is inverse - smaller is better
            # Convert to similarity score
            return 1 / (1 + score)

    def _embedding_retrieval(
        self,
        query_embedding: list[float],
        top_k: int = 10,
        num_candidates: int = 500,
        exclude_document_embeddings: bool = True,
        filters: dict[str, Any] | None = None,
        scale_scores: bool = False,
        content_key: str | None = None,
        embedding_key: str | None = None,
    ) -> list[Document]:
        """
        Retrieve documents by vector similarity.

        Args:
            query_embedding (List[float]): Query vector.
            top_k (int): Number of results. Defaults to 10.
            num_candidates (int): Number of candidates to consider in the retriever. Defaults to 500.
            exclude_document_embeddings (bool): Exclude embeddings in response. Defaults to True.
            filters (dict[str, Any] | None): Metadata filters. Defaults to None.
            scale_scores (bool): Whether to scale scores to 0-1 range. Defaults to False.
            content_key (Optional[str]): The field used to store content in the storage.
            embedding_key (Optional[str]): The field used to store embeddings in the storage.

        Returns:
            List[Document]: Retrieved documents.

        Raises:
            ValueError: If query_embedding is invalid.
        """
        if not query_embedding:
            raise ValueError("query_embedding must not be empty")

        embedding_key = embedding_key or self.embedding_key
        query = {
            "knn": {
                "field": embedding_key,
                "query_vector": query_embedding,
                "k": top_k,
                "num_candidates": num_candidates,
            }
        }

        top_level_fields = (content_key or self.content_key, embedding_key)
        filters = _normalize_filters(filters, top_level_fields=top_level_fields) if filters else None
        if filters:
            query["knn"]["filter"] = {"bool": filters}

        response = self.client.search(
            index=self.index_name,
            query=query,
            size=top_k,
            _source_excludes=([embedding_key] if exclude_document_embeddings else None),
        )
        content_key = content_key or self.content_key

        documents = []
        for hit in response["hits"]["hits"]:
            score = hit["_score"]
            if scale_scores:
                score = self._scale_score(score, self.similarity)

            if content_key not in hit["_source"]:
                continue

            doc = Document(
                id=hit["_id"],
                content=hit["_source"][content_key],
                metadata=hit["_source"]["metadata"],
                score=score,
            )
            if not exclude_document_embeddings:
                doc.embedding = hit["_source"][embedding_key]
            documents.append(doc)

        return documents

    def retrieve_document_by_file_id(
        self,
        file_id: str,
        include_embeddings: bool = False,
        content_key: str | None = None,
        embedding_key: str | None = None,
    ):
        embedding_key = embedding_key or self.embedding_key
        content_key = content_key or self.content_key

        response = self.client.get(
            index=self.index_name,
            id=file_id,
            _source_excludes=([embedding_key] if not include_embeddings else None),
        )

        doc = Document(
            id=response["_id"],
            content=response["_source"][content_key],
            metadata=response["_source"]["metadata"],
        )
        if include_embeddings:
            doc.embedding = response["_source"][embedding_key]

        return doc

    def get_documents_by_id(
        self,
        ids: list[str],
        content_key: str | None = None,
        embedding_key: str | None = None,
        include_embeddings: bool = False,
    ) -> list[Document]:
        """
        Fetch documents by their exact ids (not a similarity search).

        Args:
            ids (list[str]): The document ids to fetch (stored as the Elasticsearch ``_id``).
            content_key (Optional[str]): The field used to store content in the storage.
            embedding_key (Optional[str]): The field used to store vector in the storage.
            include_embeddings (bool): Whether to include document embeddings in the result.

        Returns:
            list[Document]: The documents whose ids were found. Missing ids are skipped.
        """
        if not ids:
            return []

        embedding_key = embedding_key or self.embedding_key
        content_key = content_key or self.content_key

        response = self.client.mget(
            index=self.index_name,
            ids=list(ids),
            _source_excludes=([embedding_key] if not include_embeddings else None),
        )

        documents = []
        for hit in response["docs"]:
            if not hit.get("found"):
                continue
            source = hit["_source"]
            if content_key not in source:
                continue
            doc = Document(
                id=hit["_id"],
                content=source[content_key],
                metadata=source.get("metadata", {}),
            )
            if include_embeddings and embedding_key in source:
                doc.embedding = source[embedding_key]
            documents.append(doc)

        return documents

    def delete_documents(self, document_ids: list[str] | None = None, delete_all: bool = False) -> None:
        """
        Delete documents from the store.

        Args:
            document_ids (Optional[List[str]]): IDs to delete. Defaults to None.
            delete_all (bool): Delete all documents. Defaults to False.
        """
        if delete_all:
            self.client.delete_by_query(index=self.index_name, query={"match_all": {}}, refresh=True)
        elif document_ids:
            operations = []
            for doc_id in document_ids:
                operations.append({"delete": {"_index": self.index_name, "_id": doc_id}})
            if operations:
                self.client.bulk(operations=operations, refresh=True)
        else:
            logger.warning("No document IDs provided. No documents will be deleted.")

    def delete_documents_by_filters(self, filters: dict[str, Any]) -> None:
        """Delete documents matching filters.

        Args:
            filters (dict[str, Any]): Metadata filters.
        """
        if not filters:
            logger.warning("No filters provided. No documents will be deleted.")
            return

        filters = _normalize_filters(
            normalize_deletion_filters(filters), top_level_fields=(self.content_key, self.embedding_key)
        )
        bool_query = {"bool": filters}

        self.client.delete_by_query(index=self.index_name, query=bool_query, refresh=True)

    def delete_documents_by_file_id(self, file_id: str) -> None:
        """Delete documents whose metadata holds the file ID.

        Args:
            file_id (str): The file ID to filter by.
        """
        self.delete_documents_by_file_ids([file_id])

    def delete_documents_by_file_ids(self, file_ids: list[str], batch_size: int = 500) -> None:
        """Delete documents whose metadata holds one of the file IDs.

        File IDs are matched exactly on ``metadata.file_id``. The shared file ID filter cannot be used: it names a
        top-level ``file_id`` field, not ``metadata.file_id``.

        Args:
            file_ids (list[str]): The file IDs to filter by.
            batch_size (int): Maximum number of file IDs to delete in one request. Defaults to 500.
        """
        if not file_ids:
            logger.warning("No file IDs provided. No documents will be deleted.")
            return
        for start in range(0, len(file_ids), batch_size):
            batch = file_ids[start : start + batch_size]
            self.delete_documents_by_filters({"field": "metadata.file_id", "operator": "contains_any", "value": batch})

    def list_documents(
        self,
        top_k: int | None = 100,
        include_embeddings: bool = False,
        content_key: str | None = None,
        embedding_key: str | None = None,
        scale_scores: bool = False,
    ) -> list[Document]:
        """
        List documents in the Pinecone vector store.

        Args:
            top_k (Optional[int]): Maximal number of documents to retrieve. Defaults to 100.
            include_embeddings (bool): Whether to include embeddings in the results. Defaults to False.
            content_key (Optional[str]): The field used to store content in the storage.
            embedding_key (Optional[str]): The field used to store embeddings in the storage.
            scale_scores (bool): Whether to scale scores to 0-1 range. Defaults to False.

        Returns:
            list[Document]: List of Document objects retrieved.
        """
        embedding_key = embedding_key or self.embedding_key
        content_key = content_key or self.content_key

        response = self.client.search(
            index=self.index_name,
            query={"match_all": {}},
            size=top_k,
            _source_excludes=([embedding_key] if not include_embeddings else None),
        )

        all_documents = []
        for hit in response["hits"]["hits"]:
            score = hit["_score"]
            if scale_scores:
                score = self._scale_score(score, self.similarity)

            if content_key not in hit["_source"]:
                continue

            doc = Document(
                id=hit["_id"],
                content=hit["_source"][content_key],
                metadata=hit["_source"]["metadata"],
                score=score,
            )
            if include_embeddings:
                doc.embedding = hit["_source"][embedding_key]
            all_documents.append(doc)

        return all_documents

    def count_documents(self) -> int:
        """
        Count the number of documents in the store.

        Returns:
            int: The number of documents in the store.
        """
        response = self.client.count(
            index=self.index_name,
            query={"match_all": {}},
        )
        return response.get("count", 0)

    def get_field_statistics(self, field: str) -> dict[str, Any]:
        """
        Get statistics for a numeric field.

        Args:
            field (str): Full field name (must be numeric)

        Returns:
            Dictionary with min, max, avg, sum
        """
        response = self.client.search(
            index=self.index_name,
            body={"size": 0, "aggs": {"stats": {"stats": {"field": field}}}},
        )
        return response["aggregations"]["stats"]

    def replace_document_metadata(self, document_ids: str | list[str], metadata: dict[str, Any]) -> None:
        """Replace the metadata of one or more documents with new metadata (full replacement).

        A scripted update assigns the whole ``metadata`` object, so keys absent from ``metadata``
        are dropped rather than merged (a plain partial update would deep-merge the object).

        Args:
            document_ids (str | list[str]): The id, or list of ids, of the documents to update.
            metadata (dict[str, Any]): The new metadata that fully replaces the existing one.

        Raises:
            VectorStoreException: If any of the given ids does not exist. No document is
                modified in that case (fail-fast), so the call never partially applies.
        """
        ids = self._normalize_document_ids(document_ids)
        if not ids:
            return

        # Fail-fast: verify every id exists before mutating anything, otherwise a missing id
        # mid-loop would raise after earlier ids were already updated (a partial write).
        response = self.client.mget(index=self.index_name, body={"ids": ids}, _source=False)
        missing = [doc["_id"] for doc in response["docs"] if not doc.get("found")]
        if missing:
            raise VectorStoreException(f"Documents {missing} not found in index '{self.index_name}'")

        for document_id in ids:
            self.client.update(
                index=self.index_name,
                id=document_id,
                body={
                    "script": {
                        "source": "ctx._source.metadata = params.metadata",
                        "lang": "painless",
                        "params": {"metadata": metadata},
                    }
                },
                refresh=True,
            )

    def update_document_by_file_id(
        self,
        file_id: str,
        content: str | None = None,
        metadata: dict[str, Any] | None = None,
        embedding: list[float] | None = None,
        content_key: str | None = None,
        embedding_key: str | None = None,
    ) -> None:
        """Update an existing document.

        Args:
            file_id (str): Document ID
            content (Optional[str]): Update content
            metadata (Optional[dict[str, Any]]): Update field metadata or add new fields
            embedding (Optional[list[float]]): New embedding vector
            content_key (Optional[str]): Key for content field.
            embedding_key (Optional[str]): The field used to store embeddings in the storage.
        """
        update_fields = {}
        if content is not None:
            update_fields[content_key or self.content_key] = content
        if metadata is not None:
            update_fields["metadata"] = metadata
        if embedding is not None:
            update_fields[embedding_key or self.embedding_key] = embedding

        if update_fields:
            self.client.update(index=self.index_name, id=file_id, body={"doc": update_fields}, refresh=True)

    def update_documents_batch(
        self,
        documents: list[Document],
        batch_size: int | None = None,
        content_key: str | None = None,
        embedding_key: str | None = None,
    ) -> int:
        """
        Update multiple documents in batches.

        Args:
            documents (list[Document]): List of documents to update.
            batch_size (Optional[int]): Size of batches for bulk operations.
            content_key (Optional[str]): Key for content field.
            embedding_key (Optional[str]): The field used to store embeddings in the storage.

        Returns:
            int: Number of documents successfully updated.

        """
        batch_size = batch_size or self.batch_size
        total_updated = 0
        content_key = content_key or self.content_key
        embedding_key = embedding_key or self.embedding_key

        def generate_actions(docs, content_key, embedding_key):
            for i, doc in enumerate(docs):
                docs[i] = {
                    "_op_type": "update",
                    "_index": "documents",
                    "_id": doc.id,
                    "doc": {
                        content_key: doc.content,
                        "metadata": doc.metadata,
                        embedding_key: doc.embedding,
                    },
                }
            return docs

        for i in range(0, len(documents), batch_size):
            sub_set_docs = documents[i : i + batch_size]
            batch = generate_actions(sub_set_docs, content_key, embedding_key)
            success, failed = bulk(self.client, batch, refresh=True, raise_on_error=True)
            total_updated += success
        return total_updated

    def create_alias(
        self,
        alias_name: str,
        index_names: list[str] | None = None,
    ) -> None:
        """
        Create an alias for one or more indices.

        Args:
            alias_name (str): Name of the alias.
            index_names (Optional[list[str]]): List of indices to include in the alias. Defaults to None.
        """
        index_names = index_names or [self.index_name]
        actions = []
        for index in index_names:
            actions.append({"add": {"index": index, "alias": alias_name}})
        self.client.indices.update_aliases({"actions": actions})

    def close(self) -> None:
        """Close the client connection."""
        if hasattr(self, "client"):
            self.client.close()

    def __del__(self):
        """Close the client if the store created it. A client passed in may be shared, so it stays open."""
        if getattr(self, "_owns_client", False):
            self.close()
