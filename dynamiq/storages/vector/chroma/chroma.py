from typing import TYPE_CHECKING, Any, Optional

from chromadb.errors import ChromaError, NotFoundError

from dynamiq.connections import Chroma
from dynamiq.nodes.dry_run import DryRunMixin
from dynamiq.storages.vector.base import BaseVectorStore
from dynamiq.storages.vector.exceptions import (
    VectorStoreDuplicateDocumentException,
    VectorStoreException,
    VectorStoreFilterException,
)
from dynamiq.storages.vector.policies import DuplicatePolicy
from dynamiq.storages.vector.utils import normalize_filters, raise_for_documents_without_embedding
from dynamiq.types import Document
from dynamiq.types.dry_run import DryRunConfig
from dynamiq.utils.logger import logger

if TYPE_CHECKING:
    from chromadb.api import ClientAPI
    from chromadb.api.types import QueryResult


CHROMA_OPERATOR_MAPPING = {
    "==": "$eq",
    "!=": "$ne",
    ">": "$gt",
    ">=": "$gte",
    "<": "$lt",
    "<=": "$lte",
    "in": "$in",
    "not in": "$nin",
    "contains_any": "$in",
}
NEGATED_CHROMA_OPERATOR_MAPPING = {
    "$eq": "$ne",
    "$ne": "$eq",
    "$gt": "$lte",
    "$gte": "$lt",
    "$lt": "$gte",
    "$lte": "$gt",
    "$in": "$nin",
    "$nin": "$in",
}
WRITE_BATCH_SIZE = 100
METADATA_FIELD_PREFIX = "metadata."
# The filter field _normalize_filters reads as the document ids rather than a metadata key.
DOCUMENT_IDS_FIELD = "metadata.id"


def _embedding_to_list(embedding: Any) -> list[float]:
    """Return an embedding, which chromadb returns as a NumPy array, as a list of Python floats."""
    return [float(value) for value in embedding]


class ChromaVectorStore(BaseVectorStore, DryRunMixin):
    """
    Vector store using Chroma.

    This class provides an interface to interact with a Chroma vector store for document storage and
    retrieval.

    Attributes:
        client (ClientAPI): The Chroma client API instance.
        index_name (str): The name of the index or collection in the vector store.
        _collection: The Chroma collection object.
    """

    def __init__(
        self,
        connection: Chroma | None = None,
        client: Optional["ClientAPI"] = None,
        index_name: str = "default",
        create_if_not_exist: bool = False,
        dry_run_config: DryRunConfig | None = None,
    ):
        """
        Initialize the ChromaVectorStore.

        Args:
            connection (Chroma | None): A Chroma connection object. Defaults to None.
            client (Optional[ClientAPI]): A Chroma client API instance. Defaults to None.
            index_name (str): The name of the index or collection. Defaults to "default".
            create_if_not_exist (bool): Whether to create the collection if it doesn't exist. Defaults to False.
            dry_run_config (DryRunConfig | None): Configuration for dry run mode. Defaults to None.
        """
        super().__init__(dry_run_config=dry_run_config)

        self.client = client
        if self.client is None:
            connection = connection or Chroma()
            self.client = connection.connect()
        self.index_name = index_name
        if create_if_not_exist:
            try:
                self._collection = self.client.get_collection(name=index_name)
            except NotFoundError:
                try:
                    self._collection = self.client.create_collection(name=index_name)
                    self._track_collection(index_name)
                except ChromaError:
                    # Another writer created the collection after the check.
                    self._collection = self.client.get_collection(name=index_name)
        else:
            self._collection = self.client.get_collection(name=index_name)

    def count_documents(self) -> int:
        """
        Get the number of documents in the collection.

        Returns:
            int: The number of documents in the collection.
        """
        return self._collection.count()

    def write_documents(self, documents: list[Document], policy: DuplicatePolicy = DuplicatePolicy.OVERWRITE) -> int:
        """
        Write (or overwrite) documents into the store, in batches of WRITE_BATCH_SIZE.

        A document whose id the collection already holds is handled by the policy:
        - `OVERWRITE` (default) and `NONE`: its content, embedding and metadata are replaced.
        - `SKIP`: it is kept and the new document is not written.
        - `FAIL`: nothing is written and an error is raised.
        When the documents repeat an id, the last of them is written, or the first with `SKIP` and `FAIL`.

        Args:
            documents (list[Document]): A list of Document objects to be written into the document
                store.
            policy (DuplicatePolicy): How to handle documents whose ids already exist. Defaults to OVERWRITE.

        Raises:
            ValueError: If an item in the documents list is not an instance of the Document class, or a document has
                no embedding.
            VectorStoreDuplicateDocumentException: If the policy is FAIL and a document already exists.

        Returns:
            int: The number of documents successfully written to the document store.
        """
        for doc in documents:
            if not isinstance(doc, Document):
                msg = (
                    "param 'documents' must contain a list of objects of type Document"
                )
                raise ValueError(msg)
        # Without an embedding, chromadb embeds the content with its own default model, which needs onnxruntime and
        # makes vectors that queries embedded by Dynamiq do not match.
        raise_for_documents_without_embedding(documents)

        keeps_existing = policy in (DuplicatePolicy.SKIP, DuplicatePolicy.FAIL)
        # chromadb rejects a call that names an id twice.
        unique: dict[str, Document] = {}
        for doc in documents:
            if keeps_existing:
                unique.setdefault(doc.id, doc)
            else:
                unique[doc.id] = doc
        documents = list(unique.values())

        if policy == DuplicatePolicy.FAIL and (existing := self._existing_ids([doc.id for doc in documents])):
            raise VectorStoreDuplicateDocumentException(
                f"Documents {existing} already exist in collection '{self.index_name}'."
            )

        written = 0
        for start in range(0, len(documents), WRITE_BATCH_SIZE):
            batch = documents[start : start + WRITE_BATCH_SIZE]
            if keeps_existing:
                # add keeps a record whose id exists, so a document another writer adds meanwhile is not replaced.
                existing = set(self._existing_ids([doc.id for doc in batch]))
                batch = [doc for doc in batch if doc.id not in existing]
                if not batch:
                    continue
                self._collection.add(**self._batch_data(batch, [doc.metadata or None for doc in batch]))
            else:
                self._collection.upsert(**self._batch_data(batch, self._replacing_metadatas(batch)))
            self._track_documents([doc.id for doc in batch])
            written += len(batch)

        return written

    def _existing_ids(self, ids: list[str]) -> list[str]:
        """Return the ids the collection already holds."""
        existing: list[str] = []
        for start in range(0, len(ids), WRITE_BATCH_SIZE):
            existing.extend(self._collection.get(ids=ids[start : start + WRITE_BATCH_SIZE], include=[])["ids"])
        return existing

    def _replacing_metadatas(self, documents: list[Document]) -> list[dict[str, Any] | None]:
        """Return metadata that replaces, rather than merges into, the metadata of documents that exist.

        upsert merges metadata into an existing record's, as update does, and removes only keys set to None.
        """
        existing = self._collection.get(ids=[doc.id for doc in documents], include=["metadatas"])
        old_metadata_by_id = {_id: (md or {}) for _id, md in zip(existing["ids"], existing["metadatas"])}
        metadatas: list[dict[str, Any] | None] = []
        for doc in documents:
            new_metadata = doc.metadata or {}
            stale_keys = {key: None for key in old_metadata_by_id.get(doc.id, {}) if key not in new_metadata}
            # Chroma rejects an empty metadata dict; None writes none.
            metadatas.append({**stale_keys, **new_metadata} or None)
        return metadatas

    @staticmethod
    def _batch_data(documents: list[Document], metadatas: list[dict[str, Any] | None]) -> dict[str, list]:
        """Return the arguments of an add or upsert call that writes the documents."""
        return {
            "ids": [doc.id for doc in documents],
            "documents": [doc.content for doc in documents],
            "embeddings": [doc.embedding for doc in documents],
            "metadatas": metadatas,
        }

    def replace_document_metadata(self, document_ids: str | list[str], metadata: dict[str, Any]) -> None:
        """
        Replace the metadata of one or more documents with new metadata (full replacement).

        Chroma's ``update`` MERGES metadata: keys omitted from the new dict are left in place and
        only keys explicitly set to ``None`` are removed. To honor the full-replacement contract,
        each document's current metadata is fetched and any key absent from ``metadata`` is nulled
        out (Chroma deletes null-valued keys), so stale keys do not survive. Document text and
        embedding are left untouched.

        Args:
            document_ids (str | list[str]): The id, or list of ids, of the documents to update.
            metadata (dict[str, Any]): The new metadata that fully replaces the existing one.

        Raises:
            VectorStoreException: If any of the given ids does not exist. Nothing is modified in
                that case (fail-fast), matching the other backends' contract.
        """
        ids = self._normalize_document_ids(document_ids)
        if not ids:
            return

        existing = self._collection.get(ids=ids, include=["metadatas"])
        found_ids = set(existing["ids"])
        missing = [_id for _id in ids if _id not in found_ids]
        if missing:
            raise VectorStoreException(f"Documents {missing} not found in collection '{self.index_name}'")

        old_metadata_by_id = {_id: (md or {}) for _id, md in zip(existing["ids"], existing["metadatas"])}
        update_ids: list[str] = []
        update_metadatas: list[dict[str, Any]] = []
        for _id in ids:
            # Null out keys the document currently has but the replacement omits so Chroma drops
            # them; the new keys overwrite the rest.
            stale_keys = {key: None for key in old_metadata_by_id[_id] if key not in metadata}
            new_metadata = {**stale_keys, **metadata}
            if new_metadata:  # Chroma rejects an empty update dict; nothing to do when it's empty.
                update_ids.append(_id)
                update_metadatas.append(new_metadata)

        if update_ids:
            self._collection.update(ids=update_ids, metadatas=update_metadatas)
        logger.debug(f"Replaced metadata for {len(ids)} document(s): {ids}.")

    def delete_documents(self, document_ids: list[str] | None = None, delete_all: bool = False) -> None:
        """
        Delete documents from the vector store based on their IDs.

        Args:
            document_ids (list[str]): A list containing the IDs of documents to be deleted from the store.
            delete_all (bool): A flag to delete all documents from the store. Defaults to False.
        """

        if delete_all and self._collection is not None:
            self.client.delete_collection(name=self.index_name)
            self._collection = self.client.get_or_create_collection(
                name=self.index_name
            )
        else:
            if not document_ids:
                logger.warning(
                    "No document IDs provided. No documents will be deleted."
                )
            else:
                self._collection.delete(ids=document_ids)

    def delete_documents_by_filters(self, filters: dict[str, Any] | None = None) -> None:
        """
        Delete documents from the vector store based on the provided filters.

        Args:
            filters (dict[str, Any] | None): The filters to apply to the document list. Defaults to
                None.
        """
        if filters is None:
            raise ValueError("No filters provided. No documents will be deleted.")
        else:
            ids, where, where_document = self._normalize_filters(filters)
            if ids == []:
                return
            if ids is None and not where and not where_document:
                raise VectorStoreFilterException(
                    f"Filters {filters!r} select every document, so nothing was deleted. "
                    "Use delete_documents(delete_all=True) to delete all documents."
                )
            self._collection.delete(ids=ids, where=where or None, where_document=where_document or None)

    def delete_collection(self, collection_name: str | None = None):
        """
        Delete a Chroma collection.

        Args:
            collection_name (str | None): Name of the collection to delete.
        """
        try:
            collection_to_delete = collection_name or self.index_name
            self.client.delete_collection(name=collection_to_delete)
            logger.info(f"Deleted collection '{collection_to_delete}'.")
        except Exception as e:
            logger.error(f"Failed to delete collection '{collection_to_delete}': {e}")
            raise

    def search_embeddings(
        self,
        query_embeddings: list[list[float]],
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[list[Document]]:
        """
        Perform vector search on the stored documents using query embeddings.

        Args:
            query_embeddings (list[list[float]]): A list of embeddings to use as queries.
            top_k (int): The maximum number of documents to retrieve.
            filters (dict[str, Any] | None): A dictionary of filters to apply to the search.
                Defaults to None.

        Returns:
            list[list[Document]]: A list of lists containing documents that match the given filters,
                for each query embedding provided.
        """
        if filters is None:
            results = self._collection.query(
                query_embeddings=query_embeddings,
                n_results=top_k,
                include=["embeddings", "documents", "metadatas", "distances"],
            )
        else:
            ids, where, where_document = self._normalize_filters(filters=filters)
            if ids == []:
                return [[] for _ in query_embeddings]
            results = self._collection.query(
                query_embeddings=query_embeddings,
                ids=ids,
                n_results=top_k,
                where=where or None,
                where_document=where_document or None,
                include=["embeddings", "documents", "metadatas", "distances"],
            )

        return self._query_result_to_documents(results)

    def filter_documents(self, filters: dict[str, Any] | None = None) -> list[Document]:
        """
        Retrieve documents that match the provided filters.

        Filters can be defined in two formats:
        1. Old format: Nested dictionaries with logical operators and comparison operators.
        2. New format: Nested dictionaries of Comparison and Logic types.

        For the new format:
        Comparison dictionaries must contain the following keys:
        - 'field': The name of one of the metadata fields of a document (e.g., 'metadata.years').
        - 'operator': One of '==', '!=', '>', '>=', '<', '<=', 'in', 'not in'.
        - 'value': A single value or (for 'in' and 'not in') a list of values.

        Logic dictionaries must contain the following keys:
        - 'operator': One of 'NOT', 'OR', 'AND'.
        - 'conditions': A list of Comparison or Logic dictionaries.

        Example of new format:
        {
            "operator": "AND",
            "conditions": [
              {
                "field": "metadata.years",
                "operator": "==",
                "value": "2019"
              },
              {
                "field": "metadata.companies",
                "operator": "in",
                "value": ["BMW", "Mercedes"]
              }
            ]
        }

        Args:
            filters (Dict[str, Any] | None): The filters to apply to the document list.
            filters (dict[str, Any] | None): The filters to apply to the document list. Defaults to
                None.

        Returns:
            list[Document]: A list of Document instances that match the given filters.
        """
        if filters:
            ids, where, where_document = self._normalize_filters(filters)
            if ids == []:
                return []
            kwargs: dict[str, Any] = {"where": where or None}

            if ids is not None:
                kwargs["ids"] = ids
            if where_document:
                kwargs["where_document"] = where_document

            result = self._collection.get(**kwargs)
        else:
            raise ValueError(
                "No filters provided. No documents will be retrieved with filters."
            )

        return self._get_result_to_documents(result)

    def list_documents(self) -> list[Document]:
        """
        List all documents in the collection.

        Returns:
            list[Document]: A list of Document instances representing all documents in the collection.
        """
        result = self._collection.get()
        return self._get_result_to_documents(result)

    @staticmethod
    def _normalize_filters(filters: dict[str, Any]) -> tuple[list[str] | None, dict[str, Any], dict[str, Any]]:
        """
        Translate filters to Chroma filters.

        Args:
            filters (Dict[str, Any]): The filters to normalize.

        Returns:
            Tuple[List[str] | None, Dict[str, Any], Dict[str, Any]]: A tuple containing:
                - The document IDs to select, None when the filters select no IDs, or an empty list when no
                  document can match
                - A dictionary of 'where' conditions
                - A dictionary of 'where_document' conditions

        Raises:
            TypeError: If the 'filters' parameter is not a dictionary.
            ValueError: If the filter structure is invalid or contains unsupported operators.
        """
        if not isinstance(filters, dict):
            raise TypeError("'filters' parameter must be a dictionary")

        if "operator" in filters or "conditions" in filters:
            filters = normalize_filters(filters)
            if filters is None:
                return None, {}, {}
            processed_filters = ChromaVectorStore._process_filter_node(filters)
        else:
            return ChromaVectorStore._process_old_filters(filters)

        ids = None
        where_document = {}

        if DOCUMENT_IDS_FIELD in processed_filters:
            ids = ChromaVectorStore._document_ids(processed_filters.pop(DOCUMENT_IDS_FIELD))

        if "content" in processed_filters:
            where_document["$contains"] = ChromaVectorStore._contained_text(processed_filters.pop("content"))

        if ChromaVectorStore._matches_nothing(processed_filters):
            return [], {}, {}

        # Filters combined with others arrive as clauses of a top-level $and. Chroma takes the document ids and the
        # text condition apart from the metadata conditions and ANDs them, so those clauses move there unchanged.
        if isinstance(processed_filters.get("$and"), list):
            metadata_clauses = []
            for clause in ChromaVectorStore._and_clauses(processed_filters["$and"]):
                if set(clause) == {"content"}:
                    if where_document:
                        raise ValueError("Chroma filters content with one condition only.")
                    where_document["$contains"] = ChromaVectorStore._contained_text(clause["content"])
                elif set(clause) == {DOCUMENT_IDS_FIELD}:
                    selected = ChromaVectorStore._document_ids(clause[DOCUMENT_IDS_FIELD])
                    ids = selected if ids is None else [document_id for document_id in ids if document_id in selected]
                elif ChromaVectorStore._matches_nothing(clause):
                    return [], {}, {}
                else:
                    metadata_clauses.append(clause)
            if metadata_clauses:
                processed_filters["$and"] = metadata_clauses
            else:
                del processed_filters["$and"]

        # Chroma has no metadata key for the document ids or text, so a condition on them left inside an OR or NOT
        # would compare a key no document holds.
        ChromaVectorStore._raise_for_nested_id_or_content(processed_filters)

        where = processed_filters

        if "$and" in where and "$or" not in where:
            and_conditions = where["$and"]
            if len(and_conditions) == 1:
                where = and_conditions[0]
        if "$or" in where and "$and" not in where:
            or_conditions = where["$or"]
            if len(or_conditions) == 1:
                where = or_conditions[0]

        try:
            if where:
                from chromadb.api.types import validate_where

                validate_where(where)
            if where_document:
                from chromadb.api.types import validate_where_document

                validate_where_document(where_document)
        except ValueError as e:
            raise ValueError(e) from e

        return ids, where, where_document

    @staticmethod
    def _document_ids(condition: dict[str, Any]) -> list[str]:
        """
        Return the document IDs that an ID comparison selects.

        Raises:
            ValueError: If the comparison is not `==` or `in`, the only ones Chroma can apply to IDs.
        """
        if "$eq" in condition:
            value = condition["$eq"]
            return list(value) if isinstance(value, list) else [value]
        if "$in" in condition:
            return list(condition["$in"])
        raise ValueError(f"Chroma filters document IDs only with '==' or 'in', not {condition}.")

    @staticmethod
    def _contained_text(condition: dict[str, Any]) -> str:
        """
        Return the text that a content comparison requires the document to contain.

        Raises:
            ValueError: If the comparison is not `==`, the only one Chroma can apply to content.
        """
        if "$eq" not in condition:
            raise ValueError(f"Chroma filters content only with '==', which matches contained text, not {condition}.")
        return condition["$eq"]

    @staticmethod
    def _and_clauses(clauses: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Return the clauses of an $and, with those of each $and nested in it in their place."""
        flat = []
        for clause in clauses:
            if set(clause) == {"$and"} and isinstance(clause["$and"], list):
                flat.extend(ChromaVectorStore._and_clauses(clause["$and"]))
            else:
                flat.append(clause)
        return flat

    @staticmethod
    def _matches_nothing(clause: dict[str, Any]) -> bool:
        """Whether a clause is a metadata `in` an empty list, which Chroma rejects and no document matches."""
        if len(clause) != 1:
            return False
        condition = next(iter(clause.values()))
        return (
            isinstance(condition, dict)
            and set(condition) == {"$in"}
            and isinstance(condition["$in"], (list, tuple))
            and not condition["$in"]
        )

    @staticmethod
    def _raise_for_nested_id_or_content(clause: dict[str, Any]) -> None:
        """
        Raise if a document ID or content condition is left among the metadata conditions.

        Raises:
            ValueError: If such a condition sits inside an OR or NOT group, where Chroma cannot apply it.
        """
        for key, value in clause.items():
            if key in (DOCUMENT_IDS_FIELD, "content"):
                raise ValueError(
                    "Chroma filters document IDs and content only in conditions that every document must match, "
                    f"not inside OR or NOT groups: {clause}."
                )
            if key.startswith("$") and isinstance(value, list):
                for nested in value:
                    ChromaVectorStore._raise_for_nested_id_or_content(nested)

    @staticmethod
    def _process_old_filters(filters: dict[str, Any]) -> tuple[list[str] | None, dict[str, Any], dict[str, Any]]:
        """
        Translate filters given as `{"field": value}` pairs or in Chroma's own syntax.

        A list value matches any of its items, `id` selects document IDs and `content` text the document contains.
        Several pairs must all match.
        """
        ids = None
        matches_nothing = False
        clauses = []
        where_document = {}
        # As in structured filters, "metadata.topic" names the metadata key "topic".
        for field, value in ((key.removeprefix("metadata."), value) for key, value in filters.items()):
            if field == "content":
                where_document["$contains"] = value
            elif field == "id":
                ids = list(value) if isinstance(value, (list, tuple)) else [value]
            elif isinstance(value, (list, tuple)):
                if value:
                    clauses.append(ChromaVectorStore._membership_clause(field, list(value)))
                else:
                    matches_nothing = True
            else:
                clauses.append({field: value})

        if matches_nothing:
            ids = []
        where = clauses[0] if len(clauses) == 1 else ({"$and": clauses} if clauses else {})
        return ids, where, where_document

    @staticmethod
    def _process_filter_node(node: dict[str, Any], negated: bool = False) -> dict[str, Any]:
        """
        Process a single node in the filter structure.

        Args:
            node (Dict[str, Any]): A dictionary representing a filter node.
            negated (bool): Whether the node is being negated by an enclosing NOT operator.

        Returns:
            Dict[str, Any]: The processed filter node.

        Raises:
            ValueError: If the node structure is invalid.
        """
        if "operator" in node and "conditions" in node:
            return ChromaVectorStore._process_logic_node(node, negated=negated)
        elif "field" in node and "operator" in node and "value" in node:
            return ChromaVectorStore._process_comparison_node(node, negated=negated)
        else:
            raise ValueError("Invalid filter node structure")

    @staticmethod
    def _process_logic_node(node: dict[str, Any], negated: bool = False) -> dict[str, Any]:
        """
        Process a logic node in the filter structure.

        Args:
            node (Dict[str, Any]): A dictionary representing a logic node.
            negated (bool): Whether the node is being negated by an enclosing NOT operator.

        Returns:
            Dict[str, Any]: The processed logic node.
        """
        operator = node["operator"].lower()
        if operator == "not":
            # NOT negates the AND of its conditions: NOT(A AND B) == (NOT A) OR (NOT B),
            # and double negation restores the AND.
            negated = not negated
            operator = "and"
        if operator not in ("and", "or"):
            raise ValueError(f"Unsupported logical operator: {node['operator']}")

        # De Morgan's law pushes negation down to the leaves because Chroma has no $not operator.
        effective_operator = ("or" if operator == "and" else "and") if negated else operator
        conditions = [
            ChromaVectorStore._process_filter_node(condition, negated=negated) for condition in node["conditions"]
        ]
        # Chroma rejects an $and or $or with fewer than two clauses, and one clause means the same on its own.
        if len(conditions) == 1:
            return conditions[0]
        return {f"${effective_operator}": conditions}

    @staticmethod
    def _process_comparison_node(node: dict[str, Any], negated: bool = False) -> dict[str, Any]:
        """
        Process a comparison node in the filter structure.

        Args:
            node (Dict[str, Any]): A dictionary representing a comparison node.
            negated (bool): Whether the comparison is being negated by an enclosing NOT operator.

        Returns:
            Dict[str, Any]: The processed comparison node.

        Raises:
            ValueError: If the operator is unsupported.
        """
        field = node["field"]
        operator = node["operator"]
        value = node["value"]

        # "id" names the document ids, as in {"id": [...]} pairs and in the other stores' filters.
        if field == "id":
            field = DOCUMENT_IDS_FIELD
        # Chroma stores metadata keys without the "metadata." prefix that filters of other stores accept.
        elif field.startswith(METADATA_FIELD_PREFIX) and field != DOCUMENT_IDS_FIELD:
            field = field.removeprefix(METADATA_FIELD_PREFIX)

        chroma_operator = CHROMA_OPERATOR_MAPPING.get(operator)

        if chroma_operator is None:
            raise ValueError(f"Unsupported operator: {operator}")
        if negated:
            if field in (DOCUMENT_IDS_FIELD, "content"):
                raise ValueError(
                    "Chroma filters document IDs and content only in conditions that every document must match, "
                    f"not inside OR or NOT groups: {node}."
                )
            chroma_operator = NEGATED_CHROMA_OPERATOR_MAPPING[chroma_operator]
        if chroma_operator in ("$in", "$nin") and field not in (DOCUMENT_IDS_FIELD, "content"):
            return ChromaVectorStore._membership_clause(field, value, negated=chroma_operator == "$nin")

        return {field: {chroma_operator: value}}

    @staticmethod
    def _membership_clause(field: str, values: list[Any], negated: bool = False) -> dict[str, Any]:
        """
        Build a clause matching a field that holds one of the values, as a single value or as an item of a list.

        `$in` and `$nin` compare a single value, and `$contains` and `$not_contains` look for an item of a list, so
        both are used.
        """
        if not isinstance(values, list) or not values:
            return {field: {"$nin" if negated else "$in": values}}
        if negated:
            return {"$and": [{field: {"$nin": values}}, *({field: {"$not_contains": value}} for value in values)]}
        return {"$or": [{field: {"$in": values}}, *({field: {"$contains": value}} for value in values)]}

    def get_documents_by_id(self, ids: list[str], include_embeddings: bool = False) -> list[Document]:
        """
        Fetch documents by their exact ids (not a similarity search).

        Args:
            ids (list[str]): The document ids to fetch.
            include_embeddings (bool): Whether to include document embeddings in the result.

        Returns:
            list[Document]: The documents whose ids were found. Missing ids are skipped.
        """
        if not ids:
            return []

        include = ["documents", "metadatas"]
        if include_embeddings:
            include.append("embeddings")

        result = self._collection.get(ids=list(ids), include=include)
        return self._get_result_to_documents(result)

    @staticmethod
    def _query_result_to_documents(result: "QueryResult") -> list[list[Document]]:
        """
        Convert Chroma query results into Dynamiq Documents.

        Args:
            result (QueryResult): The result from a Chroma query operation.

        Returns:
            list[list[Document]]: A list of lists containing Document objects created from the
                Chroma query result.
        """
        return_value: list[list[Document]] = []
        documents = result.get("documents")
        if documents is None:
            return return_value

        for i, answers in enumerate(documents):
            converted_answers = []
            for j in range(len(answers)):
                document_dict: dict[str, Any] = {
                    "id": result["ids"][i][j],
                    "content": documents[i][j],
                }

                if metadatas := result.get("metadatas"):
                    document_dict["metadata"] = dict(metadatas[i][j] or {})

                if embeddings := result.get("embeddings"):
                    document_dict["embedding"] = _embedding_to_list(embeddings[i][j])

                if distances := result.get("distances"):
                    document_dict["score"] = distances[i][j]

                converted_answers.append(Document(**document_dict))
            return_value.append(converted_answers)

        return return_value

    @staticmethod
    def _get_result_to_documents(result: "QueryResult") -> list[Document]:
        """
        Convert Chroma get result into Dynamiq Documents.

        Args:
            result (GetResult): The result from a Chroma get operation.

        Returns:
            list[Document]: A list containing Document objects created from the
                Chroma get result.
        """
        return_value: list[Document] = []
        documents = result.get("documents")
        if documents is None:
            return return_value

        for i, content in enumerate(documents):
            document_dict: dict[str, Any] = {
                "id": result["ids"][i],
                "content": content,
            }

            if metadatas := result.get("metadatas"):
                document_dict["metadata"] = dict(metadatas[i] or {})

            # The embeddings come back as a numpy array, whose truth value is ambiguous, so it is compared with None.
            if (embeddings := result.get("embeddings")) is not None:
                document_dict["embedding"] = _embedding_to_list(embeddings[i])

            if distances := result.get("distances"):
                document_dict["score"] = distances[i]

            return_value.append(Document(**document_dict))
        return return_value
