import datetime
import re
import uuid
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Optional

from weaviate.classes.config import Configure, DataType, Property, Tokenization, Vectorizers
from weaviate.classes.query import HybridFusion
from weaviate.classes.tenants import Tenant, TenantActivityStatus
from weaviate.exceptions import ObjectAlreadyExistsException, UnexpectedStatusCodeError, WeaviateQueryError
from weaviate.util import generate_uuid5

from dynamiq.connections import Weaviate
from dynamiq.nodes.dry_run import DryRunMixin
from dynamiq.storages.vector.base import BaseVectorStore, BaseVectorStoreParams, BaseWriterVectorStoreParams
from dynamiq.storages.vector.exceptions import VectorStoreDuplicateDocumentException, VectorStoreException
from dynamiq.storages.vector.policies import DuplicatePolicy
from dynamiq.storages.vector.utils import (
    DEFAULT_SEARCHABLE_TEXT_METADATA_FIELDS,
    normalize_deletion_filters,
    raise_for_documents_without_embedding,
)
from dynamiq.types import Document
from dynamiq.types.dry_run import DryRunConfig
from dynamiq.utils.logger import logger

from .filters import Filter, convert_filters, filter_fields, matches_whole_text_values

if TYPE_CHECKING:
    from weaviate import WeaviateClient
    from weaviate.collections.classes.data import DataObject


DEFAULT_QUERY_LIMIT = 9999


class WeaviateWriterVectorStoreParams(BaseWriterVectorStoreParams):
    """Parameters for creating and managing Weaviate collections with multi-tenancy."""
    tenant_name: str | None = None


class WeaviateRetrieverVectorStoreParams(BaseVectorStoreParams):
    """Parameters for using existing Weaviate collections with tenant context."""
    alpha: float = 0.5
    max_vector_distance: float | None = None
    tenant_name: str | None = None


def _comparable_file_id(file_id: Any) -> str | None:
    """
    Return a file id in the form Weaviate's stored values compare in.

    A collection types file_id from its first write: as uuid when that id is one, which Weaviate returns as a UUID
    object and matches in any letter case, as a number, which it returns as a float, or as text.
    """
    if file_id is None:
        return None
    if isinstance(file_id, float) and file_id.is_integer():
        file_id = int(file_id)
    try:
        return str(uuid.UUID(str(file_id)))
    except ValueError:
        return str(file_id)


class WeaviateVectorStore(BaseVectorStore, DryRunMixin):
    """
    A Document Store for Weaviate.

    This class can be used with Weaviate Cloud Services or self-hosted instances.
    """

    PATTERN_COLLECTION_NAME = re.compile(r"^[A-Z][_0-9A-Za-z]*$")
    PATTERN_PROPERTY_NAME = re.compile(r"^[_A-Za-z][_0-9A-Za-z]*$")
    _PROPERTY_DATA_TYPES: dict[str, str] = {
        "content": DataType.TEXT,
        "message_content": DataType.TEXT,
        "message_role": DataType.TEXT,
        "message_timestamp": DataType.NUMBER,
        "message_id": DataType.TEXT,
        "user_id": DataType.TEXT,
        "session_id": DataType.TEXT,
    }
    # Weaviate tokenizes text into words by default, so an equality filter for the id "report-2024" would also match
    # "report-2024-v2" and "2024 report". file_id is left to the data, which may hold numbers; deletes by file id
    # compare each candidate's file_id whole.
    _PROPERTY_TOKENIZATIONS: dict[str, Tokenization] = {
        "_original_id": Tokenization.FIELD,
    }
    _DEFAULT_QUERY_METADATA_PROPERTIES: tuple[str, ...] = DEFAULT_SEARCHABLE_TEXT_METADATA_FIELDS

    def _get_property_type(self, property_name: str) -> str:
        """Gets the Weaviate data type for a known property, defaults to TEXT."""
        if property_name == self.content_key:
            return DataType.TEXT
        return self._PROPERTY_DATA_TYPES.get(property_name, DataType.TEXT)

    def _get_query_properties(self, properties: list[Any], content_key: str | None = None) -> list[str]:
        """Return text properties that should participate in keyword/hybrid search."""
        available_properties = {
            prop.name
            for prop in properties
            if prop.data_type in {DataType.TEXT, DataType.TEXT_ARRAY} and prop.index_searchable
        }
        preferred_properties = (content_key or self.content_key, *self._DEFAULT_QUERY_METADATA_PROPERTIES)
        return [prop for prop in preferred_properties if prop in available_properties]

    @staticmethod
    def is_valid_collection_name(name: str) -> bool:
        return bool(WeaviateVectorStore.PATTERN_COLLECTION_NAME.fullmatch(name))

    @staticmethod
    def is_valid_property_name(name: str) -> bool:
        """
        Check if a property name is valid according to Weaviate naming rules.

        Args:
            name (str): The property name to check

        Returns:
            bool: True if the name is valid, False otherwise
        """
        return bool(WeaviateVectorStore.PATTERN_PROPERTY_NAME.fullmatch(name))

    @classmethod
    def _fix_and_validate_index_name(cls, index_name: str) -> str:
        """
        Fix the index name if it starts with a lowercase letter and then validate it.
        Logs a warning if the index name is corrected.
        """
        if index_name and index_name[0].islower():
            fixed_name = index_name[0].upper() + index_name[1:]
            logger.warning(
                f"Index name '{index_name}' starts with a lowercase letter. "
                f"Automatically updating it to '{fixed_name}'."
            )
            index_name = fixed_name
        if not cls.is_valid_collection_name(index_name):
            msg = (
                f"Collection name '{index_name}' is invalid. It must match the pattern "
                f"{cls.PATTERN_COLLECTION_NAME.pattern}"
            )
            raise ValueError(msg)
        return index_name

    def __init__(
        self,
        connection: Weaviate | None = None,
        client: Optional["WeaviateClient"] = None,
        index_name: str = "default",
        create_if_not_exist: bool = False,
        content_key: str = "content",
        tenant_name: str | None = None,
        alpha: float = 0.5,
        dry_run_config: DryRunConfig | None = None,
    ):
        """
        Initialize a new instance of WeaviateDocumentStore and connect to the
        Weaviate instance.

        Args:
            connection (Weaviate | None): A Weaviate connection object. If None, a
                new one is created.
            client (Optional[WeaviateClient]): A Weaviate client. If None, one is
                created from the connection.
            index_name (str): The name of the index to use. Defaults to "default".
            content_key (Optional[str]): The field used to store content in the
                storage.
            tenant_name (str | None): The name of the tenant to use for all operations.
                If provided, multi-tenancy will be enabled for the collection.
            alpha (float): The alpha value used for hybrid retrieval operations. Controls
                the balance between keyword and vector search. Defaults to 0.5.
            dry_run_config (Optional[DryRunConfig]): Configuration for dry run mode.
        """
        super().__init__(dry_run_config=dry_run_config)

        index_name = self._fix_and_validate_index_name(index_name)
        collection_name = index_name

        # A client handed in may already have been closed by whoever owns it — pooled clients are shared,
        # and closing one is not visible to the next holder. PGVectorStore makes the same check against
        # psycopg's `closed`; Weaviate reports it through is_connected().
        self.client = client
        if self.client is None or (hasattr(self.client, "is_connected") and not self.client.is_connected()):
            if connection is None:
                connection = Weaviate()
            self.client = connection.connect()

        self._multi_tenancy_enabled = tenant_name is not None
        self.content_key = content_key
        self.alpha = alpha

        if not self.client.collections.exists(collection_name):
            if create_if_not_exist:
                if self._create_collection(collection_name, tenant_name):
                    self._track_collection(collection_name)
            else:
                raise ValueError(
                    f"Collection '{collection_name}' does not exist. Set 'create_if_not_exist' to True to create it."
                )

        base_collection = self.client.collections.get(collection_name)

        self._update_multi_tenancy_status(base_collection)

        self._setup_collection(base_collection, collection_name, tenant_name)

    def _create_collection(
        self, collection_name: str, tenant_name: str | None, properties_to_define: list[str] | None = None
    ) -> bool:
        """
        Create a new Weaviate collection with appropriate configuration and properties.

        Args:
            collection_name: Name of the collection to create
            tenant_name: Optional tenant name to enable multi-tenancy
            properties_to_define: List of property names to explicitly define in the schema.

        Returns:
            bool: True if this call created the collection, False if it already existed.
        """
        collection_config_params = {
            "name": collection_name,
            "inverted_index_config": Configure.inverted_index(index_null_state=True),
            "vector_config": Configure.Vectors.self_provided(vector_index_config=Configure.VectorIndex.hnsw()),
        }

        if tenant_name is not None:
            collection_config_params["multi_tenancy_config"] = Configure.multi_tenancy(enabled=True)

        properties = []
        all_props_to_define = set(properties_to_define or [])
        all_props_to_define.add(self.content_key)
        all_props_to_define.update(self._PROPERTY_TOKENIZATIONS)

        for prop_name in all_props_to_define:
            if self.is_valid_property_name(prop_name):
                prop_type = self._get_property_type(prop_name)
                properties.append(
                    Property(
                        name=prop_name, data_type=prop_type, tokenization=self._PROPERTY_TOKENIZATIONS.get(prop_name)
                    )
                )
                logger.debug(f"Prepared property definition: {prop_name} (Type: {prop_type})")
            else:
                logger.warning(f"Skipping definition for invalid property name: '{prop_name}'")

        if properties:
            collection_config_params["properties"] = properties
        try:
            self.client.collections.create(**collection_config_params)
            logger.info(f"Created collection '{collection_name}' with defined properties.")
            return True
        except ObjectAlreadyExistsException:
            logger.warning(f"Collection '{collection_name}' already exists. Skipping creation.")
            return False
        except UnexpectedStatusCodeError as e:
            # Another writer created the collection after the existence check; Weaviate answers 422. It also answers
            # 422 for a name that differs from an existing collection's only in case, which leaves this one missing.
            if e.status_code != 422 or not self.client.collections.exists(collection_name):
                logger.error(f"Failed to create collection '{collection_name}': {e}")
                raise
            logger.warning(f"Collection '{collection_name}' already exists. Skipping creation.")
            return False
        except Exception as e:
            logger.error(f"Failed to create collection '{collection_name}': {e}")
            raise

    def delete_collection(self, collection_name: str | None = None):
        """
        Delete a Weaviate collection.

        Args:
            collection_name (str | None): Name of the collection to delete. Defaults to this store's collection.

        Raises:
            ValueError: If no name is given and the store is scoped to a tenant, since its collection holds the
                documents of other tenants too.
        """
        if collection_name is None:
            if self._tenant_name:
                raise ValueError(
                    f"Collection '{self._collection.name}' holds the documents of other tenants too, so it was not "
                    f"deleted. Remove this store's tenant with remove_tenants(['{self._tenant_name}']) instead."
                )
            collection_name = self._collection.name
        try:
            self.client.collections.delete(collection_name)
            logger.info(f"Deleted collection '{collection_name}'.")
        except Exception as e:
            logger.error(f"Failed to delete collection '{collection_name}': {e}")
            raise

    def ensure_properties_exist(self, properties_to_ensure: list[str]):
        """
        Checks if properties exist in the schema and adds them if they don't.

        Args:
            properties_to_ensure: A list of property names to check/add.
        """
        if not properties_to_ensure:
            return

        try:
            collection_config = self._collection.config.get()
            existing_properties = {prop.name for prop in collection_config.properties}

            for prop_name in properties_to_ensure:
                if prop_name not in existing_properties and self.is_valid_property_name(prop_name):
                    prop_type = self._get_property_type(prop_name)
                    try:
                        self._collection.config.add_property(Property(name=prop_name, data_type=prop_type))
                        logger.info(
                            f"Added missing property '{prop_name}' "
                            f"(Type: {prop_type}) to collection "
                            f"'{self._collection.name}' schema."
                        )
                    except Exception as add_err:
                        logger.error(f"Failed to add property '{prop_name}' to schema: {add_err}")
                elif prop_name in existing_properties:
                    logger.debug(f"Property '{prop_name}' already exists in schema.")
                elif not self.is_valid_property_name(prop_name):
                    logger.warning(f"Cannot ensure invalid property name: '{prop_name}'")

        except Exception as e:
            logger.error(f"Failed to check or update schema properties for collection '{self._collection.name}': {e}")

    def _update_multi_tenancy_status(self, collection):
        """
        Update the multi-tenancy status based on the actual collection configuration.

        Args:
            collection: The Weaviate collection
        """
        try:
            collection_config = collection.config.get()
            actual_multi_tenancy_enabled = False

            if hasattr(collection_config, "multi_tenancy_config") and collection_config.multi_tenancy_config:
                actual_multi_tenancy_enabled = collection_config.multi_tenancy_config.enabled

            self._multi_tenancy_enabled = actual_multi_tenancy_enabled

        except Exception as e:
            logger.warning(f"Failed to retrieve multi-tenancy configuration: {str(e)}")
            # Keep the inferred multi-tenancy setting as fallback

    def _setup_collection(self, base_collection, collection_name, tenant_name):
        """
        Set up the collection with or without tenant context.

        Args:
            base_collection: The base Weaviate collection
            collection_name: Name of the collection
            tenant_name: Optional tenant name to use
        """
        if not tenant_name:
            self._collection = base_collection
            self._tenant_name = None
            return

        if not self._multi_tenancy_enabled:
            raise ValueError(
                f"Collection '{collection_name}' has multi-tenancy disabled, "
                f"but tenant_name '{tenant_name}' was provided. "
                f"To use a tenant, create the collection with a tenant_name parameter."
            )

        self._ensure_tenant_exists(base_collection, tenant_name)
        self._collection = base_collection.with_tenant(tenant_name)
        self._tenant_name = tenant_name

    def _ensure_tenant_exists(self, collection, tenant_name):
        """
        Check if the tenant exists and create it if it doesn't.

        Args:
            collection: The Weaviate collection
            tenant_name: Name of the tenant to check/create
        """
        try:
            tenant = None
            try:
                tenant = collection.tenants.get_by_name(tenant_name)
            except AttributeError:
                # Fallback for older clients - search in the list
                tenants = collection.tenants.get()

                # Handle different response formats
                if isinstance(tenants, dict) and tenant_name in tenants:
                    tenant = tenants[tenant_name]
                elif isinstance(tenants, list):
                    for t in tenants:
                        if (
                            (isinstance(t, dict) and t.get("name") == tenant_name)
                            or (hasattr(t, "name") and t.name == tenant_name)
                            or (str(t) == tenant_name)
                        ):
                            tenant = t
                            break

            if not tenant:
                logger.info(f"Creating new tenant '{tenant_name}' in collection")
                collection.tenants.create(tenants=[Tenant(name=tenant_name)])
                logger.info(f"Successfully created tenant '{tenant_name}'")
            else:
                logger.info(f"Tenant '{tenant_name}' already exists, no need to create")

        except Exception as e:
            logger.warning(
                f"Error while checking/creating tenant '{tenant_name}': {str(e)}\n"
                f"Error type: {type(e).__name__}\n"
                f"Will continue with the assumption that the tenant exists."
            )

    def close(self):
        """Close the connection to Weaviate."""
        if self.client:
            self.client.close()

    def count_documents(self) -> int:
        """
        Count the number of documents in the DocumentStore.

        Returns:
            int: The number of documents in the store.
        """
        total = self._collection.aggregate.over_all(total_count=True).total_count
        return total if total else 0

    def _to_data_object(self, document: Document, content_key: str | None = None) -> dict[str, Any]:
        """
        Convert a Document to a Weaviate data object ready to be saved.

        Args:
            document (Document): The document to convert.
            content_key (Optional[str]): The field used to store content in the storage.

        Returns:
            dict[str, Any]: A dictionary representing the Weaviate data object.

        Raises:
            ValueError: If any property name is invalid according to Weaviate naming rules
        """
        data = document.to_dict()
        data[content_key or self.content_key] = data.pop("content", "")
        data["_original_id"] = data.pop("id")
        metadata = data.get("metadata", {})

        for key, val in metadata.items():
            if not self.is_valid_property_name(key):
                raise ValueError(
                    f"Invalid property name: '{key}'. Property names must match the pattern: [_A-Za-z][_0-9A-Za-z]*"
                )
            data[key] = val

        invalid_props = []
        for key in data:
            if key not in ["_original_id", "embedding", "metadata"] and not self.is_valid_property_name(key):
                invalid_props.append(key)

        if invalid_props:
            raise ValueError(
                f"Invalid property names: {invalid_props}. "
                "Property names must match the pattern: [_A-Za-z][_0-9A-Za-z]*"
            )

        del data["embedding"]
        del data["metadata"]

        return data

    def _to_document(
        self,
        data: "DataObject[dict[str, Any], None]",
        content_key: str | None = None,
    ) -> Document:
        """
        Convert a data object read from Weaviate into a Document.

        Args:
            data (DataObject[dict[str, Any], None]): The data object from Weaviate.
            content_key (Optional[str]): The field used to store content in the storage.

        Returns:
            Document: The converted Document object.
        """
        document_data = dict(data.properties)
        document_id = document_data.pop("_original_id")

        content = document_data.pop(content_key or self.content_key) or ""

        if isinstance(data.vector, list):
            document_data["embedding"] = data.vector
        elif isinstance(data.vector, dict):
            document_data["embedding"] = data.vector.get("default")
        else:
            document_data["embedding"] = None

        for key, value in document_data.items():
            if isinstance(value, datetime.datetime):
                document_data[key] = value.strftime("%Y-%m-%dT%H:%M:%SZ")

        if weaviate_meta := getattr(data, "metadata", None):
            if weaviate_meta.score is not None:
                document_data["score"] = weaviate_meta.score
            elif weaviate_meta.certainty is not None:
                document_data["score"] = weaviate_meta.certainty

        score = document_data.pop("score", None)
        embedding = document_data.pop("embedding", None)

        data = {
            "id": str(document_id),
            "content": content,
            "metadata": document_data,
            "score": score,
            "embedding": embedding,
        }

        logger.debug(f"Document loaded from Weaviate: {data}")

        return Document(**data)

    def add_tenants(self, tenant_names: list[str]) -> None:
        """
        Add new tenants to the collection.

        Args:
            tenant_names (list[str]): List of tenant names to add.
        """
        if not self._multi_tenancy_enabled:
            raise ValueError("Multi-tenancy is not enabled for this collection")

        tenants = [Tenant(name=name) for name in tenant_names]
        self._collection.tenants.create(tenants=tenants)

    def remove_tenants(self, tenant_names: list[str]) -> None:
        """
        Remove tenants from the collection.

        Args:
            tenant_names (list[str]): List of tenant names to remove.
        """
        if not self._multi_tenancy_enabled:
            raise ValueError("Multi-tenancy is not enabled for this collection")

        self._collection.tenants.remove(tenant_names)

    def list_tenants(self) -> list[dict[str, Any]]:
        """
        List all tenants in the collection.

        Returns:
            list[dict[str, Any]]: List of tenant information.
        """
        if not self._multi_tenancy_enabled:
            raise ValueError("Multi-tenancy is not enabled for this collection")

        return self._collection.tenants.get()

    def get_tenant(self, tenant_name: str) -> dict[str, Any] | None:
        """
        Get information about a specific tenant.

        Args:
            tenant_name (str): Name of the tenant to get.

        Returns:
            dict[str, Any] | None: Tenant information or None if tenant doesn't exist.
        """
        if not self._multi_tenancy_enabled:
            raise ValueError("Multi-tenancy is not enabled for this collection")

        try:
            try:
                return self._collection.tenants.get_by_name(tenant_name)
            except AttributeError:
                # Fallback for older client versions
                tenants = self.list_tenants()

                for tenant in tenants:
                    if isinstance(tenant, dict) and tenant.get("name") == tenant_name:
                        return tenant
                    elif hasattr(tenant, "name") and tenant.name == tenant_name:
                        return tenant

                return None
        except Exception as e:
            logger.warning(f"Error getting tenant '{tenant_name}': {str(e)}")
            return None

    def update_tenant_status(self, tenant_name: str, status: TenantActivityStatus) -> None:
        """
        Update the activity status of a tenant.

        Args:
            tenant_name (str): Name of the tenant to update.
            status (TenantActivityStatus): New activity status (ACTIVE, INACTIVE, or OFFLOADED).

        Raises:
            ValueError: If multi-tenancy is not enabled or the tenant doesn't exist.
        """
        if not self._multi_tenancy_enabled:
            raise ValueError("Multi-tenancy is not enabled for this collection")

        tenant = self.get_tenant(tenant_name)
        if not tenant:
            raise ValueError(f"Tenant '{tenant_name}' does not exist")

        try:
            self._collection.tenants.update(tenants=[Tenant(name=tenant_name, activity_status=status)])
            logger.info(f"Updated tenant '{tenant_name}' status to {status}")
        except Exception as e:
            logger.error(f"Failed to update tenant '{tenant_name}' status: {str(e)}")
            raise

    def _query(self) -> list[dict[str, Any]]:
        """
        Query all documents from Weaviate.

        Returns:
            list[dict[str, Any]]: A list of all documents in the store.

        Raises:
            VectorStoreException: If the query fails.
        """
        properties = [p.name for p in self._collection.config.get().properties]
        try:
            result = self._collection.iterator(
                include_vector=True, return_properties=properties
            )
        except WeaviateQueryError as e:
            msg = f"Failed to query documents in Weaviate. Error: {e.message}"
            raise VectorStoreException(msg) from e
        return result

    def _query_with_filters(self, filters: dict[str, Any], content_key: str | None = None) -> list[dict[str, Any]]:
        """
        Query documents from Weaviate with filters.

        Args:
            filters (dict[str, Any]): The filters to apply to the query.
            content_key (str | None): The content property, whose filters match words.

        Returns:
            list[dict[str, Any]]: A list of documents matching the filters.

        Raises:
            VectorStoreException: If the query fails.
        """
        collection_properties = self._collection.config.get().properties
        properties = [p.name for p in collection_properties]

        free_text_fields = self._free_text_fields(content_key)
        case_sensitive_fields = self._case_sensitive_fields(collection_properties)
        offset = 0
        partial_result = None
        result = []
        while partial_result is None or len(partial_result.objects) == DEFAULT_QUERY_LIMIT:
            try:
                partial_result = self._collection.query.fetch_objects(
                    filters=convert_filters(filters),
                    include_vector=True,
                    limit=DEFAULT_QUERY_LIMIT,
                    offset=offset,
                    return_properties=properties,
                )
            except WeaviateQueryError as e:
                msg = f"Failed to query documents in Weaviate. Error: {e.message}"
                raise VectorStoreException(msg) from e
            result.extend(
                obj
                for obj in partial_result.objects
                if matches_whole_text_values(filters, obj.properties, free_text_fields, case_sensitive_fields)
            )
            offset += DEFAULT_QUERY_LIMIT
        return result

    def filter_documents(self, filters: dict[str, Any] | None = None, content_key: str | None = None) -> list[Document]:
        """
        Filter documents based on the provided filters.

        Args:
            filters (dict[str, Any] | None): The filters to apply to the document list.
            content_key (Optional[str]): The field used to store content in the storage.

        Returns:
            list[Document]: A list of Documents that match the given filters.
        """
        if filters:
            result = self._query_with_filters(filters, content_key=content_key)
        else:
            result = self._query()
        return [self._to_document(doc, content_key=content_key) for doc in result]

    def list_documents(self, include_embeddings: bool = False, content_key: str | None = None) -> list[Document]:
        """
        List all documents in the DocumentStore.

        Args:
            include_embeddings (bool): Whether to include document embeddings in the result.
            content_key (Optional[str]): The field used to store content in the storage.

        Returns:
            list[Document]: A list of all documents in the store.
        """
        documents = []
        for item in self._collection.iterator(include_vector=include_embeddings):
            document = self._to_document(item, content_key=content_key or self.content_key)
            documents.append(document)
        return documents

    def get_documents_by_id(
        self,
        ids: list[str],
        content_key: str | None = None,
        include_embeddings: bool = False,
    ) -> list[Document]:
        """
        Fetch documents by their exact ids (not a similarity search).

        Documents are stored under a deterministic Weaviate UUID derived from the Dynamiq
        document id (see ``generate_uuid5`` usage in the write/delete paths), so the ids are
        resolved the same way here.

        Args:
            ids (list[str]): The Dynamiq document ids to fetch.
            content_key (Optional[str]): The field used to store content in the storage.
            include_embeddings (bool): Whether to include document embeddings in the result.

        Returns:
            list[Document]: The documents whose ids were found. Missing ids are skipped.

        Raises:
            VectorStoreException: If the query fails.
        """
        if not ids:
            return []

        weaviate_ids = [generate_uuid5(doc_id) for doc_id in ids]
        properties = [p.name for p in self._collection.config.get().properties]

        objects = []
        # Chunk the id filter so a large batch never exceeds Weaviate's max-results cap (DEFAULT_QUERY_LIMIT).
        # Each chunk filters to exactly its ids, so one fetch per chunk (limit=len(chunk)) returns them all.
        for start in range(0, len(weaviate_ids), DEFAULT_QUERY_LIMIT):
            chunk = weaviate_ids[start : start + DEFAULT_QUERY_LIMIT]
            try:
                result = self._collection.query.fetch_objects(
                    filters=Filter.by_id().contains_any(chunk),
                    include_vector=include_embeddings,
                    limit=len(chunk),
                    return_properties=properties,
                )
            except WeaviateQueryError as e:
                msg = f"Failed to fetch documents by id in Weaviate. Error: {e.message}"
                raise VectorStoreException(msg) from e
            objects.extend(result.objects)

        return [self._to_document(obj, content_key=content_key) for obj in objects]

    def _batch_write(self, documents: list[Document], content_key: str | None = None) -> int:
        """
        Write documents to Weaviate in batches.

        Args:
            documents (list[Document]): The list of documents to write.
            content_key (Optional[str]): The field used to store content in the storage.

        Returns:
            int: The number of documents written.

        Raises:
            ValueError: If any of the input is not a Document.
            VectorStoreException: If the write operation fails.
        """
        # A batch's failed objects are kept on the collection object it started from, and the next batch on that object
        # replaces them. Stores copied by Node.clone (Map items, parallel tool calls) share their collection object, so
        # each write uses a handle of its own.
        collection = self.client.collections.get(self._collection.name)
        if self._tenant_name:
            collection = collection.with_tenant(self._tenant_name)
        with collection.batch.dynamic() as batch:
            for doc in documents:
                if not isinstance(doc, Document):
                    msg = f"Expected a Document, got '{type(doc)}' instead."
                    raise ValueError(msg)

                batch.add_object(
                    properties=self._to_data_object(doc, content_key=content_key),
                    uuid=generate_uuid5(doc.id),
                    vector=doc.embedding,
                )

        if batch.number_errors:
            failed_objects = collection.batch.failed_objects
            mapped_objects = {}
            for obj in failed_objects:
                properties = obj.object_.properties or {}
                id_ = properties.get("_original_id", obj.object_.uuid)
                mapped_objects[id_] = obj.message if hasattr(obj, "message") else str(obj)

            msg = "\n".join(
                [
                    f"Failed to write object with id '{id_}'. Error: '{message}'"
                    for id_, message in mapped_objects.items()
                ]
            )
            raise VectorStoreException(msg)

        return len(documents)

    def _write(self, documents: list[Document], policy: DuplicatePolicy, content_key: str | None = None) -> int:
        """
        Write documents to Weaviate using the specified policy.

        Args:
            documents (list[Document]): The list of documents to write.
            policy (DuplicatePolicy): The policy to use for handling duplicates.
            content_key (Optional[str]): The field used to store content in the storage.

        Returns:
            int: The number of documents written.

        Raises:
            ValueError: If any of the input is not a Document.
            VectorStoreDuplicateDocumentException: If duplicates are found with FAIL policy.
        """
        written = 0
        duplicate_errors_ids = []
        for doc in documents:
            if not isinstance(doc, Document):
                msg = f"Expected a Document, got '{type(doc)}' instead."
                raise ValueError(msg)

            if policy == DuplicatePolicy.SKIP and self._collection.data.exists(uuid=generate_uuid5(doc.id)):
                continue

            try:
                insert_params = {
                    "uuid": generate_uuid5(doc.id),
                    "properties": self._to_data_object(doc, content_key=content_key),
                    "vector": doc.embedding,
                }

                self._collection.data.insert(**insert_params)
                written += 1
            except UnexpectedStatusCodeError:
                if policy == DuplicatePolicy.FAIL:
                    duplicate_errors_ids.append(doc.id)
        if duplicate_errors_ids:
            msg = f"IDs '{', '.join(duplicate_errors_ids)}' already exist in the document store."
            raise VectorStoreDuplicateDocumentException(msg)
        return written

    def _has_vectorizer(self) -> bool:
        """Whether the collection embeds objects written without a vector on the server.

        Collections that Dynamiq creates have none; a collection created elsewhere may use a vectorizer module.
        """
        config = self._collection.config.get()
        if config.vector_config:
            return any(vector.vectorizer.vectorizer != Vectorizers.NONE for vector in config.vector_config.values())
        return config.vectorizer not in (None, Vectorizers.NONE)

    def write_documents(
        self, documents: list[Document], policy: DuplicatePolicy = DuplicatePolicy.NONE, content_key: str | None = None
    ) -> int:
        """
        Write documents to Weaviate using the specified policy.

        Args:
            documents (list[Document]): The list of documents to write.
            policy (DuplicatePolicy): The policy to use for handling duplicates.
            content_key (Optional[str]): The field used to store content in the storage.

        Returns:
            int: The number of documents written.

        Raises:
            ValueError: If a document has no embedding and the collection has no vectorizer to make one.
        """
        if any(not doc.embedding for doc in documents) and not self._has_vectorizer():
            raise_for_documents_without_embedding(documents)
        self._track_documents([doc.id for doc in documents])

        if policy in [DuplicatePolicy.NONE, DuplicatePolicy.OVERWRITE]:
            return self._batch_write(documents, content_key=content_key)

        return self._write(documents, policy, content_key=content_key)

    def replace_document_metadata(self, document_ids: str | list[str], metadata: dict[str, Any]) -> None:
        """
        Replace the metadata of one or more documents with new metadata (full replacement).

        Weaviate flattens metadata into object properties, so each object is fetched (with its
        vector and content) and re-written under the same id. Re-writing overwrites the object
        entirely, which drops metadata keys not present in ``metadata`` instead of merging.

        Args:
            document_ids (str | list[str]): The id, or list of ids, of the documents to update.
            metadata (dict[str, Any]): The new metadata that fully replaces the existing one.

        Raises:
            VectorStoreException: If any of the given ids does not exist.
        """
        ids = self._normalize_document_ids(document_ids)
        documents, missing = [], []
        for document_id in ids:
            uuid = generate_uuid5(document_id)
            obj = self._collection.query.fetch_object_by_id(uuid, include_vector=True)
            if obj is None:
                missing.append(document_id)
                continue
            content = obj.properties.get(self.content_key, "")
            vector = obj.vector.get("default") if isinstance(obj.vector, dict) else obj.vector
            documents.append(Document(id=document_id, content=content, embedding=vector, metadata=metadata))

        if missing:
            raise VectorStoreException(f"Documents {missing} not found in collection '{self._collection.name}'")
        if documents:
            self.write_documents(documents, policy=DuplicatePolicy.OVERWRITE)
        logger.debug(f"Replaced metadata for {len(documents)} document(s): {ids}.")

    def delete_documents(self, document_ids: list[str] | None = None, delete_all: bool = False) -> None:
        """
        Delete documents from the DocumentStore.

        Args:
            document_ids (list[str], optional): The IDs of documents to delete.
            delete_all (bool): If True, delete all documents. Defaults to False.

        Raises:
            ValueError: If neither document_ids nor delete_all is provided.
        """
        if delete_all:
            weaviate_ids = [item.uuid for item in self._collection.iterator()]
        elif document_ids:
            weaviate_ids = [generate_uuid5(doc_id) for doc_id in document_ids]
        else:
            msg = "Either 'document_ids' or 'delete_all' must be set."
            raise ValueError(msg)
        if weaviate_ids:
            self._delete_many(Filter.by_id().contains_any(weaviate_ids))

    def _delete_many(self, where: Any) -> None:
        """Delete every object that matches the filter.

        A delete_many call removes at most the server's QUERY_MAXIMUM_RESULTS objects, 10,000 by default, so it is
        repeated until it deletes nothing.

        Raises:
            VectorStoreException: If objects that match are left, such as on a read-only shard.
        """
        while True:
            result = self._collection.data.delete_many(where=where)
            if not result.successful:
                break
        if result.failed:
            raise VectorStoreException(
                f"Weaviate failed to delete {result.matches} objects from '{self._collection.name}'."
            )

    def delete_documents_by_filters(self, filters: dict[str, Any]) -> None:
        """
        Delete documents from the DocumentStore based on the provided filters.

        Args:
            filters (dict[str, Any]): The filters to apply to the document list.
        """
        if filters:
            filters = normalize_deletion_filters(filters)
            free_text_fields = self._free_text_fields()
            case_sensitive_fields = self._case_sensitive_fields()
            self._delete_matching(
                convert_filters(filters),
                properties=sorted(filter_fields(filters)),
                keep=lambda properties: matches_whole_text_values(
                    filters, properties, free_text_fields, case_sensitive_fields
                ),
            )
        else:
            raise ValueError("No filters provided to delete documents.")

    def delete_documents_by_file_id(self, file_id: str) -> None:
        """Delete the documents whose file_id equals the file ID.

        Args:
            file_id (str): The file ID to filter by.
        """
        self.delete_documents_by_file_ids([file_id])

    def delete_documents_by_file_ids(self, file_ids: list[str], batch_size: int = 500) -> None:
        """Delete the documents whose file_id equals one of the file IDs.

        Args:
            file_ids (list[str]): The file IDs to filter by.
            batch_size (int): Maximum number of file IDs to process in a single batch. Defaults to 500.
        """
        if not file_ids:
            logger.warning("No file IDs provided. No documents will be deleted.")
            return
        for start in range(0, len(file_ids), batch_size):
            self._delete_documents_with_file_ids(file_ids[start : start + batch_size])

    def _delete_documents_with_file_ids(self, file_ids: list[str]) -> None:
        """Delete the documents whose file_id equals one of the file IDs, compared whole and with its case.

        Raises:
            VectorStoreException: If the candidates cannot be fetched.
        """
        wanted = {_comparable_file_id(file_id) for file_id in file_ids}
        self._delete_matching(
            Filter.any_of([Filter.by_property("file_id").equal(file_id) for file_id in file_ids]),
            properties=["file_id"],
            keep=lambda properties: _comparable_file_id(properties.get("file_id")) in wanted,
        )

    def _delete_matching(self, candidates: Any, properties: list[str], keep: Callable[[dict[str, Any]], bool]) -> None:
        """Delete the documents that the server filter matches and the check of their properties keeps.

        A collection whose properties Weaviate created on the first write tokenizes text into words, and the server
        filter then also matches values that only share words with the wanted ones, such as other files' ids. The
        filter only narrows the candidates: each candidate is checked before its object is deleted. Past a full page
        of candidates, those left in place are skipped with ContainsNone, which needs Weaviate 1.33 or later.

        Args:
            candidates (Any): The Weaviate filter that narrows the candidates.
            properties (list[str]): The properties the check reads.
            keep (Callable[[dict[str, Any]], bool]): Whether a candidate with these properties is deleted.

        Raises:
            VectorStoreException: If the candidates cannot be fetched.
        """
        others = []
        while True:
            where = candidates & Filter.by_id().contains_none(others) if others else candidates
            try:
                result = self._collection.query.fetch_objects(
                    filters=where, limit=DEFAULT_QUERY_LIMIT, return_properties=properties
                )
            except WeaviateQueryError as e:
                msg = f"Failed to find the documents to delete in Weaviate. Error: {e.message}"
                raise VectorStoreException(msg) from e

            matching = []
            for obj in result.objects:
                (matching if keep(obj.properties) else others).append(obj.uuid)
            if matching:
                self._delete_many(Filter.by_id().contains_any(matching))
            if len(result.objects) < DEFAULT_QUERY_LIMIT:
                return

    def _free_text_fields(self, content_key: str | None = None) -> set[str]:
        """Properties whose text filters match words, which whole-value checks leave to the server."""
        return {content_key or self.content_key}

    def _case_sensitive_fields(self, properties: list[Any] | None = None) -> set[str]:
        """Properties whose tokenization keeps case, so the server compares their text with case."""
        if properties is None:
            properties = self._collection.config.get().properties
        return {
            prop.name
            for prop in properties
            if getattr(prop, "tokenization", None) in (Tokenization.FIELD, Tokenization.WHITESPACE)
        }

    def _search_whole_text_matches(
        self,
        search: Callable[[Any, int | None, list[str] | None], Any],
        filters: dict[str, Any] | None,
        limit: int | None,
        content_key: str | None = None,
    ) -> list[Any]:
        """
        Run a search and keep the objects that match the filters with their values compared whole.

        Objects the server matched only by shared words, as on properties Weaviate tokenized into words, are left
        out. When the first page holds such objects and is full, the search runs again over pages four times larger,
        fetching only the filtered properties, until it finds `limit` objects or its page is not full; the objects it
        found are then fetched whole, in the order and with the scores the search ranked them by.

        Args:
            search (Callable): Runs the search with a Weaviate filter, a page size, and the properties to return, all
                of them when None.
            filters (dict[str, Any] | None): Filters in dynamiq format.
            limit (int | None): The number of objects to return at most.
            content_key (str | None): The content property, whose filters match words.

        Returns:
            list[Any]: The matching objects, in the order the search ranked them.
        """
        where = convert_filters(filters) if filters else None
        if where is None:
            return search(None, limit, None).objects
        free_text_fields = self._free_text_fields(content_key)
        case_sensitive_fields = self._case_sensitive_fields()

        def whole_matches(objects: list[Any]) -> list[Any]:
            return [
                obj
                for obj in objects
                if matches_whole_text_values(filters, obj.properties, free_text_fields, case_sensitive_fields)
            ]

        objects = search(where, limit, None).objects
        kept = whole_matches(objects)
        if len(kept) == len(objects) or limit is None or len(objects) < limit:
            return kept

        # Look further down the ranking for `limit` whole matches, reading only the filtered properties.
        fields = sorted(filter_fields(filters))
        page = limit
        while len(kept) < limit and len(objects) == page and page < DEFAULT_QUERY_LIMIT:
            page = min(page * 4, DEFAULT_QUERY_LIMIT)
            objects = search(where, page, fields).objects
            kept = whole_matches(objects)
        if len(kept) < limit and len(objects) == page:
            logger.warning(
                f"Weaviate matched more than {page - len(kept)} objects of '{self._collection.name}' only by words "
                "their filtered text shares with the filter, so fewer than the requested documents are returned. "
                "Filter on properties created with field tokenization to avoid this."
            )

        ids = [obj.uuid for obj in kept[:limit]]
        if not ids:
            return []
        found = {obj.uuid: obj for obj in search(where & Filter.by_id().contains_any(ids), len(ids), None).objects}
        ranked = [obj for obj in kept[:limit] if obj.uuid in found]
        for obj in ranked:
            # Hybrid search scores relative to the objects it returns, so the fetch over the kept objects alone
            # rescores them; each keeps the score its ranking gave it.
            found[obj.uuid].metadata = obj.metadata
        return [found[obj.uuid] for obj in ranked]

    def _keyword_retrieval(
        self,
        query: str,
        filters: dict[str, Any] | None = None,
        top_k: int | None = None,
        content_key: str | None = None,
    ) -> list[Document]:
        """
        Perform BM25 retrieval on the documents.

        Args:
            query (str): The query string.
            filters (dict[str, Any] | None): Filters to apply to the query.
            top_k (int | None): The number of top results to return.

        Returns:
            list[Document]: A list of retrieved documents.
        """
        collection_properties = self._collection.config.get().properties
        properties = [p.name for p in collection_properties]
        objects = self._search_whole_text_matches(
            lambda where, page, fields: self._collection.query.bm25(
                query=query,
                filters=where,
                limit=page,
                include_vector=fields is None,
                query_properties=self._get_query_properties(collection_properties, content_key=content_key),
                return_properties=fields or properties,
                return_metadata=["score"],
            ),
            filters,
            top_k,
            content_key,
        )

        return [self._to_document(doc, content_key=content_key) for doc in objects]

    def _embedding_retrieval(
        self,
        query_embedding: list[float],
        filters: dict[str, Any] | None = None,
        top_k: int | None = None,
        exclude_document_embeddings=True,
        distance: float | None = None,
        certainty: float | None = None,
        content_key: str | None = None,
    ) -> list[Document]:
        """
        Perform embedding-based retrieval on the documents.

        Args:
            query_embedding (list[float]): The query embedding.
            filters (dict[str, Any] | None): Filters to apply to the query.
            top_k (int | None): The number of top results to return.
            exclude_document_embeddings (bool): Whether to exclude document embeddings in the result.
            distance (float | None): The maximum distance for retrieval.
            certainty (float | None): The minimum certainty for retrieval.
            content_key (Optional[str]): The field used to store content in the storage.

        Returns:
            list[Document]: A list of retrieved documents.

        Raises:
            ValueError: If both distance and certainty are provided.
        """
        if distance is not None and certainty is not None:
            msg = "Can't use 'distance' and 'certainty' parameters together"
            raise ValueError(msg)

        properties = [p.name for p in self._collection.config.get().properties]
        objects = self._search_whole_text_matches(
            lambda where, page, fields: self._collection.query.near_vector(
                near_vector=query_embedding,
                distance=distance,
                certainty=certainty,
                include_vector=fields is None and not exclude_document_embeddings,
                filters=where,
                limit=page,
                return_properties=fields or properties,
                return_metadata=["certainty"],
            ),
            filters,
            top_k,
            content_key,
        )

        return [self._to_document(doc, content_key=content_key) for doc in objects]

    def _hybrid_retrieval(
        self,
        query_embedding: list[float],
        query: str,
        filters: dict[str, Any] | None = None,
        top_k: int | None = None,
        exclude_document_embeddings=True,
        alpha: float = 0.5,
        fusion_type: HybridFusion = HybridFusion.RELATIVE_SCORE,
        content_key: str | None = None,
        max_vector_distance: float | None = None,
    ) -> list[Document]:
        """
        Perform hybrid retrieval on the documents.

        Args:
            query (str): The query string.
            filters (dict[str, Any] | None): Filters to apply to the query.
            top_k (int | None): The number of top results to return.

        Returns:
            list[Document]: A list of retrieved documents.
        """
        collection_properties = self._collection.config.get().properties
        properties = [p.name for p in collection_properties]

        query_alpha = self.alpha if alpha is None else alpha
        objects = self._search_whole_text_matches(
            lambda where, page, fields: self._collection.query.hybrid(
                query=query,
                vector=query_embedding,
                filters=where,
                limit=page,
                include_vector=fields is None and not exclude_document_embeddings,
                query_properties=self._get_query_properties(collection_properties, content_key=content_key),
                return_properties=fields or properties,
                return_metadata=["score"],
                alpha=query_alpha,
                fusion_type=fusion_type,
                max_vector_distance=max_vector_distance,
            ),
            filters,
            top_k,
            content_key,
        )

        return [self._to_document(doc, content_key=content_key) for doc in objects]
