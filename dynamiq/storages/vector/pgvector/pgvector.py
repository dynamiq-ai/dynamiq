import numbers
import re
import threading
import weakref
from contextlib import contextmanager
from enum import Enum
from typing import TYPE_CHECKING, Any, Literal, Optional

import psycopg
from pgvector.psycopg import register_vector
from psycopg import Cursor
from psycopg import errors as psycopg_errors
from psycopg.rows import dict_row
from psycopg.sql import SQL, Composable, Composed, Identifier
from psycopg.sql import Literal as SQLLiteral
from psycopg.sql import Placeholder
from psycopg.types.json import Jsonb

from dynamiq.connections import PostgreSQL
from dynamiq.nodes.dry_run import DryRunMixin
from dynamiq.storages.vector.base import BaseVectorStore, BaseVectorStoreParams, BaseWriterVectorStoreParams
from dynamiq.storages.vector.exceptions import VectorStoreException
from dynamiq.storages.vector.pgvector.filters import _convert_filters_to_query
from dynamiq.storages.vector.utils import (
    DEFAULT_SEARCHABLE_TEXT_METADATA_FIELDS,
    create_pgvector_file_id_filter,
    create_pgvector_file_ids_filter,
    normalize_deletion_filters,
    normalize_filters,
)
from dynamiq.types import Document
from dynamiq.types.constants import SANITIZED_VALUE_PLACEHOLDER
from dynamiq.types.dry_run import DryRunConfig
from dynamiq.utils.logger import logger

if TYPE_CHECKING:
    from psycopg import Connection as PsycopgConnection

# Stores of concurrent runs share a connection through ConnectionManager, so two steps run under a lock for each
# connection. Registering the vector types opens a transaction on it, and a commit by another thread inside that
# transaction fails. A search sets its index's search parameter on the connection, then queries, and another search
# setting its own in between would cap the results at its smaller top_k.
_connection_locks: "weakref.WeakKeyDictionary[Any, threading.Lock]" = weakref.WeakKeyDictionary()
_connection_locks_guard = threading.Lock()


def _connection_lock(conn: Any) -> threading.Lock:
    with _connection_locks_guard:
        return _connection_locks.setdefault(conn, threading.Lock())


class PGVectorVectorFunction(str, Enum):
    COSINE_SIMILARITY = "cosine_similarity"
    INNER_PRODUCT = "inner_product"
    L2_DISTANCE = "l2_distance"
    L1_DISTANCE = "l1_distance"


class PGVectorIndexMethod(str, Enum):
    EXACT = "exact_nearest_neighbor_search"
    IVFFLAT = "ivfflat"
    HNSW = "hnsw"


VECTOR_FUNCTION_TO_POSTGRESQL_OPS = {
    PGVectorVectorFunction.COSINE_SIMILARITY: "vector_cosine_ops",
    PGVectorVectorFunction.INNER_PRODUCT: "vector_ip_ops",
    PGVectorVectorFunction.L2_DISTANCE: "vector_l2_ops",
    PGVectorVectorFunction.L1_DISTANCE: "vector_l1_ops",
}

VECTOR_FUNCTION_TO_SCORE_DEFINITION = {
    PGVectorVectorFunction.COSINE_SIMILARITY: "1 - ({embedding_key} <=> {query_embedding})",
    PGVectorVectorFunction.INNER_PRODUCT: "({embedding_key} <#> {query_embedding}) * -1",
    PGVectorVectorFunction.L2_DISTANCE: "{embedding_key} <-> {query_embedding}",
    PGVectorVectorFunction.L1_DISTANCE: "{embedding_key} <+> {query_embedding}",
}

# Ordering by <-> or <+> can use an approximate index created by another store.
# The same distance functions called directly do not trigger an ANN index scan.
_EXACT_SCORE_DEFINITIONS = {
    **VECTOR_FUNCTION_TO_SCORE_DEFINITION,
    PGVectorVectorFunction.L2_DISTANCE: "l2_distance({embedding_key}, {query_embedding})",
    PGVectorVectorFunction.L1_DISTANCE: "l1_distance({embedding_key}, {query_embedding})",
}

DEFAULT_TABLE_NAME = "default"
DEFAULT_SCHEMA_NAME = "public"
DEFAULT_LANGUAGE = "english"

DEFAULT_KEYWORD_RANK_CONSTANT = 60
DEFAULT_TOP_K_SUBQUERY_MULTIPLIER = 4

DEFAULT_IVFFLAT_LISTS = None  # Auto-calculated
DEFAULT_HNSW_M = 16
DEFAULT_HNSW_EF_CONSTRUCTION = 64
# Bump when _keyword_search_vector changes so existing expression indexes do not mask new indexes.
KEYWORD_INDEX_VERSION = 2


def _default_keyword_index_name(table_name: str) -> str:
    return f"{table_name}_keyword_index_v{KEYWORD_INDEX_VERSION}"


class PGVectorStoreParams(BaseVectorStoreParams):
    table_name: str = DEFAULT_TABLE_NAME
    schema_name: str = DEFAULT_SCHEMA_NAME
    dimension: int = 1536
    vector_function: PGVectorVectorFunction = PGVectorVectorFunction.COSINE_SIMILARITY
    index_method: PGVectorIndexMethod = PGVectorIndexMethod.EXACT
    embedding_key: str = "embedding"
    index_name: str | None = None
    keyword_index_name: str | None = None
    language: str = DEFAULT_LANGUAGE


class PGVectorStoreRetrieverParams(PGVectorStoreParams):
    alpha: float = 0.5


class PGVectorStoreWriterParams(PGVectorStoreParams, BaseWriterVectorStoreParams):
    create_if_not_exist: bool = False


class PGVectorStore(BaseVectorStore, DryRunMixin):
    """Vector store using pgvector."""

    _DEFAULT_QUERY_METADATA_PROPERTIES: tuple[str, ...] = DEFAULT_SEARCHABLE_TEXT_METADATA_FIELDS

    def __init__(
        self,
        connection: PostgreSQL | str | None = None,
        client: Optional["PsycopgConnection"] = None,
        create_extension: bool = True,
        table_name: str = DEFAULT_TABLE_NAME,
        schema_name: str = DEFAULT_SCHEMA_NAME,
        dimension: int = 1536,
        vector_function: PGVectorVectorFunction = PGVectorVectorFunction.COSINE_SIMILARITY,
        index_method: PGVectorIndexMethod = PGVectorIndexMethod.EXACT,
        index_name: str | None = None,
        create_if_not_exist: bool = False,
        content_key: str = "content",
        embedding_key: str = "embedding",
        keyword_index_name: str | None = None,
        language: str = DEFAULT_LANGUAGE,
        ivfflat_lists: int | None = DEFAULT_IVFFLAT_LISTS,
        hnsw_m: int = DEFAULT_HNSW_M,
        hnsw_ef_construction: int = DEFAULT_HNSW_EF_CONSTRUCTION,
        set_runtime_params: bool = True,
        dry_run_config: DryRunConfig | None = None,
    ):
        """
        Initialize a PGVectorStore instance.

        Args:
            connection (PostgreSQL | str): PostgreSQL connection instance. Defaults to None.
            client (Optional[PsycopgConnection]): Psycopg connection instance. Defaults to None.
            create_extension (bool): Whether to create the vector extension (if it does not exist). Defaults to True.
            table_name (str): Name of the table in the database. Defaults to "default".
            schema_name (str): Name of the schema in the database.
            dimension (int): Dimension of the embeddings. Defaults to 1536.
            vector_function (PGVectorVectorFunction): The vector function to use for similarity calculations.
            index_method (PGVectorIndexMethod): The index method to use for the vector store.
            index_name (str | None): Name of the index to create.
            create_if_not_exist (bool): Whether to create the table and index if they do not exist.
            content_key (str): The field used to store content in the storage.
            embedding_key (str): The field used to store embeddings in the storage.
            keyword_index_name (str | None): Name of the keyword index.
            language (str): Language for full-text search.
            ivfflat_lists (int | None): Number of lists for IVFFLAT index. Auto-calculated if None.
            hnsw_m (int): Number of connections per layer for HNSW index.
            hnsw_ef_construction (int): Size of the dynamic candidate list for HNSW index construction.
            set_runtime_params (bool): Whether to automatically set pgvector runtime parameters for optimal performance.
            dry_run_config (Optional[DryRunConfig]): Configuration for dry run mode.
        """
        super().__init__(dry_run_config=dry_run_config)

        if vector_function not in PGVectorVectorFunction:
            raise ValueError(f"vector_function must be one of {list(PGVectorVectorFunction)}")
        if index_method is not None and index_method not in PGVectorIndexMethod:
            raise ValueError(f"index_method must be one of {list(PGVectorIndexMethod)}")

        self._owns_client = client is None or bool(getattr(client, "closed", False))
        # Reconnecting through the connection keeps its TLS settings, which a connection string leaves out.
        self._postgresql = connection if self._owns_client and isinstance(connection, PostgreSQL) else None
        if self._owns_client:
            if isinstance(connection, str):
                self.connection_string = connection
                self._conn = psycopg.connect(self.connection_string)
            elif isinstance(connection, PostgreSQL):
                self._conn = connection.connect()
                self.connection_string = connection.conn_params
            else:
                raise ValueError("Either 'connection' (str or PostgreSQL) or 'client' must be provided")
            self.client = self._conn
        else:
            self.client = client
            self._conn = client
            self.connection_string = None

        self.create_extension = create_extension
        with _connection_lock(self._conn):
            if self.create_extension:
                self._conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
                self._conn.commit()
            if self._conn.adapters.types.get("vector") is None:
                register_vector(self._conn)

        self.table_name = table_name
        self.schema_name = schema_name
        self.dimension = dimension
        self.index_method = index_method
        self.vector_function = vector_function
        self.index_name = index_name or f"{self.table_name}_{self.index_method}_index"
        self.keyword_index_name = keyword_index_name or _default_keyword_index_name(self.table_name)
        self.language = language
        self.ivfflat_lists = ivfflat_lists
        self.hnsw_m = hnsw_m
        self.hnsw_ef_construction = hnsw_ef_construction
        self.set_runtime_params = set_runtime_params

        self.content_key = content_key
        self.embedding_key = embedding_key

        self.create_if_not_exist = create_if_not_exist
        self._created_schema = False

        if (
            self.index_method == PGVectorIndexMethod.IVFFLAT
            and self.vector_function == PGVectorVectorFunction.L1_DISTANCE
        ):
            msg = "IVFFLAT index does not support L1 distance metric"
            raise VectorStoreException(msg)

        if self.create_if_not_exist:
            with self._get_connection() as conn:
                # Checked before the tables are created, so a dry run's cleanup deletes only a table this store created.
                table_exists = self._check_if_table_exists(conn)
                # Other tables may live in a schema that already existed, so deleting the collection keeps it.
                schema_exists = self._check_if_schema_exists(conn)

                self._create_schema(conn)
                self._created_schema = not schema_exists
                self._create_tables(conn)
                if self.index_method in [
                    PGVectorIndexMethod.IVFFLAT,
                    PGVectorIndexMethod.HNSW,
                ]:
                    self._create_index_unless_present(conn)
                self._create_keyword_index(conn)

                if not table_exists:
                    self._track_collection(f"{self.schema_name}.{self.table_name}")
        else:
            try:
                if not self._check_if_schema_exists(self._conn):
                    msg = f"Schema '{self.schema_name}' does not exist"
                    raise VectorStoreException(msg)
                if not self._check_if_table_exists(self._conn):
                    msg = f"Table '{self.table_name}' does not exist"
                    raise VectorStoreException(msg)
            except Exception:
                self._safe_rollback()
                raise

        logger.debug(f"PGVectorStore initialized with table_name: {self.table_name}")

    def _sanitize_error_message(self, error_msg: str) -> str:
        """
        Sanitize error messages to prevent exposure of credentials.

        Args:
            error_msg: Raw error message from database operations.

        Returns:
            Sanitized error message safe for logging.
        """
        sanitized = error_msg

        sanitized = re.sub(
            r'postgresql://[^\'"\s]+',
            f"postgresql://{SANITIZED_VALUE_PLACEHOLDER}",
            sanitized,
        )
        sanitized = re.sub(r'password=[^\'"\s&]+', f"password={SANITIZED_VALUE_PLACEHOLDER}", sanitized)
        sanitized = re.sub(r'user=[^\'"\s&]+', f"user={SANITIZED_VALUE_PLACEHOLDER}", sanitized)

        if len(sanitized) > 500:
            sanitized = sanitized[:497] + "..."

        return sanitized

    def _prepare_filters(
        self,
        filters: dict[str, Any] | None,
        operator: Literal["WHERE", "AND"] = "WHERE",
    ) -> tuple[SQL, tuple]:
        """
        Prepare filters for SQL queries.

        Args:
            filters: Dictionary of filters to convert to SQL WHERE clause.
            operator: SQL clause prefix to use for the generated filter.

        Returns:
            Tuple of (SQL where clause, parameter tuple).
        """
        filters = normalize_filters(filters)
        if not filters:
            return SQL(""), ()
        top_level_fields = {"id", "metadata", self.content_key, self.embedding_key}
        return _convert_filters_to_query(filters, operator=operator, top_level_fields=top_level_fields)

    def _set_pgvector_runtime_params(self, conn: "PsycopgConnection", top_k: int) -> None:
        """
        Set pgvector runtime parameters for optimal query performance.

        Args:
            conn: Database connection to set parameters on.
            top_k: Number of results requested, used to tune parameters.
        """
        if not self.set_runtime_params:
            return

        if self.index_method == PGVectorIndexMethod.IVFFLAT:
            probes = max(top_k // 10, 1)
            probes = min(probes, 100)
            conn.execute(f"SET ivfflat.probes = {probes}")
        elif self.index_method == PGVectorIndexMethod.HNSW:
            # For HNSW, ef_search should be at least top_k
            ef_search = max(top_k * 2, 40)
            ef_search = min(ef_search, 1000)
            conn.execute(f"SET hnsw.ef_search = {ef_search}")

    @contextmanager
    def _get_connection(self):
        """Context manager for handling a single connection"""
        if self._conn is None or self._conn.closed:
            if self._postgresql is None and not self.connection_string:
                raise VectorStoreException("Connection is closed and no connection string available for reconnection")
            self._conn = (
                self._postgresql.connect() if self._postgresql is not None else psycopg.connect(self.connection_string)
            )
            register_vector(self._conn)
            self.client = self._conn
        try:
            yield self._conn
        except Exception as e:
            self._safe_rollback()
            raise e

    def _check_if_schema_exists(self, conn: psycopg.Connection) -> bool:
        """
        Check if the schema exists in the database.

        Args:
            conn (psycopg.Connection): The connection to the database.

        Returns:
            bool: True if the schema exists, False otherwise.
        """

        query = SQL(
            """
            SELECT EXISTS (
                SELECT 1
                FROM information_schema.schemata
                WHERE schema_name = %s
            );
            """
        )

        with conn.cursor(row_factory=dict_row) as cur:
            result = self._execute_sql_query(query, (self.schema_name,), cursor=cur).fetchone()
            return bool(result["exists"]) if result else False

    def _check_if_table_exists(self, conn: psycopg.Connection) -> bool:
        """
        Check if the table exists in the database.

        Args:
            conn (psycopg.Connection): The connection to the database.

        Returns:
            bool: True if the table exists, False otherwise.
        """

        query = SQL(
            """
            SELECT EXISTS (
                SELECT 1
                FROM information_schema.tables
                WHERE table_schema = %s
                AND table_name = %s
            );
            """
        )

        with conn.cursor(row_factory=dict_row) as cur:
            result = self._execute_sql_query(query, (self.schema_name, self.table_name), cursor=cur).fetchone()
            return bool(result["exists"]) if result else False

    def _safe_rollback(self) -> None:
        """
        Safely attempt to rollback the current transaction.
        """
        if self._conn and not self._conn.closed:
            try:
                self._conn.rollback()
            except Exception as rollback_error:
                logger.warning(f"Failed to rollback transaction: {rollback_error}")

    def _handle_db_exception(self, e: BaseException, log_context: str = "") -> None:
        """
        Handle database exceptions: rollback, sanitize, log, and re-raise.

        Args:
            e: The exception that was raised.
            log_context: Optional suffix for the generic error log message (e.g. " during batch insert").

        Raises:
            VectorStoreException: For connection, privilege, syntax, and unexpected errors.
            ValueError: For invalid document data (e.g. wrong dimension).
        """
        self._safe_rollback()
        sanitized = self._sanitize_error_message(str(e))
        if isinstance(e, psycopg_errors.OperationalError):
            logger.warning(f"Database connection error: {sanitized}")
            raise VectorStoreException("Database connection error") from e
        if isinstance(e, psycopg_errors.UniqueViolation):
            logger.debug(f"Duplicate key violation: {sanitized}")
            raise VectorStoreException("Document already exists") from e
        if isinstance(e, psycopg_errors.DataError):
            logger.error(f"Data validation error: {sanitized}")
            raise ValueError("Invalid document data provided") from e
        if isinstance(e, psycopg_errors.SyntaxError):
            logger.error(f"SQL syntax error: {sanitized}")
            raise VectorStoreException("Database query syntax error") from e
        if isinstance(e, psycopg_errors.InsufficientPrivilege):
            logger.error(f"Insufficient privileges: {sanitized}")
            raise VectorStoreException("Insufficient database privileges") from e
        logger.error(f"Unexpected database error{log_context}: {sanitized}", exc_info=True)
        raise VectorStoreException("Unexpected database error") from e

    def _validate_query_embedding(self, query_embedding: list[float]) -> None:
        """Validate query_embedding is non-empty and matches store dimension. Raises ValueError if not."""
        if not query_embedding:
            raise ValueError("query_embedding must be a non-empty list")
        if len(query_embedding) != self.dimension:
            raise ValueError(f"query_embedding must be of dimension {self.dimension}, got {len(query_embedding)}")

    def _validate_top_k(self, top_k: int) -> None:
        """Validate top_k is positive. Raises ValueError if not."""
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")

    def _execute_sql_query(self, sql_query: Any, params: tuple | None = None, cursor: Cursor | None = None) -> Cursor:
        """
        Internal method to execute a SQL query.

        Args:
            sql_query (Any): The SQL query to execute.
            params (tuple | None): The parameters to pass to the query. Defaults to None.
            cursor (Cursor | None): The cursor to use for the query. Defaults to None.

        Raises:
            VectorStoreException: If an error occurs while executing the query.
            ValueError: If invalid data is provided.

        Returns:
            Cursor: The cursor with query results.
        """

        params = params or ()

        try:
            result = cursor.execute(sql_query, params)
            return result
        except (
            psycopg_errors.OperationalError,
            psycopg_errors.UniqueViolation,
            psycopg_errors.DataError,
            psycopg_errors.SyntaxError,
            psycopg_errors.InsufficientPrivilege,
            Exception,
        ) as e:
            self._handle_db_exception(e)

    def _create_tables(
        self,
        conn: psycopg.Connection,
        content_key: str | None = None,
        embedding_key: str | None = None,
    ) -> None:
        """
        Internal method to create the tables in the database (if they do not exist).

        Args:
            conn (psycopg.Connection): The connection to the database.
            content_key (str | None): The field used to store content in the storage. Defaults to None.
            embedding_key (str | None): The field used to store embeddings in the storage. Defaults to None.
        """

        content_key = content_key or self.content_key
        embedding_key = embedding_key or self.embedding_key

        query = SQL(
            """
            CREATE TABLE IF NOT EXISTS {schema_name}.{table_name} (
                id VARCHAR(128) PRIMARY KEY,
                {content_key} TEXT,
                metadata JSONB,
                {embedding_key} vector({dimension})
            );
            """
        ).format(
            schema_name=Identifier(self.schema_name),
            table_name=Identifier(self.table_name),
            content_key=Identifier(content_key),
            embedding_key=Identifier(embedding_key),
            dimension=self.dimension,
        )

        with conn.cursor(row_factory=dict_row) as cur:
            self._execute_sql_query(query, cursor=cur)
            conn.commit()

    def _drop_tables(self, conn: psycopg.Connection) -> None:
        """
        Internal method to drop the tables in the database (if they exist).

        Args:
            conn (psycopg.Connection): The connection to the database.
        """

        query = SQL(
            """
            DROP TABLE IF EXISTS {schema_name}.{table_name};
            """
        ).format(
            schema_name=Identifier(self.schema_name),
            table_name=Identifier(self.table_name),
        )

        with conn.cursor(row_factory=dict_row) as cur:
            self._execute_sql_query(query, cursor=cur)
            conn.commit()

    def _create_index_unless_present(self, conn: psycopg.Connection) -> None:
        """Create the vector index unless the embedding column has one already, or IVFFlat has no rows to learn from."""
        if self._has_vector_index(conn):
            # Its name can differ from the one derived here, as from a store given the index method as a string.
            logger.debug(f"Table '{self.schema_name}.{self.table_name}' already has a {self.index_method} index.")
            return
        if self.index_method == PGVectorIndexMethod.IVFFLAT and not self._has_rows(conn):
            # IVFFlat computes its lists from the rows present when it is built; built on no rows, it misses neighbours.
            logger.warning(
                f"The IVFFlat index of table '{self.schema_name}.{self.table_name}' is not built while the table is "
                "empty; it is built the next time a store with create_if_not_exist starts on the filled table."
            )
            return
        self._create_index(conn)

    def _has_vector_index(self, conn: psycopg.Connection) -> bool:
        """Check if the embedding column has an index of the store's method and vector operators, whatever its name."""
        query = SQL(
            """
            SELECT EXISTS (
                SELECT 1
                FROM pg_index i
                JOIN pg_class t ON t.oid = i.indrelid
                JOIN pg_namespace n ON n.oid = t.relnamespace
                JOIN pg_class ix ON ix.oid = i.indexrelid
                JOIN pg_am am ON am.oid = ix.relam
                JOIN pg_attribute a ON a.attrelid = t.oid AND a.attnum = i.indkey[0]
                JOIN pg_opclass oc ON oc.oid = i.indclass[0]
                WHERE n.nspname = %s AND t.relname = %s AND a.attname = %s AND am.amname = %s AND oc.opcname = %s
            );
            """
        )
        params = (
            self.schema_name,
            self.table_name,
            self.embedding_key,
            PGVectorIndexMethod(self.index_method).value,
            VECTOR_FUNCTION_TO_POSTGRESQL_OPS[self.vector_function],
        )
        with conn.cursor(row_factory=dict_row) as cur:
            result = self._execute_sql_query(query, params, cursor=cur).fetchone()
            return bool(result["exists"]) if result else False

    def _has_rows(self, conn: psycopg.Connection) -> bool:
        """Check if the table holds any row."""
        query = SQL("SELECT EXISTS (SELECT 1 FROM {schema_name}.{table_name} LIMIT 1);").format(
            schema_name=Identifier(self.schema_name), table_name=Identifier(self.table_name)
        )
        with conn.cursor(row_factory=dict_row) as cur:
            result = self._execute_sql_query(query, cursor=cur).fetchone()
            return bool(result["exists"]) if result else False

    def _create_index(
        self,
        conn: psycopg.Connection,
        embedding_key: str | None = None,
    ) -> None:
        """
        Internal method to create the index in the database (if it does not exist).
        Should only be called if the index method is either `ivfflat` or `hnsw`.

        Args:
            conn (psycopg.Connection): The connection to the database.
            embedding_key (str | None): The field used to store embeddings in the storage. Defaults to None.

        Raises:
            ValueError: If the index method is not valid.
        """

        embedding_key = embedding_key or self.embedding_key

        if self.index_method not in PGVectorIndexMethod:
            msg = f"Invalid index method: {self.index_method}"
            raise ValueError(msg)

        vector_ops = VECTOR_FUNCTION_TO_POSTGRESQL_OPS[self.vector_function]

        if self.index_method == PGVectorIndexMethod.IVFFLAT:
            lists = self.ivfflat_lists
            if lists is None:
                try:
                    # pgvector's guidance for IVFFlat is rows / 1000 lists for up to a million rows.
                    row_count = self.count_documents()
                    lists = max(min(row_count // 1000, 1000), 10)
                except Exception:
                    lists = 100

            query = SQL(
                """
                CREATE INDEX IF NOT EXISTS {index_name}
                ON {schema_name}.{table_name} USING ivfflat ({embedding} {vector_ops})
                WITH (lists = {lists})
                """
            ).format(
                index_name=Identifier(self.index_name),
                schema_name=Identifier(self.schema_name),
                table_name=Identifier(self.table_name),
                embedding=Identifier(embedding_key),
                vector_ops=Identifier(vector_ops),
                lists=SQLLiteral(lists),
            )
        elif self.index_method == PGVectorIndexMethod.HNSW:
            query = SQL(
                """
                CREATE INDEX IF NOT EXISTS {index_name}
                ON {schema_name}.{table_name} USING hnsw ({embedding} {vector_ops})
                WITH (m = {m}, ef_construction = {ef_construction})
                """
            ).format(
                index_name=Identifier(self.index_name),
                schema_name=Identifier(self.schema_name),
                table_name=Identifier(self.table_name),
                embedding=Identifier(embedding_key),
                vector_ops=Identifier(vector_ops),
                m=SQLLiteral(self.hnsw_m),
                ef_construction=SQLLiteral(self.hnsw_ef_construction),
            )
        else:
            # EXACT search
            return

        with conn.cursor(row_factory=dict_row) as cur:
            self._execute_sql_query(query, cursor=cur)
            conn.commit()

    def _create_keyword_index(
        self,
        conn: psycopg.Connection,
        content_key: str | None = None,
    ) -> None:
        """
        Internal method to create the keyword index in the database (if it does not exist).

        Args:
            conn (psycopg.Connection): The connection to the database.
            content_key (str | None): The field used to store content in the storage. Defaults to None.
        """

        content_key = content_key or self.content_key
        search_vector = self._keyword_search_vector(content_key)

        existing_definition = self._index_definition(conn, self.keyword_index_name)
        language = self.language.lower().rsplit(".", 1)[-1]
        if existing_definition is not None and f"to_tsvector('{language}'::regconfig" not in existing_definition:
            # Built for another language, which no query in this language can use.
            self.keyword_index_name = f"{self.keyword_index_name}_{language}"

        create_keyword_index_query = SQL(
            """
            CREATE INDEX IF NOT EXISTS {index_name}
            ON {schema_name}.{table_name}
            USING gin({search_vector});
            """
        ).format(
            index_name=Identifier(self.keyword_index_name),
            schema_name=Identifier(self.schema_name),
            table_name=Identifier(self.table_name),
            search_vector=search_vector,
        )

        with conn.cursor(row_factory=dict_row) as cur:
            self._execute_sql_query(create_keyword_index_query, cursor=cur)
            conn.commit()

    def _index_definition(self, conn: psycopg.Connection, index_name: str) -> str | None:
        """Return the definition of the table's index of that name, or None if it has none."""
        query = SQL("SELECT indexdef FROM pg_indexes WHERE schemaname = %s AND tablename = %s AND indexname = %s;")
        with conn.cursor(row_factory=dict_row) as cur:
            result = self._execute_sql_query(query, (self.schema_name, self.table_name, index_name), cursor=cur)
            row = result.fetchone()
            return row.get("indexdef") if row else None

    def _keyword_search_vector(self, content_key: str | None = None) -> SQL:
        """Build the full-text vector over content and selected searchable metadata."""
        content_key = content_key or self.content_key
        searchable_parts = [SQL("coalesce({content_key}, '')").format(content_key=Identifier(content_key))]
        searchable_parts.extend(
            SQL("coalesce(metadata->>{field}, '')").format(field=SQLLiteral(field))
            for field in self._DEFAULT_QUERY_METADATA_PROPERTIES
        )
        searchable_text = SQL(" || ' ' || ").join(searchable_parts)

        return SQL("to_tsvector({language}, {searchable_text})").format(
            language=SQLLiteral(self.language),
            searchable_text=searchable_text,
        )

    def _keyword_tsquery(self, query: Composable) -> Composed:
        """Build the tsquery of a keyword search in the store's language, matching text that holds every lexeme."""
        # Not any lexeme: a long question then matches nearly every row, and ts_rank_cd, which has no inverse document
        # frequency, ranks common words first. On SEC filings that made hybrid search worse and about 40 times slower.
        return SQL("plainto_tsquery({language}, {query})").format(language=SQLLiteral(self.language), query=query)

    def _drop_index(self, conn: psycopg.Connection) -> None:
        """
        Internal method to drop the index in the database (if it exists).
        Should only be called if the index method is either `ivfflat` or `hnsw`.

        Args:
            conn (psycopg.Connection): The connection to the database.

        Raises:
            ValueError: If the index method is not valid.
        """
        if self.index_method not in PGVectorIndexMethod:
            msg = f"Invalid index method: {self.index_method}"
            raise ValueError(msg)

        query = SQL(
            """
            DROP INDEX IF EXISTS {index_name};
            """
        ).format(
            index_name=Identifier(self.index_name),
        )

        with conn.cursor(row_factory=dict_row) as cur:
            self._execute_sql_query(query, cursor=cur)
            conn.commit()

    def _create_schema(self, conn: psycopg.Connection) -> None:
        """
        Internal method to create the schema in the database (if it does not exist).

        Args:
            conn (psycopg.Connection): The connection to the database.
        """

        query = SQL(
            """
            CREATE SCHEMA IF NOT EXISTS {schema_name};
            """
        ).format(
            schema_name=Identifier(self.schema_name),
        )

        with conn.cursor(row_factory=dict_row) as cur:
            self._execute_sql_query(query, cursor=cur)
            conn.commit()

    def _drop_schema(self, conn: psycopg.Connection) -> None:
        """
        Internal method to drop the schema in the database if it exists and holds no other objects.

        Args:
            conn (psycopg.Connection): The connection to the database.
        """

        query = SQL(
            """
            DROP SCHEMA IF EXISTS {schema_name} RESTRICT;
            """
        ).format(
            schema_name=Identifier(self.schema_name),
        )

        with conn.cursor(row_factory=dict_row) as cur:
            try:
                cur.execute(query)
            except psycopg_errors.DependentObjectsStillExist:
                self._safe_rollback()
                logger.info(f"Kept schema '{self.schema_name}': it holds objects other than this store's table.")
                return
            conn.commit()

    def delete_collection(self, collection_name: str | None = None) -> None:
        """
        Delete the collection in the database: this store's table with its indexes, and the schema if this store
        created it and nothing else is left in it.

        Args:
            collection_name (str | None): Name of the collection to delete.
        """
        try:
            with self._get_connection() as conn:
                self._drop_tables(conn)
                if self._created_schema and self.schema_name != DEFAULT_SCHEMA_NAME:
                    self._drop_schema(conn)
        except Exception as e:
            logger.error(f"Failed to delete collection '{self.schema_name}.{self.table_name}': {e}")
            raise

    def count_documents(self) -> int:
        """
        Count the number of documents in the store.

        Returns:
            int: The number of documents in the store.
        """

        with self._get_connection() as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                query = SQL("SELECT COUNT(*) FROM {schema_name}.{table_name}").format(
                    schema_name=Identifier(self.schema_name),
                    table_name=Identifier(self.table_name),
                )
                result = self._execute_sql_query(query, cursor=cur)
                row = result.fetchone()
                if row is None:
                    return 0
                return int(row.get("count", 0))

    def write_documents(
        self,
        documents: list[Document],
        content_key: str | None = None,
        embedding_key: str | None = None,
    ) -> int:
        """
        Write documents to the pgvector vector store.

        Args:
            documents (list[Document]): List of Document objects to write.
            content_key (str | None): The field used to store content in the storage. Defaults to None.
            embedding_key (str | None): The field used to store embeddings in the storage. Defaults to None.

        Returns:
            int: Number of documents successfully written.

        Raises:
            ValueError: If documents are not of type Document, or have no embedding or one of the wrong dimension.
        """
        if not documents:
            return 0

        if len(documents) > 0 and not isinstance(documents[0], Document):
            msg = "param 'documents' must contain a list of objects of type Document"
            raise ValueError(msg)

        content_key = content_key or self.content_key
        embedding_key = embedding_key or self.embedding_key

        # A row without an embedding has no similarity score and would rank first in a semantic search.
        missing_embedding_ids = [doc.id for doc in documents if doc.embedding is None]
        if missing_embedding_ids:
            raise ValueError(
                f"Documents {missing_embedding_ids} have no embedding. Embed documents before writing them to PGVector."
            )

        document_ids = []
        for doc in documents:
            if len(doc.embedding) != self.dimension:
                raise ValueError(
                    f"Document {doc.id} embedding dimension {len(doc.embedding)} "
                    f"does not match configured dimension {self.dimension}"
                )
            document_ids.append(doc.id)

        batch_data = [(doc.id, doc.content, Jsonb(doc.metadata), doc.embedding) for doc in documents]

        query = SQL(
            """
            INSERT INTO {schema_name}.{table_name} (id, {content_key}, metadata, {embedding_key})
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (id) DO UPDATE SET
                {content_key} = EXCLUDED.{content_key},
                metadata = EXCLUDED.metadata,
                {embedding_key} = EXCLUDED.{embedding_key}
            """
        ).format(
            schema_name=Identifier(self.schema_name),
            table_name=Identifier(self.table_name),
            content_key=Identifier(content_key),
            embedding_key=Identifier(embedding_key),
        )

        with self._get_connection() as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                try:
                    cur.executemany(query, batch_data)
                    conn.commit()
                except (
                    psycopg_errors.OperationalError,
                    psycopg_errors.UniqueViolation,
                    psycopg_errors.DataError,
                    psycopg_errors.SyntaxError,
                    psycopg_errors.InsufficientPrivilege,
                    Exception,
                ) as e:
                    self._handle_db_exception(e, log_context=" during batch insert")

        self._track_documents(document_ids)
        return len(documents)

    def replace_document_metadata(self, document_ids: str | list[str], metadata: dict[str, Any]) -> None:
        """
        Replace the metadata of one or more documents with new metadata (full replacement).

        Args:
            document_ids (str | list[str]): The id, or list of ids, of the documents to update.
            metadata (dict[str, Any]): The new metadata that fully replaces the existing one.

        Raises:
            VectorStoreException: If any of the given ids does not exist. The existence check
                and the update run in the same transaction, so a mixed present/missing list
                never partially applies (fail-fast).
        """
        ids = self._normalize_document_ids(document_ids)
        if not ids:
            return

        select_query = SQL("SELECT id FROM {schema_name}.{table_name} WHERE id = ANY(%s)").format(
            schema_name=Identifier(self.schema_name),
            table_name=Identifier(self.table_name),
        )
        update_query = SQL("UPDATE {schema_name}.{table_name} SET metadata = %s WHERE id = ANY(%s)").format(
            schema_name=Identifier(self.schema_name),
            table_name=Identifier(self.table_name),
        )
        with self._get_connection() as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                # Fail-fast in one transaction: raise before the UPDATE if any id is missing,
                # so a mixed present/missing list is never silently applied to only some rows.
                cur.execute(select_query, (ids,))
                found = {row["id"] for row in cur.fetchall()}
                missing = [document_id for document_id in ids if document_id not in found]
                if missing:
                    raise VectorStoreException(f"Documents {missing} not found in {self.schema_name}.{self.table_name}")
                cur.execute(update_query, (Jsonb(metadata), ids))
                updated = cur.rowcount
                conn.commit()

        logger.debug(f"Replaced metadata for {updated} document(s): {ids}.")

    def delete_documents_by_filters(self, filters: dict[str, Any]) -> None:
        """
        Delete documents from the pgvector vector store using filters.

        Args:
            filters (dict[str, Any]): Filters to select documents to delete.
        """
        if filters:
            filters = normalize_deletion_filters(filters)
            with self._get_connection() as conn:
                with conn.cursor(row_factory=dict_row) as cur:
                    sql_where_clause, params = self._prepare_filters(filters)
                    query = SQL("DELETE FROM {schema_name}.{table_name}").format(
                        schema_name=Identifier(self.schema_name),
                        table_name=Identifier(self.table_name),
                    )
                    query += sql_where_clause
                    self._execute_sql_query(query, params, cursor=cur)
                    conn.commit()
        else:
            logger.warning("No filters provided. No documents will be deleted.")

    def delete_documents_by_file_id(self, file_id: str) -> None:
        """
        Delete documents from the vector store based on the provided file ID.
        File ID should be located in the metadata of the document.

        Args:
            file_id (str): The file ID to filter by.
        """
        filters = create_pgvector_file_id_filter(file_id)
        self.delete_documents_by_filters(filters)

    def delete_documents_by_file_ids(self, file_ids: list[str], batch_size: int = 500) -> None:
        """
        Delete documents from the vector store based on the provided list of file IDs.
        File IDs should be located in the metadata of the documents.

        Args:
            file_ids (list[str]): The list of file IDs to filter by.
            batch_size (int): Maximum number of file IDs to process in a single batch. Defaults to 500.
        """
        if not file_ids:
            logger.warning("No file IDs provided. No documents will be deleted.")
            return

        if len(file_ids) > batch_size:
            for i in range(0, len(file_ids), batch_size):
                batch = file_ids[i : i + batch_size]
                filters = create_pgvector_file_ids_filter(batch)
                self.delete_documents_by_filters(filters)
                logger.debug(f"Deleted documents batch {i//batch_size + 1} with {len(batch)} file IDs")
        else:
            filters = create_pgvector_file_ids_filter(file_ids)
            self.delete_documents_by_filters(filters)

    def delete_documents(self, document_ids: list[str] | None = None, delete_all: bool = False) -> None:
        """
        Delete documents from the pgvector vector store.

        Args:
            document_ids (list[str]): List of document IDs to delete. Defaults to None.
            delete_all (bool): If True, delete all documents. Defaults to False.
        """
        if delete_all:
            with self._get_connection() as conn:
                with conn.cursor(row_factory=dict_row) as cur:
                    query = SQL("DELETE FROM {schema_name}.{table_name}").format(
                        schema_name=Identifier(self.schema_name),
                        table_name=Identifier(self.table_name),
                    )
                    self._execute_sql_query(query, cursor=cur)
                    conn.commit()
        else:
            if not document_ids:
                logger.warning("No document IDs provided. No documents will be deleted.")
            else:
                with self._get_connection() as conn:
                    with conn.cursor(row_factory=dict_row) as cur:
                        query = SQL("DELETE FROM {schema_name}.{table_name} WHERE id = ANY(%s::text[])").format(
                            schema_name=Identifier(self.schema_name),
                            table_name=Identifier(self.table_name),
                        )
                        self._execute_sql_query(query, (document_ids,), cursor=cur)
                        conn.commit()

    def list_documents(
        self,
        include_embeddings: bool = False,
        content_key: str | None = None,
        embedding_key: str | None = None,
        offset: int = 0,
        limit: int | None = None,
    ) -> list[Document]:
        """
        List documents in the pgvector vector store with optional pagination.

        Args:
            include_embeddings (bool): Whether to include embeddings in the results. Defaults to False.
            content_key (str): The field used to store content in the storage. Defaults to None.
            embedding_key (str): The field used to store embeddings in the storage. Defaults to None.
            offset (int): Number of documents to skip. Defaults to 0.
            limit (int | None): Maximum number of documents to return. If None, returns all documents.

        Returns:
            list[Document]: List of Document objects retrieved.
        """
        if offset < 0:
            msg = f"offset must be non-negative, got {offset}"
            raise ValueError(msg)
        if limit is not None and limit <= 0:
            msg = f"limit must be positive, got {limit}"
            raise ValueError(msg)

        content_key = content_key or self.content_key
        embedding_key = embedding_key or self.embedding_key

        select_columns = [SQL("id"), Identifier(content_key), SQL("metadata")]
        if include_embeddings:
            select_columns.append(Identifier(embedding_key))

        query = SQL("SELECT {} FROM {}.{} ORDER BY id").format(
            SQL(", ").join(select_columns),
            Identifier(self.schema_name),
            Identifier(self.table_name),
        )

        if limit is not None:
            query = query + SQL(" LIMIT {} OFFSET {}").format(SQLLiteral(limit), SQLLiteral(offset))
        elif offset > 0:
            query = query + SQL(" OFFSET {}").format(SQLLiteral(offset))

        with self._get_connection() as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                result = self._execute_sql_query(query, cursor=cur)
                records = result.fetchall()

                return self._convert_query_result_to_documents(
                    records, content_key=content_key, embedding_key=embedding_key
                )

    def get_documents_by_id(
        self,
        ids: list[str],
        content_key: str | None = None,
        embedding_key: str | None = None,
        include_embeddings: bool = False,
    ) -> list[Document]:
        """Fetch documents by their exact ids (e.g. to pull a graph fact's source chunk by ``source_doc_id``).

        Args:
            ids (list[str]): The document ids to fetch. Order of the result is not guaranteed.
            content_key (str): Field used to store content. Defaults to the store's content_key.
            embedding_key (str): Field used to store embeddings. Defaults to the store's embedding_key.
            include_embeddings (bool): Whether to include embeddings in the results. Defaults to False.

        Returns:
            list[Document]: The matching documents (ids with no row are simply absent).
        """
        if not ids:
            return []

        content_key = content_key or self.content_key
        select_columns = [SQL("id"), Identifier(content_key), SQL("metadata")]
        if include_embeddings:
            select_columns.append(Identifier(embedding_key or self.embedding_key))

        query = SQL("SELECT {} FROM {}.{} WHERE id = ANY(%s::text[])").format(
            SQL(", ").join(select_columns),
            Identifier(self.schema_name),
            Identifier(self.table_name),
        )

        with self._get_connection() as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                result = self._execute_sql_query(query, params=(list(ids),), cursor=cur)
                records = result.fetchall()
                return self._convert_query_result_to_documents(
                    records, content_key=content_key, embedding_key=embedding_key
                )

    def _convert_query_result_to_documents(
        self,
        query_result: dict[str, Any],
        content_key: str | None = None,
        embedding_key: str | None = None,
    ) -> list[Document]:
        """
        Convert pgvector query results to Document objects.

        Args:
            query_result (dict[str, Any]): The query result from pgvector.
            content_key (str): The field used to store content in the storage. Defaults to None.
            embedding_key (str): The field used to store embeddings in the storage. Defaults to None.

        Returns:
            list[Document]: List of Document objects created from the query result.
        """
        documents = []

        content_key = content_key or self.content_key
        embedding_key = embedding_key or self.embedding_key

        for doc in query_result:
            document = Document(
                id=doc["id"],
                content=doc[content_key],
                metadata=doc["metadata"],
            )

            if doc.get(embedding_key) is not None:
                document.embedding = self._convert_pg_embedding_to_list(doc[embedding_key])
            else:
                document.embedding = None

            if doc.get("score") is not None:
                document.score = float(doc["score"])
            else:
                document.score = None

            documents.append(document)
        return documents

    def _convert_pg_embedding_to_list(self, pg_embedding: Any) -> list[float]:
        """
        Helper method to convert a pgvector embedding type to a list of floats.
        e.g. '[0.1,0.2,0.3]' -> [0.1, 0.2, 0.3]

        Args:
            pg_embedding (Any): The pgvector embedding.

        Returns:
            list[float]: The embedding as a list of floats.
        """

        if isinstance(pg_embedding, str):
            return [float(x) for x in pg_embedding.strip("[]").split(",") if x]
        return pg_embedding

    def _convert_query_embedding_to_pgvector_format(self, query_embedding: list[float]) -> SQLLiteral:
        """
        Helper method to convert query embedding to a pgvector literal.
        e.g. [0.1, 0.2, 0.3] -> '[0.1,0.2,0.3]'

        Args:
            query_embedding (list[float]): The query embedding vector.

        Returns:
            SQLLiteral: The query embedding as a quoted pgvector literal (e.g. '[0.1,0.2,0.3]').

        Raises:
            ValueError: If an element is not a number.
        """
        for el in query_embedding:
            if isinstance(el, bool) or not isinstance(el, numbers.Real):
                raise ValueError(f"query_embedding must contain only numbers, got {type(el).__name__}")
        return SQLLiteral(f"[{','.join(repr(float(el)) for el in query_embedding)}]")

    def _score_definition(self, vector_function: str, embedding_key: str, query_embedding: SQLLiteral) -> SQL:
        """Builds the similarity score expression with the embedding column quoted as an identifier."""
        definitions = VECTOR_FUNCTION_TO_SCORE_DEFINITION
        if self.index_method == PGVectorIndexMethod.EXACT:
            definitions = _EXACT_SCORE_DEFINITIONS
        return SQL(definitions[vector_function]).format(
            embedding_key=Identifier(embedding_key), query_embedding=query_embedding
        )

    @staticmethod
    def _has_embedding_condition(embedding_key: str) -> Composed:
        """Builds the WHERE clause leaving out rows without an embedding, whose NULL score ORDER BY DESC puts first."""
        return SQL(" WHERE {embedding_key} IS NOT NULL").format(embedding_key=Identifier(embedding_key))

    @staticmethod
    def _select_fields(content_key: str, exclude_document_embeddings: bool) -> SQL:
        """Builds the selected columns with the content column quoted as an identifier."""
        if not exclude_document_embeddings:
            return SQL("*")
        return SQL("id, {content_key}, metadata").format(content_key=Identifier(content_key))

    def _embedding_retrieval(
        self,
        query_embedding: list[float],
        top_k: int = 10,
        exclude_document_embeddings: bool = True,
        filters: dict[str, Any] | None = None,
        content_key: str | None = None,
        embedding_key: str | None = None,
    ) -> list[Document]:
        """
        Retrieve documents similar to the given query embedding.

        Args:
            query_embedding (list[float]): The query embedding vector.
            top_k (int): Maximum number of documents to retrieve. Defaults to 10.
            exclude_document_embeddings (bool): Whether to exclude embeddings in results. Defaults to True.
            filters (dict[str, Any] | None): Filters for the query. Defaults to None.
            content_key (str): The field used to store content in the storage. Defaults to None.
            embedding_key (str): The field used to store embeddings in the storage. Defaults to None.

        Returns:
            list[Document]: List of retrieved Document objects.

        Raises:
            ValueError: If query_embedding is empty or has incorrect dimension.
        """
        self._validate_query_embedding(query_embedding)
        self._validate_top_k(top_k)

        vector_function = self.vector_function
        content_key = content_key or self.content_key
        embedding_key = embedding_key or self.embedding_key

        if vector_function not in PGVectorVectorFunction:
            msg = f"Invalid vector function: {vector_function}"
            raise ValueError(msg)

        query_embedding = self._convert_query_embedding_to_pgvector_format(query_embedding)

        score_definition = self._score_definition(vector_function, embedding_key, query_embedding)

        base_select = SQL("SELECT {fields}, {score} AS score FROM {schema_name}.{table_name}").format(
            fields=self._select_fields(content_key, exclude_document_embeddings),
            score=score_definition,
            schema_name=Identifier(self.schema_name),
            table_name=Identifier(self.table_name),
        )

        where_clause, params = self._prepare_filters(filters, operator="AND")

        is_distance_metric = vector_function in ["l2_distance", "l1_distance"]

        # The smaller the distance, the more similar the vectors are.
        sort_order = "ASC" if is_distance_metric else "DESC"

        order_by = SQL(" ORDER BY score {sort_order} LIMIT {limit}").format(
            sort_order=SQL(sort_order), limit=SQLLiteral(top_k)
        )

        sql_query = base_select + self._has_embedding_condition(embedding_key) + where_clause + order_by

        with self._get_connection() as conn, _connection_lock(conn):
            self._set_pgvector_runtime_params(conn, top_k)

            with conn.cursor(row_factory=dict_row) as cur:
                result = self._execute_sql_query(sql_query, params, cursor=cur)
                records = result.fetchall()

                return self._convert_query_result_to_documents(
                    records, content_key=content_key, embedding_key=embedding_key
                )

    def _keyword_retrieval(
        self,
        query: str,
        top_k: int = 10,
        exclude_document_embeddings: bool = True,
        filters: dict[str, Any] | None = None,
        content_key: str | None = None,
        embedding_key: str | None = None,
    ) -> list[Document]:
        """
        Retrieve documents similar to the given query using keyword search.

        Args:
            query (str): The query string.
            top_k (int): Maximum number of documents to retrieve. Defaults to 10.
            exclude_document_embeddings (bool): Whether to exclude embeddings in results. Defaults to True.
            filters (dict[str, Any] | None): Filters for the query. Defaults to None.
            content_key (str): The field used to store content in the storage. Defaults to None.
            embedding_key (str): The field used to store embeddings in the storage. Defaults to None.

        Returns:
            list[Document]: List of retrieved Document objects.

        Raises:
            ValueError: If query is empty.
        """
        if not query:
            raise ValueError("query must be provided for keyword retrieval")

        self._validate_top_k(top_k)

        content_key = content_key or self.content_key
        search_vector = self._keyword_search_vector(content_key)

        base_select = SQL(
            """
            SELECT {fields}, ts_rank_cd({search_vector}, query) AS score
            FROM {schema_name}.{table_name}, (SELECT {tsquery} AS query) AS keyword_query
            WHERE {search_vector} @@ query
            """
        ).format(
            fields=self._select_fields(content_key, exclude_document_embeddings),
            schema_name=Identifier(self.schema_name),
            table_name=Identifier(self.table_name),
            tsquery=self._keyword_tsquery(Placeholder()),
            search_vector=search_vector,
        )

        where_clause, params = self._prepare_filters(filters, operator="AND")

        order_by = SQL(" ORDER BY score DESC LIMIT {limit}").format(limit=SQLLiteral(top_k))

        sql_query = base_select + where_clause + order_by

        with self._get_connection() as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                result = self._execute_sql_query(sql_query, (query, *params), cursor=cur)
                records = result.fetchall()

                return self._convert_query_result_to_documents(
                    records, content_key=content_key, embedding_key=embedding_key
                )

    def _hybrid_retrieval(
        self,
        query: str,
        query_embedding: list[float],
        top_k: int = 10,
        exclude_document_embeddings: bool = True,
        keyword_rank_constant: int = DEFAULT_KEYWORD_RANK_CONSTANT,
        top_k_subquery_multiplier: int = DEFAULT_TOP_K_SUBQUERY_MULTIPLIER,
        filters: dict[str, Any] | None = None,
        alpha: float = 0.5,
        content_key: str | None = None,
        embedding_key: str | None = None,
    ) -> list[Document]:
        """
        Retrieve documents similar to the given query using a hybrid approach.

        Args:
            query (str): The query string.
            query_embedding (list[float]): The query embedding vector.
            top_k (int): Maximum number of documents to retrieve. Defaults to 10.
            exclude_document_embeddings (bool): Whether to exclude embeddings in results. Defaults to True.
            keyword_rank_constant (int): Constant used in RRF (Reciprocal Rank Fusion) score calculation.
            top_k_subquery_multiplier (int): Multiplier for subquery limits to ensure enough candidates.
            filters (dict[str, Any] | None): Filters for the query. Defaults to None.
            alpha (float): Weight for semantic search (0-1). 0 = pure keyword, 1 = pure semantic, 0.5 = balanced.
            content_key (str): The field used to store content in the storage. Defaults to None.
            embedding_key (str): The field used to store embeddings in the storage. Defaults to None.

        Returns:
            list[Document]: List of retrieved Document objects.

        Raises:
            ValueError: If query is empty, query_embedding is None/empty, or parameters are invalid.
        """

        if not query:
            raise ValueError("query must be provided for hybrid retrieval")

        self._validate_query_embedding(query_embedding)
        self._validate_top_k(top_k)

        if not 0 <= alpha <= 1:
            raise ValueError(f"alpha must be between 0 and 1, got {alpha}")

        vector_function = self.vector_function
        content_key = content_key or self.content_key
        embedding_key = embedding_key or self.embedding_key
        search_vector = self._keyword_search_vector(content_key)

        if alpha == 0:
            return self._keyword_retrieval(
                query,
                top_k=top_k,
                exclude_document_embeddings=exclude_document_embeddings,
                filters=filters,
                content_key=content_key,
                embedding_key=embedding_key,
            )
        elif alpha == 1:
            return self._embedding_retrieval(
                query_embedding,
                top_k=top_k,
                exclude_document_embeddings=exclude_document_embeddings,
                filters=filters,
                content_key=content_key,
                embedding_key=embedding_key,
            )

        query_embedding = self._convert_query_embedding_to_pgvector_format(query_embedding)

        score_definition = self._score_definition(vector_function, embedding_key, query_embedding)

        is_distance_metric = vector_function in ["l2_distance", "l1_distance"]
        sort_order = "ASC" if is_distance_metric else "DESC"

        if alpha < 0.1 or alpha > 0.9:
            subquery_limit = max(top_k * 2, 20)
        else:
            subquery_limit = max(top_k * top_k_subquery_multiplier, 50)

        filters_clause, params = self._prepare_filters(filters, operator="AND")
        semantic_where_clause = self._has_embedding_condition(embedding_key) + filters_clause
        keyword_where_clause = filters_clause

        embedding_select = SQL("") if exclude_document_embeddings else SQL(", ") + Identifier(embedding_key)
        semantic_search_query = SQL(
            """
            WITH semantic_search AS (
                SELECT id, {content_key}, metadata{embedding_select},
                       RANK() OVER (ORDER BY {score_definition} {sort_order}) AS rank
                FROM {schema_name}.{table_name}
                {where_clause}
                ORDER BY rank, id
                LIMIT {subquery_limit}
            ),
            """
        ).format(
            content_key=Identifier(content_key),
            embedding_select=embedding_select,
            score_definition=score_definition,
            schema_name=Identifier(self.schema_name),
            table_name=Identifier(self.table_name),
            where_clause=semantic_where_clause,
            subquery_limit=SQLLiteral(subquery_limit),
            sort_order=SQL(sort_order),
        )

        keyword_search_query = SQL(
            """
            keyword_search AS (
                SELECT id, {content_key}, metadata{embedding_select},
                       RANK() OVER (ORDER BY ts_rank_cd({search_vector}, query) DESC) AS rank
                FROM {schema_name}.{table_name}, (SELECT {tsquery} AS query) AS keyword_query
                WHERE {search_vector} @@ query
                {where_clause}
                ORDER BY rank, id
                LIMIT {subquery_limit}
            )
            """
        ).format(
            content_key=Identifier(content_key),
            embedding_select=embedding_select,
            schema_name=Identifier(self.schema_name),
            table_name=Identifier(self.table_name),
            # A parameter, not a literal: psycopg would read a % in the query text as a placeholder.
            tsquery=self._keyword_tsquery(Placeholder()),
            search_vector=search_vector,
            where_clause=keyword_where_clause,
            subquery_limit=SQLLiteral(subquery_limit),
        )

        # Build the final query to merge the results and sort them by score

        embedding_line = (
            SQL("")
            if exclude_document_embeddings
            else SQL(
                ", COALESCE(semantic_search.{embedding_key}, keyword_search.{embedding_key}) AS {embedding_key}"
            ).format(embedding_key=Identifier(embedding_key))
        )

        merge_query = SQL(
            """
            SELECT
                COALESCE(semantic_search.id, keyword_search.id) AS id,
                COALESCE(semantic_search.{content_key}, keyword_search.{content_key}) AS {content_key},
                COALESCE(semantic_search.metadata, keyword_search.metadata) AS metadata
                {embedding_line},
                COALESCE({alpha} / ({k} + semantic_search.rank), 0.0)
            + COALESCE((1 - {alpha}) / ({k} + keyword_search.rank), 0.0)
                AS score
            FROM semantic_search
            FULL OUTER JOIN keyword_search
                ON semantic_search.id = keyword_search.id
            ORDER BY score DESC
            LIMIT {top_k}
            """
        ).format(
            content_key=Identifier(content_key),
            embedding_line=embedding_line,
            top_k=SQLLiteral(top_k),
            alpha=SQLLiteral(alpha),
            k=SQLLiteral(keyword_rank_constant),
        )

        sql_query = semantic_search_query + keyword_search_query + merge_query

        params = params + (query,) + params

        with self._get_connection() as conn, _connection_lock(conn):
            self._set_pgvector_runtime_params(conn, top_k)

            with conn.cursor(row_factory=dict_row) as cur:
                result = self._execute_sql_query(sql_query, params, cursor=cur)
                records = result.fetchall()

                return self._convert_query_result_to_documents(
                    records, content_key=content_key, embedding_key=embedding_key
                )

    def close(self):
        """Close the connection to the PostgreSQL database."""
        if hasattr(self, "_conn") and self._conn is not None and not self._conn.closed:
            self._conn.close()

    def __del__(self):
        """Close the connection if the store opened it. A client passed in may be shared, so it stays open."""
        if getattr(self, "_owns_client", False):
            self.close()
