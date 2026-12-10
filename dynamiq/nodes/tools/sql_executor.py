import base64
import csv
import io
import json
import math
import re
import threading
import weakref
from collections.abc import Iterable, Iterator
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from enum import Enum
from pathlib import PurePosixPath, PureWindowsPath
from time import monotonic
from typing import IO, Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from dynamiq.connections import AWSRedshift, BigQuery, DatabricksSQL, MySQL, PostgreSQL, Snowflake
from dynamiq.nodes import NodeGroup
from dynamiq.nodes.agents.exceptions import ToolExecutionException
from dynamiq.nodes.node import ConnectionNode, ensure_config
from dynamiq.nodes.types import ActionType
from dynamiq.runnables import RunnableConfig
from dynamiq.types.cancellation import CanceledException, check_cancellation
from dynamiq.utils.files import DiskFile
from dynamiq.utils.logger import logger

# Runs share a cached connection, and DB-API connections such as MySQL's crash or corrupt results when several threads
# use one at once, so queries on a connection run one at a time.
_connection_locks: "weakref.WeakKeyDictionary[Any, threading.Lock]" = weakref.WeakKeyDictionary()
_connection_locks_guard = threading.Lock()


def _connection_lock(client: Any) -> threading.Lock:
    with _connection_locks_guard:
        return _connection_locks.setdefault(client, threading.Lock())


BIGQUERY_DEFAULT_MAXIMUM_BYTES_BILLED = 10 * 1024**3
_BIGQUERY_SELECT_STATEMENT_TYPE = "SELECT"
_BIGQUERY_LABEL_MAX_LENGTH = 63
_BYTES_PER_GB = 10**9
# Larger integers lose precision as JSON numbers, which are doubles in JavaScript.
_JSON_EXACT_INTEGER_LIMIT = 2**53

OUTPUT_FILE_MAX_BYTES = 100 * 1024**2
# A result file is written a page at a time, so it holds no more than a page of rows in memory, whatever its size.
_OUTPUT_FILE_PAGE_ROWS = 10_000
# A single-node Redshift cluster fetches at most 1,000 rows of a cursor at a time.
_REDSHIFT_CURSOR_PAGE_ROWS = 1_000
# BigQuery serves each page in an HTTP request of its own, so larger pages take fewer round trips, though each is
# held in memory while it is written. The API may send fewer rows than asked, and the client then asks for the rest.
_BIGQUERY_PAGE_ROWS = 100_000
# Reading a BigQuery result's pages into a file has a deadline of its own, longer than a query's timeout: a large
# result takes many requests.
_OUTPUT_FILE_MAX_SECONDS = 600
_OUTPUT_FILE_SAMPLE_ROWS = 10
_OUTPUT_FILE_SAMPLE_LINE_MAX_CHARS = 1_000
_POSTGRES_OUTPUT_CURSOR_NAME = "dynamiq_output_file"
# How Postgres refuses a statement DECLARE cannot take, before running it: a syntax error for anything but a query,
# and "feature not supported" for a query whose WITH changes data.
_DECLARE_REFUSALS = frozenset({"42601", "0A000"})
# JSON leaves these unescaped, and Python's str.splitlines() ends a line at each of them.
_JSONL_LINE_BREAKS = str.maketrans({"\x85": "\\u0085", "\u2028": "\\u2028", "\u2029": "\\u2029"})

DESCRIPTION_SQL = """Executes SQL queries on multiple database systems including PostgreSQL,
MySQL, Snowflake, and AWS Redshift.

Key Capabilities:
- Full SQL operations: SELECT, INSERT, UPDATE, DELETE, DDL
- Multi-database support with automatic connection handling
- Complex query execution with joins, aggregations, subqueries
- Automatic result formatting and error handling

Usage Strategy:
- Use parameterized queries with placeholders instead of string concatenation
- Use specific columns instead of SELECT * for performance
- Include LIMIT clauses for large datasets
- If you have a sandbox or a file store, write a result of more than a few hundred rows to a file with output_file,
  then read it with your file tools or a script
- Leverage database-specific features for optimization
- Handle transactions appropriately for data modifications

Parameter Guide:
- query: SQL statement with placeholders to execute (required)
- parameters: dict or list of values to bind to query placeholders (recommended for security)
- output_file: only if you have a sandbox or a file store, a relative file name ending in .jsonl or .csv, such as
  orders.jsonl (not /home/user/orders.jsonl), and a different name for each query; the whole result is written
  there, and you get its row count, columns and first rows instead of every row
- Database connection configured at tool initialization

Examples:
- {"query": "SELECT name, email FROM users WHERE status = %s LIMIT 10", "parameters": ["active"]}
- {"query": "SELECT department, COUNT(*) FROM employees GROUP BY department"}
- {"query": "INSERT INTO products (name, price) VALUES (%s, %s)", "parameters": ["Widget", 29.99]}
- {"query": "SELECT id, status, total FROM orders WHERE created_at >= %s", "parameters": ["2026-01-01"],
   "output_file": "orders.jsonl"}"""

_DESCRIPTION_BIGQUERY_RULES = """Runs a query on Google BigQuery and returns the result rows.

Rules:
- Write BigQuery Standard SQL (GoogleSQL), and name each table in full, in backticks: `project.dataset.table`.
- A dry run first checks how many bytes the query would read, and a query over the limit is refused: select only
  the columns needed, filter on partition columns, and avoid SELECT *.
- Only the first rows of a large result come back: aggregate (COUNT, SUM, AVG with GROUP BY) and add LIMIT rather than
  reading raw rows. If you have a sandbox or a file store, you can also write every row to a file with output_file
  and read it with your file tools or a script.
"""
_DESCRIPTION_BIGQUERY_READ_ONLY = (
    "- Only SELECT statements run. Anything else is refused: INSERT, UPDATE, DELETE, MERGE, DDL, and scripts of\n"
    "  several statements.\n"
)
_DESCRIPTION_BIGQUERY_WRITES = "- Any statement runs, DML, DDL and scripts included.\n"
_DESCRIPTION_BIGQUERY_GUIDE = """
Exploring the data:
- Datasets: SELECT schema_name FROM `project`.`region-us`.INFORMATION_SCHEMA.SCHEMATA (with the datasets' region)
- Tables: SELECT table_name, table_type FROM `project.dataset`.INFORMATION_SCHEMA.TABLES
- Columns: SELECT column_name, data_type FROM `project.dataset`.INFORMATION_SCHEMA.COLUMNS WHERE table_name = 'orders'

Parameter Guide:
- query: the SQL to run (required)
- parameters: values to bind, a dict for @name placeholders or a list for ? placeholders. Bind strings, numbers
  and booleans; write lists and NULL (IS NULL to compare) into the query.
- output_file: only if you have a sandbox or a file store, a relative file name ending in .jsonl or .csv, such as
  orders.jsonl (not /home/user/orders.jsonl), and a different name for each query; the whole result is written
  there, and you get its row count, columns and first rows instead of every row. Use it for more than a few hundred
  rows.

Examples:
- {"query": "SELECT status, COUNT(*) AS orders FROM `shop.sales.orders` GROUP BY status ORDER BY orders DESC"}
- {"query": "SELECT name FROM `shop.crm.users` WHERE country = @country LIMIT 50", "parameters": {"country": "DE"}}
- {"query": "SELECT order_id, day, total FROM `shop.sales.orders` WHERE day >= '2026-01-01'",
   "output_file": "orders.jsonl"}"""

DESCRIPTION_BIGQUERY = _DESCRIPTION_BIGQUERY_RULES + _DESCRIPTION_BIGQUERY_READ_ONLY + _DESCRIPTION_BIGQUERY_GUIDE
DESCRIPTION_BIGQUERY_WRITES_ALLOWED = (
    _DESCRIPTION_BIGQUERY_RULES + _DESCRIPTION_BIGQUERY_WRITES + _DESCRIPTION_BIGQUERY_GUIDE
)
_DEFAULT_DESCRIPTIONS = (DESCRIPTION_SQL, DESCRIPTION_BIGQUERY, DESCRIPTION_BIGQUERY_WRITES_ALLOWED)


class OutputFileFormat(str, Enum):
    """The format of a result file, named by the extension of the file's name."""

    JSONL = ".jsonl"
    CSV = ".csv"

    @classmethod
    def of(cls, file_name: str) -> "OutputFileFormat | None":
        """The format a file name asks for, or None if its extension names no format."""
        suffix = PurePosixPath(file_name).suffix.lower()
        return next((file_format for file_format in cls if file_format.value == suffix), None)

    @property
    def content_type(self) -> str:
        return "text/csv" if self is OutputFileFormat.CSV else "application/jsonl"

    @property
    def label(self) -> str:
        return "CSV" if self is OutputFileFormat.CSV else "JSON Lines"


def _is_relative_file_name(file_name: str) -> bool:
    """Whether a file name stays inside the folder it is saved in, on any system: it is printable and not blank, names
    no drive, and has no empty or '..' part between its slashes or backslashes."""
    return (
        file_name.isprintable()
        and not file_name.isspace()
        and not PureWindowsPath(file_name).drive
        and all(part not in ("", "..") for part in re.split(r"[/\\]", file_name))
    )


class SQLInputSchema(BaseModel):
    query: str | None = Field(None, description="Parameter to provide a query that needs to be executed.")
    parameters: dict[str, Any] | list[Any] | None = Field(
        None,
        description="Parameters to bind to query placeholders for safe, parameterized execution.",
    )
    output_file: str | None = Field(
        None,
        description=(
            "Only if you have a sandbox or a file store to keep the file in. Write the whole result to this file "
            "instead of returning its rows: a relative name ending in .jsonl or .csv, such as orders.jsonl (not "
            "/home/user/orders.jsonl), and a different name for each query. You get the row count, the columns and "
            "the first rows. Use it for a result of more than a few hundred rows, then read it with your file tools "
            "or a script. Only for a query that returns rows. A .jsonl file "
            "holds a JSON object per row; a .csv file a header, then a row per line. "
            "Dates are ISO 8601 and bytes base64. In .jsonl, integers beyond 2^53 and decimals a double cannot hold "
            "exactly are strings, so a numeric column may mix numbers and strings."
        ),
    )

    @field_validator("output_file")
    @classmethod
    def _check_output_file(cls, file_name: str | None) -> str | None:
        """Refuse a file name that could leave the folder the file is saved in, or that names no format; an empty one
        asks for rows, as models send empty optionals."""
        if not file_name:
            return None
        if not _is_relative_file_name(file_name):
            raise ValueError(
                "output_file must be a relative path of printable characters, without '..' or empty parts. Name the "
                "file like orders.jsonl or reports/orders.csv."
            )
        if OutputFileFormat.of(file_name) is None:
            raise ValueError(f"output_file must end in .jsonl or .csv, such as orders.jsonl (got '{file_name}')")
        return file_name


class SQLExecutor(ConnectionNode):
    """
    A tool for SQL query execution.

    On BigQuery, a query runs only after a dry run shows that it is a SELECT, unless writes_allowed is set, and that it
    reads no more than the connection's maximum_bytes_billed, or 10 GiB when that is unset. The job bills at most that
    much, runs for at most query_timeout_seconds and returns at most max_rows rows.

    With output_file in its input, a query's result goes to a file instead, a page of rows at a time; the output's
    `files` holds the file, and `content` says what it holds. A result that outgrows output_file_max_bytes, or on
    BigQuery whose pages take longer than 600 seconds to read, saves no file: the call fails, saying how many rows
    were written.

    Attributes:
        group (Literal[NodeGroup.TOOLS]): The group to which this tool belongs.
        name (str): The name of the tool.
        description (str): A brief description of the tool.
        connection (PostgreSQL|MySQL|Snowflake|AWSRedshift|DatabricksSQL|BigQuery): The connection instance for the
            specified storage.
        query (Optional[str]): The SQL statement to execute.
        max_rows (int): BigQuery only: the most rows a result returns.
        query_timeout_seconds (float): BigQuery only: how long a query may run.
        writes_allowed (bool): BigQuery only: whether statements other than SELECT may run.
        output_file_max_bytes (int): The most bytes a result file holds.
        input_schema (SQLInputSchema): The input schema for the tool.
    """

    group: Literal[NodeGroup.TOOLS] = NodeGroup.TOOLS
    action_type: ActionType = ActionType.DATABASE_QUERY
    name: str = "sql-executor"
    description: str = DESCRIPTION_SQL
    connection: PostgreSQL | MySQL | Snowflake | AWSRedshift | DatabricksSQL | BigQuery
    query: str | None = None
    parameters: dict[str, Any] | list[Any] | None = None
    max_rows: int = Field(
        default=1000,
        gt=0,
        description=(
            "BigQuery only: the most rows a result returns. A result cut short says so. A result written to a file "
            "is bounded by output_file_max_bytes instead."
        ),
    )
    query_timeout_seconds: float = Field(
        default=60,
        gt=0,
        description=(
            "BigQuery only: how long a query may run before it is cancelled, in seconds. Writing its result to a file "
            f"has a deadline of its own, {_OUTPUT_FILE_MAX_SECONDS} seconds."
        ),
    )
    writes_allowed: bool = Field(
        default=False,
        description=(
            "BigQuery only: whether statements other than SELECT may run, such as DML, DDL and scripts. Without it, "
            "the dry run before each query must show a SELECT. The other databases run any statement."
        ),
    )
    output_file_max_bytes: int = Field(
        default=OUTPUT_FILE_MAX_BYTES,
        gt=0,
        description=(
            "The most bytes a result file holds. A result that does not fit saves no file: the call fails, saying how "
            "many rows fit."
        ),
    )

    model_config = ConfigDict(arbitrary_types_allowed=True)

    input_schema: ClassVar[type[SQLInputSchema]] = SQLInputSchema

    @model_validator(mode="after")
    def _describe_bigquery(self) -> "SQLExecutor":
        """Tell an agent BigQuery's rules, unless the node has a description of its own."""
        if isinstance(self.connection, BigQuery) and self.description in _DEFAULT_DESCRIPTIONS:
            self.description = DESCRIPTION_BIGQUERY_WRITES_ALLOWED if self.writes_allowed else DESCRIPTION_BIGQUERY
        return self

    def format_results(self, results: list[dict[str, Any]], query: str) -> str:
        """Format the retrieved results.

        Args:
            query (str): The executed SQL statement.
            results (list[dict[str,Any]]): List of execution results.

        Returns:
            str: Formatted content of the query result.
        """
        formatted_results = []
        if not results:
            return f'Query "{query}" executed successfully. No results returned.'
        for i, result in enumerate(results):
            formatted_result = f"Row {i + 1}\n"
            formatted_result += "\n".join(f"{key}: {value}" for key, value in result.items())
            formatted_results.append(formatted_result)
        return "\n\n".join(formatted_results)

    def execute(self, input_data: SQLInputSchema, config: RunnableConfig = None, **kwargs) -> dict[str, Any]:

        config = ensure_config(config)
        check_cancellation(config)
        self.run_on_node_execute_run(config.callbacks, **kwargs)

        query = input_data.query or self.query
        params = input_data.parameters if input_data.parameters is not None else self.parameters
        if isinstance(self.connection, BigQuery):
            return self._execute_bigquery(query, params, config, input_data.output_file)
        try:
            if not query:
                raise ValueError("Query cannot be empty")
            with _connection_lock(self.client):
                if input_data.output_file:
                    return self._execute_into_file(query, params, input_data.output_file, config)
                cursor = self.client.cursor(
                    **(
                        self.connection.cursor_params
                        if not isinstance(self.connection, (PostgreSQL, AWSRedshift, DatabricksSQL))
                        else {}
                    )
                )
                if params is not None:
                    cursor.execute(query, params)
                else:
                    cursor.execute(query)
                output = cursor.fetchall() if cursor.description is not None else []
                cursor.close()
            if isinstance(self.connection, DatabricksSQL):
                output = [row.asDict(True) for row in output]
            if self.is_optimized_for_agents:
                output = self.format_results(output, query)
            return {"content": output}
        except (CanceledException, ToolExecutionException):
            raise
        except Exception as e:
            logger.error(f"Tool {self.name} - {self.id}: failed to get results. Error: {str(e)}")
            raise ToolExecutionException(
                f"Tool {self.name} failed to execute query {query}. Error: {e}", recoverable=True
            )

    def _execute_into_file(
        self, query: str, params: dict[str, Any] | list[Any] | None, file_name: str, config: RunnableConfig
    ) -> dict[str, Any]:
        """Runs a query on a DB-API connection, whose lock the caller holds, and writes its result to a file a page
        at a time.

        psycopg's client-side cursor holds a whole result, so Postgres and Redshift read through a server-side one,
        which lives in a transaction. Its DECLARE takes only a query, such as SELECT, and runs nothing when it refuses
        a statement; such a statement then runs as in rows mode, and what it returns is read whole. A refusal with a
        context came from a function the query called, after the function ran, so the query fails instead. A result
        stopped before its last row rolls the transaction back, as its statement did not finish.
        """
        if isinstance(self.connection, (PostgreSQL, AWSRedshift)):
            # Deferred: psycopg is slow to import, and only these connections use it.
            from psycopg import Error as PostgresError

            page_rows = (
                _REDSHIFT_CURSOR_PAGE_ROWS if isinstance(self.connection, AWSRedshift) else _OUTPUT_FILE_PAGE_ROWS
            )
            declared = False
            try:
                with self.client.transaction(), self.client.cursor(name=_POSTGRES_OUTPUT_CURSOR_NAME) as cursor:
                    _execute(cursor, query, params)
                    declared = True
                    columns = _column_names(cursor.description)
                    return self._file_output(file_name, columns, _pages(cursor, page_rows), config)
            except PostgresError as e:
                if declared or e.sqlstate not in _DECLARE_REFUSALS or e.diag.context:
                    raise
                logger.debug(f"Tool {self.name} - {self.id}: the statement takes no cursor; reading its result whole.")
        cursor_params = self.connection.cursor_params if isinstance(self.connection, (MySQL, Snowflake)) else {}
        if isinstance(self.connection, MySQL):
            # Unbuffered, a cursor reads rows from the connection as they are fetched rather than all at once.
            cursor_params = cursor_params | {"buffered": False}
        cursor = self.client.cursor(**cursor_params)
        try:
            _execute(cursor, query, params)
            if cursor.description is None:
                return _no_rows_to_write(query)
            pages = _pages(cursor)
            if isinstance(self.connection, DatabricksSQL):
                pages = ([row.asDict(True) for row in page] for page in pages)
            return self._file_output(file_name, _column_names(cursor.description), pages, config)
        finally:
            if isinstance(self.connection, MySQL):
                self._end_mysql_result(cursor)
            cursor.close()

    def _end_mysql_result(self, cursor: Any) -> None:
        """Reads what is left of a MySQL result, which the connection must read before it runs anything else.

        The server sends the whole result, however few rows the client reads, so a result left at the size limit or a
        cancellation would hold the connection, and its lock, until its last row came. Its statement is killed first,
        from a short-lived connection of its own, which leaves the rows the server had sent and then error 1317. A
        statement that cannot be killed is read to its end.
        """
        # Deferred: mysql-connector-python comes with the sql extra, and the tool runs on Postgres without it.
        from mysql.connector import Error as MySQLError
        from mysql.connector import errorcode

        if not self.client.unread_result:
            return
        try:
            killer = self.connection.connect()
            try:
                killer.cursor().execute("KILL QUERY %s", (self.client.connection_id,))
            finally:
                killer.close()
        except (ConnectionError, MySQLError) as e:
            logger.warning(
                f"Tool {self.name} - {self.id}: could not stop the MySQL statement, so its rows are read to the end. "
                f"Error: {e}"
            )
        try:
            for _ in _pages(cursor):
                pass
        except MySQLError as e:
            if e.errno != errorcode.ER_QUERY_INTERRUPTED:
                raise

    def _file_output(
        self,
        file_name: str,
        columns: list[str],
        pages: Iterable[Iterable[Any]],
        config: RunnableConfig,
        deadline: float | None = None,
        total_rows: int | None = None,
    ) -> dict[str, Any]:
        """Writes a result's rows to a file on disk, and returns the file in `files` with a summary of it in `content`.

        Rows are dicts, or rows that read their cells by column name like BigQuery's. The file is a temporary DiskFile,
        deleted once it is closed or collected, and at once if the writing fails. The model named it, so an agent saves
        it under that name and replaces a file of the name, as a retry of the same call would want.

        A limit that stops the writing before the last row deletes the file and raises, as a script that read the
        first rows would take them for the whole result.

        Raises:
            ToolExecutionException: If a limit stopped the writing, saying how many rows were written.
        """
        file_format = OutputFileFormat.of(file_name)
        output_file = DiskFile.temporary(file_name, file_format.content_type, overwrite_allowed=True)
        try:
            with open(output_file.path, "wb") as file:
                written = _write_rows(
                    file, file_format, columns, pages, self.output_file_max_bytes, config, deadline, total_rows
                )
            if written.stopped_by is not None:
                raise self._stopped_writing(written, total_rows)
        except BaseException:
            output_file.close()
            raise
        return {
            "content": _file_summary(file_format, columns, written),
            "files": [output_file],
            "rows": written.rows,
            "columns": columns,
        }

    def _stopped_writing(self, written: "_WrittenRows", total_rows: int | None) -> ToolExecutionException:
        """The error for a result a limit stopped before its last row: how many rows were written, and the limit."""
        limit = (
            f"a result file holds at most {_format_size(self.output_file_max_bytes)}"
            if written.stopped_by is _WritingLimit.SIZE
            else f"writing a result may take at most {_OUTPUT_FILE_MAX_SECONDS} seconds"
        )
        rows = f"{written.rows:,}" if total_rows is None else f"{written.rows:,} of {total_rows:,}"
        logger.info(f"Tool {self.name} - {self.id}: saved no result file, stopped after {rows} rows: {limit}.")
        return ToolExecutionException(
            f"Stopped writing the file after {rows} {_rows_word(total_rows or written.rows)} "
            f"({_format_size(written.size)}): {limit}, so no file was saved. Aggregate in SQL or narrow the query: "
            "filter the rows or select fewer columns.",
            recoverable=True,
        )

    def _execute_bigquery(
        self,
        query: str | None,
        parameters: dict[str, Any] | list[Any] | None,
        config: RunnableConfig,
        output_file: str | None = None,
    ) -> dict[str, Any]:
        """Runs a query on BigQuery once a dry run has checked it, within the byte, time and row limits.

        Agents get the rows as text in `content`; other callers get them as a list, with `columns`, `truncated`
        and `total_rows`. The BigQuery client is thread-safe, so unlike a DB-API connection it takes no lock.

        With output_file, every row goes to a file instead, a page at a time. The job's timeout bounds only the wait
        for the job, so reading the pages has a deadline of its own, checked between pages: a result it stops saves
        no file.

        Raises:
            ToolExecutionException: If the query is refused or fails, with a message an agent can act on.
        """
        from google.cloud.bigquery import QueryJobConfig

        if not query:
            raise ToolExecutionException("BigQuery: the query is empty.", recoverable=True)
        query_parameters = _bigquery_query_parameters(parameters)
        maximum_bytes_billed = self.connection.maximum_bytes_billed or BIGQUERY_DEFAULT_MAXIMUM_BYTES_BILLED

        # A cached result would report no bytes processed.
        dry_run_config = QueryJobConfig(dry_run=True, use_query_cache=False, query_parameters=query_parameters)
        try:
            dry_run = self.client.query(query, job_config=dry_run_config, timeout=self.query_timeout_seconds)
        except Exception as e:
            raise self._bigquery_failure(e) from e
        self._check_bigquery_dry_run(dry_run, maximum_bytes_billed)

        job_config = QueryJobConfig(
            maximum_bytes_billed=maximum_bytes_billed,
            job_timeout_ms=math.ceil(self.query_timeout_seconds * 1000),
            labels=self._bigquery_labels(config),
            query_parameters=query_parameters,
        )
        job = None
        try:
            job = self.client.query(query, job_config=job_config, timeout=self.query_timeout_seconds)
            if output_file:
                rows = job.result(timeout=self.query_timeout_seconds, page_size=_BIGQUERY_PAGE_ROWS)
                # A statement that returns no rows, such as DML, has no schema; reading its pages would ask the API.
                if not rows.schema:
                    return _no_rows_to_write(query)
                return self._file_output(
                    output_file,
                    [field.name for field in rows.schema],
                    rows.pages,
                    config,
                    deadline=monotonic() + _OUTPUT_FILE_MAX_SECONDS,
                    total_rows=rows.total_rows,
                )
            rows = job.result(timeout=self.query_timeout_seconds, max_results=self.max_rows)
            records = [{name: _json_safe(value) for name, value in row.items()} for row in rows]
        except (CanceledException, ToolExecutionException):
            raise
        except TimeoutError as e:
            self._cancel_bigquery_job(job)
            raise ToolExecutionException(
                f"BigQuery: the query did not finish within {self.query_timeout_seconds:g} seconds and was cancelled. "
                "Make it read less: filter, select fewer columns or aggregate.",
                recoverable=True,
            ) from e
        except Exception as e:
            raise self._bigquery_failure(e) from e

        total_rows = rows.total_rows if rows.total_rows is not None else len(records)
        truncated = total_rows > len(records)
        if self.is_optimized_for_agents:
            content = self.format_results(records, query)
            if truncated:
                content += (
                    f"\n\nShowing the first {len(records)} of {total_rows} rows. "
                    "To cover the rest, aggregate or filter in the query."
                )
            return {"content": content}
        return {
            "content": records,
            "columns": _bigquery_columns(rows.schema),
            "truncated": truncated,
            "total_rows": total_rows,
        }

    def _check_bigquery_dry_run(self, dry_run: Any, maximum_bytes_billed: int) -> None:
        """Refuse a query that is not a SELECT, unless writes are allowed, or that would read more than the limit.

        Raises:
            ToolExecutionException: If the query is refused.
        """
        statement_type = dry_run.statement_type
        if not self.writes_allowed and statement_type != _BIGQUERY_SELECT_STATEMENT_TYPE:
            logger.info(f"Tool {self.name} - {self.id}: refused a BigQuery {statement_type} statement.")
            raise ToolExecutionException(
                f"BigQuery: only SELECT queries are allowed (got {statement_type or 'an unknown statement'})",
                recoverable=True,
            )
        estimate = dry_run.total_bytes_processed or 0
        if estimate > maximum_bytes_billed:
            logger.info(f"Tool {self.name} - {self.id}: refused a BigQuery query that would process {estimate} bytes.")
            raise ToolExecutionException(
                f"BigQuery: the query would process {estimate / _BYTES_PER_GB:,.3f} GB, more than the "
                f"{maximum_bytes_billed / _BYTES_PER_GB:,.3f} GB limit. Select fewer columns, filter on partition "
                "columns or aggregate.",
                recoverable=True,
            )

    def _bigquery_labels(self, config: RunnableConfig) -> dict[str, str]:
        """Label the job with the node and the run, which BigQuery's job history and billing then show."""
        labels = {"dynamiq_node": self.id, "dynamiq_run": config.run_id}
        return {key: _bigquery_label_value(value) for key, value in labels.items() if value}

    def _bigquery_failure(self, error: Exception) -> ToolExecutionException:
        logger.error(f"Tool {self.name} - {self.id}: BigQuery query failed. Error: {error}")
        return ToolExecutionException(f"BigQuery: {_bigquery_error_message(error)}", recoverable=True)

    def _cancel_bigquery_job(self, job: Any) -> None:
        """Cancel a job the client stopped waiting for: BigQuery's own job timeout may not stop it at once."""
        if job is None:
            return
        try:
            job.cancel(timeout=self.query_timeout_seconds)
        except Exception as e:
            logger.warning(f"Tool {self.name} - {self.id}: failed to cancel BigQuery job {job.job_id}. Error: {e}")


def _bigquery_query_parameters(parameters: dict[str, Any] | list[Any] | None) -> list[Any]:
    """Bind a dict to @name placeholders and a list to ? placeholders, typed by their Python values.

    Raises:
        ToolExecutionException: If a value has no BigQuery scalar type.
    """
    from google.cloud.bigquery import ScalarQueryParameter

    if isinstance(parameters, dict):
        return [
            ScalarQueryParameter(name, _bigquery_parameter_type(f"'{name}'", value), value)
            for name, value in parameters.items()
        ]
    return [
        ScalarQueryParameter(None, _bigquery_parameter_type(str(position), value), value)
        for position, value in enumerate(parameters or [], start=1)
    ]


def _bigquery_parameter_type(parameter: str, value: Any) -> str:
    """The BigQuery type of a parameter's value.

    Raises:
        ToolExecutionException: If the value is None, whose type BigQuery cannot tell from the value, or has no
            BigQuery scalar type, such as a list or a dict.
    """
    if value is None:
        # Bound with a guessed type, a NULL fails against a column of any other type, and `= NULL` is never true.
        raise ToolExecutionException(
            f"BigQuery: parameter {parameter} is null, which cannot be bound. Write NULL or IS NULL into the query.",
            recoverable=True,
        )
    if isinstance(value, bool):
        return "BOOL"
    if isinstance(value, int):
        return "INT64"
    if isinstance(value, float):
        return "FLOAT64"
    if isinstance(value, Decimal):
        # BIGNUMERIC holds any NUMERIC value too, and NUMERIC columns compare with it.
        return "BIGNUMERIC"
    # STRING also coerces to the date and time types.
    if isinstance(value, str):
        return "STRING"
    if isinstance(value, bytes):
        return "BYTES"
    if isinstance(value, datetime):
        return "DATETIME" if value.tzinfo is None else "TIMESTAMP"
    if isinstance(value, date):
        return "DATE"
    if isinstance(value, time):
        return "TIME"
    raise ToolExecutionException(
        f"BigQuery: parameter {parameter} is a {type(value).__name__}, which cannot be bound. Bind a string, number "
        "or boolean, and write lists into the query.",
        recoverable=True,
    )


def _bigquery_label_value(value: Any) -> str:
    """Fit a value to BigQuery's label rules: lowercase letters, digits, underscores and dashes, at most 63."""
    return re.sub(r"[^a-z0-9_-]", "_", str(value).lower())[:_BIGQUERY_LABEL_MAX_LENGTH]


def _bigquery_error_message(error: Exception) -> str:
    """BigQuery's message for a failed request or job, without the request URL and job footer that str() adds."""
    errors = getattr(error, "errors", None)
    if errors and isinstance(errors[0], dict) and errors[0].get("message"):
        return errors[0]["message"]
    return str(error)


def _bigquery_columns(schema: list[Any] | None) -> list[dict[str, str]]:
    """Each result column's name and BigQuery type, with a repeated column's type as ARRAY<type>."""
    return [
        {"name": field.name, "type": f"ARRAY<{field.field_type}>" if field.mode == "REPEATED" else field.field_type}
        for field in schema or []
    ]


def _json_safe(value: Any) -> Any:
    """Converts a cell to a value JSON holds exactly.

    Numbers that a JSON number would round (integers beyond 2**53, Decimals a float cannot hold) become strings,
    as do non-finite floats, dates and times (ISO 8601), durations ([-]HH:MM:SS[.ffffff]) and bytes (base64).
    Structs and arrays are converted item by item, and a set, such as a MySQL SET, becomes a sorted array.
    """
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return value if abs(value) <= _JSON_EXACT_INTEGER_LIMIT else str(value)
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        return "NaN" if math.isnan(value) else ("Infinity" if value > 0 else "-Infinity")
    if isinstance(value, Decimal):
        if not value.is_finite():
            return str(value)
        if value == value.to_integral_value():
            return _json_safe(int(value))
        number = float(value)
        return number if Decimal(repr(number)) == value else str(value)
    if isinstance(value, (date, time)):
        return value.isoformat()
    if isinstance(value, timedelta):
        return _duration(value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return base64.b64encode(value).decode("ascii")
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return [_json_safe(item) for item in sorted(value, key=str)]
    # Such as an INTERVAL, which the client reads as a dateutil relativedelta.
    return str(value)


def _duration(value: timedelta) -> str:
    """A duration as [-]HH:MM:SS[.ffffff], with every hour in HH, as MySQL writes a TIME: a MySQL TIME and a Postgres
    INTERVAL both arrive as a timedelta, whose own text counts days and puts a negative one's sign on its days."""
    sign = "-" if value < timedelta(0) else ""
    seconds, microseconds = divmod(abs(value) // timedelta(microseconds=1), 1_000_000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    fraction = f".{microseconds:06d}" if microseconds else ""
    return f"{sign}{hours:02d}:{minutes:02d}:{seconds:02d}{fraction}"


def _execute(cursor: Any, query: str, params: dict[str, Any] | list[Any] | None) -> None:
    if params is not None:
        cursor.execute(query, params)
    else:
        cursor.execute(query)


def _pages(cursor: Any, rows: int = _OUTPUT_FILE_PAGE_ROWS) -> Iterator[list[Any]]:
    """A DB-API cursor's rows, a page of at most `rows` at a time."""
    while page := cursor.fetchmany(rows):
        yield page


def _column_names(description: Any) -> list[str]:
    """A cursor's column names, each once: a row holds one cell per name, as the rows of the dict cursors do."""
    return list(dict.fromkeys(column[0] for column in description))


def _file_summary(file_format: OutputFileFormat, columns: list[str], written: "_WrittenRows") -> str:
    """What a result file holds, for the model to read instead of the rows: how many rows, their size and format, their
    columns and the file's first lines. It names no path, as the agent that saves the file says where."""
    if written.rows:
        size = _format_size(written.size)
        head = f"Wrote {written.rows:,} {_rows_word(written.rows)} ({size}) as {file_format.label}."
    elif file_format is OutputFileFormat.CSV:
        head = "The query returned no rows, so the CSV file holds only its header."
    else:
        head = "The query returned no rows, so the JSON Lines file is empty."
    lines = [head, f"Columns: {', '.join(columns)}"]
    if written.rows:
        lines += ["The file begins:", *written.first_lines]
    return "\n".join(lines)


def _no_rows_to_write(query: str) -> dict[str, Any]:
    return {"content": f'Query "{query}" executed successfully. It returns no rows, so no file was written.'}


class _WritingLimit(str, Enum):
    """A limit that stops writing a result file before its last row."""

    SIZE = "size"
    TIME = "time"


class _WrittenRows(BaseModel):
    """What a result file holds: its rows, its size in bytes and its first lines; and the limit that stopped the
    writing before the last row, if one did."""

    rows: int
    size: int
    first_lines: list[str]
    stopped_by: _WritingLimit | None = None


def _write_rows(
    file: IO[bytes],
    file_format: OutputFileFormat,
    columns: list[str],
    pages: Iterable[Iterable[Any]],
    max_bytes: int,
    config: RunnableConfig,
    deadline: float | None,
    total_rows: int | None,
) -> _WrittenRows:
    """Writes rows to a file, each line whole, until the next line would take the file past max_bytes or the
    deadline passes between pages.

    A run's cancellation is checked before each page is written.
    """
    if file_format is OutputFileFormat.CSV:
        csv_line = _CsvLines()
        header = csv_line(columns)

        def line_of(row: Any) -> str:
            return csv_line(_csv_cell(row[column]) for column in columns)

    else:
        header = ""

        def line_of(row: Any) -> str:
            return _jsonl_line(columns, row)

    first_lines = [_shown_line(header)] if header else []
    size = len(header.encode())
    if size > max_bytes:
        return _WrittenRows(rows=0, size=0, first_lines=[], stopped_by=_WritingLimit.SIZE)
    file.write(header.encode())
    rows = 0
    for page in pages:
        check_cancellation(config)
        for row in page:
            line = line_of(row)
            data = line.encode()
            if size + len(data) > max_bytes:
                return _WrittenRows(rows=rows, size=size, first_lines=first_lines, stopped_by=_WritingLimit.SIZE)
            file.write(data)
            size += len(data)
            rows += 1
            if rows <= _OUTPUT_FILE_SAMPLE_ROWS:
                first_lines.append(_shown_line(line))
        if total_rows is not None and rows >= total_rows:
            break
        if deadline is not None and monotonic() > deadline:
            return _WrittenRows(rows=rows, size=size, first_lines=first_lines, stopped_by=_WritingLimit.TIME)
    return _WrittenRows(rows=rows, size=size, first_lines=first_lines)


def _jsonl_line(columns: list[str], row: Any) -> str:
    """A row as a line of JSON Lines: one object, its keys the columns, in their order."""
    line = json.dumps(
        {column: _json_safe(row[column]) for column in columns},
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )
    # JSON escapes \n and \r inside strings, but not these, at which str.splitlines() would split a row.
    return (line if line.isascii() else line.translate(_JSONL_LINE_BREAKS)) + "\n"


class _CsvLines:
    """Writes rows as CSV lines (RFC 4180): fields that hold a comma, a quote or a line break are quoted, quotes
    doubled, and each line ends with CRLF."""

    def __init__(self) -> None:
        self._buffer = io.StringIO()
        self._writer = csv.writer(self._buffer, lineterminator="\r\n")

    def __call__(self, cells: Iterable[Any]) -> str:
        self._buffer.seek(0)
        self._buffer.truncate()
        self._writer.writerow(cells)
        return self._buffer.getvalue()


def _csv_cell(value: Any) -> Any:
    """A cell as CSV text holds it: numbers exact, NULL as an empty field, booleans as true and false, arrays and
    objects as JSON, and the rest as JSON Lines writes it."""
    if isinstance(value, Decimal) and value.is_finite():
        return format(value, "f")
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    value = _json_safe(value)
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return value


def _shown_line(line: str) -> str:
    """A line of the file as the summary shows it: without its line break, and cut short if it is long."""
    line = line.rstrip("\r\n")
    cut = _OUTPUT_FILE_SAMPLE_LINE_MAX_CHARS
    return line if len(line) <= cut else f"{line[:cut]} [... {len(line) - cut:,} more characters]"


def _rows_word(count: int) -> str:
    return "row" if count == 1 else "rows"


def _format_size(size: int) -> str:
    """A size in bytes as people read it, such as 512 bytes, 12.3 KiB or 100 MiB."""
    if size < 1024:
        return f"{size:,} {'byte' if size == 1 else 'bytes'}"
    amount = float(size)
    for unit in ("KiB", "MiB", "GiB"):
        amount /= 1024
        if amount < 1024 or unit == "GiB":
            break
    return f"{amount:,.1f}".removesuffix(".0") + f" {unit}"
