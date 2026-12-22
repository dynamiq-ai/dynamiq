import base64
import bisect
import csv
import io
import itertools
import json
import math
import re
import threading
import uuid
import weakref
from collections.abc import Iterable, Iterator
from contextlib import ExitStack, closing
from dataclasses import dataclass, replace
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from enum import Enum
from functools import cache
from pathlib import PurePosixPath, PureWindowsPath
from time import monotonic
from typing import IO, Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from dynamiq.connections import (
    AWSRedshift,
    BigQuery,
    BigQueryOAuth2,
    ClickHouse,
    DatabricksSQL,
    MySQL,
    PostgreSQL,
    Snowflake,
)
from dynamiq.connections.managers import ConnectionManager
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

# The limits of a query on a database that is read-only and limited by default, where the node leaves them unset.
DEFAULT_MAX_ROWS = 1000
DEFAULT_QUERY_TIMEOUT_SECONDS = 60
# How long past its time limit a query may run before the executor kills it, should the server not stop it: on
# ClickHouse a user whose settings profile is read-only may not set the limit at all, and MySQL's stops SELECT
# statements alone.
_KILL_GRACE_SECONDS = 5
# The furthest limits every database takes: PostgreSQL holds a statement to 2,147,483,647 milliseconds at most, about
# 24 days, and ClickHouse's analyzer refuses a query's own LIMIT once the limit setting, a row more than the limit,
# passes 4,294,967,295. A limit past them holds as no limit would.
_LONGEST_TIMEOUT_SECONDS = 2_147_483
_MOST_ROWS = 2**32 - 2
# The shortest time limit every database takes: MariaDB counts one in microseconds, and holds a statement to a limit
# under a microsecond as to none.
_SHORTEST_TIMEOUT_SECONDS = 0.001
# How many connections a kill tries to reach the statement's server with: behind a balancer of two servers that sends
# each connection to either at random, all 8 miss it once in 256 kills.
_KILL_ATTEMPTS = 8
# How often a PostgreSQL or Redshift statement run outside a transaction block is cancelled again, from its time limit
# until it stops, and how many times at most: PgBouncer loses a cancel sent while the client still waits for a server,
# which by default it lets a client do for two minutes, and the server one that comes before the statement does.
_CANCEL_EVERY_SECONDS = 1
_CANCEL_ATTEMPTS = 120
# How long a cancel waits for the server to take it. It goes over a connection of its own, which a server that stopped
# answering leaves waiting, and the answer to a statement that ends meanwhile waits for the cancel.
_CANCEL_TIMEOUT_SECONDS = 5
# MySQL's error for a statement a KILL QUERY stopped, and for a system variable the server doesn't have.
_MYSQL_QUERY_INTERRUPTED = 1317
_MYSQL_UNKNOWN_VARIABLE = 1193
# The ClickHouse settings that hold a query to the limits.
_CLICKHOUSE_LIMIT_SETTINGS = ("readonly", "max_execution_time", "timeout_overflow_mode", "limit")
# The first words of the statements ClickHouse refuses the FORMAT clause after, which clickhouse-connect's stream puts
# after every query but an INSERT, as 24.8 and 25.8 read them: GRANT, REVOKE, SET, USE, SYSTEM, MOVE, DELETE, UPDATE,
# COMMIT and ROLLBACK always, and CREATE, ALTER, DROP and CHECK for a user, role, quota, profile, policy, function,
# named collection, index or grant, and command() runs their other statements as well. KILL, OPTIMIZE and the rest
# take the clause.
_CLICKHOUSE_COMMANDS = frozenset(
    "ALTER CHECK COMMIT CREATE DELETE DROP GRANT MOVE REVOKE ROLLBACK SET SYSTEM UPDATE USE".split()
)
# ClickHouse refuses the clause after a bare SHOW [ROW] POLICIES too, a read whose rows the limit setting still caps.
_CLICKHOUSE_BARE_POLICIES = re.compile(r"\s*SHOW\s+(?:ROW\s+)?POLICIES\s*", re.IGNORECASE | re.ASCII)


@dataclass(frozen=True)
class _Limits:
    """What a query may do: whether it only reads, the most rows it returns and how long it may run, in seconds."""

    read_only: bool
    max_rows: int | None
    timeout: float | None


@dataclass(frozen=True)
class _Dialect:
    """How agents are told to query a database, and the statements that only read there."""

    engine: str
    reads: tuple[str, ...]
    hash_comments: bool
    explore: str
    parameters: str
    examples: str
    rules: str = ""


class _FailedOutsideTransaction(Exception):
    """A statement run outside a transaction block that failed, or that ran past its time limit and was `stopped`:
    anything it committed by then stays."""

    def __init__(self, error: Exception, stopped: bool):
        super().__init__(str(error))
        self.error = error
        self.stopped = stopped


_PERCENT_PARAMETERS = (
    "- parameters: values to bind, a list for %s placeholders or a dict for %(name)s placeholders. With parameters,\n"
    "  write a literal % as %%."
)
_PERCENT_EXAMPLES = """\
- {"query": "SELECT status, COUNT(*) AS orders FROM sales.orders GROUP BY status ORDER BY orders DESC"}
- {"query": "SELECT name, email FROM sales.users WHERE country = %s LIMIT 50", "parameters": ["DE"]}"""
_INTEGER_DIVISION = "- Dividing integers drops the fraction: 7 / 2 is 3, while 1.0 * 7 / 2 is 3.5.\n"

_POSTGRESQL = _Dialect(
    engine="PostgreSQL",
    reads=("SELECT", "WITH", "SHOW", "EXPLAIN", "VALUES", "TABLE"),
    hash_comments=False,
    rules=_INTEGER_DIVISION,
    explore="""- Tables: SELECT c.oid::regclass AS table_name, obj_description(c.oid, 'pg_class') AS comment
  FROM pg_class c WHERE c.relkind IN ('r', 'p', 'v', 'm', 'f') AND NOT c.relispartition
  AND c.relnamespace NOT IN ('pg_catalog'::regnamespace, 'information_schema'::regnamespace)
  AND has_schema_privilege(c.relnamespace, 'USAGE') AND has_any_column_privilege(c.oid, 'SELECT')
- Columns: SELECT quote_ident(attname) AS column_name, format_type(atttypid, atttypmod) AS data_type,
  col_description(attrelid, attnum) AS comment FROM pg_attribute WHERE attrelid = 'sales.orders'::regclass
  AND attnum > 0 AND NOT attisdropped AND has_column_privilege(attrelid, attnum, 'SELECT') ORDER BY attnum""",
    parameters=_PERCENT_PARAMETERS,
    examples=_PERCENT_EXAMPLES,
)
_REDSHIFT = _Dialect(
    engine="Amazon Redshift",
    reads=("SELECT", "WITH", "SHOW", "EXPLAIN"),
    hash_comments=False,
    rules=_INTEGER_DIVISION,
    explore="""- Tables: SELECT table_schema, table_name, remarks FROM svv_tables
  WHERE table_schema NOT IN ('pg_catalog', 'information_schema')
- Columns: SELECT column_name, data_type, remarks FROM svv_columns
  WHERE table_schema = 'sales' AND table_name = 'orders' ORDER BY ordinal_position""",
    parameters=_PERCENT_PARAMETERS,
    examples=_PERCENT_EXAMPLES,
)
_MYSQL = _Dialect(
    engine="MySQL",
    reads=("SELECT", "WITH", "SHOW", "EXPLAIN", "DESCRIBE", "DESC", "TABLE", "VALUES"),
    hash_comments=True,
    explore="""- Tables: SELECT table_schema, table_name, table_comment FROM information_schema.tables
  WHERE table_schema NOT IN ('mysql', 'information_schema', 'performance_schema', 'sys')
  ORDER BY table_schema = DATABASE() DESC, table_schema, table_name
- Columns: SELECT column_name, column_type, column_comment FROM information_schema.columns
  WHERE table_schema = 'sales' AND table_name = 'orders' ORDER BY ordinal_position""",
    parameters=_PERCENT_PARAMETERS,
    examples=_PERCENT_EXAMPLES,
)
_CLICKHOUSE = _Dialect(
    engine="ClickHouse",
    reads=("SELECT", "WITH", "SHOW", "EXPLAIN", "DESCRIBE", "DESC", "EXISTS"),
    hash_comments=True,
    rules="""- Leave out FORMAT: the rows come back as they are.
- A table whose engine is a ReplacingMergeTree or CollapsingMergeTree of any kind may hold a row more than once
  until its parts merge: read it with FINAL, as in FROM sales.orders FINAL.
- Filter on the first columns of a table's sorting key, or on its partition key, so the query reads less.
- uniq, quantile and median are approximate: for exact figures use uniqExact, and quantileExactInclusive, which
  interpolates as PERCENTILE_CONT does.
""",
    explore="""- Tables: SELECT database, name, engine, partition_key, sorting_key, total_rows, comment
  FROM system.tables WHERE database NOT IN ('system', 'INFORMATION_SCHEMA', 'information_schema')
  ORDER BY database = currentDatabase() DESC, database, name
- Columns: SELECT name, type, comment FROM system.columns WHERE database = 'sales' AND table = 'orders'""",
    parameters="- parameters: a dict of values for {name:Type} placeholders, such as WHERE id = {id:UInt64}.",
    examples="""\
- {"query": "SELECT status, count() AS orders FROM sales.orders GROUP BY status ORDER BY orders DESC"}
- {"query": "SELECT name, email FROM sales.users WHERE country = {country:String} LIMIT 50",
   "parameters": {"country": "DE"}}""",
)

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


def _describe_limited(dialect: _Dialect, limits: _Limits) -> str:
    """Tell an agent how to query a database whose queries run within limits."""
    if limits.read_only:
        rules = (
            f"- Only statements that read run, starting with {', '.join(dialect.reads)}.\n"
            "  Anything else is refused: INSERT, UPDATE, DELETE, DDL and the like.\n"
        )
    else:
        rules = "- Any statement runs, DML and DDL included.\n"
    if limits.timeout is not None:
        rules += "- A query that runs too long is stopped: filter, select fewer columns or aggregate.\n"
    if limits.max_rows is not None:
        rules += (
            "- Only the first rows of a large result come back: aggregate (COUNT, SUM, AVG with GROUP BY) and add\n"
            "  LIMIT rather than reading raw rows.\n"
        )
    return (
        f"Runs one SQL query on {dialect.engine} and returns the result rows.\n\n"
        f"Rules:\n- Write {dialect.engine} SQL, one statement per call.\n{rules}{dialect.rules}\n"
        "Exploring the data: a comment, where a table or column has one, describes what it holds.\n"
        f"{dialect.explore}\n\n"
        f"Parameter Guide:\n- query: the SQL to run (required)\n{dialect.parameters}\n\n"
        f"Examples:\n{dialect.examples}"
    )


# The descriptions 0.74 and 0.75 gave the executor, which a node they saved still carries in its YAML.
_RELEASED_DESCRIPTIONS = (
    """Executes SQL queries on multiple database systems including PostgreSQL,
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
- Leverage database-specific features for optimization
- Handle transactions appropriately for data modifications

Parameter Guide:
- query: SQL statement with placeholders to execute (required)
- parameters: dict or list of values to bind to query placeholders (recommended for security)
- Database connection configured at tool initialization

Examples:
- {"query": "SELECT name, email FROM users WHERE status = %s LIMIT 10", "parameters": ["active"]}
- {"query": "SELECT department, COUNT(*) FROM employees GROUP BY department"}
- {"query": "INSERT INTO products (name, price) VALUES (%s, %s)", "parameters": ["Widget", 29.99]}""",
    """Runs a query on Google BigQuery and returns the result rows.

Rules:
- Write BigQuery Standard SQL (GoogleSQL), and name each table in full, in backticks: `project.dataset.table`.
- A dry run first checks how many bytes the query would read, and a query over the limit is refused: select only
  the columns needed, filter on partition columns, and avoid SELECT *.
- Only the first rows of a large result come back: aggregate (COUNT, SUM, AVG with GROUP BY) and add LIMIT rather than
  reading raw rows.
- Only SELECT statements run. Anything else is refused: INSERT, UPDATE, DELETE, MERGE, DDL, and scripts of
  several statements.

Exploring the data:
- Datasets: SELECT schema_name FROM `project`.`region-us`.INFORMATION_SCHEMA.SCHEMATA (with the datasets' region)
- Tables: SELECT table_name, table_type FROM `project.dataset`.INFORMATION_SCHEMA.TABLES
- Columns: SELECT column_name, data_type FROM `project.dataset`.INFORMATION_SCHEMA.COLUMNS WHERE table_name = 'orders'

Parameter Guide:
- query: the SQL to run (required)
- parameters: values to bind, a dict for @name placeholders or a list for ? placeholders. Bind strings, numbers
  and booleans; write lists and NULL (IS NULL to compare) into the query.

Examples:
- {"query": "SELECT status, COUNT(*) AS orders FROM `shop.sales.orders` GROUP BY status ORDER BY orders DESC"}
- {"query": "SELECT name FROM `shop.crm.users` WHERE country = @country LIMIT 50", "parameters": {"country": "DE"}}""",
    """Runs a query on Google BigQuery and returns the result rows.

Rules:
- Write BigQuery Standard SQL (GoogleSQL), and name each table in full, in backticks: `project.dataset.table`.
- A dry run first checks how many bytes the query would read, and a query over the limit is refused: select only
  the columns needed, filter on partition columns, and avoid SELECT *.
- Only the first rows of a large result come back: aggregate (COUNT, SUM, AVG with GROUP BY) and add LIMIT rather than
  reading raw rows.
- Any statement runs, DML, DDL and scripts included.

Exploring the data:
- Datasets: SELECT schema_name FROM `project`.`region-us`.INFORMATION_SCHEMA.SCHEMATA (with the datasets' region)
- Tables: SELECT table_name, table_type FROM `project.dataset`.INFORMATION_SCHEMA.TABLES
- Columns: SELECT column_name, data_type FROM `project.dataset`.INFORMATION_SCHEMA.COLUMNS WHERE table_name = 'orders'

Parameter Guide:
- query: the SQL to run (required)
- parameters: values to bind, a dict for @name placeholders or a list for ? placeholders. Bind strings, numbers
  and booleans; write lists and NULL (IS NULL to compare) into the query.

Examples:
- {"query": "SELECT status, COUNT(*) AS orders FROM `shop.sales.orders` GROUP BY status ORDER BY orders DESC"}
- {"query": "SELECT name FROM `shop.crm.users` WHERE country = @country LIMIT 50", "parameters": {"country": "DE"}}""",
)


@cache
def _default_descriptions() -> frozenset[str]:
    """Every description the executor gives itself, which it may replace with another as its settings change."""
    limited = {
        _describe_limited(dialect, _Limits(read_only, max_rows, timeout))
        for dialect in (_POSTGRESQL, _REDSHIFT, _MYSQL, _CLICKHOUSE)
        for read_only in (False, True)
        for max_rows in (None, DEFAULT_MAX_ROWS)
        for timeout in (None, DEFAULT_QUERY_TIMEOUT_SECONDS)
    }
    current = {DESCRIPTION_SQL, DESCRIPTION_BIGQUERY, DESCRIPTION_BIGQUERY_WRITES_ALLOWED}
    return frozenset(current | limited | set(_RELEASED_DESCRIPTIONS))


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

    A query may run within limits: read-only, returning at most max_rows rows and running for at most
    query_timeout_seconds. They apply on BigQuery and ClickHouse unless the node lifts them, and on PostgreSQL, MySQL
    and Amazon Redshift once the node sets any of them. Snowflake and Databricks run every query as it is: give their
    connections a role that can only read.

    Within limits, each query is a single statement, and none runs that sets limits of its own: MySQL's
    MAX_EXECUTION_TIME and SET_VAR hints, MariaDB's SET STATEMENT ... FOR and ClickHouse's SETTINGS clause are refused.
    On PostgreSQL, Redshift and MySQL it runs on a connection of its own, in a transaction that is read-only and rolled
    back unless writes are allowed, and a read-only query must start with a statement that reads. MySQL's own time limit
    stops SELECT statements alone, so the executor kills any other statement, such as a write or a SHOW ... WHERE, a few
    seconds past it. With writes allowed on PostgreSQL and Redshift, a statement runs to its end, so its whole result is
    read before the rows past the limit are dropped; a CALL or a DO block, which may commit, runs outside a transaction
    block, and so does a statement the server refuses to run in one, such as VACUUM or CREATE INDEX CONCURRENTLY, where
    it is cancelled at the time limit and again every second, for two minutes at most, until it stops; anything it
    committed by then stays. On ClickHouse it runs with the readonly setting and the server's own row and time limits,
    of those the user may set and within the bounds their settings profile sets: a shorter time limit of the profile
    holds, and a user whose profile is readonly = 1 may set only what it marks CHANGEABLE_IN_READONLY, so without a time
    limit it may set, it needs a profile that sets max_execution_time, or readonly = 2, which reads and may set limits.
    On BigQuery, a query runs only after a dry run shows that it is a SELECT, unless writes are allowed, and that it
    reads no more than the connection's maximum_bytes_billed, or 10 GiB when that is unset; the job bills at most that
    much. The limits keep a mistaken or misled query from changing data, but the database user is the boundary: give the
    connection a user that can only read what the tool should.

    With output_file in its input, a query that runs as it always has, or on BigQuery, writes its result to a file
    instead, a page of rows at a time; the output's `files` holds the file, and `content` says what it holds. A result
    that outgrows output_file_max_bytes, or on BigQuery whose pages take longer than 600 seconds to read, saves no
    file: the call fails, saying how many rows were written. Within the limits on PostgreSQL, MySQL, Redshift and
    ClickHouse, output_file is refused.

    Attributes:
        group (Literal[NodeGroup.TOOLS]): The group to which this tool belongs.
        name (str): The name of the tool.
        description (str): A brief description of the tool.
        connection: The connection to the database.
        query (Optional[str]): The SQL statement to execute.
        max_rows (int | None): The most rows a result returns. Unset: 1000 on BigQuery and ClickHouse, no limit
            elsewhere.
        query_timeout_seconds (float | None): How long a query may run. Unset: 60 seconds on BigQuery and ClickHouse,
            no limit elsewhere. On ClickHouse, a shorter limit of the user's settings profile holds.
        writes_allowed (bool | None): Whether statements that change data may run. Unset: no on BigQuery and
            ClickHouse, yes elsewhere.
        output_file_max_bytes (int): The most bytes a result file holds.
        input_schema (SQLInputSchema): The input schema for the tool.
    """

    group: Literal[NodeGroup.TOOLS] = NodeGroup.TOOLS
    action_type: ActionType = ActionType.DATABASE_QUERY
    name: str = "sql-executor"
    description: str = DESCRIPTION_SQL
    connection: PostgreSQL | MySQL | Snowflake | AWSRedshift | DatabricksSQL | BigQuery | BigQueryOAuth2 | ClickHouse
    query: str | None = None
    parameters: dict[str, Any] | list[Any] | None = None
    max_rows: int | None = Field(
        default=None,
        gt=0,
        description=(
            "The most rows a result returns; a result cut short says so. Unset: 1000 on BigQuery and ClickHouse, no "
            "limit on PostgreSQL, MySQL and Redshift. Not applied on Snowflake and Databricks. A result written to a "
            "file is bounded by output_file_max_bytes instead."
        ),
    )
    query_timeout_seconds: float | None = Field(
        default=None,
        gt=0,
        description=(
            "How long a query may run before it is stopped, in seconds. Unset: 60 on BigQuery and ClickHouse, no "
            "limit on PostgreSQL, MySQL and Redshift. On ClickHouse, a shorter limit of the user's settings profile "
            "holds. Not applied on Snowflake and Databricks. Writing a BigQuery result to a file has a deadline of its "
            f"own, {_OUTPUT_FILE_MAX_SECONDS} seconds."
        ),
    )
    writes_allowed: bool | None = Field(
        default=None,
        description=(
            "Whether statements that change data may run, such as DML and DDL. Unset: no on BigQuery and ClickHouse, "
            "yes on PostgreSQL, MySQL and Redshift. Snowflake and Databricks run any statement."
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
    def _describe(self) -> "SQLExecutor":
        """Tell an agent the database's rules, unless the node has a description of its own."""
        if self.description in _default_descriptions():
            self.description = self._default_description()
        return self

    def _default_description(self) -> str:
        limits = self._limits()
        if isinstance(self.connection, (BigQuery, BigQueryOAuth2)):
            return DESCRIPTION_BIGQUERY if limits.read_only else DESCRIPTION_BIGQUERY_WRITES_ALLOWED
        if limits is None:
            return DESCRIPTION_SQL
        return _describe_limited(self._dialect(), limits)

    def _limits(self) -> _Limits | None:
        """The limits a query runs within, or None where it runs as it always has."""
        if isinstance(self.connection, (BigQuery, BigQueryOAuth2, ClickHouse)):
            read_only = not self.writes_allowed
            max_rows = self.max_rows or DEFAULT_MAX_ROWS
            timeout = self.query_timeout_seconds or DEFAULT_QUERY_TIMEOUT_SECONDS
        elif not isinstance(self.connection, (PostgreSQL, AWSRedshift, MySQL)) or (
            self.writes_allowed is None and self.max_rows is None and self.query_timeout_seconds is None
        ):
            return None
        else:
            read_only, max_rows, timeout = self.writes_allowed is False, self.max_rows, self.query_timeout_seconds
        return _Limits(
            read_only=read_only,
            max_rows=None if max_rows is None else min(max_rows, _MOST_ROWS),
            timeout=None if timeout is None else min(max(timeout, _SHORTEST_TIMEOUT_SECONDS), _LONGEST_TIMEOUT_SECONDS),
        )

    def _dialect(self) -> _Dialect:
        if isinstance(self.connection, ClickHouse):
            return _CLICKHOUSE
        if isinstance(self.connection, MySQL):
            return _MYSQL
        if isinstance(self.connection, AWSRedshift):
            return _REDSHIFT
        return _POSTGRESQL

    def init_components(self, connection_manager: ConnectionManager | None = None):
        """Connect at once where queries run as they always have, and on BigQuery, whose client connects to
        nothing yet; elsewhere when a query runs, so a database that can't be reached fails that query, which an
        agent can recover from, rather than the workflow."""
        if isinstance(self.connection, (BigQuery, BigQueryOAuth2)) or self._limits() is None:
            super().init_components(connection_manager)
            return
        self._connection_manager = connection_manager or ConnectionManager()
        # Node's own initialisation, without ConnectionNode's client.
        super(ConnectionNode, self).init_components(self._connection_manager)

    def to_dict(self, **kwargs) -> dict[str, Any]:
        """The node as a dict, without the limits it leaves unset: a release before they could be unset refuses a
        null limit, so a workflow dumped now still loads after a rollback."""
        data = super().to_dict(**kwargs)
        for name in ("writes_allowed", "max_rows", "query_timeout_seconds"):
            if data.get(name) is None:
                data.pop(name, None)
        return data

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
        if isinstance(self.connection, (BigQuery, BigQueryOAuth2)):
            return self._execute_bigquery(query, params, config, input_data.output_file)
        limits = self._limits()
        if limits is not None:
            if input_data.output_file:
                raise ToolExecutionException(
                    f"{self._dialect().engine}: output_file isn't available within the tool's limits. Leave it out "
                    "and aggregate or filter in the query.",
                    recoverable=True,
                )
            return self._execute_limited(query, params, limits)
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

    def _execute_limited(
        self, query: str | None, parameters: dict[str, Any] | list[Any] | None, limits: _Limits
    ) -> dict[str, Any]:
        """Runs one statement within the limits, on PostgreSQL, Redshift, MySQL or ClickHouse.

        Agents get the rows as text in `content`; other callers get them as a list, with `columns` and `truncated`.

        Raises:
            ToolExecutionException: If the query is refused or fails, with a message an agent can act on.
        """
        dialect = self._dialect()
        query = _without_trailing_semicolon(query or "")
        if not query:
            raise ToolExecutionException(f"{dialect.engine}: the query is empty.", recoverable=True)
        _refuse_hints_that_lift_the_limits(query, dialect)
        if limits.read_only:
            _refuse_unless_it_reads(query, dialect)
        try:
            if isinstance(self.connection, ClickHouse):
                columns, rows = self._query_clickhouse(query, parameters, limits)
            elif isinstance(self.connection, MySQL):
                columns, rows = self._query_mysql(query, parameters, limits)
            else:
                columns, rows = self._query_postgresql(query, parameters, limits)
        except ToolExecutionException:
            raise
        except Exception as e:
            logger.error(f"Tool {self.name} - {self.id}: {dialect.engine} query failed. Error: {e}")
            raise ToolExecutionException(
                f"{dialect.engine}: {_limited_error_message(e, limits)}", recoverable=True
            ) from e

        truncated = limits.max_rows is not None and len(rows) > limits.max_rows
        rows = rows[: limits.max_rows] if truncated else rows
        records = [[_json_safe(value) for value in row] for row in rows]
        if self.is_optimized_for_agents:
            # A read that returns no rows may come back without its columns too: psycopg's stream() names them
            # only with a first row.
            if not columns and not limits.read_only:
                return {"content": f'Query "{query}" executed successfully. No results returned.'}
            content = _format_table(columns, records) if records else "The query returned no rows."
            if truncated:
                content += (
                    f"\n\nShowing the first {len(records)} rows; the query returned more. To cover the rest, aggregate "
                    "or filter in the query."
                )
            return {"content": content}
        return {
            "content": [dict(zip(columns, record)) for record in records],
            "columns": columns,
            "truncated": truncated,
        }

    def _connect_for_query(self) -> Any:
        """A connection of the query's own, which the caller closes, so queries an agent runs at once don't wait for
        each other, and what a query leaves on its session goes with it. Behind a pooler in transaction mode, such as
        PgBouncer, the server's session outlives the connection, and with it a session-level advisory lock the query
        took, or a setting it committed where writes are allowed.

        Raises:
            ToolExecutionException: If the connection names an SSH tunnel, or can't connect.
        """
        engine = self._dialect().engine
        if getattr(self.connection, "ssh_tunnel", None):
            raise ToolExecutionException(
                f"{engine}: this connection reaches the database through an SSH tunnel, which the SQL tool doesn't "
                "support. Connect to the database directly.",
                recoverable=True,
            )
        try:
            return self.connection.connect()
        except Exception as e:
            logger.error(f"Tool {self.name} - {self.id}: failed to connect to {engine}. Error: {e}")
            raise ToolExecutionException(f"{engine}: couldn't connect to the database. {e}", recoverable=True) from e

    def _query_postgresql(
        self, query: str, parameters: dict[str, Any] | list[Any] | None, limits: _Limits
    ) -> tuple[list[str], list[tuple]]:
        """Runs one statement on PostgreSQL or Redshift in a transaction of its own, rolled back unless writes are
        allowed, and returns its columns and up to one row more than the limit. Where writes are allowed, a CALL or a
        DO block runs outside a transaction block, as a procedure may commit, and so does a statement the server
        refuses to run in one, such as VACUUM or CREATE INDEX CONCURRENTLY.

        Raises:
            _FailedOutsideTransaction: If a statement run outside a transaction block failed, or ran past the time limit
                and was cancelled.
        """
        from psycopg import errors
        from psycopg.rows import tuple_row

        connection = self._connect_for_query()
        started = monotonic()
        try:
            # Where writes are allowed, the server's default rather than READ WRITE, which a hot standby refuses to
            # begin, even to read.
            connection.read_only = True if limits.read_only else None
            if _first_word(query, hash_comments=False) in ("CALL", "DO"):
                # The server would refuse a procedure that commits only once it got there, after work a second run
                # outside one would do again, with only the time the first left.
                return self._query_postgresql_outside_transaction(connection, query, parameters, limits, started)
            try:
                with connection.transaction(force_rollback=limits.read_only):
                    cursor = connection.cursor(row_factory=tuple_row)
                    if limits.timeout is not None:
                        cursor.execute(f"SET LOCAL statement_timeout = {math.ceil(limits.timeout * 1000)}")
                    if limits.read_only:
                        # stream() reads rows as they come and always uses the extended protocol, which runs a single
                        # statement. It needs a statement that returns rows, as every one that reads does.
                        with closing(cursor.stream(query, parameters)) as stream:
                            rows = list(itertools.islice(stream, _rows_to_read(limits)))
                            return [column.name for column in cursor.description or []], rows
                    # In a pipeline psycopg sends every query by the extended protocol too: of several statements, a
                    # SET or a COMMIT would lift the time limit for the rest, or end the transaction.
                    with connection.pipeline():
                        cursor.execute(query, parameters)
                    return _postgresql_rows(cursor, limits)
            except errors.Error as e:
                if limits.read_only or not _refused_in_a_transaction(e):
                    raise
            return self._query_postgresql_outside_transaction(connection, query, parameters, limits, started)
        finally:
            connection.close()

    def _query_postgresql_outside_transaction(
        self,
        connection: Any,
        query: str,
        parameters: dict[str, Any] | list[Any] | None,
        limits: _Limits,
        started: float,
    ) -> tuple[list[str], list[tuple]]:
        """Runs, outside a transaction block, a procedure, or a statement the server refused to run in one and rolled
        back, and cancels it at the time limit counted from `started`. A statement_timeout of the session would outlive
        the query on a server that a pooler in transaction mode, such as PgBouncer, shares with other clients, and might
        not even reach the server that runs it.

        Raises:
            _FailedOutsideTransaction: If it failed, or ran past the time limit and was cancelled.
        """
        from psycopg import errors
        from psycopg.rows import tuple_row

        cursor = connection.cursor(row_factory=tuple_row)
        cancelled = threading.Event()
        ended = threading.Event()
        canceller = None
        if limits.timeout is not None:
            canceller = threading.Thread(
                target=self._cancel_postgresql_statement,
                args=(connection, started + limits.timeout, ended, cancelled),
                daemon=True,
            )
            canceller.start()
        try:
            with connection.pipeline():
                cursor.execute(query, parameters)
            return _postgresql_rows(cursor, limits)
        except Exception as e:
            # Redshift words a cancel its own way, and documents no SQLSTATE for it.
            stopped = cancelled.is_set() and (isinstance(e, errors.QueryCanceled) or "on user's request" in str(e))
            raise _FailedOutsideTransaction(e, stopped) from e
        finally:
            ended.set()
            # libpq reads the connection as a cancel starts: one under way must end before the connection closes.
            if canceller is not None:
                canceller.join()

    def _cancel_postgresql_statement(
        self, connection: Any, deadline: float, ended: threading.Event, cancelled: threading.Event
    ) -> None:
        """From another thread, cancel the statement a PostgreSQL or Redshift connection runs once `deadline` passes,
        and again every _CANCEL_EVERY_SECONDS until it has `ended`, _CANCEL_ATTEMPTS times at most. A cancel that fails
        is logged, once, and sent again."""
        if ended.wait(max(deadline - monotonic(), 0)):
            return
        cancelled.set()
        failed = False
        for _ in range(_CANCEL_ATTEMPTS):
            try:
                connection.cancel_safe(timeout=_CANCEL_TIMEOUT_SECONDS)
            except Exception as e:
                if not failed:
                    logger.warning(
                        f"Tool {self.name} - {self.id}: failed to cancel a statement past its time limit. Error: {e}"
                    )
                    failed = True
            if ended.wait(_CANCEL_EVERY_SECONDS):
                return
        logger.warning(
            f"Tool {self.name} - {self.id}: a statement ran on past its time limit: {_CANCEL_ATTEMPTS} cancels didn't "
            "stop it."
        )

    def _query_mysql(
        self, query: str, parameters: dict[str, Any] | list[Any] | None, limits: _Limits
    ) -> tuple[list[str], list[tuple]]:
        """Runs one statement on MySQL or MariaDB in a transaction of its own, read-only unless writes are allowed,
        and returns its columns and up to one row more than the limit.

        Raises:
            TimeoutError: If the statement ran past the time limit and the grace after it, and was killed.
        """
        connection = self._connect_for_query()
        kill_after = killer = None
        killed = threading.Event()
        try:
            cursor = connection.cursor()
            if limits.read_only:
                # A statement that commits implicitly, such as DDL, would end a read-only transaction and run.
                cursor.execute("SET SESSION TRANSACTION READ ONLY")
            if limits.timeout is not None:
                if "mariadb" in connection.get_server_info().lower():
                    cursor.execute("SET SESSION max_statement_time = %s", (limits.timeout,))
                else:
                    cursor.execute("SET SESSION max_execution_time = %s", (math.ceil(limits.timeout * 1000),))
                    # MySQL's own limit stops SELECT statements alone: a write, or a SHOW ... WHERE whose condition
                    # calls SLEEP(), runs on unless it is killed, on the server that runs it.
                    server = _mysql_server(cursor)
                    kill_after = None if server is None else limits.timeout + _KILL_GRACE_SECONDS
            if limits.max_rows is not None:
                cursor.execute("SET SESSION sql_select_limit = %s", (limits.max_rows + 1,))
            cursor.execute("START TRANSACTION READ ONLY" if limits.read_only else "START TRANSACTION")
            if kill_after is not None:
                timer = threading.Timer(
                    kill_after, self._kill_mysql_statement, (connection.connection_id, server, killed)
                )
                timer.daemon = True
                timer.start()
                # Named the killer once it runs: one that never started can't be waited for.
                killer = timer
            if parameters is not None:
                cursor.execute(query, parameters)
            else:
                cursor.execute(query)
            columns = [column[0] for column in cursor.description or []]
            rows = []
            if columns:
                rows = cursor.fetchall() if limits.max_rows is None else cursor.fetchmany(limits.max_rows + 1)
            if not limits.read_only:
                if connection.unread_result:
                    cursor.fetchall()
                # A kill landing in the commit would fail a write that may have committed, and MySQL drops one that
                # lands between statements at the next: so a kill under way lands before the commit starts.
                _stop_killer(killer)
                connection.commit()
        except Exception as e:
            if killed.is_set() and getattr(e, "errno", None) == _MYSQL_QUERY_INTERRUPTED:
                raise TimeoutError("the statement ran past its time limit and was killed") from e
            raise
        finally:
            _stop_killer(killer)
            # A query with a LIMIT of its own may leave rows unread, which a polite close would wait to read.
            if connection.unread_result:
                connection.shutdown()
            else:
                connection.close()
        return columns, rows

    def _kill_mysql_statement(self, thread_id: int, server: tuple[str, str], killed: threading.Event) -> None:
        """Stop a MySQL statement past its time limit, from a connection of its own, on the server that runs it.
        Behind a balancer or a proxy, such as ProxySQL, that spreads connections over several servers, the kill's
        connection may reach another, where the statement's id may name someone else's session: it connects again
        until one reaches the statement's server, _KILL_ATTEMPTS times at most, and kills only from that one. A user
        may stop its own statements, so a refusal, or a server that can't be reached, is logged and left."""
        try:
            for _ in range(_KILL_ATTEMPTS):
                connection = self.connection.connect()
                try:
                    cursor = connection.cursor()
                    if _mysql_server(cursor) == server:
                        killed.set()
                        cursor.execute("KILL QUERY %s", (thread_id,))
                        return
                finally:
                    connection.close()
            logger.warning(
                f"Tool {self.name} - {self.id}: did not kill MySQL statement {thread_id}: each of the kill's "
                f"{_KILL_ATTEMPTS} connections reached another server."
            )
        except Exception as e:
            logger.warning(f"Tool {self.name} - {self.id}: failed to kill MySQL statement {thread_id}. Error: {e}")

    def _clickhouse_client(self) -> Any:
        """The client for the connection, made when a query first needs it and shared by the runs that use the
        connection.

        Raises:
            ToolExecutionException: If it can't connect.
        """
        if self.client is None:
            manager = self._connection_manager or ConnectionManager()
            try:
                self.client = manager.get_connection_client(connection=self.connection, init_type=self.CLIENT_INIT_TYPE)
            except Exception as e:
                logger.error(f"Tool {self.name} - {self.id}: failed to connect to ClickHouse. Error: {e}")
                raise ToolExecutionException(f"ClickHouse: couldn't connect. {e}", recoverable=True) from e
        return self.client

    def _query_clickhouse(
        self, query: str, parameters: dict[str, Any] | list[Any] | None, limits: _Limits
    ) -> tuple[list[str], list[tuple]]:
        """Runs one statement on ClickHouse within the limits, and returns its columns and up to one row more than
        the limit. clickhouse-connect's stream sends a query with FORMAT Native after it, which ClickHouse refuses
        after a statement such as GRANT, SET, SYSTEM or DELETE: so a statement that starts with one of them goes
        through command(), with the same settings and kill. Its first word is read as the read-only check reads it,
        so no read leaves the stream and its row limit but a bare SHOW [ROW] POLICIES, which ClickHouse refuses the
        clause after too and still holds to the limit setting.

        Raises:
            ToolExecutionException: If the user may not set the time limit and its settings profile sets none: a
                query could then run without end, and closing its response reads the rest of it first. Also if a
                read-only query can't be held to reading, or the profile fixes timeout_overflow_mode = 'break'.
        """
        client = self._clickhouse_client()
        settings, time_limit = _clickhouse_settings(client, limits)
        if limits.timeout is not None and time_limit is None:
            raise ToolExecutionException(
                "ClickHouse: the connection's user may not set a time limit, and its settings profile sets none, so a "
                "query could run without end. Give the user a settings profile with readonly = 2, which reads and "
                "may set limits, or one that sets max_execution_time.",
                recoverable=True,
            )
        query_id = str(uuid.uuid4())
        settings["query_id"] = query_id
        killer = None
        if limits.timeout is not None:
            killer = threading.Timer(limits.timeout + _KILL_GRACE_SECONDS, _kill_clickhouse_query, (client, query_id))
            killer.daemon = True
            killer.start()
        try:
            if _first_word(
                query, _CLICKHOUSE.hash_comments
            ) in _CLICKHOUSE_COMMANDS or _CLICKHOUSE_BARE_POLICIES.fullmatch(query):
                return _clickhouse_command_output(client.command(query, parameters=parameters, settings=settings))
            with ExitStack() as stack:
                stream = stack.enter_context(
                    client.query_row_block_stream(
                        query,
                        parameters=parameters,
                        settings=settings,
                        # As text rather than bytes padded with NUL.
                        query_formats={"FixedString": "string"},
                    )
                )
                columns = list(stream.source.column_names)
                rows: list[tuple] = []
                for block in stream:
                    rows.extend(block)
                    if limits.max_rows is not None and len(rows) > limits.max_rows:
                        if "limit" not in settings:
                            # Closing the response reads the rest of it first, which a server holding the query to
                            # no row limit sends until the query stops, at its time limit if the kill is refused: so
                            # the rows return at once, and the response closes after.
                            _kill_clickhouse_query(client, query_id)
                            threading.Thread(target=stack.pop_all().close, daemon=True).start()
                        break
        except Exception as e:
            if time_limit is not None and "timeout_exceeded" in str(e).lower():
                # The server stopped it at its own time limit, which may be the profile's rather than the tool's.
                logger.error(f"Tool {self.name} - {self.id}: ClickHouse query failed. Error: {e}")
                stopped_by = replace(limits, timeout=time_limit)
                raise ToolExecutionException(
                    f"ClickHouse: {_limited_error_message(e, stopped_by)}", recoverable=True
                ) from e
            raise
        finally:
            if killer is not None:
                killer.cancel()
        return columns, rows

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

        limits = self._limits()
        timeout = limits.timeout
        if not query:
            raise ToolExecutionException("BigQuery: the query is empty.", recoverable=True)
        query_parameters = _bigquery_query_parameters(parameters)
        maximum_bytes_billed = self.connection.maximum_bytes_billed or BIGQUERY_DEFAULT_MAXIMUM_BYTES_BILLED

        # A cached result would report no bytes processed.
        dry_run_config = QueryJobConfig(dry_run=True, use_query_cache=False, query_parameters=query_parameters)
        try:
            dry_run = self.client.query(query, job_config=dry_run_config, timeout=timeout)
        except Exception as e:
            raise self._bigquery_failure(e) from e
        self._check_bigquery_dry_run(dry_run, maximum_bytes_billed, limits.read_only)

        job_config = QueryJobConfig(
            maximum_bytes_billed=maximum_bytes_billed,
            job_timeout_ms=math.ceil(timeout * 1000),
            labels=self._bigquery_labels(config),
            query_parameters=query_parameters,
        )
        job = None
        try:
            job = self.client.query(query, job_config=job_config, timeout=timeout)
            if output_file:
                rows = job.result(timeout=timeout, page_size=_BIGQUERY_PAGE_ROWS)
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
            rows = job.result(timeout=timeout, max_results=limits.max_rows)
            records = [{name: _json_safe(value) for name, value in row.items()} for row in rows]
        except (CanceledException, ToolExecutionException):
            raise
        except TimeoutError as e:
            self._cancel_bigquery_job(job, timeout)
            raise ToolExecutionException(
                f"BigQuery: the query did not finish within {timeout:g} seconds and was cancelled. "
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

    def _check_bigquery_dry_run(self, dry_run: Any, maximum_bytes_billed: int, read_only: bool) -> None:
        """Refuse a query that is not a SELECT, unless writes are allowed, or that would read more than the limit.

        Raises:
            ToolExecutionException: If the query is refused.
        """
        statement_type = dry_run.statement_type
        if read_only and statement_type != _BIGQUERY_SELECT_STATEMENT_TYPE:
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
        from google.api_core.exceptions import Unauthorized
        from google.auth.exceptions import RefreshError

        logger.error(f"Tool {self.name} - {self.id}: BigQuery query failed. Error: {error}")
        if not isinstance(error, (Unauthorized, RefreshError)):
            return ToolExecutionException(f"BigQuery: {_bigquery_error_message(error)}", recoverable=True)
        # Every query fails the same way until someone acts, so the agent hears to stop rather than retry. It stays
        # recoverable: an unrecoverable error would end the agent's whole run.
        if isinstance(self.connection, BigQueryOAuth2):
            message = (
                "Google refused the sign-in this connection uses, which has expired or was revoked, so every query "
                "would fail now. Tell the person; if their next request is refused too, they connect BigQuery again."
            )
        else:
            message = (
                "Google refused this connection's service account key, which may have been deleted or disabled, so "
                "every query would fail. Tell the person to connect BigQuery again with a working key."
            )
        return ToolExecutionException(f"BigQuery: {message}", recoverable=True)

    def _cancel_bigquery_job(self, job: Any, timeout: float) -> None:
        """Cancel a job the client stopped waiting for: BigQuery's own job timeout may not stop it at once."""
        if job is None:
            return
        try:
            job.cancel(timeout=timeout)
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


# Comments MySQL and MariaDB run what they hold of: /*!80000 ... */ on both, /*M! ... */ on MariaDB alone.
_EXECUTABLE_COMMENTS = ("/*!", "/*M!")
# What MySQL and MariaDB skip of a query: its comments, but for what an executable comment holds, which they run.
# -- starts a comment before a space or a control character. A comment that never ends, which they refuse, runs to
# the end of the query: looking for its end anew from each /* would take time growing with the square of its length.
_MYSQL_COMMENT = re.compile(r"/\*M?!\d*|\*/|/\*.*?(?:\*/|\Z)|#[^\n]*|--(?=[\s\x00-\x1f\x7f])[^\n]*", re.DOTALL)


def _without_trailing_semicolon(query: str) -> str:
    """The query without the semicolon that may end it, which a single statement doesn't need."""
    query = query.strip()
    return query[:-1].rstrip() if query.endswith(";") else query


def _first_word(query: str, hash_comments: bool) -> str | None:
    """The query's first word, upper-cased, after whitespace and comments; "(" for a query that starts with one; or
    None for a query that starts any other way, or with a comment databases may read differently: one that doesn't
    end, holds another, runs what it holds (MySQL's /*! ... */ and MariaDB's /*M! ... */), or is a line comment
    with a carriage return inside, which ends it on PostgreSQL but not on MySQL, MariaDB or ClickHouse."""
    position, length = 0, len(query)
    while position < length:
        if query[position].isspace():
            position += 1
        elif query.startswith("--", position) or (hash_comments and query[position] == "#"):
            end = query.find("\n", position)
            end = length if end < 0 else end
            # A carriage return before the line feed, as Windows ends a line, ends the comment everywhere alike.
            if "\r" in query[position:end].rstrip("\r"):
                return None
            position = end + 1
        elif query.startswith("/*", position):
            end = query.find("*/", position + 2)
            if end < 0 or query.startswith(_EXECUTABLE_COMMENTS, position) or "/*" in query[position + 2 : end]:
                return None
            position = end + 2
        else:
            break
    if query.startswith("(", position):
        return "("
    word = re.match(r"[A-Za-z]+", query[position:])
    return word.group(0).upper() if word else None


def _refuse_unless_it_reads(query: str, dialect: _Dialect) -> None:
    """Refuse a read-only query that starts with a statement that may write.

    A read-only transaction doesn't stop everything that writes: on Redshift a statement can make the transaction
    writable again, TRUNCATE commits it and UNLOAD writes to S3; on MySQL FLUSH and SET GLOBAL run; on ClickHouse
    BACKUP ignores readonly; and on PostgreSQL COPY ... TO PROGRAM reads within it. So a read-only query must start
    with a statement that only reads.

    Raises:
        ToolExecutionException: If the query starts any other way, or writes a file from MySQL.
    """
    first = _first_word(query, dialect.hash_comments)
    if first != "(" and first not in dialect.reads:
        raise ToolExecutionException(
            f"{dialect.engine}: only statements that read run, starting with {', '.join(dialect.reads)} "
            f"(got {first or 'something else'}).",
            recoverable=True,
        )
    if dialect is not _MYSQL:
        return
    # What one holds is code, which may write a file however its words are spaced: INTO /*!50000OUTFILE*/.
    if any(comment in query for comment in _EXECUTABLE_COMMENTS):
        raise ToolExecutionException(
            "MySQL: only statements that read run, without executable comments (/*! ... */), which run what they "
            "hold.",
            recoverable=True,
        )
    # A comment between INTO and OUTFILE separates them as a space does.
    if re.search(r"\b(OUTFILE|DUMPFILE)\b", query, re.IGNORECASE):
        raise ToolExecutionException(
            "MySQL: only statements that read run, and INTO OUTFILE or INTO DUMPFILE writes a file.", recoverable=True
        )


def _refuse_hints_that_lift_the_limits(query: str, dialect: _Dialect) -> None:
    """Refuse a query that would lift its own limits. On MySQL, optimizer hints: MAX_EXECUTION_TIME sets a statement's
    time limit over the session's, and SET_VAR sets a variable for the statement, its time and row limits among them;
    and MariaDB's SET STATEMENT ... FOR, which does the same. On ClickHouse, a SETTINGS clause, which a user who may
    change settings (readonly = 2, or writes allowed) would otherwise set its time and row limits with.

    Raises:
        ToolExecutionException: If the query does.
    """
    if dialect is _CLICKHOUSE and _clickhouse_sets_settings(query):
        raise ToolExecutionException(
            "ClickHouse: a query may not set settings of its own (SETTINGS name = value), which could lift its "
            "limits: leave the SETTINGS clause out.",
            recoverable=True,
        )
    if dialect is not _MYSQL:
        return
    # A hint ends at the first */ after it, so what opens one in a string or a quoted name and never ends is none. No
    # hint ends past the query's last */: the search stops there, or it would look for an end anew from each /*+ that
    # has none, in time growing with the square of the query's length.
    for hint in re.findall(r"/\*\+(.*?)\*/", query[: query.rfind("*/") + 2], re.DOTALL):
        if re.search(r"\b(MAX_EXECUTION_TIME|SET_VAR)\b", hint, re.IGNORECASE):
            raise ToolExecutionException(
                "MySQL: optimizer hints that set a time limit or a variable (MAX_EXECUTION_TIME, SET_VAR) are "
                "refused: leave them out.",
                recoverable=True,
            )
    if re.match(r"\s*SET\s+STATEMENT\b", _MYSQL_COMMENT.sub(" ", query), re.IGNORECASE):
        raise ToolExecutionException(
            "MySQL: SET STATEMENT ... FOR, which sets variables for a statement, its limits among them, is refused: "
            "run the statement alone.",
            recoverable=True,
        )


# ClickHouse's word characters. A name starts with one or with $, and may hold $ too; a number holds none.
_CLICKHOUSE_WORD_CHARACTERS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_")
_CLICKHOUSE_WORD = re.compile(r"[0-9][A-Za-z0-9_]*|[A-Za-z0-9_$]+")
_CLICKHOUSE_NAME_PART = re.compile(r"[A-Za-z0-9_$]+")
# What ClickHouse skips as whitespace, for a query pasted from a word processor, beyond what str.isspace() takes. That
# takes a few characters more, which ClickHouse can't read at all, so it refuses a query that holds one.
_CLICKHOUSE_SPACES = frozenset("᠎​‌‍⁠﻿")
# From 24.8, ‘’ around a string and “” around a name, with no escapes; before, a query that holds one is refused.
_CLICKHOUSE_UNICODE_QUOTES = {"‘": ("’", "'"), "“": ("”", "name")}


def _clickhouse_sets_settings(query: str) -> bool:
    """Whether a ClickHouse query has a SETTINGS clause, as any release from 23.3 on reads it. From 25.8 a heredoc's
    tag holds a name's characters alone, where earlier releases take any, so each may read a heredoc where the other
    reads names around a clause: the query is read both ways."""
    tags = _clickhouse_tags(query)
    return any(
        token.upper() == "SETTINGS" and _clickhouse_names_a_setting(tokens, index + 1)
        for tokens in (_clickhouse_tokens(query, tags, any_tag=False), _clickhouse_tokens(query, tags, any_tag=True))
        for index, token in enumerate(tokens)
    )


def _clickhouse_names_a_setting(tokens: list[str], start: int) -> bool:
    """Whether the tokens from start are a setting's name, then =. A custom setting's name may be compound, its parts
    joined by dots, and hold $; after a dot, ClickHouse reads a word that starts with a digit, such as 1b, as a name."""
    for position in range(start, len(tokens) - 1, 2):
        if not _CLICKHOUSE_NAME_PART.fullmatch(tokens[position]):
            return False
        if tokens[position + 1] == "=":
            return True
        if tokens[position + 1] != ".":
            return False
    return False


def _clickhouse_tags(query: str) -> dict[str, list[int]]:
    """Where each $tag$ of a query starts, by tag, in order: a heredoc's tag runs from a $ to the next, so each comes
    again only from a $ to the next. Looking for a tag anew from each $ would take time growing with the square of the
    query's length."""
    dollars = [position for position, char in enumerate(query) if char == "$"]
    tags: dict[str, list[int]] = {}
    for start, end in zip(dollars, dollars[1:]):
        tags.setdefault(query[start : end + 1], []).append(start)
    return tags


def _clickhouse_tokens(query: str, tags: dict[str, list[int]], any_tag: bool) -> list[str]:
    """A ClickHouse query's tokens as ClickHouse's lexer reads them, each string and heredoc as ' and each quoted name
    as "name": they and comments, which nest, hide the words they hold, so a quote in a comment opens no string."""
    tokens: list[str] = []
    position, length = 0, len(query)
    while position < length:
        char = query[position]
        if char.isspace() or char in _CLICKHOUSE_SPACES:
            position += 1
        elif char == "#" or query.startswith(("--", "//"), position):
            end = query.find("\n", position)
            position = length if end < 0 else end + 1
        elif query.startswith("/*", position):
            depth, position = 1, position + 2
            while depth and position < length:
                if query.startswith("/*", position):
                    depth, position = depth + 1, position + 2
                elif query.startswith("*/", position):
                    depth, position = depth - 1, position + 2
                else:
                    position += 1
        elif char in "'\"`":
            # A backslash escapes the character after it, and a doubled quote stands for itself.
            end = position + 1
            while end < length and not (query[end] == char and not query.startswith(char, end + 1)):
                end += 2 if query[end] == "\\" or query[end] == char else 1
            # A string can't be a setting's name, a quoted identifier can.
            tokens.append(char if char == "'" else "name")
            position = end + 1
        elif char in _CLICKHOUSE_UNICODE_QUOTES:
            closing, token = _CLICKHOUSE_UNICODE_QUOTES[char]
            end = query.find(closing, position + 1)
            tokens.append(token)
            position = length if end < 0 else end + 1
        elif char == "$" and (end := _clickhouse_heredoc_end(query, position, tags, any_tag)) is not None:
            tokens.append("'")
            position = end
        elif char == "$" and query[position + 1 : position + 2] not in _CLICKHOUSE_WORD_CHARACTERS:
            tokens.append(char)
            position += 1
        elif word := _CLICKHOUSE_WORD.match(query, position):
            tokens.append(word.group())
            position = word.end()
        else:
            tokens.append(char)
            position += 1
    return tokens


def _clickhouse_heredoc_end(query: str, start: int, tags: dict[str, list[int]], any_tag: bool) -> int | None:
    """Where a heredoc opening at start ends. ClickHouse reads $tag$...$tag$ as a string, its tag running to the next
    $, only where the tag comes again after it; and from 25.8, as any_tag off reads it, only where the tag holds a
    name's characters alone."""
    tag_end = query.find("$", start + 1)
    if tag_end < 0 or not (any_tag or _CLICKHOUSE_WORD_CHARACTERS.issuperset(query[start + 1 : tag_end])):
        return None
    tag = query[start : tag_end + 1]
    starts = tags[tag]
    again = bisect.bisect_right(starts, tag_end)
    return None if again == len(starts) else starts[again] + len(tag)


def _limited_error_message(error: Exception, limits: _Limits) -> str:
    """A database's message for a failed query, with what the agent can do about the common cases."""
    if isinstance(error, _FailedOutsideTransaction):
        if error.stopped:
            return (
                f"the query ran longer than {limits.timeout:g} seconds and was stopped. It ran outside a transaction "
                "block, so anything it committed by then stays: check what it changed before running it again."
            )
        # Outside a transaction block no SET LOCAL replaces the server's own statement_timeout, and only the tool's
        # cancel is the time limit.
        return (
            "the query ran outside a transaction block, so anything it committed before this error stays: check what "
            f"it changed before running it again. {_limited_error_message(error.error, replace(limits, timeout=None))}"
        )
    message = str(error).strip() or f"the query failed ({type(error).__name__})"
    lowered = message.lower()
    if limits.timeout is not None and (
        isinstance(error, TimeoutError)
        or "statement timeout" in lowered
        # Redshift cancels a query past its statement_timeout as its user would.
        or "on user's request" in lowered
        or "maximum statement execution time exceeded" in lowered
        or "max_statement_time exceeded" in lowered
        or "timeout_exceeded" in lowered
        or "query_was_cancelled" in lowered
    ):
        return (
            f"the query ran longer than {limits.timeout:g} seconds and was stopped. Make it read less: filter, select "
            "fewer columns or aggregate."
        )
    if "setting in readonly mode" in lowered:
        return f"only statements that read run, and they can't change settings: leave out SETTINGS. {message}"
    if "read-only transaction" in lowered or "read only transaction" in lowered or "(readonly)" in lowered:
        return f"only statements that read run. {message}"
    if "multiple commands into a prepared statement" in lowered or "multi-statements are not allowed" in lowered:
        return f"run one statement per call. {message}"
    return message


def _format_table(columns: list[str], rows: list[list[Any]]) -> str:
    """Rows as text for an agent, each column on a line of its own, keeping columns that share a name."""
    return "\n\n".join(
        f"Row {number}\n" + "\n".join(f"{column}: {value}" for column, value in zip(columns, row))
        for number, row in enumerate(rows, start=1)
    )


def _mysql_server(cursor: Any) -> tuple[str, str] | None:
    """The server a MySQL connection reached, by its @@server_uuid and @@hostname: a server's uuid tells it from
    another, unless it was cloned with its data directory, which its hostname then does. None for a server without
    @@server_uuid, which can't be told from another."""
    try:
        cursor.execute("SELECT @@server_uuid, @@hostname")
    except Exception as e:
        if getattr(e, "errno", None) == _MYSQL_UNKNOWN_VARIABLE:
            return None
        raise
    ((server_uuid, hostname),) = cursor.fetchall()
    return server_uuid, hostname


def _refused_in_a_transaction(error: Exception) -> bool:
    """Whether PostgreSQL or Redshift refused the statement itself because it can't run in a transaction block, as
    VACUUM can't: they refuse it before it does anything, but for a ddl_command_start event trigger, which runs first
    and whose writes the refusal rolls back. A refusal with a context came from a function the statement called, which
    may have done work by then. PostgreSQL may word it in another language, and Redshift gives it no SQLSTATE of its
    own: its words end the message, which a value quoted in the message, or held in its detail, doesn't.
    """
    diag = getattr(error, "diag", None)
    if diag is None or diag.context is not None:
        return False
    return getattr(error, "sqlstate", None) == "25001" or (diag.message_primary or "").endswith(
        "cannot run inside a transaction block"
    )


def _rows_to_read(limits: _Limits) -> int | None:
    """How many rows of a result to read: one past the limit says there are more."""
    return None if limits.max_rows is None else limits.max_rows + 1


def _postgresql_rows(cursor: Any, limits: _Limits) -> tuple[list[str], list[tuple]]:
    """The columns and the rows to read of a statement a psycopg cursor ran, which may return none."""
    columns = [column.name for column in cursor.description or []]
    if not columns:
        return columns, []
    count = _rows_to_read(limits)
    return columns, cursor.fetchall() if count is None else cursor.fetchmany(count)


def _stop_killer(killer: threading.Timer | None) -> None:
    """Stop a killer that hasn't fired, and wait for one that has to finish."""
    if killer is not None:
        killer.cancel()
        killer.join()


def _clickhouse_settings(client: Any, limits: _Limits) -> tuple[dict[str, Any], float | None]:
    """The settings that hold a ClickHouse query to the limits, of those the user may change, and the time limit in
    seconds that the server then holds it to, if any.

    A user whose settings profile is read-only may change only some settings, and a constraint of the profile may
    bound what they change one to: the server refuses a query that sends a setting past its bounds, and the client
    one that sends a setting it holds fixed. readonly=1 goes only to a user who could write, and the row limit only
    to a read-only query: it would cut what an INSERT ... SELECT writes. The time limit throws rather than return a
    partial result, and goes only where it is stricter than the profile's own, kept within its bounds: under a cap,
    the cap holds, and over a floor, the floor does, unless the executor's kill, past the tool's own limit, stops the
    query first.
    """
    if not limits.read_only and limits.timeout is None:
        return {}, None
    profile = _clickhouse_profile(client)
    wanted: dict[str, Any] = {}
    if limits.read_only and (readonly := profile.get("readonly")) is not None and readonly.value == "0":
        wanted["readonly"] = 1
    profile_time_limit: float | None = None
    if limits.timeout is not None:
        wanted["timeout_overflow_mode"] = "throw"
        if (setting := profile.get("max_execution_time")) is not None:
            profile_time_limit = _seconds(setting.value)
            seconds = setting.within(math.ceil(limits.timeout))
            if seconds > 0 and (profile_time_limit is None or seconds < profile_time_limit):
                wanted["max_execution_time"] = int(seconds) if float(seconds).is_integer() else seconds
    if limits.read_only and limits.max_rows is not None:
        wanted["limit"] = limits.max_rows + 1
    settings = {
        name: value
        for name, value in wanted.items()
        if (setting := profile.get(name)) is not None and setting.changeable and setting.takes(value)
    }
    connected_readonly = client.server_settings.get("readonly")
    if (
        "readonly" in wanted
        and "readonly" not in settings
        and (connected_readonly is None or str(connected_readonly.value) == "0")
    ):
        raise ToolExecutionException(
            "ClickHouse: the connection's user may write, and its settings profile holds readonly = 0, so a query "
            "can't be held to reading. Give the user a settings profile with readonly = 1 or 2, or allow writes.",
            recoverable=True,
        )
    if (
        "timeout_overflow_mode" in wanted
        and "timeout_overflow_mode" not in settings
        and (overflow := profile.get("timeout_overflow_mode")) is not None
        and overflow.value == "break"
    ):
        raise ToolExecutionException(
            "ClickHouse: the connection's settings profile holds timeout_overflow_mode = 'break', so a query past "
            "the time limit would return part of its rows as if they were all of them. Give the user a settings "
            "profile with timeout_overflow_mode = 'throw', or one that lets them change it.",
            recoverable=True,
        )
    sent = settings.get("max_execution_time")
    return settings, profile_time_limit if sent is None else float(sent)


@dataclass(frozen=True)
class _ClickHouseSetting:
    """A setting as ClickHouse holds it for a user: its value, whether the user may change it, and the least and most
    a constraint of their settings profile lets them change it to."""

    value: str
    changeable: bool
    least: float | None = None
    most: float | None = None

    def takes(self, value: Any) -> bool:
        """Whether the user may change the setting to a value, as far as its bounds say."""
        if not isinstance(value, (int, float)):
            return True
        return (self.least is None or value >= self.least) and (self.most is None or value <= self.most)

    def within(self, value: float) -> float:
        """A value held within the bounds: the most past them, or the least below them."""
        if self.most is not None:
            value = min(value, self.most)
        if self.least is not None:
            value = max(value, self.least)
        return value


def _clickhouse_profile(client: Any) -> dict[str, _ClickHouseSetting]:
    """The settings that hold a query to the limits, as ClickHouse holds them for the client's user now.

    The client reads its user's settings once, as it connects, without their bounds, and the user's settings profile
    may change while the client lives: so they are read again for each query, and the client's own copy stands only
    where they can't be. A setting the client's copy holds fixed stays fixed, as the client refuses to send it.
    """
    try:
        rows = client.query(
            "SELECT name, value, readonly, min, max FROM system.settings WHERE name IN %(names)s",
            parameters={"names": _CLICKHOUSE_LIMIT_SETTINGS},
        )
        read = {name: (value, not readonly, least, most) for name, value, readonly, least, most in rows.result_rows}
    except Exception as e:
        logger.warning(f"Failed to read the ClickHouse user's settings: using those it connected with. Error: {e}")
        read = {
            name: (setting.value, not setting.readonly, None, None)
            for name in _CLICKHOUSE_LIMIT_SETTINGS
            if (setting := client.server_settings.get(name)) is not None
        }
    profile = {}
    for name, (value, changeable, least, most) in read.items():
        connected_with = client.server_settings.get(name)
        profile[name] = _ClickHouseSetting(
            value=value,
            changeable=changeable and not (connected_with is not None and connected_with.readonly),
            least=_number(least),
            most=_number(most),
        )
    return profile


def _number(text: str | None) -> float | None:
    """A setting's number, or None for one that holds none."""
    try:
        return None if text is None else float(text)
    except ValueError:
        return None


def _seconds(text: str) -> float | None:
    """A time limit in seconds, or None for one that holds none: 0, or none at all."""
    seconds = _number(text)
    return seconds if seconds is not None and seconds > 0 else None


def _clickhouse_command_output(output: Any) -> tuple[list[str], list[tuple]]:
    """What a ClickHouse command sent back, as columns and rows: none for a statement without a result set, or one
    whose result set has no rows; else a column `result`, a row for each line, with a tab between a line's values.
    clickhouse-connect sends back a number for a single value, and splits the rest at its tabs, lines and all."""
    if isinstance(output, list):
        output = "\t".join(output)
    if isinstance(output, int):
        return ["result"], [(output,)]
    if isinstance(output, str) and output:
        return ["result"], [(line,) for line in output.split("\n")]
    return [], []


def _kill_clickhouse_query(client: Any, query_id: str) -> None:
    """Ask ClickHouse to stop a query, past the limits the server could not hold it to.

    Even a user's own query is stopped only with SELECT on system.processes, so a refusal is logged and left: the
    server then stops the query at its time limit.
    """
    try:
        client.command(f"KILL QUERY WHERE query_id = '{query_id}' ASYNC")
    except Exception as e:
        logger.warning(f"Failed to kill ClickHouse query {query_id}. Error: {e}")


def _json_safe(value: Any) -> Any:
    """Converts a database cell to a value JSON holds exactly.

    Numbers that a JSON number would round (integers beyond 2**53, Decimals a float cannot hold) become strings,
    as do non-finite floats, dates and times (ISO 8601), durations ([-]HH:MM:SS[.ffffff]) and bytes (base64).
    Structs, maps and arrays are converted item by item, with map keys that JSON can't hold as strings, and a set,
    such as a MySQL SET, becomes a sorted array.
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
        return {
            key if isinstance(key, (str, int, float, bool)) else str(_json_safe(key)): _json_safe(item)
            for key, item in value.items()
        }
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
