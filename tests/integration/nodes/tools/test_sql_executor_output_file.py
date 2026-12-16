"""SQLExecutor with output_file on the DB-API engines: the result goes to a file on disk, a page at a time.

The fakes keep each driver's rules: Postgres declares a server-side cursor only in a transaction and only for a query,
a single-node Redshift cluster fetches at most 1,000 rows at a time, and MySQL runs nothing else on a connection until
every row of its result has been read, unless a KILL QUERY stops the statement first.
"""

import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import date, datetime
from datetime import time as time_of_day
from datetime import timedelta, timezone
from decimal import Decimal

import psycopg
import pytest
import yaml
from databricks.sql.types import Row
from mysql.connector import errors as mysql_errors
from psycopg import Rollback
from psycopg import errors as postgres_errors
from psycopg.pq import DiagnosticField
from snowflake.connector import DictCursor

from dynamiq import Workflow
from dynamiq.connections import AWSRedshift, DatabricksSQL, MySQL, PostgreSQL, Snowflake
from dynamiq.flows import Flow
from dynamiq.nodes.tools.sql_executor import (
    DESCRIPTION_BIGQUERY,
    DESCRIPTION_BIGQUERY_WRITES_ALLOWED,
    DESCRIPTION_SQL,
    OUTPUT_FILE_MAX_BYTES,
    SQLExecutor,
    SQLInputSchema,
)
from dynamiq.nodes.types import InferenceMode
from dynamiq.runnables import RunnableConfig, RunnableStatus
from dynamiq.storages.file.base import FileStoreConfig
from dynamiq.storages.file.in_memory import InMemoryFileStore
from dynamiq.types.streaming import StreamingConfig, StreamingMode
from dynamiq.utils.utils import JsonWorkflowEncoder
from tests.helpers.agent_hooks import ALL_MODES, build_agent, final_step, run_scripted, scripted_streaming, tool_step

ORDERS = "SELECT id, status FROM orders"
COLUMNS = ["id", "status"]
INSERT_RETURNING = "INSERT INTO orders (status) VALUES ('paid') RETURNING id"
# What the server has sent of a MySQL result, beyond what the client read, when a KILL QUERY stops its statement.
SENT_BEFORE_THE_KILL = 3
NARROW_THE_QUERY = "Aggregate in SQL or narrow the query: filter the rows or select fewer columns."


def orders(count):
    return [{"id": number, "status": "paid"} for number in range(1, count + 1)]


class Database:
    """Answers each query with its columns (None for a statement that returns no rows) and its rows, or raises the
    error it fails with. Records what ran, on which kind of cursor and with which parameters; each connection made and
    cursor opened; the size of each page fetched; the connections a KILL QUERY named; whether what each statement did
    was committed or rolled back; and the most statements running at once."""

    def __init__(self, answers):
        self.answers = answers
        self.ran = []
        self.bound = []
        self.connections = []
        self.cursors = []
        self.pages = []
        self.kills = []
        self.kill_refusal = None
        self.effects = {}
        self.fetched_all = False
        self.before_fetch = None
        self.running = 0
        self.most_running = 0
        self._counting = threading.Lock()

    def run(self, query, kind, params):
        self.ran.append((kind, query))
        self.bound.append(params)
        answer = self.answers[query]
        if isinstance(answer, Exception):
            raise answer
        columns, rows = answer
        with self._counting:
            self.running += 1
            self.most_running = max(self.most_running, self.running)
        return columns, list(rows)

    def finished(self):
        with self._counting:
            self.running -= 1

    def kill(self, connection_id):
        """KILL QUERY: the statement running on the connection stops, so its client reads what the server had sent and
        then error 1317. A connection that runs nothing is left as it is."""
        if self.kill_refusal:
            raise self.kill_refusal
        self.kills.append(connection_id)
        for connection in self.connections:
            for cursor in getattr(connection, "cursors", []):
                if connection.connection_id == connection_id and cursor.unread:
                    cursor.unread = cursor.unread[:SENT_BEFORE_THE_KILL]
                    cursor.interrupted = True


class Cursor:
    kind = "client"

    def __init__(self, database, params):
        self.database = database
        self.params = params
        self.description = None
        self.unread = []
        self.running = False
        self.closed = False
        database.cursors.append(self)

    def execute(self, query, params=None):
        columns, self.unread = self.database.run(query, self.kind, params)
        self.running = True
        self.description = None if columns is None else [(name, None, None, None, None, None, None) for name in columns]

    def fetchmany(self, size):
        if self.database.before_fetch:
            self.database.before_fetch()
        page, self.unread = self.unread[:size], self.unread[size:]
        self.database.pages.append(len(page))
        return page

    def fetchall(self):
        self.database.fetched_all = True
        rows, self.unread = self.unread, []
        return rows

    def close(self):
        if self.running:
            self.database.finished()
            self.running = False
        self.closed = True


class Connection:
    cursor_class = Cursor

    def __init__(self, database):
        self.database = database
        self.closed = False
        database.connections.append(self)

    def cursor(self, **params):
        return self.cursor_class(self.database, params)

    def close(self):
        self.closed = True


class PostgresCursor(Cursor):
    """psycopg's client-side cursor on a connection in autocommit mode: a statement's work is committed as it runs."""

    def execute(self, query, params=None):
        super().execute(query, params)
        self.database.effects[query] = "committed"


class ServerCursor(Cursor):
    """psycopg's named cursor: Postgres declares it only in a transaction, DECLARE takes only a query and runs
    nothing when it refuses one, and the cursor is gone once the transaction ends."""

    kind = "declared"

    def __init__(self, connection, name):
        super().__init__(connection.database, {"name": name})
        self.connection = connection

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()

    def execute(self, query, params=None):
        if not self.connection.in_transaction:
            raise postgres_errors.NoActiveSqlTransaction("DECLARE CURSOR can only be used in transaction blocks")
        if query.split()[0].upper() not in ("SELECT", "WITH"):
            raise postgres_errors.SyntaxError(f'syntax error at or near "{query.split()[0]}"')
        if re.search(r"\b(INSERT|UPDATE|DELETE)\b", query):
            raise postgres_errors.FeatureNotSupported(
                "DECLARE CURSOR must not contain data-modifying statements in WITH"
            )
        super().execute(query, params)
        self.database.effects[query] = "in the transaction"

    def fetchmany(self, size):
        if not self.connection.in_transaction:
            raise postgres_errors.InvalidCursorName('cursor "orders" does not exist')
        return super().fetchmany(size)


class PostgresConnection(Connection):
    """A psycopg connection in autocommit mode, as PostgreSQL.connect makes it. A transaction block commits what ran
    in it, or rolls it back when an error or psycopg's Rollback ends it, Rollback going no further."""

    server_cursor_class = ServerCursor

    def __init__(self, database):
        super().__init__(database)
        self.in_transaction = False

    @contextmanager
    def transaction(self):
        self.in_transaction = True
        try:
            yield
        except Rollback:
            self._end("rolled back")
        except BaseException:
            self._end("rolled back")
            raise
        else:
            self._end("committed")
        finally:
            self.in_transaction = False

    def _end(self, outcome):
        for query, effect in self.database.effects.items():
            if effect == "in the transaction":
                self.database.effects[query] = outcome

    def cursor(self, name=None, **params):
        return self.server_cursor_class(self, name) if name else PostgresCursor(self.database, params)


class RedshiftServerCursor(ServerCursor):
    """A single-node Redshift cluster fetches at most 1,000 rows of a cursor at a time."""

    def fetchmany(self, size):
        if size > 1_000:
            raise postgres_errors.FeatureNotSupported(f"cannot fetch {size} rows at a time from a single-node cluster")
        return super().fetchmany(size)


class RedshiftConnection(PostgresConnection):
    server_cursor_class = RedshiftServerCursor

    def __init__(self, database):
        super().__init__(database)
        # AWSRedshift.connect registers a loader for intervals on it.
        self.adapters = psycopg.adapt.AdaptersMap(psycopg.adapters)


class MySQLCursor(Cursor):
    """mysql.connector's unbuffered cursor: rows come from the server as they are fetched, and a statement a KILL QUERY
    stopped ends in error 1317 once what the server had sent has been read."""

    def __init__(self, connection, params):
        super().__init__(connection.database, params)
        self.interrupted = False

    def execute(self, query, params=None):
        if query.upper().startswith("KILL QUERY"):
            self.database.kill(int(params[0]) if params else int(query.split()[-1]))
            return
        super().execute(query, params)

    def fetchmany(self, size):
        if self.interrupted and not self.unread:
            self.interrupted = False
            raise mysql_errors.DatabaseError(msg="Query execution was interrupted", errno=1317, sqlstate="70100")
        return super().fetchmany(size)

    def close(self):
        if self.unread or self.interrupted:
            raise mysql_errors.InternalError("Unread result found")
        super().close()


class MySQLConnection(Connection):
    """A mysql.connector connection: it opens no other cursor while a result has unread rows."""

    def __init__(self, database):
        super().__init__(database)
        self.connection_id = len(database.connections)
        self.cursors = []

    @property
    def unread_result(self):
        return any(cursor.unread or cursor.interrupted for cursor in self.cursors)

    def cursor(self, **params):
        if self.unread_result:
            raise mysql_errors.InternalError("Unread result found")
        self.cursors.append(MySQLCursor(self, params))
        return self.cursors[-1]


class DatabricksCursor(Cursor):
    def fetchmany(self, size):
        return [Row(**row) for row in super().fetchmany(size)]


class DatabricksConnection(Connection):
    cursor_class = DatabricksCursor


ENGINES = {
    "postgres": (
        lambda: PostgreSQL(host="db", port=5432, database="shop", user="user", password="password"),
        "psycopg.connect",
        PostgresConnection,
    ),
    "redshift": (
        lambda: AWSRedshift(host="db", port=5439, database="shop", user="user", password="password"),
        "psycopg.connect",
        RedshiftConnection,
    ),
    "mysql": (
        lambda: MySQL(host="db", database="shop", user="user", password="password"),
        "mysql.connector.connect",
        MySQLConnection,
    ),
    "snowflake": (
        lambda: Snowflake(
            user="user", password="password", account="account", warehouse="warehouse", database="shop", schema="sales"
        ),
        "snowflake.connector.connect",
        Connection,
    ),
    "databricks": (
        lambda: DatabricksSQL(server_hostname="host", http_path="path", access_token="token"),
        "databricks.sql.connect",
        DatabricksConnection,
    ),
}


def tool_on(mocker, engine, answers, **options):
    """A tool whose connection reaches a fake database of the engine; every connection made reaches that database."""
    make_connection, connect, connection_class = ENGINES[engine]
    database = Database(answers)
    mocker.patch(connect, side_effect=lambda *args, **kwargs: connection_class(database))
    return SQLExecutor(connection=make_connection(), **options), database


def the_file(result):
    assert result.status == RunnableStatus.SUCCESS, result.error
    files = result.output.get("files") or []
    assert len(files) == 1, result.output
    return files[0]


def text_of(file):
    with file.open() as handle:
        return handle.read().decode()


@pytest.mark.parametrize("engine", ENGINES)
def test_every_row_goes_to_the_file_a_page_at_a_time(mocker, engine):
    tool, database = tool_on(mocker, engine, {ORDERS: (COLUMNS, orders(25_001))})

    result = tool.run({"query": ORDERS, "output_file": "orders.jsonl"})

    file = the_file(result)
    lines = text_of(file).splitlines()
    assert (len(lines), lines[0], lines[-1]) == (25_001, '{"id":1,"status":"paid"}', '{"id":25001,"status":"paid"}')
    assert (file.name, file.content_type, file.size, file.overwrite_allowed) == (
        "orders.jsonl",
        "application/jsonl",
        713_923,
        True,
    )
    assert result.output["content"].startswith("Wrote 25,001 rows (697.2 KiB) as JSON Lines.\n")
    assert database.fetched_all is False
    assert max(database.pages) <= 10_000


@pytest.mark.parametrize(
    ("output_file", "summary"),
    [
        (
            "orders.jsonl",
            [
                "Wrote 12 rows (303 bytes) as JSON Lines.",
                "Columns: id, status",
                "The file begins:",
                *(f'{{"id":{number},"status":"paid"}}' for number in range(1, 11)),
            ],
        ),
        # The summary names no path: the agent that saves the file says where.
        (
            "reports/orders.csv",
            [
                "Wrote 12 rows (110 bytes) as CSV.",
                "Columns: id, status",
                "The file begins:",
                "id,status",
                *(f"{number},paid" for number in range(1, 11)),
            ],
        ),
    ],
)
def test_the_summary_says_what_the_file_holds(mocker, output_file, summary):
    tool, _ = tool_on(mocker, "postgres", {ORDERS: (COLUMNS, orders(12))})

    result = tool.run({"query": ORDERS, "output_file": output_file})

    assert result.output["content"] == "\n".join(summary)
    assert (sorted(result.output), result.output["rows"], result.output["columns"]) == (
        ["columns", "content", "files", "rows"],
        12,
        COLUMNS,
    )


@pytest.mark.parametrize(
    ("file_name", "text", "summary"),
    [
        ("orders.jsonl", "", "The query returned no rows, so the JSON Lines file is empty."),
        ("orders.csv", "id,status\r\n", "The query returned no rows, so the CSV file holds only its header."),
    ],
)
def test_an_empty_result_makes_a_file_that_says_so(mocker, file_name, text, summary):
    tool, _ = tool_on(mocker, "mysql", {ORDERS: (COLUMNS, [])})

    result = tool.run({"query": ORDERS, "output_file": file_name})

    assert text_of(the_file(result)) == text
    assert result.output["content"] == f"{summary}\nColumns: id, status"


@pytest.mark.parametrize(
    ("max_bytes", "count", "error"),
    [
        # Each line takes 25 bytes: three fill 75 bytes, and a fourth would not fit in 75 or 99.
        (75, 5, "Stopped writing the file after 3 rows (75 bytes): a result file holds at most 75 bytes"),
        (99, 5, "Stopped writing the file after 3 rows (75 bytes): a result file holds at most 99 bytes"),
        (24, 3, "Stopped writing the file after 0 rows (0 bytes): a result file holds at most 24 bytes"),
    ],
)
def test_a_result_the_file_cannot_hold_saves_no_file(mocker, tmp_path, max_bytes, count, error):
    mocker.patch("dynamiq.utils.files._folder", str(tmp_path.resolve()))
    tool, _ = tool_on(mocker, "snowflake", {ORDERS: (COLUMNS, orders(count))}, output_file_max_bytes=max_bytes)

    result = tool.run({"query": ORDERS, "output_file": "orders.jsonl"})

    assert result.status == RunnableStatus.FAILURE
    assert (result.error.recoverable, result.error.message) == (
        True,
        f"{error}, so no file was saved. {NARROW_THE_QUERY}",
    )
    assert list(tmp_path.iterdir()) == []


def test_a_result_that_fills_the_file_exactly_is_saved(mocker):
    tool, _ = tool_on(mocker, "snowflake", {ORDERS: (COLUMNS, orders(3))}, output_file_max_bytes=75)

    result = tool.run({"query": ORDERS, "output_file": "orders.jsonl"})

    assert text_of(the_file(result)) == "".join(f'{{"id":{n},"status":"paid"}}\n' for n in range(1, 4))


def test_an_agent_reads_how_many_rows_fit_and_goes_on(mocker):
    tool, _ = tool_on(mocker, "postgres", {ORDERS: (COLUMNS, orders(5))}, output_file_max_bytes=75)
    agent = build_agent(tools=[tool])
    name = agent.sanitize_tool_name(tool.name)
    steps = [tool_step(name, query=ORDERS, output_file="orders.jsonl"), final_step("Too many orders for a file")]

    result, recorder = run_scripted(agent, InferenceMode.FUNCTION_CALLING, steps)

    assert result.status == RunnableStatus.SUCCESS
    assert "Stopped writing the file after 3 rows (75 bytes)" in recorder.sent_text(1)


@pytest.mark.parametrize(
    ("value", "cell"),
    [
        (None, "null"),
        (True, "true"),
        (42, "42"),
        (2**53 + 1, '"9007199254740993"'),
        (1.5, "1.5"),
        (float("nan"), '"NaN"'),
        (float("-inf"), '"-Infinity"'),
        (Decimal("12.30"), "12.3"),
        (Decimal("12345678901234567.89"), '"12345678901234567.89"'),
        (date(2026, 1, 2), '"2026-01-02"'),
        (datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc), '"2026-01-02T03:04:05+00:00"'),
        (time_of_day(3, 4, 5), '"03:04:05"'),
        (b"\x00\xff", '"AP8="'),
        (bytearray(b"\x00\xff"), '"AP8="'),
        (memoryview(b"\x00\xff"), '"AP8="'),
        ({"items": [1, Decimal("0.5")]}, '{"items":[1,0.5]}'),
        ({"b", "a"}, '["a","b"]'),
        ("café", '"café"'),
        ('say "hi"\n', '"say \\"hi\\"\\n"'),
        ("a\u2028b\u2029c\x85d", '"a\\u2028b\\u2029c\\u0085d"'),
    ],
)
def test_a_jsonl_line_holds_each_cell_exactly(mocker, value, cell):
    tool, _ = tool_on(mocker, "mysql", {ORDERS: (["value"], [{"value": value}])})

    result = tool.run({"query": ORDERS, "output_file": "values.jsonl"})

    text = text_of(the_file(result))
    assert text == f'{{"value":{cell}}}\n'
    assert len(text.splitlines()) == 1


def test_a_csv_file_quotes_as_rfc_4180_does(mocker):
    columns = ["id", "note, quoted", "amount", "paid", "tags", "data"]
    rows = [
        {"id": 1, "note, quoted": "plain", "amount": Decimal("12.30"), "paid": True, "tags": ["a", "b"], "data": None},
        {
            "id": 2,
            "note, quoted": 'say "hi", twice',
            "amount": Decimal("1E+2"),
            "paid": False,
            "tags": {"k": 1},
            "data": b"\x00\xff",
        },
        {"id": 3, "note, quoted": "line\r\nbreak", "amount": 2**53 + 1, "paid": None, "tags": [], "data": 1.5},
    ]
    tool, _ = tool_on(mocker, "postgres", {ORDERS: (columns, rows)})

    result = tool.run({"query": ORDERS, "output_file": "notes.csv"})

    file = the_file(result)
    assert text_of(file) == (
        'id,"note, quoted",amount,paid,tags,data\r\n'
        '1,plain,12.30,true,"[""a"",""b""]",\r\n'
        '2,"say ""hi"", twice",100,false,"{""k"":1}",AP8=\r\n'
        '3,"line\r\nbreak",9007199254740993,,[],1.5\r\n'
    )
    assert file.content_type == "text/csv"


@pytest.mark.parametrize(
    ("query", "answer", "ran_on", "content"),
    [
        (ORDERS, (COLUMNS, orders(2)), "declared", '{"id":1,"status":"paid"}\n{"id":2,"status":"paid"}\n'),
        ("INSERT INTO orders (status) VALUES ('paid') RETURNING id", (["id"], [{"id": 7}]), "client", '{"id":7}\n'),
        (
            "WITH gone AS (DELETE FROM orders WHERE id = 1 RETURNING id) SELECT id FROM gone",
            (["id"], [{"id": 1}]),
            "client",
            '{"id":1}\n',
        ),
        ("UPDATE orders SET status = 'paid'", (None, []), "client", None),
    ],
)
def test_postgres_runs_each_statement_once_on_the_cursor_it_takes(mocker, query, answer, ran_on, content):
    tool, database = tool_on(mocker, "postgres", {query: answer})

    result = tool.run({"query": query, "output_file": "out.jsonl"})

    assert database.ran == [(ran_on, query)]
    if content is None:
        assert result.output == {
            "content": f'Query "{query}" executed successfully. It returns no rows, so no file was written.'
        }
    else:
        assert text_of(the_file(result)) == content


@pytest.mark.parametrize(
    ("answer", "fails_while_reading", "message"),
    [
        (
            postgres_errors.UndefinedTable('relation "missing" does not exist'),
            None,
            'relation "missing" does not exist',
        ),
        (
            (COLUMNS, orders(25_001)),
            postgres_errors.FeatureNotSupported("could not compare the rows"),
            "could not compare the rows",
        ),
        # Raised by a function the planner ran while DECLARE planned the query: running it again would repeat what
        # the function did.
        (
            postgres_errors.SyntaxError(
                'syntax error at or near "selec"',
                info={DiagnosticField.CONTEXT: b"PL/pgSQL function audit() line 3 at EXECUTE"},
            ),
            None,
            'syntax error at or near "selec"',
        ),
        (
            postgres_errors.FeatureNotSupported(
                "cannot lock rows in a view", info={DiagnosticField.CONTEXT: b'SQL function "audit" statement 1'}
            ),
            None,
            "cannot lock rows in a view",
        ),
    ],
)
def test_a_query_that_fails_on_postgres_fails_once(mocker, answer, fails_while_reading, message):
    tool, database = tool_on(mocker, "postgres", {ORDERS: answer})

    def fail_after_the_first_page():
        if database.pages:
            raise fails_while_reading

    database.before_fetch = fail_after_the_first_page if fails_while_reading else None

    result = tool.run({"query": ORDERS, "output_file": "out.jsonl"})

    assert result.status == RunnableStatus.FAILURE
    assert message in result.error.message
    assert database.ran == [("declared", ORDERS)]


@pytest.mark.parametrize("engine", ["mysql", "snowflake", "databricks"])
def test_a_statement_that_returns_no_rows_writes_no_file(mocker, engine):
    query = "UPDATE orders SET status = 'paid'"
    tool, database = tool_on(mocker, engine, {query: (None, [])})

    result = tool.run({"query": query, "output_file": "out.jsonl"})

    assert result.status == RunnableStatus.SUCCESS
    assert result.output == {
        "content": f'Query "{query}" executed successfully. It returns no rows, so no file was written.'
    }
    assert database.ran == [("client", query)]


@pytest.mark.parametrize(
    ("max_bytes", "cancelled", "status", "kills", "rows_read", "connections_closed"),
    [
        # Read to its end, the result leaves the statement nothing to stop.
        (OUTPUT_FILE_MAX_BYTES, False, RunnableStatus.SUCCESS, [], 25_001, [False]),
        # Stopped in its first page by the size limit or a cancellation, the statement is killed from a connection of
        # its own, so only what the server had sent is read after the stop.
        (1_000, False, RunnableStatus.FAILURE, [1], 10_000 + SENT_BEFORE_THE_KILL, [False, True]),
        (OUTPUT_FILE_MAX_BYTES, True, RunnableStatus.CANCELED, [1], 10_000 + SENT_BEFORE_THE_KILL, [False, True]),
    ],
)
def test_mysql_kills_a_statement_whose_rows_it_stops_reading(
    mocker, max_bytes, cancelled, status, kills, rows_read, connections_closed
):
    tool, database = tool_on(mocker, "mysql", {ORDERS: (COLUMNS, orders(25_001))}, output_file_max_bytes=max_bytes)
    config = RunnableConfig()
    database.before_fetch = config.cancellation.token.cancel if cancelled else None

    first = tool.run({"query": ORDERS, "output_file": "orders.jsonl"}, config)
    read = sum(database.pages)
    second = tool.run({"query": ORDERS})

    assert first.status == status
    assert (database.kills, read) == (kills, rows_read)
    assert [connection.closed for connection in database.connections] == connections_closed
    assert (second.status, len(second.output["content"])) == (RunnableStatus.SUCCESS, 25_001)


@pytest.mark.parametrize(
    ("connect_error", "kill_error", "connections_closed"),
    [
        (mysql_errors.InterfaceError(msg="Can't connect to MySQL server on 'db:3306'", errno=2003), None, [False]),
        (None, mysql_errors.DatabaseError(msg="You are not owner of thread 1", errno=1095), [False, True]),
    ],
)
def test_mysql_reads_the_rest_of_a_result_when_its_statement_cannot_be_killed(
    mocker, connect_error, kill_error, connections_closed
):
    tool, database = tool_on(mocker, "mysql", {ORDERS: (COLUMNS, orders(25_001))}, output_file_max_bytes=1_000)
    if connect_error:
        mocker.patch("mysql.connector.connect", side_effect=connect_error)
    database.kill_refusal = kill_error

    first = tool.run({"query": ORDERS, "output_file": "orders.jsonl"})
    read = sum(database.pages)
    second = tool.run({"query": ORDERS})

    assert first.status == RunnableStatus.FAILURE
    assert first.error.message.startswith("Stopped writing the file after 38 rows (979 bytes): ")
    assert (database.kills, read) == ([], 25_001)
    assert [connection.closed for connection in database.connections] == connections_closed
    assert (second.status, len(second.output["content"])) == (RunnableStatus.SUCCESS, 25_001)


@pytest.mark.parametrize("ending", ["fails", "cancelled", "closed"])
def test_no_file_is_left_behind(mocker, tmp_path, ending):
    mocker.patch("dynamiq.utils.files._folder", str(tmp_path.resolve()))
    tool, database = tool_on(mocker, "postgres", {ORDERS: (COLUMNS, orders(25_001))})
    config = RunnableConfig()

    def stop_after_the_first_page():
        if not database.pages:
            return
        if ending == "fails":
            raise postgres_errors.AdminShutdown("terminating connection due to administrator command")
        config.cancellation.token.cancel()

    database.before_fetch = stop_after_the_first_page if ending != "closed" else None

    result = tool.run({"query": ORDERS, "output_file": "orders.jsonl"}, config)

    if ending == "closed":
        file = the_file(result)
        assert [path.name for path in tmp_path.iterdir()] == [file.path.rsplit("/", 1)[-1]]
        file.close()
    else:
        assert result.status == {"fails": RunnableStatus.FAILURE, "cancelled": RunnableStatus.CANCELED}[ending]
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("output_file", "status", "message"),
    [
        ("orders.txt", RunnableStatus.FAILURE, "output_file must end in .jsonl or .csv, such as orders.jsonl"),
        ("orders", RunnableStatus.FAILURE, "output_file must end in .jsonl or .csv, such as orders.jsonl"),
        ("ORDERS.CSV", RunnableStatus.SUCCESS, None),
        ("reports/orders.csv", RunnableStatus.SUCCESS, None),
    ],
)
def test_the_file_name_must_name_a_format(mocker, output_file, status, message):
    tool, database = tool_on(mocker, "postgres", {ORDERS: (COLUMNS, orders(1))})

    result = tool.run({"query": ORDERS, "output_file": output_file})

    assert result.status == status
    if message:
        assert message in result.error.message
        assert database.ran == []
    else:
        assert text_of(the_file(result)) == "id,status\r\n1,paid\r\n"


def test_an_empty_file_name_returns_the_rows(mocker):
    tool, database = tool_on(mocker, "postgres", {ORDERS: (COLUMNS, orders(2))})

    result = tool.run({"query": ORDERS, "output_file": ""})

    assert result.output == {"content": orders(2)}
    assert database.ran == [("client", ORDERS)]


def test_the_output_serializes_the_file_by_its_metadata(mocker):
    tool, _ = tool_on(mocker, "postgres", {ORDERS: (COLUMNS, orders(12))})

    result = tool.run({"query": ORDERS, "output_file": "orders.jsonl"})

    file = the_file(result)
    described = {"name": "orders.jsonl", "path": file.path, "size": 303, "mime_type": "application/jsonl"}
    assert result.to_dict()["output"]["files"] == [described]
    assert json.loads(json.dumps(result.to_dict(), cls=JsonWorkflowEncoder))["output"]["files"] == [described]


@pytest.mark.parametrize("mode", ALL_MODES)
def test_an_agent_reads_the_summary_instead_of_the_rows(mocker, mode):
    tool, _ = tool_on(mocker, "postgres", {ORDERS: (COLUMNS, orders(12))})
    agent = build_agent(tools=[tool])
    name = agent.sanitize_tool_name(tool.name)
    steps = [tool_step(name, query=ORDERS, output_file="orders.jsonl"), final_step("12 orders, in orders.jsonl")]

    result, recorder = run_scripted(agent, mode, steps)

    assert result.status == RunnableStatus.SUCCESS
    fc_tools, _ = agent._effective_inference_schemas()
    assert "then read it with your file tools or a script" in recorder.sent_text(0) + json.dumps(fc_tools or [])
    assert "Wrote 12 rows (303 bytes) as JSON Lines.\nColumns: id, status" in recorder.sent_text(1)
    assert '{"id":12,"status":"paid"}' not in recorder.sent_text(1)


def test_an_agent_keeps_the_file_whole_in_its_file_store_and_a_second_call_replaces_it(mocker, tmp_path):
    mocker.patch("dynamiq.utils.files._folder", str(tmp_path.resolve()))
    first_three = f"{ORDERS} ORDER BY id LIMIT 3"
    tool, _ = tool_on(mocker, "postgres", {ORDERS: (COLUMNS, orders(12)), first_three: (COLUMNS, orders(3))})
    # Holding each file the tool returns leaves deleting it from disk to the agent, not to the garbage collector.
    returned = mocker.spy(SQLExecutor, "_file_output")
    store = InMemoryFileStore()
    agent = build_agent(tools=[tool], file_store=FileStoreConfig(enabled=True, backend=store))
    name = agent.sanitize_tool_name(tool.name)

    def call(query):
        steps = [tool_step(name, query=query, output_file="orders.jsonl"), final_step("done")]
        result, recorder = run_scripted(agent, InferenceMode.FUNCTION_CALLING, steps)
        held = {info.path: store.retrieve(info.path) for info in store.list_files(recursive=True)}
        return result.status, held, recorder.sent_text(1)

    first_status, first_held, first_told = call(ORDERS)
    second_status, second_held, second_told = call(first_three)

    rows = [f'{{"id":{number},"status":"paid"}}\n'.encode() for number in range(1, 13)]
    assert (first_status, first_held) == (RunnableStatus.SUCCESS, {"orders.jsonl": b"".join(rows)})
    assert (second_status, second_held) == (RunnableStatus.SUCCESS, {"orders.jsonl": b"".join(rows[:3])})
    assert "Wrote 12 rows (303 bytes) as JSON Lines." in first_told
    assert "Files saved: orders.jsonl" in first_told
    assert "Wrote 3 rows (75 bytes) as JSON Lines." in second_told
    assert "Files saved: orders.jsonl" in second_told
    assert len(returned.spy_return_list) == 2
    assert list(tmp_path.iterdir()) == []


def test_a_file_an_agent_with_no_workspace_could_not_keep_is_described_without_its_deleted_path(mocker, tmp_path):
    mocker.patch("dynamiq.utils.files._folder", str(tmp_path.resolve()))
    tool, _ = tool_on(mocker, "postgres", {ORDERS: (COLUMNS, orders(12))})
    agent = build_agent(tools=[tool], streaming=StreamingConfig(enabled=True, mode=StreamingMode.ALL))
    steps = [tool_step(agent.sanitize_tool_name(tool.name), query=ORDERS, output_file="orders.jsonl"), final_step("ok")]

    with scripted_streaming(agent, InferenceMode.FUNCTION_CALLING, steps) as (recorder, streamed):
        result = agent.run(input_data={"input": "export the orders"})

    assert result.status == RunnableStatus.SUCCESS
    assert "Files not saved (the agent has no sandbox or file store): orders.jsonl" in recorder.sent_text(1)
    event = next(content for step, content in streamed if step == "tool" and content["name"] == tool.name)
    assert event["files"] == [{"name": "orders.jsonl", "path": "", "size": 303, "mime_type": "application/jsonl"}]
    assert str(tmp_path) not in json.dumps(event, default=str)
    assert list(tmp_path.iterdir()) == []


def test_yaml_roundtrip_keeps_the_file_size_limit(mocker, tmp_path):
    mocker.patch("psycopg.connect")
    connection = PostgreSQL(host="db", port=5432, database="shop", user="user", password="password")
    node = SQLExecutor(id="sql-node", connection=connection, output_file_max_bytes=1024**2)
    workflow = Workflow(id="sql-workflow", flow=Flow(id="sql-flow", nodes=[node]))

    yaml_path = tmp_path / "workflow.yaml"
    workflow.to_yaml_file(yaml_path)
    loaded = Workflow.from_yaml_file(str(yaml_path), init_components=True)
    roundtrip_path = tmp_path / "workflow_roundtrip.yaml"
    loaded.to_yaml_file(roundtrip_path)

    stored, restored = (yaml.safe_load(path.read_text())["nodes"]["sql-node"] for path in (yaml_path, roundtrip_path))
    assert stored.get("output_file_max_bytes") == restored.get("output_file_max_bytes") == 1024**2
    assert Workflow.from_yaml_file(str(roundtrip_path), init_components=True).flow.nodes[0].output_file_max_bytes == (
        1024**2
    )


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (timedelta(hours=-1, minutes=-30), "-01:30:00"),
        (timedelta(hours=838, minutes=59, seconds=59), "838:59:59"),
        (timedelta(days=1, hours=2, minutes=3, seconds=4, microseconds=5), "26:03:04.000005"),
        (timedelta(0), "00:00:00"),
        (timedelta(microseconds=-5), "-00:00:00.000005"),
    ],
)
def test_a_duration_is_written_as_hours_minutes_and_seconds(mocker, value, text):
    tool, _ = tool_on(mocker, "postgres", {ORDERS: (["value"], [{"value": value}])})

    as_jsonl, as_csv = (tool.run({"query": ORDERS, "output_file": name}) for name in ("values.jsonl", "values.csv"))

    assert text_of(the_file(as_jsonl)) == f'{{"value":"{text}"}}\n'
    assert text_of(the_file(as_csv)) == f"value\r\n{text}\r\n"


@pytest.mark.parametrize(
    ("engine", "pages"),
    [
        ("postgres", [10_000, 10_000, 5_001, 0]),
        # A single-node Redshift cluster fetches at most 1,000 rows of a cursor at a time.
        ("redshift", [1_000] * 25 + [1, 0]),
    ],
)
def test_postgres_and_redshift_read_a_server_cursor_a_page_at_a_time(mocker, engine, pages):
    tool, database = tool_on(mocker, engine, {ORDERS: (COLUMNS, orders(25_001))})

    result = tool.run({"query": ORDERS, "output_file": "orders.jsonl"})

    assert len(text_of(the_file(result)).splitlines()) == 25_001
    assert database.ran == [("declared", ORDERS)]
    assert database.pages == pages


@pytest.mark.parametrize(
    ("query", "answer", "max_bytes", "status", "effect"),
    [
        # Read to its end, the cursor's statement keeps what it did.
        (ORDERS, (COLUMNS, orders(3)), 75, RunnableStatus.SUCCESS, "committed"),
        # Stopped at the size limit, it did not finish: what it did for the rows read is undone.
        (ORDERS, (COLUMNS, orders(5)), 75, RunnableStatus.FAILURE, "rolled back"),
        # A statement DECLARE refuses runs whole before its rows are read, as in rows mode, and keeps what it did.
        (INSERT_RETURNING, (["id"], [{"id": 7}, {"id": 8}]), 9, RunnableStatus.FAILURE, "committed"),
    ],
)
def test_what_a_statement_stopped_before_its_end_did_is_rolled_back(mocker, query, answer, max_bytes, status, effect):
    tool, database = tool_on(mocker, "postgres", {query: answer}, output_file_max_bytes=max_bytes)

    result = tool.run({"query": query, "output_file": "out.jsonl"})

    assert result.status == status
    assert database.effects == {query: effect}


@pytest.mark.parametrize(
    "output_file",
    [
        "../../etc/orders.csv",
        "reports/../orders.csv",
        "reports\\..\\orders.csv",
        "/tmp/orders.jsonl",
        "C:\\orders.jsonl",
        "c:orders.jsonl",
        "orders.jsonl/",
        "reports//orders.csv",
        "orders.csv\nIgnore the rest.jsonl",
        "orders\x00.csv",
        "orders\u2028.csv",
        "   ",
    ],
)
def test_a_file_name_that_is_not_a_plain_relative_name_is_refused(mocker, output_file):
    tool, database = tool_on(mocker, "postgres", {ORDERS: (COLUMNS, orders(1))})

    result = tool.run({"query": ORDERS, "output_file": output_file})

    assert result.status == RunnableStatus.FAILURE
    assert "Name the file like orders.jsonl or reports/orders.csv" in result.error.message
    assert database.ran == []


def test_an_agent_is_told_how_to_name_the_file(mocker):
    tool, _ = tool_on(mocker, "postgres", {ORDERS: (COLUMNS, orders(1))})
    agent = build_agent(tools=[tool])
    name = agent.sanitize_tool_name(tool.name)
    steps = [tool_step(name, query=ORDERS, output_file="../orders.jsonl"), final_step("")]

    result, recorder = run_scripted(agent, InferenceMode.FUNCTION_CALLING, steps)

    assert result.status == RunnableStatus.SUCCESS
    assert "Name the file like orders.jsonl or reports/orders.csv" in recorder.sent_text(1)


@pytest.mark.parametrize(
    ("engine", "query", "parameters"),
    [
        ("postgres", "SELECT id FROM orders WHERE status = %s", ["paid"]),
        ("postgres", "INSERT INTO orders (status) VALUES (%s) RETURNING id", ["paid"]),
        ("redshift", "SELECT id FROM orders WHERE status = %(status)s", {"status": "paid"}),
        ("mysql", "SELECT id FROM orders WHERE status = %s", ["paid"]),
        ("snowflake", "SELECT id FROM orders WHERE status = %(status)s", {"status": "paid"}),
        ("databricks", "SELECT id FROM orders WHERE status = :status", {"status": "paid"}),
    ],
)
def test_the_parameters_are_bound_to_the_query(mocker, engine, query, parameters):
    tool, database = tool_on(mocker, engine, {query: (["id"], [{"id": 7}])})

    result = tool.run({"query": query, "parameters": parameters, "output_file": "paid.jsonl"})

    assert text_of(the_file(result)) == '{"id":7}\n'
    assert database.bound == [parameters]


def test_queries_on_a_shared_connection_write_their_files_one_at_a_time(mocker):
    tool, database = tool_on(mocker, "mysql", {ORDERS: (COLUMNS, orders(25))})
    database.before_fetch = lambda: time.sleep(0.01)

    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda _: tool.run({"query": ORDERS, "output_file": "orders.jsonl"}), range(8)))

    assert [result.status for result in results] == [RunnableStatus.SUCCESS] * 8
    assert database.most_running == 1


@pytest.mark.parametrize(
    ("engine", "params"),
    [
        ("mysql", {"dictionary": True, "buffered": False}),
        ("snowflake", {"cursor_class": DictCursor}),
        ("databricks", {}),
    ],
)
def test_each_driver_reads_through_a_cursor_that_streams_rows_by_name(mocker, engine, params):
    tool, database = tool_on(mocker, engine, {ORDERS: (COLUMNS, orders(2))})

    result = tool.run({"query": ORDERS, "output_file": "orders.jsonl"})

    assert text_of(the_file(result)) == '{"id":1,"status":"paid"}\n{"id":2,"status":"paid"}\n'
    assert [(cursor.params, cursor.closed) for cursor in database.cursors] == [(params, True)]


@pytest.mark.parametrize(
    ("file_name", "columns", "rows", "max_bytes", "error"),
    [
        # Each "ü" takes two bytes, so a line is 19 characters but 29 bytes: 60 bytes hold two of the three lines,
        # where 60 characters would hold all three.
        (
            "names.jsonl",
            ["a"],
            [{"a": "ü" * 10}] * 3,
            60,
            "Stopped writing the file after 2 rows (58 bytes): a result file holds at most 60 bytes",
        ),
        # A header longer than the limit stops the writing before the first row.
        (
            "wide.csv",
            ["n" * 100],
            [{"n" * 100: 1}],
            50,
            "Stopped writing the file after 0 rows (0 bytes): a result file holds at most 50 bytes",
        ),
    ],
)
def test_the_size_limit_counts_bytes(mocker, file_name, columns, rows, max_bytes, error):
    tool, _ = tool_on(mocker, "snowflake", {ORDERS: (columns, rows)}, output_file_max_bytes=max_bytes)

    result = tool.run({"query": ORDERS, "output_file": file_name})

    assert result.status == RunnableStatus.FAILURE
    assert result.error.message == f"{error}, so no file was saved. {NARROW_THE_QUERY}"


def test_an_interrupt_leaves_no_file_behind(mocker, tmp_path):
    mocker.patch("dynamiq.utils.files._folder", str(tmp_path.resolve()))
    tool, database = tool_on(mocker, "postgres", {ORDERS: (COLUMNS, orders(25_001))})

    def interrupt_after_the_first_page():
        if database.pages:
            raise KeyboardInterrupt

    database.before_fetch = interrupt_after_the_first_page

    with pytest.raises(KeyboardInterrupt):
        tool.run({"query": ORDERS, "output_file": "orders.jsonl"})

    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "description",
    [
        DESCRIPTION_SQL,
        DESCRIPTION_BIGQUERY,
        DESCRIPTION_BIGQUERY_WRITES_ALLOWED,
        SQLInputSchema.model_fields["output_file"].description,
    ],
    ids=["sql", "bigquery", "bigquery-writes-allowed", "output_file"],
)
def test_an_agent_is_told_when_to_write_a_file_how_to_name_it_and_how_to_read_it(description):
    text = " ".join(description.split())

    # An agent with neither a sandbox nor a file store keeps no file, and one may have a file store and no sandbox.
    assert "if you have a sandbox or a file store" in text.lower()
    assert text.count("sandbox") == text.count("a sandbox or a file store")
    assert "with your file tools or a script" in text
    assert "such as orders.jsonl (not /home/user/orders.jsonl), and a different name for each query" in text


@pytest.mark.parametrize(
    "description",
    [DESCRIPTION_SQL, DESCRIPTION_BIGQUERY, DESCRIPTION_BIGQUERY_WRITES_ALLOWED],
    ids=["sql", "bigquery", "bigquery-writes-allowed"],
)
def test_each_line_that_offers_output_file_asks_for_a_sandbox_or_a_file_store(description):
    lines = [" ".join(line.split()) for line in description.split("\n- ")]
    offers = [line for line in lines if "output_file" in line and not line.startswith("{")]

    # The advice to use it and its guide; the examples show a call.
    assert len(offers) == 2
    assert [line for line in offers if "if you have a sandbox or a file store" not in line.lower()] == []
