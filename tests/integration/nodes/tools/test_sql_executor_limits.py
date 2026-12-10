"""The SQL tool's limits on PostgreSQL, Redshift, MySQL and ClickHouse: what runs read-only, how many rows come back,
when a query stops, and what an agent is told when one is refused."""

import hashlib
import re
import threading
import time
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from dynamiq import Workflow
from dynamiq.connections import AWSRedshift, ClickHouse, MySQL, PostgreSQL, Snowflake
from dynamiq.connections.connections import SSHTunnel
from dynamiq.nodes.agents.exceptions import ToolExecutionException
from dynamiq.nodes.tools.sql_executor import _RELEASED_DESCRIPTIONS, SQLExecutor

PG = PostgreSQL(host="db.internal", database="shop", user="codex", password="pw")
REDSHIFT = AWSRedshift(host="wh.internal", database="dev", user="codex", password="pw")
MY = MySQL(host="db.internal", database="shop", user="codex", password="pw")
CH = ClickHouse(host="ch.internal", username="codex", password="pw")
# A workflow as the platform stores one, whose connection names an SSH tunnel as the platform's connection form saves
# it: without a port, which is then SSH's own.
TUNNELLED_WORKFLOW = """
connections:
  warehouse:
    type: dynamiq.connections.PostgreSQL
    host: db.internal
    port: 5432
    database: shop
    user: codex
    password: pw
    ssh_tunnel:
      host: bastion.example.com
      user: ubuntu
      private_key: "-----BEGIN OPENSSH PRIVATE KEY-----\\nkey\\n-----END OPENSSH PRIVATE KEY-----\\n"
nodes:
  sql:
    type: dynamiq.nodes.tools.SQLExecutor
    connection: warehouse
    writes_allowed: false
flows:
  flow:
    nodes:
      - sql
workflows:
  workflow:
    flow: flow
"""


class FakePostgres:
    """A psycopg connection that records what the tool asks of it and streams the rows it is given."""

    def __init__(self, columns=("id",), rows=(), error=None):
        self.columns, self.rows, self.error = list(columns), list(rows), error
        self.read_only = None
        self.autocommit = False
        self.statements: list[str] = []
        self.transactions: list[dict] = []
        self.streamed: list[tuple] = []
        self.closed = False
        self.pipelined = False
        self.queued: list = []
        self.in_transaction = False
        # What the server answers a statement it won't run in a transaction block, and the statements it ran outside
        # one.
        self.refused_in_transaction: Exception | None = None
        self.alone: list[str] = []
        # A statement outside a transaction runs until it is cancelled, or for `runs_for` seconds, as one a cancel
        # never reached; one the server refuses in a transaction is refused `first_run` seconds in.
        self.runs_until_cancelled = False
        self.runs_for = 5.0
        self.first_run = 0.0
        # How many cancels are lost on the way before one stops the statement, as PgBouncer loses one sent while the
        # client waits for a server; how many fail first, as to a server that can't be reached for a moment; whether
        # each gets no answer at all, as from a server that stopped answering; and how long one takes once the server
        # has it, and whether the connection was closed meanwhile.
        self.drops_cancels = 0
        self.cancel_fails = 0
        self.cancel_hangs = False
        self.cancel_takes = 0.0
        # What the server answers a statement a cancel stopped, if not PostgreSQL's error for it.
        self.cancel_error: Exception | None = None
        self.cancelling = False
        self.closed_during_cancel = False
        self.cancels: list[float] = []
        self.cancelled = threading.Event()
        self.started_alone: float | None = None
        import psycopg

        self.adapters = psycopg.adapt.AdaptersMap(psycopg.adapters)

    @contextmanager
    def transaction(self, force_rollback=False):
        self.transactions.append({"read_only": self.read_only, "force_rollback": force_rollback})
        self.in_transaction = True
        try:
            yield
        finally:
            self.in_transaction = False

    @contextmanager
    def pipeline(self):
        self.pipelined, self.queued = True, []
        try:
            yield
        finally:
            self.pipelined = False
        # psycopg sends a pipeline's statements as they are queued, and waits for their results as it is left.
        for statement in self.queued:
            statement()

    def cancel_safe(self, *, timeout=30.0):
        import psycopg

        self.cancels.append(time.monotonic())
        if self.cancel_hangs:
            time.sleep(timeout)
            raise psycopg.errors.CancellationTimeout("cancellation timeout expired")
        if self.cancel_fails:
            self.cancel_fails -= 1
            raise psycopg.OperationalError('connection to server at "db.internal" failed: timeout expired')
        self.cancelling = True
        if self.drops_cancels:
            self.drops_cancels -= 1
        else:
            self.cancelled.set()
        time.sleep(self.cancel_takes)
        self.cancelling = False

    def cursor(self, row_factory=None):
        return FakePostgresCursor(self)

    def close(self):
        self.closed = True
        self.closed_during_cancel = self.closed_during_cancel or self.cancelling


class FakePostgresCursor:
    def __init__(self, connection):
        self.connection = connection
        self.description = None
        self._rows: list[tuple] = []

    def _run(self, query, extended):
        import psycopg

        connection = self.connection
        connection.statements.append(query)
        if not connection.in_transaction:
            connection.alone.append(query)
        # The extended protocol runs a single statement; the simple one runs them all, as PostgreSQL does. A body in
        # dollar quotes is one string.
        if extended and ";" in re.sub(r"\$\$.*?\$\$", "", query, flags=re.DOTALL):
            raise Exception("cannot insert multiple commands into a prepared statement")
        if query.startswith("SET LOCAL"):
            return
        if connection.in_transaction and connection.refused_in_transaction is not None:
            time.sleep(connection.first_run)
            raise connection.refused_in_transaction
        if not connection.in_transaction and connection.runs_until_cancelled:
            connection.started_alone = time.monotonic()
            # The server ignores a cancel that comes before the statement does.
            connection.cancelled.clear()
            if connection.cancelled.wait(connection.runs_for):
                raise connection.cancel_error or psycopg.errors.QueryCanceled("canceling statement due to user request")
        if connection.error:
            raise connection.error
        self.description = [SimpleNamespace(name=name) for name in connection.columns] or None
        self._rows = list(connection.rows)

    def execute(self, query, parameters=None):
        if self.connection.pipelined:
            self.connection.queued.append(lambda: self._run(query, extended=True))
        else:
            self._run(query, extended=parameters is not None)

    def stream(self, query, parameters=None):
        self._run(query, extended=True)
        for row in self._rows:
            self.connection.streamed.append(row)
            yield row

    def fetchmany(self, size):
        rows, self._rows = self._rows[:size], self._rows[size:]
        return rows

    def fetchall(self):
        rows, self._rows = self._rows, []
        return rows

    def close(self):
        pass


def server_error(kind, message, detail=None, context=None):
    """A psycopg error as PostgreSQL sends it: its diagnostic fields, and its text as psycopg gives it."""
    import psycopg
    from psycopg.pq import DiagnosticField

    info = {DiagnosticField.MESSAGE_PRIMARY: message.encode()}
    text = message
    if detail is not None:
        info[DiagnosticField.MESSAGE_DETAIL] = detail.encode()
        text += f"\nDETAIL:  {detail}"
    if context is not None:
        info[DiagnosticField.CONTEXT] = context.encode()
        text += f"\nCONTEXT:  {context}"
    return getattr(psycopg.errors, kind)(text, info=info)


class FakeMySQL:
    def __init__(
        self,
        columns=("id",),
        rows=(),
        error=None,
        server="8.4.3",
        until=None,
        kill=None,
        identity=("3e11fa47-71ca-11e1-9e33-c80aa9429562", "db-1"),
        asked=None,
    ):
        self.columns, self.rows, self.error, self.server = list(columns), list(rows), error, server
        # A statement waits for `until` before it ends, as one the server runs on does; `kill` is what a KILL QUERY
        # sent on this connection does.
        self.until, self.kill = until, kill
        # The server's @@server_uuid and @@hostname, or None for one that has no @@server_uuid; `asked` is set once
        # they are asked for.
        self.identity, self.asked = identity, asked
        self.connection_id = 42
        self.statements: list[tuple] = []
        self.unread_result = False
        self.committed = False
        self.ended = None

    def get_server_info(self):
        return self.server

    def cursor(self):
        return FakeMySQLCursor(self)

    def commit(self):
        self.committed = True

    def close(self):
        self.ended = "close"

    def shutdown(self):
        self.ended = "shutdown"


class FakeMySQLCExtension(FakeMySQL):
    """A connection of mysql-connector's C extension, which has no shutdown()."""

    def shutdown(self):
        raise NotImplementedError


class FakeMySQLCursor:
    def __init__(self, connection):
        self.connection = connection
        self.description = None
        self._rows: list[tuple] = []

    def execute(self, query, parameters=None):
        self.connection.statements.append((query, parameters))
        if query.startswith(("SET ", "START TRANSACTION")):
            return
        if query == "KILL QUERY %s":
            self.connection.kill(*parameters)
            return
        if query == "SELECT @@server_uuid, @@hostname":
            if self.connection.asked is not None:
                self.connection.asked.set()
            if self.connection.identity is None:
                raise unknown_variable()
            self.description, self._rows = [("@@server_uuid",), ("@@hostname",)], [self.connection.identity]
            return
        if self.connection.until is not None:
            assert self.connection.until.wait(5)
        if self.connection.error:
            raise self.connection.error
        self.description = [(name,) for name in self.connection.columns] or None
        self._rows = list(self.connection.rows)
        self.connection.unread_result = bool(self.description)

    def fetchmany(self, size):
        rows, self._rows = self._rows[:size], self._rows[size:]
        self.connection.unread_result = bool(self._rows)
        return rows

    def fetchall(self):
        rows, self._rows = self._rows, []
        self.connection.unread_result = False
        return rows


class FakeClickHouse:
    """A clickhouse-connect client: the settings its user may change, the blocks of rows a query streams, and what a
    command sends back."""

    SETTINGS = ("readonly", "max_execution_time", "timeout_overflow_mode", "limit")

    def __init__(
        self,
        columns=("number",),
        blocks=(),
        error=None,
        readonly="0",
        fixed=(),
        unknown=(),
        profile=None,
        bounds=None,
        release=None,
        command_result=None,
        command_waits=False,
    ):
        from clickhouse_connect.driver.summary import QuerySummary

        values = {"readonly": readonly} | (profile or {})
        # system.settings for the user: each setting's value, whether they may not change it, and the least and most
        # a constraint of their settings profile lets them change it to.
        self.system_settings = [
            (name, values.get(name, "0"), int(name in fixed), *(bounds or {}).get(name, (None, None)))
            for name in self.SETTINGS
            if name not in unknown
        ]
        # The client's own copy, which it reads as it connects, without the bounds.
        self.server_settings = {
            name: SimpleNamespace(value=value, readonly=flag) for name, value, flag, _, _ in self.system_settings
        }
        self.read_error = None
        self.columns, self.blocks, self.error = list(columns), list(blocks), error
        self.queries: list[dict] = []
        self.commands: list[str] = []
        self.streamed: list[list] = []
        # The kills sent and the responses closed, in order: clickhouse-connect reads the rest of a response before
        # it closes it, which takes until `release` is set, if it is given.
        self.events: list[str] = []
        self.release = release
        self.closed = threading.Event()
        # What a statement the stream can't send gets back: a summary, as for one without a result set, unless given.
        self.command_result = QuerySummary() if command_result is None else command_result
        self.command_calls: list[dict] = []
        # Such a statement waits for a kill, if it is to, and then fails as the server's cancel does.
        self.killed = threading.Event() if command_waits else None

    @contextmanager
    def query_row_block_stream(self, query, parameters=None, settings=None, query_formats=None):
        for name in settings or {}:
            if (setting := self.server_settings.get(name)) is not None and setting.readonly:
                raise Exception(f"Setting {name} is readonly")
        self.queries.append({"query": query, "parameters": parameters, "settings": settings})
        if self.error:
            raise self.error
        try:
            yield FakeBlockStream(self)
        finally:
            if self.release is not None:
                self.release.wait(2)
            self.events.append("closed")
            self.closed.set()

    def command(self, command, parameters=None, settings=None):
        if settings is None:
            # The executor's kill.
            self.commands.append(command)
            self.events.append(command)
            if self.killed is not None:
                self.killed.set()
            return None
        for name in settings:
            if (setting := self.server_settings.get(name)) is not None and setting.readonly:
                raise Exception(f"Setting {name} is readonly")
        self.command_calls.append({"command": command, "parameters": parameters, "settings": settings})
        if self.killed is not None:
            assert self.killed.wait(5)
            raise Exception("Code: 394. DB::Exception: Query was cancelled. (QUERY_WAS_CANCELLED)")
        if self.error:
            raise self.error
        return self.command_result

    def query(self, query, parameters=None):
        from clickhouse_connect.driver.binding import bind_query

        if self.read_error:
            raise self.read_error
        sent, _ = bind_query(query, parameters)
        return SimpleNamespace(result_rows=[row for row in self.system_settings if f"'{row[0]}'" in sent])


class FakeBlockStream:
    def __init__(self, client):
        self.client = client
        self.source = SimpleNamespace(column_names=client.columns)

    def __iter__(self):
        for block in self.client.blocks:
            self.client.streamed.append(block)
            yield block


def run(connection, query, parameters=None, **fields):
    tool = SQLExecutor(connection=connection, **fields)
    return tool.execute(tool.input_schema(query=query, parameters=parameters))


@pytest.fixture
def postgres(mocker):
    fake = FakePostgres(columns=("id", "name"), rows=[(i, f"n{i}") for i in range(1, 6)])
    connect = mocker.patch("psycopg.connect", return_value=fake)
    fake.connect = connect
    return fake


@pytest.mark.parametrize("connection", [PG, REDSHIFT])
def test_a_read_only_query_runs_in_a_read_only_transaction_within_the_limits(postgres, connection):
    result = run(
        connection, "SELECT id, name FROM customers;", writes_allowed=False, max_rows=2, query_timeout_seconds=1.5
    )

    assert result == {
        "content": [{"id": 1, "name": "n1"}, {"id": 2, "name": "n2"}],
        "columns": ["id", "name"],
        "truncated": True,
    }
    assert postgres.transactions == [{"read_only": True, "force_rollback": True}]
    assert postgres.statements == ["SET LOCAL statement_timeout = 1500", "SELECT id, name FROM customers"]
    # One row past the limit says there are more, and the rest are never read.
    assert len(postgres.streamed) == 3
    assert postgres.closed


def test_writes_commit_when_allowed(postgres):
    run(PG, "UPDATE customers SET name = 'x'", writes_allowed=True)

    # The server's default rather than READ WRITE, which a hot standby refuses to begin, even to read.
    assert postgres.transactions == [{"read_only": None, "force_rollback": False}]


@pytest.mark.parametrize(
    "query",
    ["SET LOCAL statement_timeout = 0; SELECT pg_sleep(100)", "COMMIT; SELECT pg_sleep(100)"],
)
def test_writes_run_one_statement_per_call(postgres, query):
    """Of several statements, a SET or a COMMIT would lift the time limit for the rest, or end the transaction."""
    with pytest.raises(ToolExecutionException, match="run one statement per call"):
        run(PG, query, writes_allowed=True, query_timeout_seconds=2)


@pytest.mark.parametrize("connection", [PG, REDSHIFT])
@pytest.mark.parametrize(
    "query, refusal, message",
    [
        ("VACUUM orders", "ActiveSqlTransaction", "VACUUM cannot run inside a transaction block"),
        (
            "CREATE INDEX CONCURRENTLY orders_placed ON orders (placed_at)",
            "ActiveSqlTransaction",
            "CREATE INDEX CONCURRENTLY cannot run inside a transaction block",
        ),
        # PostgreSQL answering in German, as lc_messages may have it.
        ("VACUUM orders", "ActiveSqlTransaction", "VACUUM kann nicht in einem Transaktionsblock laufen"),
        # Redshift, which documents no SQLSTATE for it.
        ("VACUUM orders", "InternalError_", "VACUUM cannot run inside a transaction block"),
    ],
)
def test_writes_the_server_refuses_in_a_transaction_run_outside_one(postgres, connection, query, refusal, message):
    """VACUUM, CREATE INDEX CONCURRENTLY and others refuse to run in a transaction block before they do anything:
    they run again outside one, with no session setting, which would outlive the query on a server a pooler such as
    PgBouncer shares with other clients."""
    postgres.columns = []
    postgres.refused_in_transaction = server_error(refusal, message)

    result = run(connection, query, writes_allowed=True, max_rows=1000, query_timeout_seconds=60)

    assert result == {"content": [], "columns": [], "truncated": False}
    assert postgres.statements == ["SET LOCAL statement_timeout = 60000", query, query]
    assert postgres.alone == [query]
    assert postgres.transactions == [{"read_only": None, "force_rollback": False}]
    assert postgres.cancels == []


@pytest.mark.parametrize(
    "connection, query",
    [
        (PG, "CALL archive_orders()"),
        (REDSHIFT, "call load_staging()"),
        (PG, "/* nightly */ CALL archive_orders()"),
        (REDSHIFT, "-- nightly\nCALL load_staging()"),
        (PG, "DO $$ BEGIN DELETE FROM carts WHERE placed_at < now() - interval '30 days'; COMMIT; END $$"),
    ],
)
def test_a_procedure_runs_outside_a_transaction_from_the_start(postgres, connection, query):
    """A procedure may commit, which the server refuses in a transaction block only once it gets there: a second run
    outside one would do again what the first did, a call to another server or a file written among it, with only the
    time the first left."""
    postgres.columns = []

    result = run(connection, query, writes_allowed=True, max_rows=1000, query_timeout_seconds=60)

    assert result == {"content": [], "columns": [], "truncated": False}
    assert postgres.statements == [query]
    assert postgres.alone == [query]
    assert postgres.transactions == []


@pytest.mark.parametrize("query", ["SELECT archive_orders()", "INSERT INTO calls (id) VALUES (1)"])
def test_a_statement_that_only_names_a_procedure_runs_in_a_transaction(postgres, query):
    """A function can't commit, and neither can an INSERT into a table named calls."""
    run(PG, query, writes_allowed=True, max_rows=1000, query_timeout_seconds=60)

    assert postgres.statements == ["SET LOCAL statement_timeout = 60000", query]
    assert postgres.alone == []


@pytest.mark.parametrize("query", ["VACUUM FULL orders", "CALL archive_orders()"])
def test_a_write_run_outside_a_transaction_is_cancelled_at_the_time_limit(postgres, query):
    """A procedure may have committed part of its work by then, and VACUUM some of the tables it cleans: reading less
    would not help, and what it committed stays."""
    postgres.refused_in_transaction = server_error(
        "ActiveSqlTransaction", "VACUUM cannot run inside a transaction block"
    )
    postgres.runs_until_cancelled = True

    with pytest.raises(ToolExecutionException) as stopped:
        run(PG, query, writes_allowed=True, query_timeout_seconds=0.05)

    assert str(stopped.value) == (
        "PostgreSQL: the query ran longer than 0.05 seconds and was stopped. It ran outside a transaction block, so "
        "anything it committed by then stays: check what it changed before running it again."
    )
    assert len(postgres.cancels) == 1
    assert postgres.alone == [query]


def test_a_redshift_statement_run_outside_a_transaction_reads_its_cancel_as_the_time_limit(postgres):
    """Redshift documents no SQLSTATE for a cancel: its words say it."""
    postgres.runs_until_cancelled = True
    postgres.cancel_error = server_error("InternalError_", "Query (1234) cancelled on user's request")

    with pytest.raises(ToolExecutionException) as stopped:
        run(REDSHIFT, "CALL load_staging()", writes_allowed=True, query_timeout_seconds=0.05)

    assert str(stopped.value) == (
        "Amazon Redshift: the query ran longer than 0.05 seconds and was stopped. It ran outside a transaction block, "
        "so anything it committed by then stays: check what it changed before running it again."
    )


def test_a_statement_that_fails_on_its_own_after_a_lost_cancel_reads_as_the_servers(postgres):
    """A cancel PgBouncer lost stops nothing: the procedure's own error comes later, and is the server's."""
    postgres.runs_until_cancelled = True
    postgres.runs_for = 0.3
    postgres.drops_cancels = 1
    postgres.error = server_error("UniqueViolation", 'duplicate key value violates unique constraint "orders_pkey"')

    with pytest.raises(ToolExecutionException) as failed:
        run(PG, "CALL archive_orders()", writes_allowed=True, query_timeout_seconds=0.05)

    assert str(failed.value) == (
        "PostgreSQL: the query ran outside a transaction block, so anything it committed before this error stays: "
        'check what it changed before running it again. duplicate key value violates unique constraint "orders_pkey"'
    )
    assert len(postgres.cancels) == 1


def test_a_cancel_lost_on_the_way_is_sent_again_until_the_statement_stops(postgres):
    """PgBouncer loses a cancel sent while the client waits for a server, and the server one that comes before the
    statement does: the statement would then run on with no limit at all."""
    postgres.runs_until_cancelled = True
    postgres.runs_for = 3.0
    postgres.drops_cancels = 1

    with pytest.raises(ToolExecutionException, match="ran longer than 0.05 seconds and was stopped"):
        run(PG, "CALL archive_orders()", writes_allowed=True, query_timeout_seconds=0.05)

    assert len(postgres.cancels) == 2


def test_a_cancel_that_fails_is_sent_again_and_logged_once(postgres, mocker, caplog):
    mocker.patch("dynamiq.nodes.tools.sql_executor._CANCEL_EVERY_SECONDS", 0.25)
    postgres.runs_until_cancelled = True
    postgres.cancel_fails = 3

    with pytest.raises(ToolExecutionException, match="ran longer than 0.05 seconds and was stopped"):
        run(PG, "CALL archive_orders()", writes_allowed=True, query_timeout_seconds=0.05)

    assert len(postgres.cancels) == 4
    assert sum("failed to cancel a statement past its time limit" in record.message for record in caplog.records) == 1


def test_a_cancel_under_way_ends_before_the_connection_closes(postgres):
    """libpq reads the connection as a cancel starts, and would read it freed once it closed."""
    postgres.runs_until_cancelled = True
    postgres.cancel_takes = 0.2

    with pytest.raises(ToolExecutionException, match="was stopped"):
        run(PG, "CALL archive_orders()", writes_allowed=True, query_timeout_seconds=0.05)

    assert not postgres.closed_during_cancel


def test_a_statement_run_outside_a_transaction_that_ends_in_time_is_answered_at_once_and_never_cancelled(postgres):
    postgres.columns = []
    started = time.monotonic()

    run(PG, "CALL archive_orders()", writes_allowed=True, query_timeout_seconds=0.5)

    assert time.monotonic() - started < 0.4
    time.sleep(0.6)
    assert postgres.cancels == []


@pytest.mark.parametrize(
    "connection, kind, text, fields, message",
    [
        # An administrator's pg_cancel_backend().
        (
            PG,
            "QueryCanceled",
            "canceling statement due to user request",
            {},
            "PostgreSQL: the query ran outside a transaction block, so anything it committed before this error stays: "
            "check what it changed before running it again. canceling statement due to user request",
        ),
        # The statement_timeout of the role or the database, which no SET LOCAL replaces outside a transaction block.
        (
            PG,
            "QueryCanceled",
            "canceling statement due to statement timeout",
            {},
            "PostgreSQL: the query ran outside a transaction block, so anything it committed before this error stays: "
            "check what it changed before running it again. canceling statement due to statement timeout",
        ),
        # Redshift words its statement_timeout and an administrator's CANCEL alike.
        (
            REDSHIFT,
            "QueryCanceled",
            "Query (1234) cancelled on user's request",
            {},
            "Amazon Redshift: the query ran outside a transaction block, so anything it committed before this error "
            "stays: check what it changed before running it again. Query (1234) cancelled on user's request",
        ),
        # A statement of the procedure after the batches it committed.
        (
            PG,
            "UniqueViolation",
            'duplicate key value violates unique constraint "orders_pkey"',
            {
                "detail": "Key (id)=(1) already exists.",
                "context": 'SQL statement "INSERT INTO orders VALUES (1)"\nPL/pgSQL function archive_orders() line 5',
            },
            "PostgreSQL: the query ran outside a transaction block, so anything it committed before this error stays: "
            "check what it changed before running it again. "
            'duplicate key value violates unique constraint "orders_pkey"'
            "\nDETAIL:  Key (id)=(1) already exists."
            '\nCONTEXT:  SQL statement "INSERT INTO orders VALUES (1)"\nPL/pgSQL function archive_orders() line 5',
        ),
    ],
)
def test_a_failure_outside_a_transaction_reads_as_the_servers_and_says_what_stays(
    postgres, connection, kind, text, fields, message
):
    """Whatever stopped it, a statement outside a transaction block may have committed part of its work by then, and
    only the tool's own cancel is the time limit."""
    postgres.error = server_error(kind, text, **fields)

    with pytest.raises(ToolExecutionException) as failed:
        run(connection, "CALL archive_orders()", writes_allowed=True, query_timeout_seconds=60)

    assert str(failed.value) == message
    assert postgres.cancels == []


def test_a_cancel_that_gets_no_answer_holds_the_answer_no_longer_than_its_own_time_limit(postgres, mocker):
    """A cancel goes over a connection of its own, which a server that stopped answering leaves waiting: a statement
    that ends meanwhile is answered once the cancel gives up, rather than after libpq's 30 seconds."""
    mocker.patch("dynamiq.nodes.tools.sql_executor._CANCEL_TIMEOUT_SECONDS", 0.2)
    postgres.columns = []
    postgres.runs_until_cancelled = True
    postgres.runs_for = 0.5
    postgres.cancel_hangs = True
    started = time.monotonic()

    result = run(PG, "CALL archive_orders()", writes_allowed=True, query_timeout_seconds=0.05)

    assert result == {"content": [], "columns": [], "truncated": False}
    assert time.monotonic() - started < 2


def test_a_statement_no_cancel_stops_is_cancelled_a_bounded_number_of_times(postgres, mocker, caplog):
    """A pooler that loses every cancel would otherwise get one each second for as long as the statement runs."""
    mocker.patch("dynamiq.nodes.tools.sql_executor._CANCEL_EVERY_SECONDS", 0.05)
    mocker.patch("dynamiq.nodes.tools.sql_executor._CANCEL_ATTEMPTS", 3)
    postgres.columns = []
    postgres.runs_until_cancelled = True
    postgres.runs_for = 1.5
    postgres.drops_cancels = 1000

    result = run(PG, "CALL archive_orders()", writes_allowed=True, query_timeout_seconds=0.05)

    assert result == {"content": [], "columns": [], "truncated": False}
    assert len(postgres.cancels) == 3
    assert sum("ran on past its time limit" in record.message for record in caplog.records) == 1


def test_a_write_run_outside_a_transaction_has_the_time_its_first_run_left(postgres):
    """A statement refused in a transaction block 0.6 seconds into its 1 second limit, as over a slow network, is
    cancelled 0.4 seconds into its run outside one, rather than given the whole second again."""
    postgres.refused_in_transaction = server_error(
        "ActiveSqlTransaction", "VACUUM cannot run inside a transaction block"
    )
    postgres.runs_until_cancelled = True
    postgres.first_run = 0.6

    with pytest.raises(ToolExecutionException, match="ran longer than 1 seconds and was stopped"):
        run(PG, "VACUUM orders", writes_allowed=True, query_timeout_seconds=1)

    assert postgres.cancels[0] - postgres.started_alone < 0.7


def test_a_write_the_server_refuses_for_another_reason_runs_once(postgres):
    import psycopg

    postgres.refused_in_transaction = psycopg.errors.FeatureNotSupported(
        "cannot use a deferrable unique constraint for ON CONFLICT"
    )

    with pytest.raises(ToolExecutionException, match="deferrable unique constraint"):
        run(PG, "INSERT INTO orders VALUES (1) ON CONFLICT (id) DO NOTHING", writes_allowed=True, max_rows=10)

    assert postgres.alone == []


@pytest.mark.parametrize(
    "refusal, message, fields",
    [
        # VACUUM run by a function the statement called, after work of the function's own.
        (
            "ActiveSqlTransaction",
            "VACUUM cannot run inside a transaction block",
            {"context": 'SQL statement "VACUUM orders"\nPL/pgSQL function tidy_orders() line 3 at EXECUTE'},
        ),
        # A value in the error's detail holds the words of the refusal.
        (
            "UniqueViolation",
            'duplicate key value violates unique constraint "notes_body_key"',
            {"detail": "Key (body)=(cannot run inside a transaction block) already exists."},
        ),
        # So does a value its message quotes.
        (
            "InvalidTextRepresentation",
            'invalid input syntax for type integer: "cannot run inside a transaction block"',
            {},
        ),
    ],
)
def test_a_write_refused_for_what_it_called_or_for_a_value_runs_once(postgres, refusal, message, fields):
    """Only the statement's own refusal comes before it does anything: a function it called may have done work a
    second run would do again."""
    postgres.refused_in_transaction = server_error(refusal, message, **fields)

    with pytest.raises(ToolExecutionException, match=re.escape(message)):
        run(PG, "SELECT tidy_orders()", writes_allowed=True, query_timeout_seconds=60)

    assert postgres.alone == []


def test_a_read_only_query_the_server_refuses_in_a_transaction_never_runs_outside_one(postgres):
    """Outside its transaction, it would no longer be read-only."""
    postgres.refused_in_transaction = server_error(
        "ActiveSqlTransaction", "VACUUM cannot run inside a transaction block"
    )

    with pytest.raises(ToolExecutionException, match="cannot run inside a transaction block"):
        run(PG, "SELECT id FROM orders", writes_allowed=False)

    assert postgres.alone == []


def test_a_row_limit_alone_keeps_writes_on_postgresql(postgres):
    """Where writes always ran, a row limit doesn't take them away: only writes_allowed=False does."""
    result = run(PG, "SELECT id, name FROM customers", max_rows=4)

    assert postgres.transactions == [{"read_only": None, "force_rollback": False}]
    assert len(result["content"]) == 4 and result["truncated"]


def test_a_time_limit_alone_applies_on_postgresql(postgres):
    run(PG, "SELECT id, name FROM customers", query_timeout_seconds=3)

    assert postgres.transactions == [{"read_only": None, "force_rollback": False}]
    assert postgres.statements[0] == "SET LOCAL statement_timeout = 3000"


@pytest.mark.parametrize("timeout", [1e12, float("inf")])
def test_limits_past_what_databases_take_hold_as_the_furthest_they_take(postgres, timeout):
    """PostgreSQL refuses a statement_timeout past 2,147,483,647 milliseconds, and Python slices no further than
    sys.maxsize rows: a limit past either would fail every query."""
    result = run(PG, "SELECT id FROM t", writes_allowed=False, max_rows=10**30, query_timeout_seconds=timeout)

    assert len(result["content"]) == 5 and not result["truncated"]
    assert postgres.statements[0] == "SET LOCAL statement_timeout = 2147483000"


def test_postgresql_without_limits_runs_as_before(postgres):
    run(PG, "SELECT id, name FROM customers")

    assert postgres.transactions == []


def test_snowflake_ignores_the_limits(mocker):
    cursor = mocker.Mock()
    cursor.fetchall.return_value = [{"n": 1}]
    mocker.patch("snowflake.connector.connect", return_value=mocker.Mock(cursor=mocker.Mock(return_value=cursor)))
    snowflake = Snowflake(user="u", password="p", database="d", account="a", warehouse="w", schema="s")

    result = run(snowflake, "DELETE FROM t", writes_allowed=False, max_rows=1)

    assert result == {"content": [{"n": 1}]}


@pytest.mark.parametrize(
    "connection, query",
    [
        (PG, "INSERT INTO t VALUES (1)"),
        (PG, "/* a comment */ DELETE FROM t"),
        (PG, "-- a comment\rDROP TABLE t"),
        (PG, "/* /* nested */ */ SELECT 1"),
        (PG, "/* never closed SELECT 1"),
        (PG, "COPY t TO PROGRAM 'id'"),
        (PG, "# not a comment here\nSELECT 1"),
        (PG, "CALL refresh()"),
        (REDSHIFT, "UNLOAD ('select 1') TO 's3://bucket/x'"),
        (MY, "/*! DELETE FROM t */"),
        # MySQL, MariaDB and ClickHouse end a line comment at a line feed alone, PostgreSQL at a carriage return too.
        (MY, "-- a comment\rSELECT 1\nDELETE FROM t"),
        (MY, "# a comment\rSELECT 1\nSET GLOBAL max_connections = 1"),
        (CH, "-- a comment\rSELECT 1\nBACKUP TABLE t TO Disk('backups', 'x')"),
        # MariaDB runs what its own executable comments hold.
        (MY, "/*M! SET GLOBAL max_connections = 1, @x = */ (SELECT 1)"),
        (MY, "REPLACE INTO t VALUES (1)"),
        (MY, "SET GLOBAL max_connections = 1"),
        (MY, "LOAD DATA INFILE 'x' INTO TABLE t"),
        (CH, "BACKUP TABLE t TO Disk('backups', 'x')"),
        (CH, "INSERT INTO FUNCTION file('x.csv') SELECT 1"),
        (CH, "OPTIMIZE TABLE t FINAL"),
    ],
)
def test_a_read_only_query_that_does_not_start_by_reading_is_refused_before_connecting(mocker, connection, query):
    connects = [mocker.patch(name) for name in ("psycopg.connect", "mysql.connector.connect")]
    connects.append(mocker.patch("clickhouse_connect.get_client"))

    with pytest.raises(ToolExecutionException, match="only statements that read run") as refused:
        run(connection, query, writes_allowed=False)

    assert refused.value.recoverable
    assert not any(connect.called for connect in connects)


@pytest.mark.parametrize(
    "query",
    [
        "SELECT * FROM t INTO OUTFILE '/tmp/t.csv'",
        "SELECT * FROM t INTO/**/OUTFILE '/tmp/t.csv'",
        "SELECT * FROM t INTO -- why\n OUTFILE '/tmp/t.csv'",
        "SELECT * FROM t into\toutfile '/tmp/t.csv'",
        "SELECT * FROM t INTO DUMPFILE '/tmp/t.bin'",
    ],
)
def test_mysql_refuses_a_select_that_writes_a_file(mocker, query):
    connect = mocker.patch("mysql.connector.connect")

    with pytest.raises(ToolExecutionException, match="writes a file"):
        run(MY, query, writes_allowed=False)

    assert not connect.called


@pytest.mark.parametrize(
    "query",
    [
        # Its version runs into the word, so no word boundary sets OUTFILE apart.
        "SELECT 1 INTO /*!50000OUTFILE*/ '/tmp/t.csv'",
        "SELECT 1 /*!, (SELECT SLEEP(100)) */",
        "SELECT 1 /*M!, 2 */",
    ],
)
def test_mysql_refuses_a_read_that_holds_an_executable_comment(mocker, query):
    connect = mocker.patch("mysql.connector.connect")

    with pytest.raises(ToolExecutionException, match="executable comments"):
        run(MY, query, writes_allowed=False)

    assert not connect.called


@pytest.mark.parametrize(
    "query",
    [
        "SELECT /*+ MAX_EXECUTION_TIME(0) */ * FROM t",
        "SELECT /*+ BKA(t) max_execution_time(100000) */ * FROM t",
        "SELECT /*+ SET_VAR(max_execution_time = 0) */ * FROM t",
        "WITH x AS (SELECT /*+ SET_VAR(sql_select_limit = 1000000) */ 1) SELECT * FROM x",
    ],
)
@pytest.mark.parametrize("limits", [{"writes_allowed": False}, {"query_timeout_seconds": 5}])
def test_mysql_refuses_hints_that_would_lift_its_limits(mocker, query, limits):
    connect = mocker.patch("mysql.connector.connect")

    with pytest.raises(ToolExecutionException, match="optimizer hints"):
        run(MY, query, **limits)

    assert not connect.called


@pytest.mark.parametrize(
    "query",
    [
        "SELECT 1 AS `/*+`, 2 AS set_var",
        "SELECT '/*+', @@max_execution_time",
        (
            "SELECT digest_text FROM performance_schema.events_statements_summary_by_digest "
            "WHERE digest_text LIKE '%/*+%' AND digest_text LIKE '%MAX_EXECUTION_TIME%'"
        ),
    ],
)
def test_mysql_runs_a_query_whose_strings_or_names_hold_what_opens_a_hint(mocker, query):
    """A hint ends at the first */ after it: what opens one in a string or a quoted name, and never ends, is no hint."""
    connection = FakeMySQL(columns=("x",))
    mocker.patch("mysql.connector.connect", return_value=connection)

    run(MY, query, writes_allowed=False, query_timeout_seconds=5)

    assert (query, None) in connection.statements


@pytest.mark.parametrize(
    "query",
    [
        "SET STATEMENT max_statement_time = 0 FOR SELECT SLEEP(100)",
        "set statement max_statement_time=0 for update t set n = n + 1",
        "SET /* why */ STATEMENT sql_select_limit = DEFAULT FOR SELECT * FROM t",
        "-- why\n# why\n/* why */ SET\nSTATEMENT max_statement_time = 0 FOR SELECT SLEEP(100)",
        "/*M!100000 SET STATEMENT max_statement_time = 0 FOR */ SELECT SLEEP(100)",
        "/*!SET STATEMENT max_statement_time = 0 FOR*/ SELECT SLEEP(100)",
        "/*!-- why\n*/ SET STATEMENT max_statement_time = 0 FOR SELECT SLEEP(100)",
        # -- starts a comment before a control character too, not only before a space.
        "SET--\x01\nSTATEMENT max_statement_time = 0 FOR SELECT SLEEP(100)",
        "SET--\x7f\nSTATEMENT max_statement_time = 0 FOR SELECT SLEEP(100)",
    ],
)
@pytest.mark.parametrize("limits", [{"writes_allowed": False}, {"writes_allowed": True, "query_timeout_seconds": 5}])
def test_mysql_refuses_set_statement_which_would_lift_its_limits(mocker, query, limits):
    connect = mocker.patch("mysql.connector.connect")

    with pytest.raises(ToolExecutionException, match="SET STATEMENT"):
        run(MY, query, **limits)

    assert not connect.called


@pytest.mark.parametrize(
    "query",
    ["UPDATE t SET statement = 'x' WHERE id = 1", "SET @statement = 1", "SELECT 'SET STATEMENT' AS statement"],
)
def test_mysql_runs_a_write_that_only_names_a_statement(mocker, query):
    connection = FakeMySQL(columns=())
    mocker.patch("mysql.connector.connect", return_value=connection)

    run(MY, query, writes_allowed=True, query_timeout_seconds=5)

    assert (query, None) in connection.statements


@pytest.mark.parametrize(
    "connection, query",
    [
        (PG, "  -- why\n  select 1"),
        (PG, "/* why */ WITH x AS (SELECT 1) SELECT * FROM x"),
        (PG, "(SELECT 1) UNION (SELECT 2)"),
        (PG, "EXPLAIN SELECT 1"),
        (REDSHIFT, "SHOW search_path"),
        (MY, "# why\nTABLE t"),
        (MY, "-- why\r\nSELECT 1"),
        (PG, "-- why\r\n\r\nSELECT 1"),
        (MY, "SELECT /*+ NO_INDEX(t) */ * FROM t"),
        (MY, "VALUES ROW(1)"),
        (MY, "DESC t"),
    ],
)
def test_reads_run(mocker, connection, query):
    mocker.patch("psycopg.connect", return_value=FakePostgres())
    mocker.patch("mysql.connector.connect", return_value=FakeMySQL())

    assert run(connection, query, writes_allowed=False)["truncated"] is False


@pytest.mark.parametrize("query", ["", "  ", ";", " ; "])
def test_an_empty_query_is_refused(mocker, query):
    connect = mocker.patch("psycopg.connect")

    with pytest.raises(ToolExecutionException, match="the query is empty"):
        run(PG, query, writes_allowed=False)

    assert not connect.called


@pytest.mark.parametrize(
    "connection, error, message",
    [
        (PG, "canceling statement due to statement timeout", "ran longer than 2 seconds and was stopped"),
        (REDSHIFT, "Query (150) cancelled on user's request", "ran longer than 2 seconds and was stopped"),
        # A replica cancels a long read that holds back replay, which a time limit doesn't explain.
        (
            PG,
            "canceling statement due to conflict with recovery",
            "PostgreSQL: canceling statement due to conflict with recovery",
        ),
        (PG, "canceling statement due to lock timeout", "PostgreSQL: canceling statement due to lock timeout"),
        (
            MY,
            "3024 (HY000): Query execution was interrupted, maximum statement execution time exceeded",
            "ran longer than 2 seconds and was stopped",
        ),
        (
            MY,
            "1969 (70100): Query execution was interrupted (max_statement_time exceeded)",
            "ran longer than 2 seconds and was stopped",
        ),
        (
            CH,
            "Code: 159. DB::Exception: Timeout exceeded: elapsed 2000 ms. (TIMEOUT_EXCEEDED)",
            "ran longer than 2 seconds and was stopped",
        ),
        (PG, "cannot execute INSERT in a read-only transaction", "only statements that read run. cannot execute"),
        (MY, "1792 (25006): Cannot execute statement in a READ ONLY transaction.", "only statements that read run."),
        (
            CH,
            "Code: 164. DB::Exception: Cannot modify 'max_threads' setting in readonly mode. (READONLY)",
            "they can't change settings: leave out SETTINGS",
        ),
        (
            CH,
            "Code: 164. DB::Exception: codex: Cannot execute query in readonly mode. (READONLY)",
            "only statements that read run. Code: 164",
        ),
        (PG, "cannot insert multiple commands into a prepared statement", "run one statement per call."),
        (CH, "Syntax error (Multi-statements are not allowed)", "run one statement per call."),
        (PG, 'relation "orders" does not exist', 'relation "orders" does not exist'),
        (MY, "", "the query failed (Exception)"),
    ],
)
def test_a_failed_query_tells_the_agent_what_to_do(mocker, connection, error, message):
    mocker.patch("psycopg.connect", return_value=FakePostgres(error=Exception(error)))
    mocker.patch("mysql.connector.connect", return_value=FakeMySQL(error=Exception(error)))
    mocker.patch("clickhouse_connect.get_client", return_value=FakeClickHouse(error=Exception(error)))

    with pytest.raises(ToolExecutionException) as failed:
        run(connection, "SELECT 1", writes_allowed=False, query_timeout_seconds=2)

    assert message in str(failed.value)
    assert failed.value.recoverable


def test_a_database_that_cannot_be_reached_fails_the_query_not_the_workflow(mocker):
    connect = mocker.patch("psycopg.connect", side_effect=Exception("timeout expired"))
    tool = SQLExecutor(connection=PG, writes_allowed=False)

    assert not connect.called
    with pytest.raises(ToolExecutionException, match="couldn't connect to the database") as failed:
        tool.execute(tool.input_schema(query="SELECT 1"))
    assert failed.value.recoverable


@pytest.mark.parametrize("connection", [PG, MY, CH])
def test_a_connection_through_an_ssh_tunnel_is_refused_rather_than_made_directly(mocker, connection):
    tunnelled = connection.model_copy(update={"ssh_tunnel": SSHTunnel(host="bastion", user="codex")})
    connects = [mocker.patch(name) for name in ("psycopg.connect", "mysql.connector.connect")]
    connects.append(mocker.patch("clickhouse_connect.get_client"))

    with pytest.raises(ToolExecutionException, match="SSH tunnel") as refused:
        run(tunnelled, "SELECT 1", writes_allowed=False)

    assert refused.value.recoverable
    assert not any(connect.called for connect in connects)


def test_a_stored_workflow_keeps_its_ssh_tunnel_through_a_dump_and_its_queries_stay_refused(mocker, tmp_path):
    connect = mocker.patch("psycopg.connect")
    stored = tmp_path / "stored.yaml"
    stored.write_text(TUNNELLED_WORKFLOW)
    dumped = tmp_path / "dumped.yaml"

    Workflow.from_yaml_file(str(stored), init_components=True).to_yaml_file(dumped)
    node = Workflow.from_yaml_file(str(dumped), init_components=True).flow.nodes[0]

    tunnel = node.connection.ssh_tunnel
    assert (tunnel.host, tunnel.port, tunnel.user) == ("bastion.example.com", 22, "ubuntu")
    assert tunnel.private_key == "-----BEGIN OPENSSH PRIVATE KEY-----\nkey\n-----END OPENSSH PRIVATE KEY-----\n"
    with pytest.raises(ToolExecutionException, match="SSH tunnel"):
        node.execute(node.input_schema(query="SELECT 1"))
    assert not connect.called


def test_queries_run_on_connections_of_their_own(postgres):
    tool = SQLExecutor(connection=PG, writes_allowed=False)
    for _ in range(3):
        tool.execute(tool.input_schema(query="SELECT 1"))

    assert postgres.connect.call_count == 3


def test_mysql_reads_in_a_read_only_session_within_the_limits(mocker):
    fake = FakeMySQL(columns=("id",), rows=[(i,) for i in range(10)])
    mocker.patch("mysql.connector.connect", return_value=fake)

    result = run(MY, "SELECT id FROM t", writes_allowed=False, max_rows=3, query_timeout_seconds=1.2)

    assert result["content"] == [{"id": 0}, {"id": 1}, {"id": 2}] and result["truncated"]
    assert fake.statements == [
        ("SET SESSION TRANSACTION READ ONLY", None),
        ("SET SESSION max_execution_time = %s", (1200,)),
        ("SELECT @@server_uuid, @@hostname", None),
        ("SET SESSION sql_select_limit = %s", (4,)),
        ("START TRANSACTION READ ONLY", None),
        ("SELECT id FROM t", None),
    ]
    assert not fake.committed
    # The rows past the limit stay unread, which a polite close would wait for.
    assert fake.ended == "shutdown"


def test_mysql_drops_the_rows_a_query_leaves_unread_whichever_driver_python_gets(mocker):
    """mysql-connector picks its C extension where a wheel of it ships for the Python it runs on, and the C extension
    has no shutdown(): a query with a LIMIT of its own past the tool's would fail as its connection closed."""

    connections = []

    def connect(**options):
        rows = [(i,) for i in range(10)]
        connections.append(FakeMySQL(rows=rows) if options.get("use_pure") else FakeMySQLCExtension(rows=rows))
        return connections[-1]

    mocker.patch("mysql.connector.connect", side_effect=connect)

    result = run(MY, "SELECT id FROM t LIMIT 10", writes_allowed=False, max_rows=3)

    assert result["content"] == [{"id": 0}, {"id": 1}, {"id": 2}] and result["truncated"]
    assert [connection.ended for connection in connections] == ["shutdown"]


def interrupted():
    from mysql.connector.errors import DatabaseError

    return DatabaseError(msg="Query execution was interrupted", errno=1317, sqlstate="70100")


def unknown_variable():
    from mysql.connector.errors import DatabaseError

    return DatabaseError(msg="Unknown system variable 'server_uuid'", errno=1193, sqlstate="HY000")


@pytest.mark.parametrize("fields", [{"writes_allowed": False}, {"writes_allowed": True}])
def test_mysql_kills_a_statement_its_own_time_limit_does_not_stop(mocker, fields):
    """MySQL's max_execution_time stops SELECT statements alone: a write, or a SHOW ... WHERE whose condition calls
    SLEEP(), runs on unless the tool kills it, from a connection of its own."""
    mocker.patch("dynamiq.nodes.tools.sql_executor._KILL_GRACE_SECONDS", 0)
    killed = threading.Event()
    statement = FakeMySQL(columns=(), until=killed, error=interrupted())
    killer = FakeMySQL(kill=lambda thread_id: thread_id == statement.connection_id and killed.set())
    mocker.patch("mysql.connector.connect", side_effect=[statement, killer])

    with pytest.raises(ToolExecutionException, match="ran longer than 0.05 seconds and was stopped"):
        run(MY, "SHOW DATABASES WHERE SLEEP(1) = 0", query_timeout_seconds=0.05, **fields)

    assert killer.statements == [("SELECT @@server_uuid, @@hostname", None), ("KILL QUERY %s", (42,))]
    assert killer.ended == "close"
    assert not statement.committed


def test_mysql_commits_a_write_only_once_a_kill_under_way_has_landed(mocker):
    """A kill landing in the commit would fail a write that may have committed, and MySQL drops one that lands
    between statements at the next: so a kill already under way as the statement ends lands before the commit."""
    mocker.patch("dynamiq.nodes.tools.sql_executor._KILL_GRACE_SECONDS", 0)
    events = []
    under_way = threading.Event()

    class Statement(FakeMySQL):
        def commit(self):
            events.append("commit")

    connections = [Statement(columns=(), until=under_way)]

    def connect(**options):
        if connections:
            return connections.pop()
        under_way.set()
        # The kill's own connection takes a while, as the statement ends.
        time.sleep(0.1)
        return FakeMySQL(kill=lambda thread_id: events.append("kill"))

    mocker.patch("mysql.connector.connect", side_effect=connect)

    result = run(MY, "UPDATE t SET a = SLEEP(1)", writes_allowed=True, query_timeout_seconds=0.05)

    assert result == {"content": [], "columns": [], "truncated": False}
    assert events == ["kill", "commit"]


def test_mysql_kills_no_statement_that_ends_in_time(mocker):
    mocker.patch("dynamiq.nodes.tools.sql_executor._KILL_GRACE_SECONDS", 0)
    connect = mocker.patch("mysql.connector.connect", return_value=FakeMySQL(rows=[(1,)]))

    run(MY, "SELECT 1", writes_allowed=False, query_timeout_seconds=0.05)
    time.sleep(0.15)

    assert connect.call_count == 1


def test_mysql_kills_a_statement_from_a_connection_that_reaches_its_server_after_one_that_does_not(mocker):
    """Behind a balancer, or a proxy such as ProxySQL, that spreads connections over several servers, the kill's own
    connection may reach another than the statement's: it connects again until one reaches the statement's."""
    mocker.patch("dynamiq.nodes.tools.sql_executor._KILL_GRACE_SECONDS", 0)
    killed = threading.Event()
    statement = FakeMySQL(columns=(), until=killed, error=interrupted())
    elsewhere = FakeMySQL(identity=("8b3ff4d6-71ca-11e1-9e33-c80aa9429562", "db-2"))
    same = FakeMySQL(kill=lambda thread_id: thread_id == statement.connection_id and killed.set())
    mocker.patch("mysql.connector.connect", side_effect=[statement, elsewhere, same])

    with pytest.raises(ToolExecutionException, match="ran longer than 0.05 seconds and was stopped"):
        run(MY, "UPDATE t SET a = SLEEP(1)", writes_allowed=True, query_timeout_seconds=0.05)

    assert elsewhere.statements == [("SELECT @@server_uuid, @@hostname", None)]
    assert elsewhere.ended == "close"
    assert same.statements == [("SELECT @@server_uuid, @@hostname", None), ("KILL QUERY %s", (42,))]
    assert not statement.committed


def test_mysql_kills_no_statement_on_another_server_than_the_one_that_runs_it(mocker):
    """On another server the statement's id names someone else's session: where each of the few connections the kill
    tries reaches another server, nothing is killed."""
    mocker.patch("dynamiq.nodes.tools.sql_executor._KILL_GRACE_SECONDS", 0)
    asked = threading.Event()
    # The statement ends once the kill's connection has asked its server which it is.
    statement = FakeMySQL(columns=(), until=asked)
    elsewhere = [FakeMySQL(identity=("8b3ff4d6-71ca-11e1-9e33-c80aa9429562", "db-2"), asked=asked) for _ in range(50)]
    mocker.patch("mysql.connector.connect", side_effect=[statement, *elsewhere])

    result = run(MY, "UPDATE t SET a = SLEEP(1)", writes_allowed=True, query_timeout_seconds=0.05)

    tried = [connection for connection in elsewhere if connection.statements]
    assert result == {"content": [], "columns": [], "truncated": False}
    assert 1 < len(tried) < len(elsewhere)
    assert [connection.statements for connection in tried] == [[("SELECT @@server_uuid, @@hostname", None)]] * len(
        tried
    )
    assert [connection.ended for connection in tried] == ["close"] * len(tried)
    assert statement.committed


def test_mysql_closes_its_connection_and_says_why_where_the_kill_cannot_be_scheduled(mocker):
    """A process out of threads can't start the timer that kills a statement past its limit: the query fails with
    why, before anything runs, and its connection closes."""
    fake = FakeMySQL(columns=())
    mocker.patch("mysql.connector.connect", return_value=fake)
    mocker.patch.object(threading.Timer, "start", side_effect=RuntimeError("can't start new thread"))

    with pytest.raises(ToolExecutionException, match="can't start new thread"):
        run(MY, "UPDATE t SET a = 1", writes_allowed=True, query_timeout_seconds=1)

    assert ("UPDATE t SET a = 1", None) not in fake.statements
    assert fake.ended == "close"


def test_mysql_kills_nothing_on_a_server_it_cannot_tell_from_another(mocker):
    """A server without @@server_uuid can't be told from another behind a balancer: MySQL's own limit still stops its
    SELECT statements, and nothing else is killed."""
    mocker.patch("dynamiq.nodes.tools.sql_executor._KILL_GRACE_SECONDS", 0)
    ends = threading.Event()
    statement = FakeMySQL(columns=(), until=ends, identity=None)
    connect = mocker.patch("mysql.connector.connect", side_effect=[statement, FakeMySQL(identity=None)])
    threading.Timer(0.3, ends.set).start()

    result = run(MY, "UPDATE t SET a = SLEEP(1)", writes_allowed=True, query_timeout_seconds=0.05)

    assert result == {"content": [], "columns": [], "truncated": False}
    assert connect.call_count == 1 and statement.committed


@pytest.mark.parametrize(
    "server, statement",
    [
        ("11.4.4-MariaDB", ("SET SESSION max_statement_time = %s", (0.001,))),
        ("8.4.3", ("SET SESSION max_execution_time = %s", (1,))),
    ],
)
def test_a_time_limit_under_a_millisecond_holds_as_one(mocker, server, statement):
    """MariaDB holds a statement to its limit in microseconds, and reads a limit under one as no limit at all."""
    fake = FakeMySQL(server=server)
    mocker.patch("mysql.connector.connect", return_value=fake)

    run(MY, "SELECT 1", writes_allowed=False, query_timeout_seconds=1e-7)

    assert statement in fake.statements


def test_mariadb_limits_time_its_own_way(mocker):
    fake = FakeMySQL(server="11.4.4-MariaDB")
    mocker.patch("mysql.connector.connect", return_value=fake)

    run(MY, "SELECT 1", writes_allowed=False, query_timeout_seconds=2.5)

    assert ("SET SESSION max_statement_time = %s", (2.5,)) in fake.statements


def test_mysql_commits_a_write_when_allowed(mocker):
    fake = FakeMySQL(columns=())
    mocker.patch("mysql.connector.connect", return_value=fake)

    result = run(MY, "UPDATE t SET a = 1", parameters=[1], writes_allowed=True)

    assert result == {"content": [], "columns": [], "truncated": False}
    assert ("START TRANSACTION", None) in fake.statements
    assert ("SET SESSION TRANSACTION READ ONLY", None) not in fake.statements
    assert fake.committed and fake.ended == "close"


@pytest.fixture
def clickhouse(mocker):
    fake = FakeClickHouse(blocks=[[(0,), (1,)], [(2,), (3,)], [(4,), (5,)]])
    mocker.patch("clickhouse_connect.get_client", return_value=fake)
    return fake


def test_clickhouse_reads_read_only_within_the_limits_by_default(clickhouse):
    result = run(CH, "SELECT number FROM numbers(100)")

    settings = clickhouse.queries[0]["settings"]
    assert {key: settings[key] for key in settings if key != "query_id"} == {
        "readonly": 1,
        "max_execution_time": 60,
        "timeout_overflow_mode": "throw",
        "limit": 1001,
    }
    assert result["truncated"] is False and len(result["content"]) == 6
    assert clickhouse.commands == []


def test_clickhouse_holds_a_row_limit_past_what_it_takes_to_the_furthest_it_takes(clickhouse):
    """ClickHouse's analyzer refuses a query's own LIMIT once the limit setting passes 4,294,967,295 (code 440)."""
    run(CH, "SELECT number FROM numbers(100) LIMIT 5", max_rows=10**30)

    assert clickhouse.queries[0]["settings"]["limit"] == 4_294_967_295


def test_clickhouse_stops_reading_past_the_limit_without_a_kill_where_the_server_limits_the_rows(clickhouse):
    result = run(CH, "SELECT number FROM numbers(100)", max_rows=3)

    assert result["content"] == [{"number": 0}, {"number": 1}, {"number": 2}] and result["truncated"]
    assert len(clickhouse.streamed) == 2
    assert clickhouse.events == ["closed"]


def test_clickhouse_kills_a_query_past_the_limit_and_closes_it_after_returning_where_the_profile_fixes_the_rows(
    mocker,
):
    """Closing reads the rest of the response first, which a server holding the query to no row limit sends until
    the query stops: the tool asks it to stop, returns the rows at once, and closes the response after."""
    release = threading.Event()
    fake = FakeClickHouse(blocks=[[(0,), (1,)], [(2,), (3,)], [(4,), (5,)]], fixed=("limit",), release=release)
    mocker.patch("clickhouse_connect.get_client", return_value=fake)

    result = run(CH, "SELECT number FROM numbers(100)", max_rows=3)

    assert result["truncated"] and len(fake.streamed) == 2
    query_id = fake.queries[0]["settings"]["query_id"]
    assert fake.events == [f"KILL QUERY WHERE query_id = '{query_id}' ASYNC"]
    release.set()
    assert fake.closed.wait(5)
    assert fake.events[-1] == "closed"


@pytest.mark.parametrize(
    "query",
    [
        "SELECT count() FROM system.numbers SETTINGS max_execution_time = 0",
        "SELECT number FROM system.numbers SETTINGS /* why */ limit /* not */ = 0",
        "SELECT 1 SETTINGS `max_execution_time`=0",
        'SELECT 1 settings "max_execution_time" = 0',
        "SELECT * FROM (SELECT 1 SETTINGS max_execution_time = 0)",
        # A line comment holds the quote that would otherwise open a string around the clause.
        "SELECT 1 # '\nSETTINGS max_execution_time = 0 -- '",
        "SELECT 1 -- '\nSETTINGS max_execution_time = 0 -- '",
        # ClickHouse nests comments: the first */ closes only the inner one.
        "SELECT 1 /* /* */ ' */ SETTINGS max_execution_time = 0 -- '",
        "SELECT 'it''s', 'it\\'s' SETTINGS max_execution_time = 0",
        # A heredoc holds the quote, and a $ inside a name opens none.
        "SELECT $$ ' $$, 1 SETTINGS max_execution_time = 0 -- '",
        "SELECT $Tag$ $tag$ ' $Tag$ SETTINGS max_execution_time = 0 -- '",
        "SELECT x$$ FROM t SETTINGS max_execution_time = 0 -- $$",
        # A heredoc's tag must come again to close it: else a $ starts a name, or stands alone.
        "SELECT count() FROM system.numbers AS $x$ SETTINGS max_execution_time = 0",
        "SELECT number FROM system.numbers AS $x$ SETTINGS limit = 0, max_execution_time = 0",
        # Before 25.8 a heredoc's tag may hold any character, and from 25.8 only a name's: each release reads one of
        # these as a heredoc, and the other as names.
        "SELECT $a b$ ' $a b$ SETTINGS max_execution_time = 0 -- '",
        "WITH 1 AS $a SELECT $a b$ SETTINGS max_execution_time = 0 -- $a b$",
        # A number holds no $, so one right after it opens a heredoc.
        "SELECT 1$$ ' $$ SETTINGS max_execution_time = 0 -- '",
        # // starts a line comment too, and Unicode's quotes hold a string or a name.
        "SELECT 1 // '\nSETTINGS max_execution_time = 0 -- '",
        "SELECT ‘'’ SETTINGS max_execution_time = 0 -- '",
        "SELECT 1 SETTINGS “max_execution_time” = 0",
        # ClickHouse skips Unicode's spaces as it does ASCII's, zero-width ones among them.
        "SELECT count() FROM system.numbers SETTINGS​max_execution_time = 0",
        "SELECT 1 SETTINGS﻿max_execution_time⁠=᠎0",
        # A custom setting's name may be compound or hold $, and one first in the list hides none after it.
        "SELECT 1 SETTINGS SQL_a.b = 1, max_execution_time = 0",
        "SELECT 1 SETTINGS `SQL_a`.`b` = 1, max_execution_time = 0",
        "SELECT 1 SETTINGS SQL_$x = 1, max_execution_time = 0",
        # After a dot, ClickHouse reads a word that starts with a digit as a name.
        "SELECT 1 SETTINGS SQL_a.1b = 1, max_execution_time = 0",
        "SELECT 1 SETTINGS `SQL_a`.1e5 = 1, max_execution_time = 0",
        'SELECT 1 SETTINGS "SQL_a" . 9_.c = 1, max_execution_time = 0',
        "SELECT 1 SETTINGS param_a.0x1 = 1, max_execution_time = 0",
    ],
)
@pytest.mark.parametrize("fields", [{}, {"writes_allowed": True}])
def test_clickhouse_refuses_a_query_that_sets_settings_of_its_own(clickhouse, query, fields):
    """A user who may change settings would lift its own limits with them, readonly = 2 among them."""
    with pytest.raises(ToolExecutionException, match="SETTINGS"):
        run(CH, query, **fields)

    assert clickhouse.queries == []


@pytest.mark.parametrize(
    "query",
    [
        "SELECT name, value FROM system.settings WHERE name = 'max_execution_time'",
        "SHOW SETTINGS LIKE 'max_%'",
        "SELECT Settings['max_threads'] FROM system.query_log WHERE type = 'QueryFinish'",
        "SELECT 'SETTINGS max_execution_time = 0' AS text",
        "SELECT `settings` FROM t WHERE x = 1",
        "SELECT 1 -- SETTINGS max_execution_time = 0",
        "SELECT 1 /* SETTINGS /* max_execution_time */ = 0 */",
        "SELECT $x$SETTINGS max_execution_time = 0$x$ AS text",
        "SELECT 1 // SETTINGS max_execution_time = 0",
        "SELECT ‘SETTINGS max_execution_time = 0’ AS text",
        "SELECT settings.name FROM system.settings AS settings WHERE settings.name = 'limit'",
    ],
)
def test_clickhouse_runs_a_query_that_only_names_settings(clickhouse, query):
    run(CH, query)

    assert clickhouse.queries[0]["query"] == query


@pytest.mark.parametrize(
    "connection, query",
    [
        # A $ whose tag never comes again opens no heredoc, whether the tag holds a name's characters or not.
        pytest.param(CH, "SELECT 1 " + "".join(f"$t{i}$ " for i in range(40_000)), id="clickhouse $tags$ unmatched"),
        pytest.param(CH, "SELECT 1 " + " ".join(f"$t{i}" for i in range(40_000)), id="clickhouse $ unclosed"),
        # A comment or an optimizer hint that never ends.
        pytest.param(MY, "SELECT 1 " + "/* " * 25_000, id="mysql comments unclosed"),
        pytest.param(MY, "SELECT 1 " + "/*+ " * 25_000, id="mysql hints unclosed"),
    ],
)
def test_a_query_is_checked_in_time_that_grows_with_its_length_not_its_square(mocker, clickhouse, connection, query):
    """The checks run in the agent's process before the query is sent: looking for the end of each $ tag, comment or
    hint anew from where it starts would take minutes for a query of a few hundred kilobytes."""
    mocker.patch("mysql.connector.connect", return_value=FakeMySQL(columns=()))
    started = time.monotonic()

    run(connection, query, writes_allowed=True)

    assert time.monotonic() - started < 2


@pytest.mark.parametrize("connection", [PG, CH])
def test_a_result_file_is_refused_within_the_limits_before_anything_runs(postgres, clickhouse, connection):
    tool = SQLExecutor(connection=connection, max_rows=10)

    with pytest.raises(ToolExecutionException, match="output_file isn't available within the tool's limits"):
        tool.execute(tool.input_schema(query="SELECT 1", output_file="rows.jsonl"))

    assert postgres.connect.call_count == 0 and clickhouse.queries == []


def test_clickhouse_writes_when_allowed_without_a_row_limit(clickhouse):
    run(CH, "INSERT INTO t SELECT number FROM numbers(10)", writes_allowed=True, max_rows=5)

    settings = clickhouse.queries[0]["settings"]
    assert "readonly" not in settings and "limit" not in settings
    assert settings["max_execution_time"] == 60


@pytest.mark.parametrize(
    "query",
    [
        "GRANT SELECT ON shop.orders TO analyst",
        "REVOKE SELECT ON shop.orders FROM analyst",
        "SET join_use_nulls = 1",
        "USE shop",
        "SYSTEM FLUSH LOGS",
        "MOVE USER analyst TO local_directory",
        "DELETE FROM shop.orders WHERE id = 1",
        "UPDATE shop.orders SET status = 'shipped' WHERE id = 1",
        "ROLLBACK",
        "CREATE USER analyst IDENTIFIED WITH no_password",
        "DROP ROW POLICY eu_only ON shop.orders",
        "CHECK GRANT SELECT ON shop.orders",
        "-- the analysts need it\nGRANT SELECT ON shop.orders TO analyst",
        "/* nightly cleanup */ delete from shop.orders where id = 1",
    ],
)
def test_clickhouse_sends_a_statement_that_takes_no_format_clause_as_a_command(clickhouse, query):
    """clickhouse-connect's stream sends a query with FORMAT Native after it, which ClickHouse refuses after these as
    a syntax error: they go through command(), within the same limits."""
    result = run(CH, query, writes_allowed=True)

    assert clickhouse.queries == []
    [call] = clickhouse.command_calls
    assert (call["command"], call["parameters"]) == (query, None)
    assert {key: value for key, value in call["settings"].items() if key != "query_id"} == {
        "max_execution_time": 60,
        "timeout_overflow_mode": "throw",
    }
    assert result == {"content": [], "columns": [], "truncated": False}


@pytest.mark.parametrize("query", ["SHOW ROW POLICIES", " show policies "])
def test_clickhouse_sends_a_bare_show_policies_as_a_command_within_the_read_only_limits(clickhouse, query):
    """A read ClickHouse refuses the FORMAT clause after too, whose rows the limit setting still caps."""
    run(CH, query)

    assert clickhouse.queries == []
    [call] = clickhouse.command_calls
    assert {key: value for key, value in call["settings"].items() if key != "query_id"} == {
        "readonly": 1,
        "max_execution_time": 60,
        "timeout_overflow_mode": "throw",
        "limit": 1001,
    }


@pytest.mark.parametrize(
    "query",
    [
        "KILL QUERY WHERE user = 'analyst'",
        "SHOW ROW POLICIES ON shop.orders",
        "OPTIMIZE TABLE shop.orders FINAL",
        "TRUNCATE TABLE shop.orders",
        "INSERT INTO shop.orders SELECT * FROM shop.staging",
        # ClickHouse reads a comment inside a comment as part of it: a read, which a command would send back whole.
        "/* /* */ GRANT */ SELECT number FROM numbers(100)",
    ],
)
def test_clickhouse_streams_a_statement_that_takes_the_format_clause(clickhouse, query):
    result = run(CH, query, writes_allowed=True, max_rows=3)

    assert clickhouse.command_calls == []
    assert [sent["query"] for sent in clickhouse.queries] == [query]
    assert (result["truncated"], len(clickhouse.streamed)) == (True, 2)


@pytest.mark.parametrize(
    "query, returned, content",
    [
        # Neither a statement without a result set nor one whose result set has no rows returns a row.
        ("GRANT SELECT ON shop.orders TO analyst", None, []),
        ("CHECK TABLE shop.orders", "", []),
        # Otherwise each line it sent back is a row, with a tab between the values of a line.
        ("CHECK GRANT SELECT ON shop.orders", 1, [{"result": 1}]),
        (
            "CHECK TABLE shop.orders",
            ["all_1_1_0", "1", "\nall_2_2_0", "1", ""],
            [{"result": "all_1_1_0\t1\t"}, {"result": "all_2_2_0\t1\t"}],
        ),
        (
            "SHOW ROW POLICIES",
            "eu_only ON shop.orders\nus_only ON shop.orders",
            [{"result": "eu_only ON shop.orders"}, {"result": "us_only ON shop.orders"}],
        ),
    ],
)
def test_clickhouse_returns_what_a_command_sends_back(mocker, query, returned, content):
    fake = FakeClickHouse(command_result=returned)
    mocker.patch("clickhouse_connect.get_client", return_value=fake)

    result = run(CH, query, writes_allowed=not query.startswith("SHOW"))

    assert result["content"] == content


def test_clickhouse_names_the_time_limit_of_the_profile_that_stopped_a_command(mocker):
    fake = FakeClickHouse(
        fixed=("max_execution_time",),
        profile={"max_execution_time": "30"},
        error=Exception("Code: 159. DB::Exception: Timeout exceeded: elapsed 30.0 seconds. (TIMEOUT_EXCEEDED)"),
    )
    mocker.patch("clickhouse_connect.get_client", return_value=fake)

    with pytest.raises(ToolExecutionException) as stopped:
        run(CH, "SYSTEM SYNC REPLICA shop.orders", writes_allowed=True)

    assert [call["command"] for call in fake.command_calls] == ["SYSTEM SYNC REPLICA shop.orders"]
    assert "the query ran longer than 30 seconds and was stopped" in str(stopped.value)


def test_clickhouse_kills_a_command_past_the_time_limit(mocker):
    mocker.patch("dynamiq.nodes.tools.sql_executor._KILL_GRACE_SECONDS", 0)
    fake = FakeClickHouse(command_waits=True)
    mocker.patch("clickhouse_connect.get_client", return_value=fake)

    with pytest.raises(ToolExecutionException) as stopped:
        run(CH, "SYSTEM SYNC REPLICA shop.orders", writes_allowed=True, query_timeout_seconds=0.1)

    query_id = fake.command_calls[0]["settings"]["query_id"]
    assert fake.commands == [f"KILL QUERY WHERE query_id = '{query_id}' ASYNC"]
    assert "the query ran longer than 0.1 seconds and was stopped" in str(stopped.value)


def test_clickhouse_sends_no_setting_a_read_only_profile_fixes(mocker):
    """A user whose profile is readonly=1 may change no setting: the server already refuses writes, and stops a
    query at the time limit the profile sets."""
    fake = FakeClickHouse(readonly="1", fixed=FakeClickHouse.SETTINGS, profile={"max_execution_time": "300"})
    mocker.patch("clickhouse_connect.get_client", return_value=fake)

    run(CH, "SELECT 1")

    assert list(fake.queries[0]["settings"]) == ["query_id"]


@pytest.mark.parametrize(
    "fixed, time_limit, bounds",
    [
        (FakeClickHouse.SETTINGS, "0", None),
        (FakeClickHouse.SETTINGS, None, None),
        # A constraint lets the user set no time limit but none at all.
        ((), "0", (None, "0")),
    ],
)
def test_clickhouse_refuses_a_user_no_time_limit_holds(mocker, fixed, time_limit, bounds):
    """With no time limit of its own nor one the tool may set, a query could run without end, and closing its
    response reads the rest of it first."""
    fake = FakeClickHouse(
        readonly="1",
        fixed=fixed,
        profile={"max_execution_time": time_limit} if time_limit else None,
        unknown=() if time_limit else ("max_execution_time",),
        bounds={"max_execution_time": bounds} if bounds else None,
    )
    mocker.patch("clickhouse_connect.get_client", return_value=fake)

    with pytest.raises(ToolExecutionException, match="readonly = 2") as refused:
        run(CH, "SELECT number FROM system.numbers")

    assert "max_execution_time" in str(refused.value)
    assert fake.queries == []


@pytest.mark.parametrize(
    "fixed, profile, bounds, error, message",
    [
        # A role made for agents (readonly = 1, max_execution_time = 30) stops a query at 30 seconds, where the tool
        # may set nothing.
        (FakeClickHouse.SETTINGS, "30", None, "Timeout exceeded: elapsed 30.0 s. (TIMEOUT_EXCEEDED)", "30 seconds"),
        # Past a longer profile limit the tool kills the query at its own, and only if the kill is refused does the
        # profile's stop it.
        (FakeClickHouse.SETTINGS, "300", None, "Query was cancelled. (QUERY_WAS_CANCELLED)", "60 seconds"),
        (FakeClickHouse.SETTINGS, "300", None, "Timeout exceeded: elapsed 300.0 s. (TIMEOUT_EXCEEDED)", "300 seconds"),
        # A user who may set the limit runs within the stricter of the tool's and the profile's.
        ((), "300", None, "Timeout exceeded: elapsed 60.0 seconds. (TIMEOUT_EXCEEDED)", "60 seconds"),
        ((), "30", None, "Timeout exceeded: elapsed 30.0 seconds. (TIMEOUT_EXCEEDED)", "30 seconds"),
        # And within the profile's bounds: under a cap, the cap holds; over a floor, the kill does.
        ((), "0", (None, "30"), "Timeout exceeded: elapsed 30.0 seconds. (TIMEOUT_EXCEEDED)", "30 seconds"),
        ((), "0", ("120", None), "Query was cancelled. (QUERY_WAS_CANCELLED)", "60 seconds"),
        ((), "300", ("120", "30"), "Timeout exceeded: elapsed 300.0 s. (TIMEOUT_EXCEEDED)", "300 seconds"),
    ],
)
def test_clickhouse_names_the_time_limit_that_stopped_a_query(mocker, fixed, profile, bounds, error, message):
    fake = FakeClickHouse(
        readonly="1",
        fixed=fixed,
        profile={"max_execution_time": profile},
        bounds={"max_execution_time": bounds} if bounds else None,
        error=Exception(error),
    )
    mocker.patch("clickhouse_connect.get_client", return_value=fake)

    with pytest.raises(ToolExecutionException) as stopped:
        run(CH, "SELECT count() FROM events")

    assert f"the query ran longer than {message} and was stopped" in str(stopped.value)
    assert stopped.value.recoverable


@pytest.mark.parametrize(
    "profile, bounds, sent",
    [
        # A shorter limit the profile sets holds already.
        ("30", None, None),
        ("60", None, None),
        ("300", None, 60),
        ("0", None, 60),
        # A constraint of the profile bounds the limit the user may set, with or without one of its own
        # (max_execution_time = 20 MAX 30, or MAX 30 alone), and the server refuses every query past its bounds.
        ("20", (None, "30"), None),
        ("0", (None, "30"), 30),
        ("0", (None, "30.5"), 30.5),
        ("0", (None, "300"), 60),
        # Over a floor, the floor goes, and the tool kills the query at its own limit; the profile's own, if shorter,
        # holds.
        ("0", ("120", None), 120),
        ("300", ("120", None), 120),
        ("10", ("120", None), None),
        # Bounds no value meets leave the profile's limit.
        ("300", ("120", "30"), None),
    ],
)
def test_clickhouse_sends_its_time_limit_where_it_is_stricter_than_the_profiles_within_its_bounds(
    mocker, profile, bounds, sent
):
    fake = FakeClickHouse(
        readonly="2", profile={"max_execution_time": profile}, bounds={"max_execution_time": bounds or (None, None)}
    )
    mocker.patch("clickhouse_connect.get_client", return_value=fake)

    run(CH, "SELECT 1")

    settings = fake.queries[0]["settings"]
    assert settings.get("max_execution_time") == sent
    assert settings["timeout_overflow_mode"] == "throw"


def test_clickhouse_holds_a_query_to_the_users_settings_as_they_are_now(mocker):
    """A client reads its user's settings once, as it connects, and their settings profile may change while it lives:
    here it held queries to 30 seconds then, and holds them to none now."""
    fake = FakeClickHouse(readonly="2", profile={"max_execution_time": "30"})
    fake.system_settings = FakeClickHouse(readonly="2").system_settings
    mocker.patch("clickhouse_connect.get_client", return_value=fake)

    run(CH, "SELECT 1")

    assert fake.queries[0]["settings"]["max_execution_time"] == 60


def test_clickhouse_refuses_a_user_no_time_limit_holds_any_more(mocker):
    fake = FakeClickHouse(readonly="1", fixed=FakeClickHouse.SETTINGS, profile={"max_execution_time": "30"})
    fake.system_settings = FakeClickHouse(readonly="1", fixed=FakeClickHouse.SETTINGS).system_settings
    mocker.patch("clickhouse_connect.get_client", return_value=fake)

    with pytest.raises(ToolExecutionException, match="readonly = 2"):
        run(CH, "SELECT number FROM system.numbers")

    assert fake.queries == []


def test_clickhouse_sends_no_setting_the_client_connected_with_as_fixed_though_the_profile_frees_it(mocker):
    """The client refuses to send a setting its own copy holds fixed, whatever the server says of it now."""
    fake = FakeClickHouse(readonly="1", fixed=FakeClickHouse.SETTINGS, profile={"max_execution_time": "300"})
    fake.system_settings = FakeClickHouse(readonly="0", profile={"max_execution_time": "300"}).system_settings
    mocker.patch("clickhouse_connect.get_client", return_value=fake)

    run(CH, "SELECT 1")

    assert list(fake.queries[0]["settings"]) == ["query_id"]


def test_clickhouse_holds_a_query_to_the_settings_it_connected_with_where_it_cannot_read_them_again(mocker):
    fake = FakeClickHouse(readonly="2", profile={"max_execution_time": "300"})
    fake.read_error = Exception("Code: 497. DB::Exception: Not enough privileges. (ACCESS_DENIED)")
    mocker.patch("clickhouse_connect.get_client", return_value=fake)

    run(CH, "SELECT 1")

    assert fake.queries[0]["settings"]["max_execution_time"] == 60


@pytest.mark.parametrize("most, sent", [("100", None), ("5000", 1001)])
def test_clickhouse_sends_its_row_limit_only_within_the_profiles_bounds(mocker, most, sent):
    """A profile may cap the rows a user asks for (limit MAX 100), and the server refuses every query that asks for
    more: past the cap the tool counts the rows itself, as where the profile fixes the limit."""
    fake = FakeClickHouse(readonly="2", bounds={"limit": (None, most)})
    mocker.patch("clickhouse_connect.get_client", return_value=fake)

    run(CH, "SELECT 1", max_rows=1000)

    assert fake.queries[0]["settings"].get("limit") == sent


def suggested_queries(description):
    """The queries a description suggests for exploring the data, each joined from the lines it is written over."""
    section = description.split("Exploring the data")[1].split("\n\n")[0]
    queries = []
    for line in section.splitlines()[1:]:
        if line.startswith("- "):
            queries.append(line.split(": ", 1)[1])
        else:
            queries[-1] += " " + line.strip()
    return queries


@pytest.mark.parametrize("connection", [PG, REDSHIFT, MY, CH])
def test_the_queries_a_description_suggests_run_as_written(mocker, connection):
    """An agent runs them as they read: each is a read the limits let through, with no % a parameter would break."""
    mocker.patch("psycopg.connect", return_value=FakePostgres())
    mocker.patch("mysql.connector.connect", return_value=FakeMySQL())
    mocker.patch("clickhouse_connect.get_client", return_value=FakeClickHouse())
    tool = SQLExecutor(connection=connection, writes_allowed=False, max_rows=1000, query_timeout_seconds=60)

    queries = suggested_queries(tool.description)

    assert queries
    for query in queries:
        assert "%" not in query
        tool.execute(tool.input_schema(query=query))


@pytest.mark.parametrize("fixed", [("readonly",), ()])
def test_clickhouse_leaves_readonly_to_a_profile_that_sets_it(mocker, fixed):
    """readonly=2 already refuses writes, and may refuse a change of readonly whether or not it says so."""
    fake = FakeClickHouse(readonly="2", fixed=fixed)
    mocker.patch("clickhouse_connect.get_client", return_value=fake)

    run(CH, "SELECT 1", max_rows=10)

    settings = fake.queries[0]["settings"]
    assert "readonly" not in settings
    assert settings["limit"] == 11 and settings["max_execution_time"] == 60


def test_clickhouse_refuses_to_read_where_the_profile_fixes_readonly_at_zero(mocker):
    """A user who may write, and may not set readonly, would run a read-only query with nothing to hold it to
    reading."""
    fake = FakeClickHouse(readonly="0", fixed=("readonly",))
    mocker.patch("clickhouse_connect.get_client", return_value=fake)

    with pytest.raises(ToolExecutionException, match="readonly = 0"):
        run(CH, "SELECT 1")

    assert fake.queries == []


def test_clickhouse_refuses_a_profile_that_fixes_the_time_limit_to_break(mocker):
    """With timeout_overflow_mode = 'break' the server stops a query at the time limit and returns the rows it read
    so far, which the tool would take for all of them."""
    fake = FakeClickHouse(
        readonly="1",
        fixed=FakeClickHouse.SETTINGS,
        profile={"max_execution_time": "30", "timeout_overflow_mode": "break"},
    )
    mocker.patch("clickhouse_connect.get_client", return_value=fake)

    with pytest.raises(ToolExecutionException, match="timeout_overflow_mode = 'break'"):
        run(CH, "SELECT 1")

    assert fake.queries == []


def test_clickhouse_leaves_out_settings_the_server_does_not_know(mocker):
    fake = FakeClickHouse(unknown=("timeout_overflow_mode",))
    mocker.patch("clickhouse_connect.get_client", return_value=fake)

    run(CH, "SELECT 1")

    assert "timeout_overflow_mode" not in fake.queries[0]["settings"]


def test_clickhouse_connects_once_for_the_queries_of_a_tool(mocker, clickhouse):
    get_client = mocker.patch("clickhouse_connect.get_client", return_value=clickhouse)
    tool = SQLExecutor(connection=CH)
    assert not get_client.called
    for _ in range(3):
        tool.execute(tool.input_schema(query="SELECT 1"))

    assert get_client.call_count == 1


def test_clickhouse_passes_parameters_to_the_server(clickhouse):
    run(CH, "SELECT * FROM t WHERE id = {id:UInt64}", parameters={"id": 7})

    assert clickhouse.queries[0]["parameters"] == {"id": 7}


@pytest.mark.parametrize(
    "fields, expected",
    [
        ({"connection": PG}, "Executes SQL queries"),
        ({"connection": PG, "writes_allowed": False}, "Only statements that read run"),
        ({"connection": PG, "writes_allowed": True, "max_rows": 10}, "Any statement runs"),
        ({"connection": PG, "writes_allowed": False}, "obj_description"),
        ({"connection": REDSHIFT, "writes_allowed": False}, "remarks FROM svv_tables"),
        ({"connection": MY, "writes_allowed": False}, "table_comment"),
        ({"connection": CH}, "{name:Type}"),
        ({"connection": CH}, "FINAL"),
    ],
)
def test_the_default_description_follows_the_engine_and_the_limits(postgres, fields, expected):
    assert expected in SQLExecutor(**fields).description


@pytest.mark.parametrize("connection", [PG, CH])
def test_limits_left_unset_stay_out_of_a_dump_which_an_earlier_release_loads(postgres, connection):
    """Releases before limits could be unset refuse a null limit, so a workflow dumped now loads after a rollback."""
    assert (
        not {"writes_allowed", "max_rows", "query_timeout_seconds"}
        & SQLExecutor(connection=connection).to_dict().keys()
    )

    dumped = SQLExecutor(connection=connection, writes_allowed=False, max_rows=5, query_timeout_seconds=2).to_dict()

    assert (dumped["writes_allowed"], dumped["max_rows"], dumped["query_timeout_seconds"]) == (False, 5, 2)


def test_a_description_dumped_by_an_earlier_release_is_replaced_but_ones_own_kept(postgres):
    earlier = SQLExecutor(connection=PG).description

    assert "ClickHouse" in SQLExecutor(connection=CH, description=earlier).description
    assert SQLExecutor(connection=CH, description="Query the events warehouse.").description == (
        "Query the events warehouse."
    )


# The SHA-256 of DESCRIPTION_SQL, DESCRIPTION_BIGQUERY and DESCRIPTION_BIGQUERY_WRITES_ALLOWED as 0.74 and 0.75 have
# them, so the copies kept of them can't drift from what those releases saved.
RELEASED_DESCRIPTION_HASHES = (
    "947103e3ff592a629d158b047aeb9f08d7bb3688e6bd1c750dee870a7bdc4174",
    "9b68098e4b6790636451cda4e94c11737fb73854288e08e34325e61512cbd69f",
    "bcbb32dbc1c61b50d304de512a300b971d25f5c39709b27c010b021b05f942e8",
)


def test_the_descriptions_kept_from_earlier_releases_are_the_ones_they_saved():
    assert tuple(hashlib.sha256(d.encode()).hexdigest() for d in _RELEASED_DESCRIPTIONS) == RELEASED_DESCRIPTION_HASHES


@pytest.mark.parametrize("released", _RELEASED_DESCRIPTIONS)
@pytest.mark.parametrize("connection", [PG, CH])
def test_a_description_saved_by_a_released_version_gives_way_to_this_ones(postgres, connection, released):
    tool = SQLExecutor(connection=connection, writes_allowed=False, max_rows=1000, description=released)

    assert tool.description == SQLExecutor(connection=connection, writes_allowed=False, max_rows=1000).description


def test_agents_get_the_rows_as_text_with_what_was_left_out(postgres):
    result = run(PG, "SELECT id, name FROM customers", writes_allowed=False, max_rows=1, is_optimized_for_agents=True)

    assert result == {
        "content": "Row 1\nid: 1\nname: n1\n\nShowing the first 1 rows; the query returned more. To cover the rest, "
        "aggregate or filter in the query."
    }


def test_agents_hear_that_a_read_returned_no_rows(mocker):
    # psycopg names a streamed result's columns only with its first row.
    mocker.patch("psycopg.connect", return_value=FakePostgres(columns=(), rows=[]))

    result = run(PG, "SELECT id FROM t WHERE false", writes_allowed=False, is_optimized_for_agents=True)

    assert result == {"content": "The query returned no rows."}
