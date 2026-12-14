import json
import threading
from unittest.mock import MagicMock

import pytest

from dynamiq.storages.graph.age import ApacheAgeGraphStore


def _age_store():
    client = MagicMock()
    client.cursor.return_value.__enter__.return_value = MagicMock()
    return ApacheAgeGraphStore(client=client, graph_name="graph")


def test_age_write_graph_is_gated_off():
    # write_graph is implemented only on the Neo4j store; AGE does not support writing and raises.
    store = _age_store()
    assert store.supports_write_graph() is False
    with pytest.raises(NotImplementedError):
        store.write_graph(
            nodes=[{"labels": ["PERSON"], "id": "jane", "properties": {}}],
            relationships=[],
        )


def test_age_run_cypher_executes_query():
    client = MagicMock()
    cursor = MagicMock()
    client.cursor.return_value.__enter__.return_value = cursor
    cursor.fetchall.return_value = [{"result": [{"name": "Ada"}]}, {"result": "[7]"}]

    store = ApacheAgeGraphStore(client=client, graph_name="graph")

    records, summary, keys = store.run_cypher("MATCH (n) RETURN n AS result", parameters={"name": "Ada"})

    assert records == [{"name": "Ada"}, 7]
    assert summary["query"] == "MATCH (n) RETURN n AS result"
    assert keys == []

    last_call = cursor.execute.call_args_list[-1]
    statement, params = last_call.args
    sql_text = statement.as_string(None)
    assert "agtype_to_json(ag_catalog.agtype_build_list(result))" in sql_text
    assert "cypher('graph', $age$\nMATCH (n) RETURN n AS result\n$age$, %s::agtype)" in sql_text
    assert params == (json.dumps({"name": "Ada"}),)
    client.transaction.assert_not_called()


def test_age_run_cypher_picks_a_dollar_quote_tag_not_in_the_query():
    client = MagicMock()
    cursor = MagicMock()
    client.cursor.return_value.__enter__.return_value = cursor
    cursor.fetchall.return_value = []
    store = ApacheAgeGraphStore(client=client, graph_name="graph")

    store.run_cypher("RETURN '$age$ 10% off' AS result")

    sql_text = cursor.execute.call_args_list[-1].args[0].as_string(None)
    assert "$age1$\nRETURN '$age$ 10%% off' AS result\n$age1$" in sql_text


@pytest.mark.parametrize("routing", ["r", "read", "R"])
def test_age_run_cypher_uses_read_only_transaction_for_read_routing(routing):
    client = MagicMock()
    cursor = MagicMock()
    client.cursor.return_value.__enter__.return_value = cursor
    cursor.fetchall.return_value = []
    store = ApacheAgeGraphStore(client=client, graph_name="graph")
    cursor.execute.reset_mock()

    store.run_cypher("MATCH (n) RETURN n AS result", routing=routing)

    client.transaction.assert_called_once()
    assert cursor.execute.call_args_list[0].args == ("SET TRANSACTION READ ONLY",)


def test_age_run_cypher_waits_for_a_read_only_transaction_on_the_shared_connection():
    client = MagicMock()
    cursor = MagicMock()
    client.cursor.return_value.__enter__.return_value = cursor
    cursor.fetchall.return_value = []
    reader = ApacheAgeGraphStore(client=client, graph_name="graph")
    writer = ApacheAgeGraphStore(client=client, graph_name="graph")

    executed = []
    reader_in_transaction = threading.Event()
    finish_reader = threading.Event()

    def execute(statement, *args):
        executed.append(threading.current_thread().name)
        if threading.current_thread().name == "reader" and statement == "SET TRANSACTION READ ONLY":
            reader_in_transaction.set()
            finish_reader.wait(timeout=5)

    cursor.execute.side_effect = execute
    read = threading.Thread(
        name="reader", target=reader.run_cypher, args=("MATCH (n) RETURN n AS result",), kwargs={"routing": "r"}
    )
    write = threading.Thread(name="writer", target=writer.run_cypher, args=("CREATE (n) RETURN n AS result",))

    read.start()
    assert reader_in_transaction.wait(timeout=5)
    write.start()
    write.join(timeout=0.2)
    assert write.is_alive()
    assert "writer" not in executed

    finish_reader.set()
    read.join(timeout=5)
    write.join(timeout=5)
    assert executed == ["reader", "reader", "writer"]
