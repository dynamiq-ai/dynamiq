from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from dynamiq.connections import HydraDB as HydraDBConnection
from dynamiq.storages.graph import HydraDBGraphStore as LazyHydraDBGraphStore
from dynamiq.storages.graph.hydradb import HydraDBGraphStore


def _row(payload):
    return SimpleNamespace(data=lambda payload=payload: payload)


def _client(counts):
    """Return a driver mock. ``counts`` is consumed in call order; a missing entry is 0."""
    client = MagicMock()
    calls = []

    def execute_query(query, parameters_=None, database_=None, **kwargs):
        calls.append({"query": query, "parameters": parameters_, "database": database_, "extra": kwargs})
        count = counts[len(calls) - 1] if len(calls) - 1 < len(counts) else 0
        return ([_row({"c": count})], None, ["c"])

    client.execute_query.side_effect = execute_query
    client.calls = calls
    return client


def test_lazy_export_matches_the_store_class():
    assert LazyHydraDBGraphStore is HydraDBGraphStore


def test_requires_connection_or_client():
    with pytest.raises(ValueError, match="Either 'connection' or 'client'"):
        HydraDBGraphStore()


def test_run_cypher_passes_params_and_database_and_drops_routing():
    client = MagicMock()
    summary = SimpleNamespace(query="MATCH (n:Person) RETURN n.name AS name", counters=None)
    client.execute_query.return_value = ([_row({"name": "Ada"})], summary, ["name"])
    store = HydraDBGraphStore(client=client, database="graphs")

    records, returned_summary, keys = store.run_cypher(
        "MATCH (n:Person) RETURN n.name AS name",
        parameters={"name": "Ada"},
        database="other",
        routing="r",
        result_transformer=lambda result: result,
    )

    assert records[0].data() == {"name": "Ada"}
    assert returned_summary is summary
    assert keys == ["name"]
    client.execute_query.assert_called_once_with(
        "MATCH (n:Person) RETURN n.name AS name",
        parameters_={"name": "Ada"},
        database_="other",
    )


def test_run_cypher_defaults_database_to_default():
    client = MagicMock()
    client.execute_query.return_value = ([], None, [])
    store = HydraDBGraphStore(client=client)

    store.run_cypher("MATCH (n:Person) RETURN n.id AS id")

    assert client.execute_query.call_args.kwargs["database_"] == "default"


def test_run_cypher_uses_the_connection_database(monkeypatch):
    client = MagicMock()
    client.execute_query.return_value = ([], None, [])
    connect = MagicMock(side_effect=AssertionError("client was provided"))
    monkeypatch.setattr(HydraDBConnection, "connect", connect)
    connection = HydraDBConnection(token="secret", database="graphs", connectivity_verification_enabled=False)
    store = HydraDBGraphStore(connection=connection, client=client)

    store.run_cypher("MATCH (n:Person) RETURN n.id AS id")

    assert client.execute_query.call_args.kwargs["database_"] == "graphs"
    connect.assert_not_called()


def test_format_records_returns_plain_dicts():
    store = HydraDBGraphStore(client=MagicMock())

    assert store.format_records([_row({"name": "Ada"})]) == [{"name": "Ada"}]


def test_supports_graph_result_is_false():
    store = HydraDBGraphStore(client=MagicMock())

    assert store.supports_graph_result() is False


def test_introspect_schema_with_configured_labels_and_types():
    # Person count, Company count, then the four directed pairs for KNOWS. Only Person->Company has edges.
    # properties() is what the default 0.6.0 engine returns, so the payload uses those values.
    counts = iter([2, 1, 0, 1, 0, 0])
    client = MagicMock()
    calls = []

    def execute_query(query, parameters_=None, database_=None, **kwargs):
        calls.append({"query": query, "parameters": parameters_, "database": database_, "extra": kwargs})
        if "properties(n)" in query and "Person" in query:
            return ([_row({"props": {"id": 2, "name": "Ada"}})], None, ["props"])
        if "properties(n)" in query and "Company" in query:
            return ([_row({"props": {"name": "Dynamiq"}})], None, ["props"])
        if "properties(e)" in query:
            return ([_row({"props": {"since": 2020}})], None, ["props"])
        return ([_row({"c": next(counts)})], None, ["c"])

    client.execute_query.side_effect = execute_query
    store = HydraDBGraphStore(
        client=client,
        labels=["Person", "Company"],
        relationship_types=["KNOWS"],
        node_properties={"Person": ["nickname"]},
        relationship_properties={"KNOWS": ["unused"]},
    )

    schema = store.introspect_schema(include_properties=True, database="graphs")

    assert [call["query"] for call in calls] == [
        "MATCH (n:`Person`) RETURN count(*) AS c",
        "MATCH (n:`Company`) RETURN count(*) AS c",
        "MATCH (a:`Person`)-[e:`KNOWS`]->(b:`Person`) RETURN count(*) AS c",
        "MATCH (a:`Person`)-[e:`KNOWS`]->(b:`Company`) RETURN count(*) AS c",
        "MATCH (a:`Company`)-[e:`KNOWS`]->(b:`Person`) RETURN count(*) AS c",
        "MATCH (a:`Company`)-[e:`KNOWS`]->(b:`Company`) RETURN count(*) AS c",
        "MATCH (n:`Person`) RETURN properties(n) AS props LIMIT 100",
        "MATCH (n:`Company`) RETURN properties(n) AS props LIMIT 100",
        "MATCH (a:`Person`)-[e:`KNOWS`]->(b:`Company`) RETURN properties(e) AS props LIMIT 100",
    ]
    assert all(call["database"] == "graphs" for call in calls)
    assert schema["labels"] == ["Person", "Company"]
    assert schema["relationship_types"] == ["KNOWS"]
    assert schema["relationships"] == ["(:`Person`)-[:`KNOWS`]->(:`Company`)"]
    assert schema["node_properties"] == [
        {
            "labels": "Person",
            "properties": [
                {"property": "id", "type": "INTEGER"},
                {"property": "name", "type": "STRING"},
            ],
        },
        {"labels": "Company", "properties": [{"property": "name", "type": "STRING"}]},
    ]
    assert schema["relationship_properties"] == [
        {"type": "KNOWS", "properties": [{"property": "since", "type": "INTEGER"}]}
    ]
    assert "note" not in schema


def test_introspect_schema_uses_configured_properties_when_discovery_fails():
    from neo4j.exceptions import Neo4jError

    client = _client([1, 1])
    real_execute = client.execute_query.side_effect

    def execute_query(query, parameters_=None, database_=None, **kwargs):
        if "properties(" in query:
            raise Neo4jError("properties() is not supported")
        return real_execute(query, parameters_=parameters_, database_=database_, **kwargs)

    client.execute_query.side_effect = execute_query
    store = HydraDBGraphStore(
        client=client,
        labels=["Person"],
        relationship_types=["KNOWS"],
        node_properties={"Person": ["name"]},
        relationship_properties={"KNOWS": ["since"]},
    )

    schema = store.introspect_schema(include_properties=True)

    assert schema["node_properties"] == [{"labels": "Person", "properties": [{"property": "name", "type": "UNKNOWN"}]}]
    assert schema["relationship_properties"] == [
        {"type": "KNOWS", "properties": [{"property": "since", "type": "UNKNOWN"}]}
    ]
    assert schema["note"] == "Properties were configured, not discovered."


def test_introspect_schema_without_config_returns_empty_lists_and_a_note():
    client = MagicMock()
    store = HydraDBGraphStore(client=client)

    schema = store.introspect_schema(include_properties=True)

    assert schema["labels"] == []
    assert schema["relationship_types"] == []
    assert schema["node_properties"] == []
    assert schema["relationship_properties"] == []
    assert schema["relationships"] == []
    assert "graph_labels" in schema["note"]
    assert "db.labels()" in schema["note"]
    client.execute_query.assert_not_called()


def test_introspect_schema_rejects_an_invalid_label():
    client = MagicMock()
    store = HydraDBGraphStore(client=client, labels=["Person`) RETURN * //"])

    with pytest.raises(ValueError, match="Invalid HydraDB label"):
        store.introspect_schema(include_properties=False)
    client.execute_query.assert_not_called()


def test_introspect_schema_omits_labels_with_no_nodes():
    client = _client([0])
    store = HydraDBGraphStore(client=client, labels=["Person"], relationship_types=["KNOWS"])

    schema = store.introspect_schema(include_properties=False)

    assert schema["labels"] == []
    assert schema["relationship_types"] == []
    assert schema["relationships"] == []
    assert "were not sampled" in schema["note"]
    assert len(client.calls) == 1


def test_write_graph_is_not_supported():
    store = HydraDBGraphStore(client=MagicMock())

    assert store.supports_write_graph() is False
    with pytest.raises(NotImplementedError):
        store.write_graph(nodes=[{"labels": ["Person"], "id": 1, "properties": {}}], relationships=[])
