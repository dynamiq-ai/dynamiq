from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from dynamiq import Workflow
from dynamiq.connections import HydraDB as HydraDBConnection
from dynamiq.connections import Neo4j as Neo4jConnection
from dynamiq.flows import Flow
from dynamiq.nodes.agents.exceptions import ToolExecutionException
from dynamiq.nodes.tools.cypher_executor import CypherExecutor, CypherInputSchema
from dynamiq.runnables import RunnableConfig
from dynamiq.storages.graph.hydradb import HydraDBGraphStore
from dynamiq.storages.graph.neo4j import Neo4jGraphStore


def _row(payload):
    return SimpleNamespace(data=lambda payload=payload: payload)


@pytest.fixture
def runnable_config() -> RunnableConfig:
    return RunnableConfig(callbacks=[])


def _connection() -> HydraDBConnection:
    return HydraDBConnection(token="secret", connectivity_verification_enabled=False)


def test_cypher_executor_uses_hydradb_graph_store(monkeypatch):
    client = MagicMock()
    monkeypatch.setattr(HydraDBConnection, "connect", lambda self: client)

    node = CypherExecutor(
        connection=_connection(),
        graph_labels=["Person"],
        graph_relationship_types=["KNOWS"],
        graph_node_properties={"Person": ["name"]},
    )
    node.init_components()

    assert isinstance(node._graph_store, HydraDBGraphStore)
    assert not isinstance(node._graph_store, Neo4jGraphStore)
    assert node._graph_store.labels == ["Person"]
    assert node._graph_store.relationship_types == ["KNOWS"]
    assert node._graph_store.node_properties == {"Person": ["name"]}
    assert "HydraDB notes" in node.description
    assert "mode=introspect" in node.description
    assert 'defaults to "default"' in node.description
    assert "ON CREATE" in node.description
    assert "db.labels()" in node.description
    assert "graph_return_enabled is not supported" in node.description


def test_neo4j_connection_is_not_treated_as_hydradb(monkeypatch):
    client = MagicMock()
    monkeypatch.setattr(Neo4jConnection, "connect", lambda self: client)
    connection = Neo4jConnection(
        uri="bolt://localhost:7687",
        username="user",
        password="pass",
        connectivity_verification_enabled=False,
    )

    node = CypherExecutor(connection=connection)
    node.init_components()

    assert isinstance(node._graph_store, Neo4jGraphStore)


def test_hydradb_introspect_and_execute(monkeypatch, runnable_config):
    client = MagicMock()

    def execute_query(query, parameters_=None, database_=None, **kwargs):
        if "properties(" in query:
            from neo4j.exceptions import Neo4jError

            raise Neo4jError("properties() is not supported")
        if "count(*)" in query:
            count = 0 if "Company" in query and "Person" in query else 1
            return ([_row({"c": count})], None, ["c"])
        return (
            [_row({"name": "Ada"})],
            SimpleNamespace(query=query, counters=None, result_available_after=1),
            ["name"],
        )

    client.execute_query.side_effect = execute_query
    monkeypatch.setattr(HydraDBConnection, "connect", lambda self: client)

    node = CypherExecutor(
        connection=_connection(),
        graph_labels=["Person"],
        graph_relationship_types=["KNOWS"],
        graph_node_properties={"Person": ["name"]},
    )
    node.init_components()

    schema = node.execute(CypherInputSchema(mode="introspect"), runnable_config)
    assert schema["labels"] == ["Person"]
    assert schema["relationship_types"] == ["KNOWS"]
    assert "Properties were configured, not discovered." in schema["content"]

    result = node.execute(
        CypherInputSchema(
            query="MATCH (n:Person) RETURN n.name AS name",
            parameters={"name": "Ada"},
            database="graphs",
            writes_allowed=False,
        ),
        runnable_config,
    )

    assert result["records"] == [{"name": "Ada"}]
    read_call = client.execute_query.call_args
    assert read_call.kwargs["database_"] == "graphs"
    assert read_call.kwargs["parameters_"] == {"name": "Ada"}
    assert "routing_" not in read_call.kwargs


def test_hydradb_rejects_writes_when_disallowed(monkeypatch, runnable_config):
    client = MagicMock()
    monkeypatch.setattr(HydraDBConnection, "connect", lambda self: client)
    node = CypherExecutor(connection=_connection(), graph_labels=["Person"])
    node.init_components()

    for query in ("MERGE (n {id: 1})", "CREATE (n {id: 1})"):
        with pytest.raises(ToolExecutionException, match="writes_allowed is false"):
            node.execute(CypherInputSchema(query=query, writes_allowed=False), runnable_config)

    client.execute_query.assert_not_called()


def test_hydradb_graph_return_is_rejected(monkeypatch, runnable_config):
    client = MagicMock()
    monkeypatch.setattr(HydraDBConnection, "connect", lambda self: client)
    node = CypherExecutor(connection=_connection(), graph_labels=["Person"])
    node.init_components()

    with pytest.raises(ToolExecutionException, match="graph_return_enabled is only supported for Neo4j"):
        node.execute(
            CypherInputSchema(query="MATCH (n:Person) RETURN n.id AS id", graph_return_enabled=True),
            runnable_config,
        )


def test_hydradb_executor_yaml_roundtrip(tmp_path, monkeypatch):
    driver = MagicMock()
    monkeypatch.setattr(HydraDBConnection, "connect", lambda self: driver)

    connection = HydraDBConnection(
        id="hydradb-conn",
        uri="bolt://localhost:7687",
        token="secret",
        username="dynamiq",
        database="default",
        connectivity_verification_enabled=False,
    )
    node = CypherExecutor(
        id="hydradb-node",
        connection=connection,
        graph_labels=["Person"],
        graph_relationship_types=["KNOWS"],
        graph_node_properties={"Person": ["name"]},
    )
    workflow = Workflow(id="hydradb-workflow", flow=Flow(id="hydradb-flow", nodes=[node]))

    yaml_path = tmp_path / "hydradb_workflow.yaml"
    workflow.to_yaml_file(yaml_path)

    loaded = Workflow.from_yaml_file(str(yaml_path), init_components=True)
    assert isinstance(loaded.flow.nodes[0], CypherExecutor)
    assert isinstance(loaded.flow.nodes[0]._graph_store, HydraDBGraphStore)
    assert loaded.flow.nodes[0].graph_labels == ["Person"]

    roundtrip_path = tmp_path / "hydradb_workflow_roundtrip.yaml"
    loaded.to_yaml_file(roundtrip_path)
    roundtrip = Workflow.from_yaml_file(str(roundtrip_path), init_components=True)

    roundtrip_node = roundtrip.flow.nodes[0]
    assert roundtrip_node.connection.id == "hydradb-conn"
    assert roundtrip_node.connection.uri == "bolt://localhost:7687"
    assert roundtrip_node.connection.database == "default"
    assert roundtrip_node.connection.token == "secret"
    assert roundtrip_node.graph_relationship_types == ["KNOWS"]
    assert roundtrip_node.graph_node_properties == {"Person": ["name"]}
    assert "secret" not in str(roundtrip_node.to_dict(for_tracing=True))


def test_hydradb_yaml_without_new_fields_still_loads(tmp_path, monkeypatch):
    """A workflow saved before these fields existed has none of them. It still loads."""
    driver = MagicMock()
    monkeypatch.setattr(HydraDBConnection, "connect", lambda self: driver)
    connection = HydraDBConnection(
        id="hydradb-conn",
        uri="bolt://localhost:7687",
        token="secret",
        connectivity_verification_enabled=False,
    )
    node = CypherExecutor(id="hydradb-node", connection=connection)
    workflow = Workflow(id="hydradb-workflow", flow=Flow(id="hydradb-flow", nodes=[node]))
    yaml_path = tmp_path / "hydradb_workflow.yaml"
    workflow.to_yaml_file(yaml_path)

    kept = []
    for line in yaml_path.read_text(encoding="utf-8").splitlines(keepends=True):
        if any(
            field in line
            for field in (
                "graph_labels:",
                "graph_relationship_types:",
                "graph_node_properties:",
                "graph_relationship_properties:",
            )
        ):
            continue
        kept.append(line)
    yaml_path.write_text("".join(kept), encoding="utf-8")

    loaded = Workflow.from_yaml_file(str(yaml_path), init_components=True)
    loaded_node = loaded.flow.nodes[0]

    assert isinstance(loaded_node, CypherExecutor)
    assert loaded_node.graph_labels is None
    assert loaded_node.graph_relationship_types is None
    assert loaded_node.graph_node_properties is None
    assert loaded_node.graph_relationship_properties is None
    assert isinstance(loaded_node._graph_store, HydraDBGraphStore)
