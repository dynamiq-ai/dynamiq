"""Opt-in live check against a HydraDB server.

Skipped unless ``HYDRADB_URI`` and ``HYDRADB_TOKEN`` are set. The test writes only the integer ids
it owns and deletes those ids afterwards.
"""

import os

import pytest

from dynamiq.connections import HydraDB as HydraDBConnection
from dynamiq.nodes.tools.cypher_executor import CypherExecutor
from dynamiq.runnables import RunnableStatus
from dynamiq.storages.graph.hydradb import HydraDBGraphStore

# High, private ids so a shared local server keeps any other graph.
COMPANY_ID = 880000001
ALICE_ID = 880000002
BOB_ID = 880000003
OWNED_IDS = [COMPANY_ID, ALICE_ID, BOB_ID]


def _skip_without_server() -> None:
    if not (os.getenv("HYDRADB_URI") and os.getenv("HYDRADB_TOKEN")):
        pytest.skip("HYDRADB_URI and HYDRADB_TOKEN are required.")


def _cleanup(store: HydraDBGraphStore) -> None:
    store.run_cypher(
        "UNWIND $rows AS row MATCH (n {id: row.id}) DETACH DELETE n",
        parameters={"rows": [{"id": node_id} for node_id in OWNED_IDS]},
    )


def test_hydradb_live_read_introspect_and_reject_write():
    _skip_without_server()
    connection = HydraDBConnection(connectivity_verification_enabled=True)
    store = HydraDBGraphStore(
        connection=connection,
        labels=["Company", "Person"],
        relationship_types=["WORKS_AT"],
        node_properties={"Company": ["name"], "Person": ["name", "role"]},
        relationship_properties={"WORKS_AT": ["since"]},
    )
    try:
        _cleanup(store)
        store.run_cypher(
            "UNWIND $rows AS row MERGE (n {id: row.id}) SET n:Company, n.name = row.name",
            parameters={"rows": [{"id": COMPANY_ID, "name": "Dynamiq"}]},
        )
        store.run_cypher(
            "UNWIND $rows AS row MERGE (n {id: row.id}) SET n:Person, n.name = row.name, n.role = row.role",
            parameters={
                "rows": [
                    {"id": ALICE_ID, "name": "Alice", "role": "Engineer"},
                    {"id": BOB_ID, "name": "Bob", "role": "PM"},
                ]
            },
        )
        store.run_cypher(
            "UNWIND $rows AS row "
            "MATCH (s:Person {id: row.person_id}), (c:Company {id: row.company_id}) "
            "MERGE (s)-[r:WORKS_AT {id: row.edge_id}]->(c) "
            "SET r.since = row.since",
            parameters={
                "rows": [
                    {"person_id": ALICE_ID, "company_id": COMPANY_ID, "edge_id": 880000004, "since": 2020},
                    {"person_id": BOB_ID, "company_id": COMPANY_ID, "edge_id": 880000005, "since": 2021},
                ]
            },
        )

        schema = store.introspect_schema(include_properties=True)
        assert "Person" in schema["labels"]
        assert "Company" in schema["labels"]
        assert "WORKS_AT" in schema["relationship_types"]
        assert "(:`Person`)-[:`WORKS_AT`]->(:`Company`)" in schema["relationships"]
        person = next(entry for entry in schema["node_properties"] if entry["labels"] == "Person")
        assert any(prop["property"] == "name" for prop in person["properties"])

        executor = CypherExecutor(
            connection=connection,
            client=store.client,
            graph_labels=["Company", "Person"],
            graph_relationship_types=["WORKS_AT"],
            graph_node_properties={"Person": ["name", "role"], "Company": ["name"]},
            graph_relationship_properties={"WORKS_AT": ["since"]},
        )
        read = executor.run(
            input_data={
                "query": (
                    "MATCH (p:Person {id: $id})-[:WORKS_AT]->(c:Company) "
                    "RETURN p.name AS name, p.role AS role, c.name AS company"
                ),
                "parameters": {"id": ALICE_ID},
                "allow_writes": False,
            },
            config=None,
        )
        assert read.status == RunnableStatus.SUCCESS
        assert read.output["records"] == [{"name": "Alice", "role": "Engineer", "company": "Dynamiq"}]

        denied = executor.run(
            input_data={
                "query": "MERGE (n {id: $id})",
                "parameters": {"id": 880000099},
                "allow_writes": False,
            },
            config=None,
        )
        assert denied.status == RunnableStatus.FAILURE
        assert "writes_allowed" in denied.error.message
    finally:
        _cleanup(store)
        store.close()
