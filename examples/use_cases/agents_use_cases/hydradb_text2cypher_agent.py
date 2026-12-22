"""Read a HydraDB graph from a text-to-Cypher agent.

HydraDB speaks Bolt, so the store uses the ``neo4j`` driver that ships with Dynamiq. Start a local
server with the "Run with Docker" command in the HydraDB README and pin the image
``ghcr.io/hydra-db/hydradb:0.6.0``:

https://github.com/hydra-db/hydradb/blob/main/README.md#run-with-docker

Then set ``HYDRADB_URI`` (default ``bolt://localhost:7687``), ``HYDRADB_TOKEN`` (the Bolt password;
any non-empty username works), and optionally ``HYDRADB_DATABASE`` (default ``default``). The reader
agent also needs ``OPENAI_API_KEY``. Without that key the script still seeds the graph and runs one
read through ``CypherExecutor``.

Node ids below are non-negative integers. Labels are written first, then edges. HydraDB's edge
batch matches both endpoints in one ``MATCH``, which ``CypherExecutor`` rejects as a comma-separated
write, so seeding goes through the store.
"""

import os

from dynamiq.connections import HydraDB as HydraDBConnection
from dynamiq.nodes.agents import Agent
from dynamiq.nodes.llms import OpenAI
from dynamiq.nodes.tools import CypherExecutor
from dynamiq.nodes.types import InferenceMode
from dynamiq.storages.graph.hydradb import HydraDBGraphStore

LABELS = ["Company", "Person"]
RELATIONSHIP_TYPES = ["WORKS_AT"]
NODE_PROPERTIES = {"Company": ["name"], "Person": ["name", "role"]}
RELATIONSHIP_PROPERTIES = {"WORKS_AT": ["since"]}


def build_llm() -> OpenAI:
    return OpenAI(
        name="gpt-6.1-sol",
        model="gpt-6.1-sol",
        temperature=0,
        max_tokens=2048,
    )


def build_connection() -> HydraDBConnection:
    return HydraDBConnection()


def build_executor(connection: HydraDBConnection, *, name: str) -> CypherExecutor:
    return CypherExecutor(
        connection=connection,
        name=name,
        graph_labels=LABELS,
        graph_relationship_types=RELATIONSHIP_TYPES,
        graph_node_properties=NODE_PROPERTIES,
        graph_relationship_properties=RELATIONSHIP_PROPERTIES,
    )


def build_readonly_agent(connection: HydraDBConnection) -> Agent:
    """Reader. The graph is assumed to be populated already."""
    cypher_executor = build_executor(connection, name="cypher_executor")
    return Agent(
        name="hydradb_reader",
        llm=build_llm(),
        tools=[cypher_executor],
        role=(
            "You answer questions against a HydraDB graph using Cypher. "
            "If the schema is unknown, call cypher_executor with mode=introspect. "
            "Then run one parameterized read with allow_writes=false. "
            "Use a directed pattern with exactly one relationship type, anchor every MATCH on a label or id, "
            "and return named properties rather than RETURN *. "
            "Node ids are non-negative integers. The database name is default. "
            "Use the XML protocol exactly with <action>cypher_executor</action> and <action_input> JSON. "
            "Do not use self-closing tool tags like <cypher_executor/>."
        ),
        inference_mode=InferenceMode.XML,
        max_loops=10,
    )


def seed_sample_graph(connection: HydraDBConnection) -> None:
    """Load a company and two people with integer ids.

    Nodes:
        (Company {id: 1, name: 'Dynamiq'})
        (Person {id: 2, name: 'Alice', role: 'Engineer'})
        (Person {id: 3, name: 'Bob', role: 'PM'})
    Relationships:
        Alice WORKS_AT Dynamiq
        Bob WORKS_AT Dynamiq
    """
    store = HydraDBGraphStore(
        connection=connection,
        labels=LABELS,
        relationship_types=RELATIONSHIP_TYPES,
        node_properties=NODE_PROPERTIES,
        relationship_properties=RELATIONSHIP_PROPERTIES,
    )
    try:
        store.run_cypher(
            "UNWIND $rows AS row MERGE (n {id: row.id}) SET n:Company, n.name = row.name",
            parameters={"rows": [{"id": 1, "name": "Dynamiq"}]},
        )
        store.run_cypher(
            "UNWIND $rows AS row MERGE (n {id: row.id}) SET n:Person, n.name = row.name, n.role = row.role",
            parameters={
                "rows": [
                    {"id": 2, "name": "Alice", "role": "Engineer"},
                    {"id": 3, "name": "Bob", "role": "PM"},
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
                    {"person_id": 2, "company_id": 1, "edge_id": 4, "since": 2020},
                    {"person_id": 3, "company_id": 1, "edge_id": 5, "since": 2021},
                ]
            },
        )
    finally:
        store.close()


def read_people(connection: HydraDBConnection) -> dict:
    executor = build_executor(connection, name="cypher_executor_read")
    result = executor.run(
        input_data={
            "query": (
                "MATCH (p:Person)-[:WORKS_AT]->(c:Company) " "RETURN p.name AS name, p.role AS role, c.name AS company"
            ),
            "parameters": {},
            "allow_writes": False,
        },
        config=None,
    )
    return result.output


if __name__ == "__main__":
    connection = build_connection()
    seed_sample_graph(connection)
    print("Seeded sample graph.")
    print("Direct read:", read_people(connection))

    if os.getenv("OPENAI_API_KEY"):
        agent = build_readonly_agent(connection)
        print("Built HydraDB read-only agent:", agent.name)
        result = agent.run(input_data={"input": "List up to 5 people and their roles."})
        print("Agent answer:", result.output)
    else:
        print("OPENAI_API_KEY is not set, so the reader agent was not run.")
