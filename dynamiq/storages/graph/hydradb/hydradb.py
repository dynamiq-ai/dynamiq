import re
from typing import Any, ClassVar, Iterable

from neo4j.exceptions import CypherSyntaxError, Neo4jError

from dynamiq.connections import HydraDB as HydraDBConnection
from dynamiq.storages.graph.base import BaseGraphStore
from dynamiq.utils.logger import logger

# Labels and relationship types are spliced into Cypher text, so they have to match this pattern.
LABEL_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
PROPERTY_KEY_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

DEFAULT_DATABASE = "default"

UNCONFIGURED_NOTE = (
    "This HydraDB engine rejected the scan for labels and relationship types. The legacy engine needs a "
    "label, an id, or a property in every MATCH, and there is no db.labels(), db.relationshipTypes(), or "
    "db.schema procedure. Set labels and relationship_types on HydraDBGraphStore, or graph_labels and "
    "graph_relationship_types on CypherExecutor."
)
TYPES_UNCONFIGURED_NOTE = (
    "This HydraDB engine rejected the scan for relationship types. Set relationship_types on "
    "HydraDBGraphStore, or graph_relationship_types on CypherExecutor."
)
PROPERTIES_CONFIGURED_NOTE = "Properties were configured, not discovered."
PROPERTIES_MISSING_NOTE = (
    "Properties were not configured. HydraDB has no db.schema procedure to discover them. Pass "
    "node_properties on the store, or graph_node_properties on CypherExecutor."
)
PROPERTY_SAMPLE_LIMIT = 100
DISCOVERY_LIMIT = 100
_TYPE_BY_PYTHON = {
    "str": "STRING",
    "float": "DOUBLE",
    "int": "INTEGER",
    "list": "LIST",
    "dict": "MAP",
    "bool": "BOOLEAN",
}


class HydraDBGraphStore(BaseGraphStore):
    """Read and introspection store for HydraDB over the Bolt driver.

    Writes stay off. HydraDB node ids are non-negative integers and its Cypher subset rejects
    ``ON CREATE``, which the shared ``write_graph`` path emits. The server has no ``db.labels()``
    or ``db.schema`` procedure, so labels and relationship types that are not configured are read
    with a scan. The legacy engine rejects that scan, so there they have to be configured.
    """

    _writes_graph: ClassVar[bool] = False

    def __init__(
        self,
        connection: HydraDBConnection | None = None,
        client: Any | None = None,
        database: str | None = None,
        labels: list[str] | None = None,
        relationship_types: list[str] | None = None,
        node_properties: dict[str, list[str]] | None = None,
        relationship_properties: dict[str, list[str]] | None = None,
    ) -> None:
        if client is None and connection is None:
            raise ValueError("Either 'connection' or 'client' must be provided.")

        self.connection = connection
        self.client = client or connection.connect()
        self.database = database or (connection.database if connection else None) or DEFAULT_DATABASE
        self.labels = list(labels or [])
        self.relationship_types = list(relationship_types or [])
        self.node_properties = {key: list(value) for key, value in (node_properties or {}).items()}
        self.relationship_properties = {key: list(value) for key, value in (relationship_properties or {}).items()}

    def run_cypher(
        self,
        query: str,
        parameters: dict[str, Any] | None = None,
        database: str | None = None,
        routing: str | None = None,
        result_transformer: Any | None = None,
        **kwargs: Any,
    ) -> tuple[Any, Any, list[str]]:
        """Run one auto-commit Cypher statement.

        ``routing`` is ignored: HydraDB has no read routing to select, and forwarding it would ask
        the driver for a mode the server does not use. ``result_transformer`` is ignored for the
        same reason graph results are off: the call is a single auto-commit ``execute_query``.
        The database is always sent. Omitting it makes the driver ask for ``neo4j``, which HydraDB
        rejects.
        """
        del routing, result_transformer
        if kwargs:
            logger.debug("Ignoring unsupported HydraDB run_cypher arguments: %s", sorted(kwargs))

        try:
            return self._execute(query, parameters, database)
        except Neo4jError as exc:
            logger.error(f"HydraDB query failed: {exc.code} - {exc.message}")
            raise

    def _execute(
        self,
        query: str,
        parameters: dict[str, Any] | None,
        database: str | None,
    ) -> tuple[Any, Any, list[str]]:
        params = parameters or {}
        target_db = database or self.database or DEFAULT_DATABASE
        return self.client.execute_query(query, parameters_=params, database_=target_db)

    @staticmethod
    def format_records(records: Iterable[Any]) -> list[dict[str, Any]]:
        """Convert driver records to plain dicts."""
        return [record.data() for record in records]

    def supports_graph_result(self) -> bool:
        """Property columns only. The 0.6.0 Cypher subset rejects a bare node or relationship in RETURN."""
        return False

    def introspect_schema(self, *, include_properties: bool, **kwargs: Any) -> dict[str, Any]:
        database = kwargs.get("database")
        self._validate_configured()
        discovery_notes: list[str] = []
        if self.labels:
            present_labels = [
                label
                for label in _dedupe(self.labels)
                if self._count(f"MATCH (n:`{label}`) RETURN count(*) AS c", database) > 0
            ]
        else:
            discovered_labels = self._discover_labels(database, discovery_notes)
            if discovered_labels is None:
                return _empty_schema(UNCONFIGURED_NOTE)
            present_labels = discovered_labels

        if self.labels and self.relationship_types:
            matched_triples = self._sample_relationships(present_labels, database)
        else:
            matched_triples = self._discover_relationships(present_labels, database, discovery_notes)
        present_types = _dedupe([rel_type for _, rel_type, _ in matched_triples])
        relationships = [
            f"(:`{source}`)-[:`{rel_type}`]->(:`{destination}`)" for source, rel_type, destination in matched_triples
        ]
        node_properties, relationship_properties, notes = self._property_payload(
            present_labels,
            present_types,
            matched_triples,
            include_properties=include_properties,
            database=database,
        )
        notes = discovery_notes + notes
        if self.labels and not present_labels:
            notes.append("None of the configured labels have nodes, so relationship types were not sampled.")
        elif self.relationship_types and present_labels and not present_types:
            notes.append("No configured relationship type was found between the labels that have nodes.")

        payload: dict[str, Any] = {
            "labels": present_labels,
            "relationship_types": present_types,
            "node_properties": node_properties,
            "relationship_properties": relationship_properties,
            "relationships": relationships,
        }
        if notes:
            payload["note"] = " ".join(notes)
        return payload

    def close(self) -> None:
        if self.client:
            self.client.close()

    def _discover_labels(self, database: str | None, notes: list[str]) -> list[str] | None:
        """Scan the graph for labels. Returns None when the engine rejects the scan."""
        rows = self._scan(
            f"MATCH (n) UNWIND labels(n) AS label RETURN DISTINCT label LIMIT {DISCOVERY_LIMIT}", database, notes
        )
        if rows is None:
            return None
        return _supported_names([row["label"] for row in rows], notes)

    def _discover_relationships(
        self, present_labels: list[str], database: str | None, notes: list[str]
    ) -> list[tuple[str, str, str]]:
        """Scan the graph for relationship types and the labels they connect.

        One scan replaces a count per label pair, which grows too fast when labels were discovered.
        """
        if not present_labels:
            return []
        rows = self._scan(
            "MATCH (a)-[e]->(b) RETURN DISTINCT labels(a) AS sources, type(e) AS type, labels(b) AS destinations "
            f"LIMIT {DISCOVERY_LIMIT}",
            database,
            notes,
        )
        if rows is None:
            notes.append(TYPES_UNCONFIGURED_NOTE)
            return []
        types = set(_supported_names([row["type"] for row in rows], notes))
        if self.relationship_types:
            types &= set(self.relationship_types)
        triples = {
            (source, row["type"], destination)
            for row in rows
            if row["type"] in types
            for source in row["sources"]
            for destination in row["destinations"]
            if source in present_labels and destination in present_labels
        }
        return sorted(triples, key=lambda triple: (triple[1], triple[0], triple[2]))

    def _scan(self, query: str, database: str | None, notes: list[str]) -> list[dict[str, Any]] | None:
        try:
            records, _, _ = self._execute(query, None, database)
        except CypherSyntaxError:
            # The legacy engine rejects a MATCH without an anchor. Other errors are real failures.
            return None
        if len(records) >= DISCOVERY_LIMIT:
            notes.append(f"The scan stopped at {DISCOVERY_LIMIT} rows, so the schema may be incomplete.")
        return [_record_dict(record) for record in records]

    def _sample_relationships(self, present_labels: list[str], database: str | None) -> list[tuple[str, str, str]]:
        """Count each configured type between labels that have nodes.

        ``db.relationshipTypes()`` is not available, so each ordered pair of configured labels is
        counted on its own. The pattern names one type, which the legacy engine requires.
        """
        matched_triples: list[tuple[str, str, str]] = []
        for rel_type in _dedupe(self.relationship_types):
            for source in present_labels:
                for destination in present_labels:
                    query = f"MATCH (a:`{source}`)-[e:`{rel_type}`]->(b:`{destination}`) RETURN count(*) AS c"
                    if self._count(query, database) > 0:
                        matched_triples.append((source, rel_type, destination))
        return matched_triples

    def _property_payload(
        self,
        present_labels: list[str],
        present_types: list[str],
        matched_triples: list[tuple[str, str, str]],
        *,
        include_properties: bool,
        database: str | None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
        if not include_properties:
            return [], [], []

        discovered_nodes, discovered_rels = self._discover_properties(present_labels, matched_triples, database)
        if discovered_nodes is not None and discovered_rels is not None:
            return discovered_nodes, discovered_rels, []

        # ``properties()`` is rejected by some engines. Report the configured names instead.
        node_properties = [
            {"labels": label, "properties": _configured_properties(self.node_properties.get(label) or [])}
            for label in present_labels
            if self.node_properties.get(label)
        ]
        relationship_properties = [
            {"type": rel_type, "properties": _configured_properties(self.relationship_properties.get(rel_type) or [])}
            for rel_type in present_types
            if self.relationship_properties.get(rel_type)
        ]
        if self.node_properties or self.relationship_properties:
            return node_properties, relationship_properties, [PROPERTIES_CONFIGURED_NOTE]
        return node_properties, relationship_properties, [PROPERTIES_MISSING_NOTE]

    def _discover_properties(
        self,
        present_labels: list[str],
        matched_triples: list[tuple[str, str, str]],
        database: str | None,
    ) -> tuple[list[dict[str, Any]] | None, list[dict[str, Any]] | None]:
        node_properties: list[dict[str, Any]] = []
        for label in present_labels:
            sampled = self._sample_property_map(
                f"MATCH (n:`{label}`) RETURN properties(n) AS props LIMIT {PROPERTY_SAMPLE_LIMIT}",
                database,
            )
            if sampled is None:
                return None, None
            if sampled:
                node_properties.append({"labels": label, "properties": sampled})

        by_type: dict[str, dict[str, str]] = {}
        for source, rel_type, destination in matched_triples:
            sampled = self._sample_property_map(
                f"MATCH (a:`{source}`)-[e:`{rel_type}`]->(b:`{destination}`) "
                f"RETURN properties(e) AS props LIMIT {PROPERTY_SAMPLE_LIMIT}",
                database,
            )
            if sampled is None:
                return None, None
            bucket = by_type.setdefault(rel_type, {})
            for entry in sampled:
                bucket.setdefault(entry["property"], entry["type"])
        relationship_properties = [
            {
                "type": rel_type,
                "properties": [{"property": key, "type": value} for key, value in props.items()],
            }
            for rel_type, props in by_type.items()
            if props
        ]
        return node_properties, relationship_properties

    def _sample_property_map(self, query: str, database: str | None) -> list[dict[str, str]] | None:
        try:
            records, _, _ = self._execute(query, None, database)
        except Neo4jError:
            # The legacy engine may reject properties(). Callers fall back to configured names.
            return None
        seen: dict[str, str] = {}
        for record in records:
            props = _record_dict(record).get("props") or {}
            if not isinstance(props, dict):
                continue
            for key, value in props.items():
                if not isinstance(key, str) or not PROPERTY_KEY_PATTERN.match(key):
                    continue
                seen.setdefault(key, _TYPE_BY_PYTHON.get(type(value).__name__, "STRING"))
        return [{"property": key, "type": value} for key, value in seen.items()]

    def _count(self, query: str, database: str | None) -> int:
        records, _, _ = self.run_cypher(query, database=database)
        if not records:
            return 0
        row = _record_dict(records[0])
        if "c" not in row:
            raise ValueError("HydraDB count query did not return column 'c'.")
        return int(row["c"] or 0)

    def _validate_configured(self) -> None:
        configured_labels = set(self.labels)
        configured_types = set(self.relationship_types)
        for label in self.labels:
            _validate_label(label)
        for rel_type in self.relationship_types:
            _validate_label(rel_type)
        for label, properties in self.node_properties.items():
            _validate_label(label)
            if label not in configured_labels:
                raise ValueError(f"Node property hints include label '{label}', which is not in labels.")
            for prop in properties:
                _validate_property(prop)
        for rel_type, properties in self.relationship_properties.items():
            _validate_label(rel_type)
            if rel_type not in configured_types:
                raise ValueError(
                    f"Relationship property hints include type '{rel_type}', which is not in relationship_types."
                )
            for prop in properties:
                _validate_property(prop)


def _empty_schema(note: str) -> dict[str, Any]:
    return {
        "labels": [],
        "relationship_types": [],
        "node_properties": [],
        "relationship_properties": [],
        "relationships": [],
        "note": note,
    }


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        ordered.append(value)
    return ordered


def _supported_names(names: list[str], notes: list[str]) -> list[str]:
    # Discovered names are spliced into Cypher text too, so they follow the same rule as configured ones.
    skipped = sorted({name for name in names if not LABEL_PATTERN.match(name)})
    if skipped:
        notes.append(f"Skipped names with unsupported characters: {', '.join(skipped)}.")
    return sorted({name for name in names if LABEL_PATTERN.match(name)})


def _configured_properties(names: list[str]) -> list[dict[str, str]]:
    # The type is unknown: these names were configured, not read off a value.
    return [{"property": name, "type": "UNKNOWN"} for name in names]


def _record_dict(record: Any) -> dict[str, Any]:
    if isinstance(record, dict):
        return record
    data = getattr(record, "data", None)
    if callable(data):
        row = data()
        if isinstance(row, dict):
            return row
    raise TypeError(f"Unexpected Cypher record type: {type(record).__name__}")


def _validate_label(label: str) -> str:
    if not LABEL_PATTERN.match(label):
        raise ValueError(f"Invalid HydraDB label: '{label}'")
    return label


def _validate_property(key: str) -> str:
    if not PROPERTY_KEY_PATTERN.match(key):
        raise ValueError(f"Invalid HydraDB property key: '{key}'")
    return key
