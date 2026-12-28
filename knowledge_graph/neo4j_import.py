"""Import Hybrid-RAG nodes and relationships into Neo4j AuraDB.

Safe-by-default:
    python -m knowledge_graph.neo4j_import --dry-run

To write to Neo4j after reviewing the dry-run:
    python -m knowledge_graph.neo4j_import --confirm-import

This importer is additive and idempotent. It does not delete or replace data.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

try:
    from .neo4j_connection import (
    NEO4J_DATABASE,
    close_connection,
    create_connection,
        verify_connection,
    )
except ImportError:  # direct execution: python knowledge_graph/neo4j_import.py
    from neo4j_connection import (
        NEO4J_DATABASE,
        close_connection,
        create_connection,
        verify_connection,
    )

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_FILE = PROJECT_ROOT / "data" / "knowledge_graph" / "relationships.json"

ALLOWED_NODE_TYPES = {
    "Scheme",
    "Fact",
    "Benefit",
    "Eligibility",
    "Officer",
}
ALLOWED_RELATIONSHIP_TYPES = {
    "HAS_FACT",
    "HAS_BENEFIT",
    "HAS_ELIGIBILITY",
    "CONTACTS_OFFICER",
}
BATCH_SIZE = 100


def load_graph(path: Path) -> dict[str, Any]:
    """Load and validate the extracted graph before connecting to Neo4j."""
    if not path.exists():
        raise FileNotFoundError(f"Relationship file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        graph = json.load(file)

    if not isinstance(graph, dict):
        raise ValueError("The relationship JSON root must be an object.")

    nodes = graph.get("nodes")
    relationships = graph.get("relationships")
    metadata = graph.get("metadata", {})

    if not isinstance(nodes, list) or not isinstance(relationships, list):
        raise ValueError("JSON must contain 'nodes' and 'relationships' arrays.")

    if not nodes:
        raise ValueError("No nodes found. Import cancelled.")

    node_ids = set()
    for index, node in enumerate(nodes):
        node_id = node.get("node_id")
        node_type = node.get("node_type")
        if not node_id or not node_type or not node.get("name"):
            raise ValueError(f"Node at index {index} is missing node_id, node_type, or name.")
        if node_type not in ALLOWED_NODE_TYPES:
            raise ValueError(f"Unsupported node type at index {index}: {node_type}")
        if node_id in node_ids:
            raise ValueError(f"Duplicate node_id found: {node_id}")
        node_ids.add(node_id)

    relationship_ids = set()
    for index, relationship in enumerate(relationships):
        relationship_id = relationship.get("relationship_id")
        relationship_type = relationship.get("relationship_type")
        source_id = relationship.get("source_id")
        target_id = relationship.get("target_id")

        if not all((relationship_id, relationship_type, source_id, target_id)):
            raise ValueError(f"Relationship at index {index} has missing required fields.")
        if relationship_type not in ALLOWED_RELATIONSHIP_TYPES:
            raise ValueError(
                f"Unsupported relationship type at index {index}: {relationship_type}"
            )
        if relationship_id in relationship_ids:
            raise ValueError(f"Duplicate relationship_id found: {relationship_id}")
        if source_id not in node_ids or target_id not in node_ids:
            raise ValueError(
                f"Relationship {relationship_id} references a missing node endpoint."
            )
        relationship_ids.add(relationship_id)

    declared_nodes = metadata.get("node_count")
    declared_relationships = metadata.get("relationship_count")
    if declared_nodes is not None and declared_nodes != len(nodes):
        raise ValueError(
            f"Metadata node_count={declared_nodes}, but JSON contains {len(nodes)} nodes."
        )
    if declared_relationships is not None and declared_relationships != len(relationships):
        raise ValueError(
            "Metadata relationship_count="
            f"{declared_relationships}, but JSON contains {len(relationships)} relationships."
        )

    return graph


def neo4j_safe_properties(properties: dict[str, Any]) -> dict[str, Any]:
    """Convert nested dictionaries to JSON strings for Neo4j property storage."""
    safe = {}
    for key, value in properties.items():
        if value is None:
            continue
        if isinstance(value, dict):
            safe[f"{key}_json"] = json.dumps(value, ensure_ascii=False)
        elif isinstance(value, (str, int, float, bool)):
            safe[key] = value
        elif isinstance(value, list):
            # Neo4j supports homogeneous primitive lists, not lists of maps.
            if all(
                item is None or isinstance(item, (str, int, float, bool))
                for item in value
            ):
                safe[key] = [item for item in value if item is not None]
            else:
                safe[f"{key}_json"] = json.dumps(value, ensure_ascii=False)
        else:
            safe[f"{key}_json"] = json.dumps(value, ensure_ascii=False)
    return safe


def prepare_nodes(nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for node in nodes:
        properties = neo4j_safe_properties(node.get("properties", {}))
        properties.update(
            {
                "hybrid_rag_id": node["node_id"],
                "hybrid_rag_node_type": node["node_type"],
                "hybrid_rag_name": node["name"],
                "hybrid_rag_project": "Hybrid-RAG",
            }
        )
        rows.append(
            {
                "hybrid_rag_id": node["node_id"],
                "node_type": node["node_type"],
                "properties": properties,
            }
        )
    return rows


def prepare_relationships(
    relationships: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows = []
    for relationship in relationships:
        properties = neo4j_safe_properties(relationship.get("properties", {}))
        properties.update(
            {
                "hybrid_rag_relationship_id": relationship["relationship_id"],
                "hybrid_rag_project": "Hybrid-RAG",
            }
        )
        rows.append(
            {
                "relationship_id": relationship["relationship_id"],
                "relationship_type": relationship["relationship_type"],
                "source_id": relationship["source_id"],
                "target_id": relationship["target_id"],
                "properties": properties,
            }
        )
    return rows


def run_batched(session, query: str, rows: list[dict[str, Any]]) -> int:
    """Execute a parameterized Cypher query in manageable batches."""
    processed = 0
    for start in range(0, len(rows), BATCH_SIZE):
        batch = rows[start : start + BATCH_SIZE]
        session.run(query, rows=batch).consume()
        processed += len(batch)
    return processed


def import_graph(driver, graph: dict[str, Any]) -> tuple[int, int]:
    """Add or update only nodes/relationships owned by this Hybrid-RAG import."""
    node_query = """
    UNWIND $rows AS row
    CALL {
        WITH row
        MERGE (n:HybridRAGNode {hybrid_rag_id: row.hybrid_rag_id})
        SET n:HybridRAG
        SET n += row.properties
        RETURN count(n) AS created_or_matched
    }
    RETURN sum(created_or_matched) AS processed
    """

    # Relationship types are selected only from a fixed allow-list above.
    relationship_queries = {
        relationship_type: f"""
        UNWIND $rows AS row
        MATCH (source:HybridRAGNode {{hybrid_rag_id: row.source_id}})
        MATCH (target:HybridRAGNode {{hybrid_rag_id: row.target_id}})
        MERGE (source)-[r:{relationship_type} {{
            hybrid_rag_relationship_id: row.relationship_id
        }}]->(target)
        SET r += row.properties
        RETURN count(r) AS processed
        """
        for relationship_type in ALLOWED_RELATIONSHIP_TYPES
    }

    node_rows = prepare_nodes(graph["nodes"])
    relationship_rows = prepare_relationships(graph["relationships"])

    with driver.session(database=NEO4J_DATABASE) as session:
        node_count = run_batched(session, node_query, node_rows)

        relationship_count = 0
        for relationship_type in sorted(ALLOWED_RELATIONSHIP_TYPES):
            rows = [
                row
                for row in relationship_rows
                if row["relationship_type"] == relationship_type
            ]
            if rows:
                relationship_count += run_batched(
                    session, relationship_queries[relationship_type], rows
                )

    return node_count, relationship_count


def verify_import(driver) -> dict[str, int]:
    """Count only the Hybrid-RAG graph records; existing graph data is excluded."""
    query = """
    MATCH (n:HybridRAGNode {hybrid_rag_project: 'Hybrid-RAG'})
    WITH count(n) AS node_count
    MATCH ()-[r]->()
    WHERE r.hybrid_rag_project = 'Hybrid-RAG'
    RETURN node_count, count(r) AS relationship_count
    """
    with driver.session(database=NEO4J_DATABASE) as session:
        record = session.run(query).single()
    return {
        "node_count": record["node_count"],
        "relationship_count": record["relationship_count"],
    }


def print_summary(graph: dict[str, Any]) -> None:
    metadata = graph.get("metadata", {})
    print("=" * 72)
    print("HYBRID-RAG NEO4J IMPORT")
    print("=" * 72)
    print(f"Project root : {PROJECT_ROOT}")
    print(f"Input file   : {INPUT_FILE}")
    print(f"Database     : {NEO4J_DATABASE}")
    print(f"Nodes        : {len(graph['nodes'])}")
    print(f"Relationships: {len(graph['relationships'])}")
    print("-" * 72)
    print("Node types:")
    for node_type, count in sorted(
        Counter(node["node_type"] for node in graph["nodes"]).items()
    ):
        print(f"  {node_type}: {count}")
    print("Relationship types:")
    for relationship_type, count in sorted(
        Counter(
            relationship["relationship_type"]
            for relationship in graph["relationships"]
        ).items()
    ):
        print(f"  {relationship_type}: {count}")
    print("-" * 72)
    print("Extraction validation:",
          "PASS" if metadata.get("validation", {}).get(
              "all_relationship_endpoints_exist"
          ) else "NOT DECLARED")
    print("Import mode is additive; no DELETE, DETACH DELETE, or database wipe is used.")
    print("=" * 72)


def main() -> int:
    parser = argparse.ArgumentParser(description="Import Hybrid-RAG graph into Neo4j.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and summarize the JSON without connecting or writing.",
    )
    mode.add_argument(
        "--confirm-import",
        action="store_true",
        help="Connect to Neo4j and perform the additive, idempotent import.",
    )
    args = parser.parse_args()

    try:
        graph = load_graph(INPUT_FILE)
        print_summary(graph)

        if args.dry_run:
            print("DRY RUN: validation completed. Neo4j was not contacted or modified.")
            return 0

        print("Connecting to Neo4j AuraDB...")
        driver = create_connection()
        try:
            verify_connection(driver)
            print("Connection established.")
            imported_nodes, imported_relationships = import_graph(driver, graph)
            counts = verify_import(driver)
            print("-" * 72)
            print(f"Processed nodes        : {imported_nodes}")
            print(f"Processed relationships: {imported_relationships}")
            print(f"Hybrid-RAG nodes in DB : {counts['node_count']}")
            print(f"Hybrid-RAG rels in DB  : {counts['relationship_count']}")

            if counts["node_count"] != len(graph["nodes"]):
                raise RuntimeError(
                    "Post-import node count does not match the input JSON."
                )
            if counts["relationship_count"] != len(graph["relationships"]):
                raise RuntimeError(
                    "Post-import relationship count does not match the input JSON."
                )

            print("SUCCESS: Hybrid-RAG graph imported and verified.")
            print("Existing non-Hybrid-RAG graph data was not targeted.")
        finally:
            close_connection(driver)

        return 0

    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
