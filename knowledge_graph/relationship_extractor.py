"""
Deterministic relationship extraction for Hybrid-RAG KnowledgeGraphRAG.

Input:
    data/knowledge_graph/entities.json

Output:
    data/knowledge_graph/relationships.json

The extractor creates a row-level graph:
    Scheme -> HAS_FACT -> Fact
    Fact -> HAS_BENEFIT -> Benefit
    Fact -> HAS_ELIGIBILITY -> Eligibility
    Fact -> CONTACTS_OFFICER -> Officer

Eligibility and Fact nodes are created here because the entity extraction phase
currently stores Scheme, Benefit, and Officer entities only.

No Neo4j connection or import is performed by this script.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
if (SCRIPT_DIR / "data" / "knowledge_graph" / "entities.json").is_file():
    PROJECT_ROOT = SCRIPT_DIR
elif (SCRIPT_DIR.parent / "data" / "knowledge_graph" / "entities.json").is_file():
    PROJECT_ROOT = SCRIPT_DIR.parent
else:
    raise FileNotFoundError(
        "Could not locate data/knowledge_graph/entities.json relative to this script."
    )

INPUT_FILE = PROJECT_ROOT / "data" / "knowledge_graph" / "entities.json"
OUTPUT_FILE = PROJECT_ROOT / "data" / "knowledge_graph" / "relationships.json"


def stable_id(prefix: str, value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.casefold()).strip("-")
    digest = hashlib.sha1(value.encode("utf-8")).hexdigest()[:10]
    return f"{prefix}-{slug[:72] or 'item'}-{digest}"


def load_input() -> dict[str, Any]:
    with INPUT_FILE.open("r", encoding="utf-8") as file:
        data = json.load(file)

    for required_key in ("metadata", "scheme_records", "facts", "entities"):
        if required_key not in data:
            raise ValueError(f"Input entities.json is missing '{required_key}'.")

    if not data["scheme_records"] or not data["facts"] or not data["entities"]:
        raise ValueError(
            "Input entities.json contains no schemes, facts, or entities. "
            "No relationships file was written."
        )

    return data


def make_relationship(
    relationship_type: str,
    source_id: str,
    target_id: str,
    fact: dict[str, Any],
    extra_properties: dict[str, Any] | None = None,
) -> dict[str, Any]:
    properties = {
        "fact_id": fact["fact_id"],
        "source_file": fact.get("source", "data/farmerdata.md"),
        "source_line": fact.get("source_line"),
        "source_evidence": fact.get("source_evidence", ""),
    }
    if extra_properties:
        properties.update(extra_properties)

    relationship_key = (
        f"{relationship_type}|{source_id}|{target_id}|{fact['fact_id']}"
    )

    return {
        "relationship_id": stable_id("rel", relationship_key),
        "relationship_type": relationship_type,
        "source_id": source_id,
        "target_id": target_id,
        "properties": properties,
    }


def build_relationships(data: dict[str, Any]) -> dict[str, Any]:
    entities = data["entities"]
    schemes = data["scheme_records"]
    facts = data["facts"]

    entity_by_type_and_name: dict[tuple[str, str], dict[str, Any]] = {}
    for entity in entities:
        key = (entity["entity_type"], entity["name"].casefold())
        entity_by_type_and_name[key] = entity

    scheme_by_id = {scheme["scheme_id"]: scheme for scheme in schemes}

    # scheme_records use their own scheme_id, while Scheme entities have
    # entity_id values. Map both identifiers so every graph edge points to
    # an actual node in the exported node collection.
    scheme_entity_id_by_scheme_id: dict[str, str] = {}
    for entity in entities:
        if entity.get("entity_type") == "Scheme":
            for scheme_id in entity.get("scheme_ids", []):
                scheme_entity_id_by_scheme_id[scheme_id] = entity["entity_id"]

    missing_scheme_entities = [
        scheme_id for scheme_id in scheme_by_id
        if scheme_id not in scheme_entity_id_by_scheme_id
    ]
    if missing_scheme_entities:
        raise ValueError(
            "No Scheme entity maps to these scheme record IDs: "
            + ", ".join(missing_scheme_entities)
        )

    relationships: list[dict[str, Any]] = []
    generated_nodes: dict[str, dict[str, Any]] = {}
    relationship_keys: set[tuple[str, str, str, str]] = set()

    counts = Counter()
    skipped_officer_links = 0

    def add_relationship(
        rel_type: str,
        source_id: str,
        target_id: str,
        fact: dict[str, Any],
        extra: dict[str, Any] | None = None,
    ) -> None:
        key = (rel_type, source_id, target_id, fact["fact_id"])
        if key in relationship_keys:
            return
        relationship_keys.add(key)
        relationships.append(
            make_relationship(rel_type, source_id, target_id, fact, extra)
        )
        counts[rel_type] += 1

    # One Fact node represents one original table row. This preserves row
    # associations without connecting every benefit to every officer in a scheme.
    for fact in facts:
        scheme_id = fact["scheme_id"]
        if scheme_id not in scheme_by_id:
            raise ValueError(
                f"Fact {fact.get('fact_id')} refers to unknown scheme {scheme_id}."
            )

        fact_id = fact["fact_id"]
        fact_node = {
            "node_id": fact_id,
            "node_type": "Fact",
            "name": f"{fact['scheme_name']} - source row {fact.get('source_line')}",
            "properties": {
                "scheme_id": scheme_id,
                "scheme_name": fact["scheme_name"],
                "benefit_text": fact.get("benefit", ""),
                "eligibility_text": fact.get("eligibility", ""),
                "officer_text": fact.get("officer", ""),
                "officer_parsing_status": "not_parsed",
                "source_file": fact.get("source", "data/farmerdata.md"),
                "source_line": fact.get("source_line"),
                "source_evidence": fact.get("source_evidence", ""),
                "field_status": fact.get("field_status", {}),
            },
        }
        generated_nodes[fact_id] = fact_node

        add_relationship(
            "HAS_FACT",
            scheme_entity_id_by_scheme_id[scheme_id],
            fact_id,
            fact,
        )

        benefit_text = (fact.get("benefit") or "").strip()
        if benefit_text:
            benefit_entity = entity_by_type_and_name.get(
                ("Benefit", benefit_text.casefold())
            )
            if benefit_entity:
                add_relationship(
                    "HAS_BENEFIT",
                    fact_id,
                    benefit_entity["entity_id"],
                    fact,
                )
            else:
                raise ValueError(
                    f"Benefit from fact {fact_id} has no matching Benefit entity."
                )

        eligibility_text = (fact.get("eligibility") or "").strip()
        if eligibility_text:
            eligibility_id = stable_id("eligibility", eligibility_text)
            if eligibility_id not in generated_nodes:
                generated_nodes[eligibility_id] = {
                    "node_id": eligibility_id,
                    "node_type": "Eligibility",
                    "name": eligibility_text,
                    "properties": {
                        "source_file": fact.get("source", "data/farmerdata.md"),
                        "source_lines": [fact.get("source_line")],
                        "source_evidence": eligibility_text,
                    },
                }
            else:
                source_lines = generated_nodes[eligibility_id]["properties"][
                    "source_lines"
                ]
                line_number = fact.get("source_line")
                if line_number not in source_lines:
                    source_lines.append(line_number)

            add_relationship(
                "HAS_ELIGIBILITY",
                fact_id,
                eligibility_id,
                fact,
            )

        officer_text = (fact.get("officer") or "").strip()
        officer_names = fact.get("officer_names") or []

        # NFSM source row 53 has concatenated designations without reliable
        # separators. Preserve its exact cell on the Fact node and do not create
        # officer links from parser fragments.
        is_ambiguous_nfsm_cell = (
            fact.get("scheme_name") == "National Food Security Mission Rice"
            and officer_text
        )

        if is_ambiguous_nfsm_cell:
            generated_nodes[fact_id]["properties"][
                "officer_parsing_status"
            ] = "unparsed_concatenated_source_cell"
            skipped_officer_links += 1
            continue

        if officer_text and officer_names:
            linked_count = 0
            for officer_name in officer_names:
                officer_entity = entity_by_type_and_name.get(
                    ("Officer", officer_name.casefold())
                )
                if officer_entity:
                    add_relationship(
                        "CONTACTS_OFFICER",
                        fact_id,
                        officer_entity["entity_id"],
                        fact,
                    )
                    linked_count += 1

            generated_nodes[fact_id]["properties"][
                "officer_parsing_status"
            ] = "linked_from_extracted_officer_names" if linked_count else "unlinked"
        elif officer_text:
            generated_nodes[fact_id]["properties"][
                "officer_parsing_status"
            ] = "raw_text_preserved_no_officer_entities"
        else:
            generated_nodes[fact_id]["properties"][
                "officer_parsing_status"
            ] = "empty_source_cell"

    # Preserve the original extracted entities as the base node collection.
    base_nodes = []
    for entity in entities:
        base_nodes.append(
            {
                "node_id": entity["entity_id"],
                "node_type": entity["entity_type"],
                "name": entity["name"],
                "properties": {
                    "description": entity.get("description", ""),
                    "source": entity.get("source", "data/farmerdata.md"),
                    "source_lines": entity.get("source_lines", []),
                    "scheme_ids": entity.get("scheme_ids", []),
                    "evidence_list": entity.get("evidence_list", []),
                },
            }
        )

    all_nodes_by_id = {node["node_id"]: node for node in base_nodes}
    all_nodes_by_id.update(generated_nodes)
    all_nodes = list(all_nodes_by_id.values())

    # Validate all relationship endpoints before saving.
    node_ids = {node["node_id"] for node in all_nodes}
    for relationship in relationships:
        if relationship["source_id"] not in node_ids:
            raise ValueError(
                f"Missing source node for {relationship['relationship_id']}."
            )
        if relationship["target_id"] not in node_ids:
            raise ValueError(
                f"Missing target node for {relationship['relationship_id']}."
            )

    result = {
        "metadata": {
            "source_file": "data/farmerdata.md",
            "input_file": "data/knowledge_graph/entities.json",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "extraction_method": (
                "deterministic row-level relationship construction from extracted "
                "facts; no LLM inference"
            ),
            "scheme_count": len(schemes),
            "source_fact_count": len(facts),
            "node_count": len(all_nodes),
            "relationship_count": len(relationships),
            "node_type_counts": dict(
                Counter(node["node_type"] for node in all_nodes)
            ),
            "relationship_type_counts": dict(counts),
            "skipped_ambiguous_officer_fact_count": skipped_officer_links,
            "validation": {
                "all_relationship_endpoints_exist": True,
                "all_facts_linked_to_scheme": counts["HAS_FACT"] == len(facts),
                "neo4j_imported": False,
            },
            "review_status": "pending",
            "important_note": (
                "The National Food Security Mission Rice officer cell is "
                "preserved verbatim on its Fact node. Individual officer "
                "relationships are intentionally omitted for that row because "
                "the source cell has concatenated designations without reliable "
                "separators."
            ),
        },
        "nodes": all_nodes,
        "relationships": relationships,
    }

    return result


def main() -> dict[str, Any]:
    print("=" * 72)
    print("HYBRID-RAG KNOWLEDGE GRAPH RELATIONSHIP EXTRACTION")
    print("=" * 72)
    print(f"Project root : {PROJECT_ROOT}")
    print(f"Input file   : {INPUT_FILE}")

    data = load_input()
    result = build_relationships(data)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    metadata = result["metadata"]
    print(f"Output file  : {OUTPUT_FILE}")
    print(f"Schemes      : {metadata['scheme_count']}")
    print(f"Source facts : {metadata['source_fact_count']}")
    print(f"Nodes        : {metadata['node_count']}")
    print(f"Relationships: {metadata['relationship_count']}")
    print("-" * 72)
    print("Node types:")
    for node_type, count in metadata["node_type_counts"].items():
        print(f"  {node_type}: {count}")
    print("Relationship types:")
    for rel_type, count in metadata["relationship_type_counts"].items():
        print(f"  {rel_type}: {count}")
    print("-" * 72)
    print(
        "Ambiguous NFSM officer rows preserved without individual officer links: "
        f"{metadata['skipped_ambiguous_officer_fact_count']}"
    )
    print("Endpoint validation: PASS")
    print("Neo4j imported     : NO")
    print("=" * 72)
    print("Relationship extraction completed. Neo4j was not modified.")

    return result


if __name__ == "__main__":
    main()
