"""
Deterministic, source-grounded entity extraction for Hybrid-RAG.

Input:
    data/farmerdata.md

Output:
    data/knowledge_graph/entities.json

This extractor handles the actual Markdown structure in farmerdata.md:
scheme names are Markdown headings (###), followed by semantic Markdown tables.
It preserves source rows and does not infer missing values or relationships.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


# Support either:
#   Hybrid-RAG/knowledge_graph/entity_extractor.py
# or:
#   Hybrid-RAG/entity_extractor.py
SCRIPT_DIR = Path(__file__).resolve().parent
if (SCRIPT_DIR / "data" / "farmerdata.md").is_file():
    PROJECT_ROOT = SCRIPT_DIR
elif (SCRIPT_DIR.parent / "data" / "farmerdata.md").is_file():
    PROJECT_ROOT = SCRIPT_DIR.parent
else:
    raise FileNotFoundError(
        "Could not locate data/farmerdata.md relative to entity_extractor.py."
    )

SOURCE_FILE = PROJECT_ROOT / "data" / "farmerdata.md"
OUTPUT_DIR = PROJECT_ROOT / "data" / "knowledge_graph"
OUTPUT_FILE = OUTPUT_DIR / "entities.json"

EXPECTED_HEADERS = (
    "welfare scheme components and its benefits",
    "eligibility and conditions for availing the benefits",
    "officer to be contacted",
)

SCHEME_ALIASES = {
    "seed multiplication scheme of paddy": "Seed Multiplication Scheme of Paddy",
    "cereals development programme - paddy": "Cereals Development Programme - Paddy",
    "iamwarm": (
        "Tamil Nadu Agricultural Modernization and Water Bodies "
        "Restoration Management (IAMWARM)"
    ),
    "seed village scheme": "Seed Village Scheme",
    "national food security mission rice": "National Food Security Mission Rice",
}

# Split slash-separated designations and clearly separated officer sentences.
# Do not split the concatenated NFSM officer cell where the source has no
# separators between designations.
OFFICER_SPLIT_PATTERN = re.compile(
    r"\s*/\s*|(?<=\.)\s+(?=(?:The\s+)?(?:Assistant|Joint|Deputy|"
    r"Agricultural|Executive|Superintending|Chief)\b)",
    flags=re.IGNORECASE,
)


def clean_cell(value: str) -> str:
    value = value.replace("<br>", " ").replace("<br/>", " ").replace("<br />", " ")
    value = re.sub(r"\*\*(.*?)\*\*", r"\1", value)
    value = re.sub(r"`([^`]*)`", r"\1", value)
    return re.sub(r"\s+", " ", value).strip()


def split_markdown_row(line: str) -> list[str] | None:
    stripped = line.strip()
    if not (stripped.startswith("|") and stripped.endswith("|")):
        return None

    body = stripped[1:-1]
    cells: list[str] = []
    current: list[str] = []
    escaped = False

    for char in body:
        if char == "|" and not escaped:
            cells.append(clean_cell("".join(current)))
            current = []
        else:
            current.append(char)

        if char == "\\" and not escaped:
            escaped = True
        else:
            escaped = False

    cells.append(clean_cell("".join(current)))
    return cells


def is_separator_row(cells: list[str]) -> bool:
    return bool(cells) and all(
        not cell or bool(re.fullmatch(r":?-{3,}:?", cell.replace(" ", "")))
        for cell in cells
    )


def slugify(value: str) -> str:
    value = value.lower()
    value = re.sub(r"[^a-z0-9]+", "-", value)
    return value.strip("-") or "item"


def stable_id(prefix: str, value: str) -> str:
    digest = hashlib.sha1(value.encode("utf-8")).hexdigest()[:10]
    return f"{prefix}-{slugify(value)[:72]}-{digest}"


def normalize_scheme_heading(raw_heading: str) -> tuple[str, str]:
    heading = clean_cell(raw_heading)
    heading = re.sub(r"^\s*(?:[A-Z]\.\s*|\d+\.\s*)", "", heading)
    lowered = heading.casefold()

    for alias, display_name in SCHEME_ALIASES.items():
        if alias in lowered:
            return display_name, alias

    return heading.strip(" :."), ""


def identify_scheme_heading(text: str) -> tuple[str, str] | None:
    display, alias = normalize_scheme_heading(text)
    return (display, alias) if alias else None


def split_officers(raw_value: str) -> list[str]:
    if not raw_value:
        return []

    pieces = OFFICER_SPLIT_PATTERN.split(raw_value)
    cleaned: list[str] = []

    for piece in pieces:
        item = clean_cell(piece).strip(" .;")
        if not item:
            continue
        if not re.search(
            r"\b(officer|director|engineer|agricultural|seed|assistant|joint|"
            r"deputy|executive|superintending|chief)\b",
            item,
            flags=re.IGNORECASE,
        ):
            continue
        if item not in cleaned:
            cleaned.append(item)

    return cleaned


def make_entity(
    entity_type: str,
    name: str,
    description: str,
    source_line: int,
    evidence: str,
    scheme_id: str | None = None,
) -> dict[str, Any]:
    entity = {
        "entity_id": stable_id(entity_type.lower(), name.casefold()),
        "entity_type": entity_type,
        "name": name,
        "description": description,
        "properties": {},
        "source": "data/farmerdata.md",
        "evidence_list": [evidence] if evidence else [],
        "source_lines": [source_line],
    }
    if scheme_id:
        entity["scheme_ids"] = [scheme_id]
    return entity


def add_entity(
    entity_index: dict[tuple[str, str], dict[str, Any]],
    entity_type: str,
    name: str,
    description: str,
    source_line: int,
    evidence: str,
    scheme_id: str | None = None,
) -> str:
    key = (entity_type, name.casefold())
    if key not in entity_index:
        entity_index[key] = make_entity(
            entity_type, name, description, source_line, evidence, scheme_id
        )
    else:
        entity = entity_index[key]
        if evidence and evidence not in entity["evidence_list"]:
            entity["evidence_list"].append(evidence)
        if source_line not in entity["source_lines"]:
            entity["source_lines"].append(source_line)
        if scheme_id:
            scheme_ids = entity.setdefault("scheme_ids", [])
            if scheme_id not in scheme_ids:
                scheme_ids.append(scheme_id)

    return entity_index[key]["entity_id"]


def is_expected_header(cells: list[str] | None) -> bool:
    return bool(
        cells
        and len(cells) >= 3
        and tuple(cell.casefold() for cell in cells[:3]) == EXPECTED_HEADERS
    )


def extract() -> dict[str, Any]:
    if not SOURCE_FILE.is_file():
        raise FileNotFoundError(f"Source Markdown file not found: {SOURCE_FILE}")

    lines = SOURCE_FILE.read_text(encoding="utf-8-sig").splitlines()

    # Validate the source structure before creating or replacing any output.
    header_line_numbers = [
        index + 1
        for index, line in enumerate(lines)
        if is_expected_header(split_markdown_row(line))
    ]
    if not header_line_numbers:
        raise ValueError(
            "No expected scheme-table header was found in data/farmerdata.md. "
            "The existing entities.json, if any, has not been changed."
        )

    scheme_records: list[dict[str, Any]] = []
    facts: list[dict[str, Any]] = []
    entity_index: dict[tuple[str, str], dict[str, Any]] = {}

    current_scheme: dict[str, Any] | None = None
    active_table_scheme_id: str | None = None
    table_count_detected = 0
    unmatched_rows = 0

    for line_index, line in enumerate(lines):
        stripped = line.strip()

        # Scheme headings in this source are Markdown headings, not table rows.
        heading_match = re.match(r"^#{1,6}\s+(.+?)\s*#*\s*$", stripped)
        if heading_match:
            heading_text = clean_cell(heading_match.group(1))
            identified = identify_scheme_heading(heading_text)

            # A new non-target heading ends the previous target scheme context.
            current_scheme = None
            active_table_scheme_id = None

            if identified:
                display_name, alias = identified
                scheme_id = stable_id("scheme", f"Tamil Nadu|{alias}")
                current_scheme = {
                    "scheme_id": scheme_id,
                    "name": display_name,
                    "source_heading": heading_text,
                    "region": "Tamil Nadu",
                    "source_line": line_index + 1,
                    "fact_ids": [],
                    "source_table_count": 0,
                }

                existing = next(
                    (item for item in scheme_records if item["scheme_id"] == scheme_id),
                    None,
                )
                if existing is None:
                    scheme_records.append(current_scheme)
                else:
                    current_scheme = existing

                add_entity(
                    entity_index,
                    "Scheme",
                    display_name,
                    f"Tamil Nadu agricultural scheme. Source heading: {heading_text}",
                    line_index + 1,
                    heading_text,
                    scheme_id,
                )
            continue

        cells = split_markdown_row(line)

        if is_expected_header(cells):
            if current_scheme is None:
                active_table_scheme_id = None
                continue

            table_count_detected += 1
            current_scheme["source_table_count"] += 1
            active_table_scheme_id = current_scheme["scheme_id"]
            continue

        if cells is None:
            # A blank line or non-table content ends the current table, but
            # retains the scheme context until the next Markdown heading.
            active_table_scheme_id = None
            continue

        if active_table_scheme_id is None or current_scheme is None:
            continue

        if is_separator_row(cells):
            continue

        # The source has a fourth empty column; only the first three columns
        # carry the semantic data used in this extraction phase.
        padded = list(cells) + [""] * max(0, 3 - len(cells))
        benefit_raw, eligibility_raw, officer_raw = padded[:3]

        if not any((benefit_raw, eligibility_raw, officer_raw)):
            continue

        raw_evidence = " | ".join((benefit_raw, eligibility_raw, officer_raw))
        fact_id = stable_id(
            "fact",
            f"{current_scheme['scheme_id']}|{line_index + 1}|{raw_evidence}",
        )

        officer_names = split_officers(officer_raw)
        fact = {
            "fact_id": fact_id,
            "scheme_id": current_scheme["scheme_id"],
            "scheme_name": current_scheme["name"],
            "benefit": benefit_raw,
            "eligibility": eligibility_raw,
            "officer": officer_raw,
            "officer_names": officer_names,
            "source": "data/farmerdata.md",
            "source_line": line_index + 1,
            "source_evidence": raw_evidence,
            "field_status": {
                "benefit_present": bool(benefit_raw),
                "eligibility_present": bool(eligibility_raw),
                "officer_present": bool(officer_raw),
            },
        }
        facts.append(fact)
        current_scheme["fact_ids"].append(fact_id)

        if benefit_raw:
            add_entity(
                entity_index,
                "Benefit",
                benefit_raw,
                "Benefit or scheme component as written in the source table.",
                line_index + 1,
                benefit_raw,
                current_scheme["scheme_id"],
            )

        for officer_name in officer_names:
            add_entity(
                entity_index,
                "Officer",
                officer_name,
                "Officer designation as written in the source table.",
                line_index + 1,
                officer_raw,
                current_scheme["scheme_id"],
            )

    required_names = [
        "Seed Multiplication Scheme of Paddy",
        "Cereals Development Programme - Paddy",
        "Tamil Nadu Agricultural Modernization and Water Bodies Restoration Management (IAMWARM)",
        "Seed Village Scheme",
        "National Food Security Mission Rice",
    ]
    extracted_names = {item["name"].casefold() for item in scheme_records}
    required_checks = {
        name: name.casefold() in extracted_names for name in required_names
    }

    # Fail safely: do not overwrite a previous output if extraction is empty,
    # incomplete, or the expected five schemes were not found.
    if table_count_detected == 0 or not facts:
        raise RuntimeError(
            "No scheme-table facts were extracted. Existing entities.json was not changed."
        )
    if not all(required_checks.values()):
        missing = [name for name, passed in required_checks.items() if not passed]
        raise RuntimeError(
            "Extraction did not find all five expected schemes: "
            + "; ".join(missing)
            + ". Existing entities.json was not changed."
        )

    entities = sorted(
        entity_index.values(),
        key=lambda item: (item["entity_type"], item["name"].casefold()),
    )
    type_counts = Counter(item["entity_type"] for item in entities)

    result = {
        "metadata": {
            "source_file": "data/farmerdata.md",
            "extraction_method": (
                "deterministic Markdown-heading-aware and table-aware parsing; "
                "row-preserving facts; no LLM inference"
            ),
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "table_count_detected": table_count_detected,
            "accepted_scheme_table_count": len(scheme_records),
            "rejected_or_unmatched_row_count": unmatched_rows,
            "scheme_count": len(scheme_records),
            "fact_count": len(facts),
            "entity_count": len(entities),
            "entity_type_counts": dict(type_counts),
            "required_scheme_checks": required_checks,
            "source_format_assessment": (
                "Markdown headings followed by semantic scheme tables; "
                "five expected Tamil Nadu scheme tables detected"
            ),
            "review_status": "pending",
            "neo4j_imported": False,
            "important_note": (
                "The National Food Security Mission Rice table is represented "
                "as one concatenated source row in farmerdata.md. Its combined "
                "benefit, eligibility, and officer cells are preserved as one "
                "fact and are not split into unsupported row-level associations."
            ),
        },
        "scheme_records": scheme_records,
        "facts": facts,
        "entities": entities,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("=" * 72)
    print("HYBRID-RAG KNOWLEDGE GRAPH ENTITY EXTRACTION")
    print("=" * 72)
    print(f"Script            : {Path(__file__).resolve()}")
    print(f"Project root      : {PROJECT_ROOT}")
    print(f"Source file       : {SOURCE_FILE}")
    print(f"Source size       : {SOURCE_FILE.stat().st_size:,} bytes")
    print(f"Detected headers  : {len(header_line_numbers)} at lines {header_line_numbers}")
    print(f"Output file       : {OUTPUT_FILE}")
    print(f"Scheme records    : {len(scheme_records)}")
    print(f"Tables detected   : {table_count_detected}")
    print(f"Facts             : {len(facts)}")
    print(f"Entities          : {len(entities)}")
    print(f"Entity types      : {dict(type_counts)}")
    print("-" * 72)
    print("Required scheme checks:")
    for name, passed in required_checks.items():
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}")
    print("-" * 72)
    print("Review status     : pending")
    print("Neo4j imported    : NO")
    print("=" * 72)
    print("Extraction completed. No Neo4j data was changed.")

    return result


if __name__ == "__main__":
    extract()
