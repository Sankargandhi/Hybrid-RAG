"""Read-only, scheme-aware retrieval utilities for Hybrid-RAG Neo4j."""

from __future__ import annotations

import re
from typing import Any

from .neo4j_connection import (
    NEO4J_DATABASE,
    close_connection,
    create_connection,
    verify_connection,
)

STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "how", "i", "in", "is", "it", "me", "of", "on", "or", "the",
    "to", "under", "what", "which", "who", "with", "you",
}

FIND_SCHEME_QUERY = """
MATCH (scheme:HybridRAGNode {
    hybrid_rag_project: 'Hybrid-RAG',
    hybrid_rag_node_type: 'Scheme'
})
WITH scheme,
     reduce(score = 0, term IN $terms |
         score + CASE
             WHEN size(term) >= 3
              AND toLower(coalesce(scheme.hybrid_rag_name, '')) CONTAINS term
             THEN 1 ELSE 0
         END
     ) AS score
WHERE score > 0
RETURN properties(scheme) AS scheme, score
ORDER BY score DESC, scheme.hybrid_rag_name
LIMIT 1
"""

SCHEME_CONTEXT_QUERY = """
MATCH (scheme:HybridRAGNode {hybrid_rag_id: $scheme_id})
      -[:HAS_FACT]->(fact:HybridRAGNode)
OPTIONAL MATCH (fact)-[:HAS_BENEFIT]->(benefit:HybridRAGNode)
OPTIONAL MATCH (fact)-[:HAS_ELIGIBILITY]->(eligibility:HybridRAGNode)
OPTIONAL MATCH (fact)-[:CONTACTS_OFFICER]->(officer:HybridRAGNode)
RETURN
    properties(scheme) AS scheme,
    properties(fact) AS fact,
    collect(DISTINCT properties(benefit)) AS benefits,
    collect(DISTINCT properties(eligibility)) AS eligibilities,
    collect(DISTINCT properties(officer)) AS officers
ORDER BY fact.source_line
"""

FACT_SEARCH_QUERY = """
MATCH (scheme:HybridRAGNode {hybrid_rag_project: 'Hybrid-RAG'})
      -[:HAS_FACT]->(fact:HybridRAGNode {
          hybrid_rag_project: 'Hybrid-RAG',
          hybrid_rag_node_type: 'Fact'
      })
WHERE any(term IN $terms WHERE
      toLower(coalesce(fact.hybrid_rag_name, '')) CONTAINS term
      OR toLower(coalesce(fact.benefit_text, '')) CONTAINS term
      OR toLower(coalesce(fact.eligibility_text, '')) CONTAINS term
      OR toLower(coalesce(fact.officer_text, '')) CONTAINS term
      OR toLower(coalesce(fact.source_evidence, '')) CONTAINS term
)
OPTIONAL MATCH (fact)-[:HAS_BENEFIT]->(benefit:HybridRAGNode)
OPTIONAL MATCH (fact)-[:HAS_ELIGIBILITY]->(eligibility:HybridRAGNode)
OPTIONAL MATCH (fact)-[:CONTACTS_OFFICER]->(officer:HybridRAGNode)
RETURN
    properties(scheme) AS scheme,
    properties(fact) AS fact,
    collect(DISTINCT properties(benefit)) AS benefits,
    collect(DISTINCT properties(eligibility)) AS eligibilities,
    collect(DISTINCT properties(officer)) AS officers
ORDER BY fact.source_line
LIMIT $limit
"""


def build_search_terms(question: str) -> list[str]:
    """Build unique lowercase search terms from a user's question."""
    words = re.findall(r"[a-zA-Z0-9]+", question.lower())
    terms: list[str] = []
    phrase = " ".join(words).strip()
    if phrase:
        terms.append(phrase)
    for word in words:
        if len(word) >= 3 and word not in STOP_WORDS and word not in terms:
            terms.append(word)
    return terms[:15]


def _clean_node(node: dict[str, Any] | None) -> dict[str, Any] | None:
    if not node:
        return None
    return {key: value for key, value in node.items() if value is not None}


def _record_to_result(record: Any) -> dict[str, Any]:
    return {
        "matched": _clean_node(record["fact"]),
        "scheme": _clean_node(record["scheme"]),
        "fact": _clean_node(record["fact"]),
        "benefits": [_clean_node(item) for item in record["benefits"] if item],
        "eligibilities": [
            _clean_node(item) for item in record["eligibilities"] if item
        ],
        "officers": [_clean_node(item) for item in record["officers"] if item],
    }


def retrieve_graph_context(question: str, top_k: int = 10) -> dict[str, Any]:
    """Retrieve scheme-specific graph evidence without cross-scheme leakage.

    If the question names a scheme, only that scheme's facts are retrieved.
    Otherwise, matching facts are searched across schemes. This function is
    read-only and does not create, update, or delete graph data.
    """
    question = (question or "").strip()
    if not question:
        raise ValueError("Please provide a question.")
    if top_k < 1 or top_k > 50:
        raise ValueError("top_k must be between 1 and 50.")

    terms = build_search_terms(question)
    if not terms:
        raise ValueError("The question does not contain searchable terms.")

    driver = create_connection()
    try:
        verify_connection(driver)
        with driver.session(database=NEO4J_DATABASE) as session:
            scheme_record = session.run(FIND_SCHEME_QUERY, terms=terms).single()

            if scheme_record:
                scheme = _clean_node(scheme_record["scheme"])
                records = session.run(
                    SCHEME_CONTEXT_QUERY,
                    scheme_id=scheme["hybrid_rag_id"],
                )
                rows = [_record_to_result(record) for record in records]
                retrieval_mode = "scheme"
                matched_scheme = scheme.get("hybrid_rag_name")
            else:
                records = session.run(
                    FACT_SEARCH_QUERY,
                    terms=terms,
                    limit=top_k,
                )
                rows = [_record_to_result(record) for record in records]
                retrieval_mode = "fact"
                matched_scheme = None
    finally:
        close_connection(driver)

    unique_rows: list[dict[str, Any]] = []
    seen_fact_ids: set[str] = set()
    for row in rows:
        fact_id = (row.get("fact") or {}).get("hybrid_rag_id")
        if fact_id and fact_id not in seen_fact_ids:
            seen_fact_ids.add(fact_id)
            unique_rows.append(row)

    return {
        "question": question,
        "search_terms": terms,
        "results": unique_rows,
        "result_count": len(unique_rows),
        "retrieval_mode": retrieval_mode,
        "matched_scheme": matched_scheme,
        "database": NEO4J_DATABASE,
    }
