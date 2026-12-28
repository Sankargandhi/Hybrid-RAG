"""KnowledgeGraphRAG pipeline: Neo4j retrieval followed by grounded LLM response."""

from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

from .graph_retriever import retrieve_graph_context
from .neo4j_connection import PROJECT_DIR

load_dotenv(PROJECT_DIR / ".env")


def _source_line(node: dict[str, Any] | None) -> str:
    if not node:
        return "line not recorded"
    lines = node.get("source_lines") or node.get("source_line")
    if isinstance(lines, list):
        return ", ".join(str(item) for item in lines)
    if lines is not None:
        return str(lines)
    return "line not recorded"


def format_graph_context(results: list[dict[str, Any]]) -> tuple[str, list[dict[str, str]]]:
    """Convert graph records to compact evidence blocks with stable citations."""
    blocks: list[str] = []
    sources: list[dict[str, str]] = []
    citation_index = 0

    for result in results:
        groups = [
            ("Scheme", result.get("scheme")),
            ("Fact", result.get("fact")),
        ]
        groups.extend(("Benefit", item) for item in result.get("benefits", []))
        groups.extend(("Eligibility", item) for item in result.get("eligibilities", []))
        groups.extend(("Officer", item) for item in result.get("officers", []))

        # If the matched node is not represented in its connected context, retain it.
        matched = result.get("matched")
        matched_id = (matched or {}).get("hybrid_rag_id")
        represented_ids = {
            (node or {}).get("hybrid_rag_id")
            for _, node in groups
            if node
        }
        if matched and matched_id not in represented_ids:
            groups.insert(0, (
                matched.get("hybrid_rag_node_type", "Matched record"),
                matched,
            ))

        for node_type, node in groups:
            if not node:
                continue
            node_id = node.get("hybrid_rag_id", "")
            # Avoid repeating the same node in the prompt.
            if any(source["node_id"] == node_id for source in sources):
                continue

            citation_index += 1
            citation = f"S{citation_index}"
            name = node.get("hybrid_rag_name", "(name not available)")
            source_file = node.get("source_file") or node.get("source") or "data/farmerdata.md"
            line = _source_line(node)

            properties = {
                key: value
                for key, value in node.items()
                if key not in {
                    "hybrid_rag_id", "hybrid_rag_name", "hybrid_rag_project",
                    "hybrid_rag_node_type",
                }
            }
            block = (
                f"[{citation}] Type: {node_type}\n"
                f"Name: {name}\n"
                f"Properties: {properties}\n"
                f"Source: {source_file}, line(s): {line}"
            )
            blocks.append(block)
            sources.append({
                "citation": f"[{citation}]",
                "node_id": node_id,
                "node_type": node_type,
                "name": str(name),
                "source": str(source_file),
                "source_lines": line,
            })

    return "\n\n".join(blocks), sources


def generate_kg_answer(
    question: str,
    graph_results: list[dict[str, Any]],
    api_key: str | None = None,
    model: str = "gpt-4o-mini",
) -> dict[str, Any]:
    """Generate an answer using only the retrieved Neo4j evidence."""
    key = api_key or os.getenv("OPENAI_API_KEY")
    if not key:
        raise ValueError(
            "OPENAI_API_KEY is missing. Add it to the Hybrid-RAG .env file "
            "or pass api_key to generate_kg_answer()."
        )

    context, sources = format_graph_context(graph_results)
    if not context:
        return {
            "answer": (
                "I could not find matching information in the Knowledge Graph. "
                "Try using a scheme name or a specific benefit or eligibility term."
            ),
            "model": model,
            "sources": [],
        }

    client = OpenAI(api_key=key)
    response = client.chat.completions.create(
        model=model,
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a KnowledgeGraphRAG assistant for Tamil Nadu paddy "
                    "schemes. Answer only from the supplied graph evidence. "
                    "Do not use outside knowledge or invent missing details. "
                    "If evidence is incomplete, say what is not available. "
                    "Cite every material factual statement using the exact "
                    "citation labels such as [S1]. Do not create new citations. "
                    "When the question asks for contact officers, officers, "
                    "officials, or responsible authorities, inspect ALL supplied "
                    "Fact and Officer evidence before answering. Include every "
                    "relevant officer designation and its administrative level "
                    "that is supported by the evidence; do not stop after finding "
                    "the first matching officer. Combine multiple designations "
                    "from the same source row into one bullet when appropriate, "
                    "but preserve each designation exactly and do not merge "
                    "different administrative levels. Cite each bullet with the "
                    "citation for its supporting Fact or Officer evidence. "
                    "Do not list officers from unrelated schemes. "
                    "Keep the answer clear and concise."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question:\n{question}\n\n"
                    f"Neo4j graph evidence:\n{context}\n\n"
                    "Answer the question using only this evidence. "
                    "If the question asks who the contact officers are, provide "
                    "a complete list of all relevant officers represented in "
                    "the supplied evidence, including their levels. Check all "
                    "relevant fact records rather than returning only the first "
                    "match. If no evidence answers the question, say so."
                ),
            },
        ],
    )

    answer = response.choices[0].message.content or ""
    return {
        "answer": answer.strip(),
        "model": model,
        "sources": sources,
    }


def ask_knowledge_graph(
    question: str,
    top_k: int = 10,
    api_key: str | None = None,
    model: str = "gpt-4o-mini",
) -> dict[str, Any]:
    """Run graph retrieval and answer generation as one pipeline."""
    retrieval = retrieve_graph_context(question=question, top_k=top_k)
    answer = generate_kg_answer(
        question=question,
        graph_results=retrieval["results"],
        api_key=api_key,
        model=model,
    )
    return {
        "question": question,
        "answer": answer["answer"],
        "model": answer["model"],
        "sources": answer["sources"],
        "retrieval": retrieval,
    }
