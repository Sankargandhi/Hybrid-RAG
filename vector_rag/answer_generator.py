from __future__ import annotations

from typing import Any

from openai import OpenAI


DEFAULT_CHAT_MODEL = "gpt-4o-mini"

SYSTEM_PROMPT = """You are a careful question-answering assistant for a farmer schemes
knowledge base.

Answer the user's question using ONLY the retrieved context supplied in this request.

Rules:
1. Do not use outside knowledge or invent facts.
2. Preserve scheme names, subsidy amounts, percentages, eligibility conditions,
   dates, locations, and officer designations exactly as supported by the context.
3. Do not combine details from different schemes. Keep each scheme clearly separated.
4. If a requested detail is not present in the context, explicitly say that the
   retrieved documents do not provide that detail.
5. If the context is insufficient to answer, say so instead of guessing.
6. Add source citations such as [S1] immediately after the statements they support.
   Cite only source IDs actually supplied in the context.
7. Use clear headings and concise bullet points when they improve readability.
8. Do not mention similarity scores, BM25, FAISS, reranking, or internal retrieval
   mechanics in the answer.
"""


def _build_context(
    retrieved_chunks: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]]]:
    context_parts: list[str] = []
    sources: list[dict[str, Any]] = []

    for index, chunk in enumerate(retrieved_chunks, start=1):
        citation = f"S{index}"
        section = str(chunk.get("section") or "General")
        source_name = str(chunk.get("source") or "Unknown source")
        chunk_id = chunk.get("chunk_id", "Unknown")

        sources.append({
            "citation": citation,
            "section": section,
            "source": source_name,
            "chunk_id": chunk_id,
        })
        context_parts.append(
            f"[{citation}]\nSection: {section}\nSource: {source_name}\n"
            f"Chunk ID: {chunk_id}\nContent:\n{chunk.get('text', '')}"
        )

    return "\n\n---\n\n".join(context_parts), sources


def generate_rag_answer(
    query: str,
    retrieved_chunks: list[dict[str, Any]],
    api_key: str,
    model: str = DEFAULT_CHAT_MODEL,
    temperature: float = 0.2,
) -> dict[str, Any]:
    """Generate a grounded answer from retrieved VectorRAG chunks."""
    if not query or not query.strip():
        raise ValueError("Please enter a question.")
    if not api_key:
        raise ValueError("OpenAI API key is required.")
    if not retrieved_chunks:
        raise ValueError("No retrieved context is available for answer generation.")

    context, sources = _build_context(retrieved_chunks)
    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model=model,
        temperature=temperature,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"USER QUESTION:\n{query.strip()}\n\n"
                    f"RETRIEVED CONTEXT:\n{context}\n\n"
                    "Write the answer using only this retrieved context. "
                    "Include inline citations in the form [S1], [S2], etc."
                ),
            },
        ],
    )

    answer = response.choices[0].message.content
    if not answer:
        raise RuntimeError("The chat model returned an empty answer.")

    return {
        "answer": answer.strip(),
        "model": model,
        "sources": sources,
        "usage": response.usage.model_dump() if response.usage else None,
    }
