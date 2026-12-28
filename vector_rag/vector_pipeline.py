from __future__ import annotations

import hashlib
import json
import pickle
import re
import time
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from openai import OpenAI
from rank_bm25 import BM25Okapi

from vector_rag.document_loader import load_markdown
from vector_rag.text_splitter import split_markdown


DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
INDEX_FORMAT_VERSION = 2


def _tokenize(text: str) -> list[str]:
    """Tokenize English/numeric and Tamil text for BM25 retrieval."""
    return re.findall(r"[A-Za-z0-9_]+|[\u0B80-\u0BFF]+", text.lower())


def _remove_scraper_metadata(markdown_text: str) -> str:
    """
    Remove scraper-generated source metadata from searchable document text.

    The original Markdown file is not modified. The source URL and scrape
    timestamp are retained separately in index metadata.
    """
    kept_lines = []
    for line in markdown_text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        if re.match(
            r"^\s*(?:[-*]\s*)?(?:\*\*)?(?:Source URL|Scraped at)(?:\*\*)?\s*:",
            line,
            flags=re.IGNORECASE,
        ):
            continue
        kept_lines.append(line)
    return "\n".join(kept_lines)


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _embed_texts(
    client: OpenAI,
    texts: list[str],
    model: str,
    batch_size: int = 100,
) -> np.ndarray:
    if not texts:
        raise ValueError("No text was supplied for embedding.")

    vectors: list[list[float]] = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        response = client.embeddings.create(model=model, input=batch)
        ordered = sorted(response.data, key=lambda item: item.index)
        vectors.extend(item.embedding for item in ordered)

    matrix = np.asarray(vectors, dtype="float32")

    if matrix.ndim != 2 or matrix.shape[0] != len(texts):
        raise ValueError("The embedding service returned an unexpected result.")

    faiss.normalize_L2(matrix)
    return matrix


def build_vector_index(
    markdown_path: str | Path,
    storage_dir: str | Path,
    api_key: str,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> dict[str, Any]:
    """Build and persist FAISS, BM25, chunk records and build metadata."""
    if not api_key:
        raise ValueError("OpenAI API key is required.")

    started = time.perf_counter()
    markdown_path = Path(markdown_path)
    storage_dir = Path(storage_dir)
    storage_dir.mkdir(parents=True, exist_ok=True)

    if not markdown_path.exists():
        raise FileNotFoundError(f"Markdown source not found: {markdown_path}")

    original_markdown = load_markdown(markdown_path)
    source_sha256 = _sha256_text(original_markdown)

    searchable_markdown = _remove_scraper_metadata(original_markdown)

    chunks = split_markdown(
        searchable_markdown,
        source_name=markdown_path.name,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    if not chunks:
        raise ValueError("No text chunks were created from the Markdown source.")

    # Ensure stable, contiguous IDs. FAISS result positions and BM25 positions
    # both refer to this exact ordering.
    for expected_id, chunk in enumerate(chunks):
        if chunk.chunk_id != expected_id:
            raise ValueError(
                "Chunk IDs must be contiguous and match their list positions."
            )

    client = OpenAI(api_key=api_key)
    embeddings = _embed_texts(
        client,
        [chunk.text for chunk in chunks],
        model=embedding_model,
    )

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    chunk_records = [
        {
            "chunk_id": chunk.chunk_id,
            "text": chunk.text,
            "source": chunk.source,
            "section": chunk.section,
            "chunk_type": chunk.chunk_type,
        }
        for chunk in chunks
    ]

    # Build both retrieval indexes from the exact same ordered chunk records.
    tokenized_corpus = [_tokenize(record["text"]) for record in chunk_records]
    bm25 = BM25Okapi(tokenized_corpus)

    if index.ntotal != len(chunk_records):
        raise RuntimeError("FAISS index count does not match chunk record count.")

    if getattr(bm25, "corpus_size", len(chunk_records)) != len(chunk_records):
        raise RuntimeError("BM25 corpus count does not match chunk record count.")

    # Write index artifacts only after all in-memory components are built.
    faiss.write_index(index, str(storage_dir / "faiss.index"))

    (storage_dir / "chunks.json").write_text(
        json.dumps(chunk_records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    with (storage_dir / "bm25.pkl").open("wb") as handle:
        pickle.dump(bm25, handle)

    chunk_manifest = json.dumps(
        chunk_records, ensure_ascii=False, sort_keys=True
    )
    metadata = {
        "index_format_version": INDEX_FORMAT_VERSION,
        "source_file": markdown_path.name,
        "source_sha256": source_sha256,
        "chunk_manifest_sha256": _sha256_text(chunk_manifest),
        "embedding_model": embedding_model,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "chunk_count": len(chunks),
        "embedding_dimension": int(embeddings.shape[1]),
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    (storage_dir / "index_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    return {
        **metadata,
        "build_seconds": round(time.perf_counter() - started, 2),
        "storage_dir": str(storage_dir),
    }


def load_vector_index(storage_dir: str | Path):
    """Load persisted indexes and validate their chunk alignment."""
    storage_dir = Path(storage_dir)
    required = [
        storage_dir / "faiss.index",
        storage_dir / "chunks.json",
        storage_dir / "bm25.pkl",
    ]

    missing = [path.name for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Vector index is incomplete. Missing: " + ", ".join(missing)
        )

    index = faiss.read_index(str(storage_dir / "faiss.index"))
    chunks = json.loads(
        (storage_dir / "chunks.json").read_text(encoding="utf-8")
    )

    with (storage_dir / "bm25.pkl").open("rb") as handle:
        bm25 = pickle.load(handle)

    metadata_path = storage_dir / "index_metadata.json"
    metadata = (
        json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata_path.exists()
        else {}
    )

    if index.ntotal != len(chunks):
        raise ValueError(
            "Saved FAISS index and chunks.json are out of sync. "
            "Please rebuild the VectorRAG index."
        )

    bm25_count = getattr(bm25, "corpus_size", len(chunks))
    if bm25_count != len(chunks):
        raise ValueError(
            "Saved BM25 index and chunks.json are out of sync. "
            "Please rebuild the VectorRAG index."
        )

    for position, chunk in enumerate(chunks):
        if chunk.get("chunk_id") != position:
            raise ValueError(
                "Saved chunk IDs do not match index positions. "
                "Please rebuild the VectorRAG index."
            )

    return index, chunks, bm25, metadata


def retrieve_vector_context(
    query: str,
    storage_dir: str | Path,
    api_key: str,
    top_k: int = 5,
    candidate_k: int = 12,
    embedding_model: str | None = None,
    use_reranker: bool = True,
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    rrf_k: int = 60,
) -> dict[str, Any]:
    """
    Retrieve using dense FAISS + lexical BM25, fuse rankings with RRF,
    and optionally rerank fused candidates with a cross-encoder.
    """
    if not query.strip():
        raise ValueError("Please enter a question.")
    if not api_key:
        raise ValueError("OpenAI API key is required.")
    if top_k < 1 or candidate_k < 1:
        raise ValueError("top_k and candidate_k must both be at least 1.")
    if rrf_k < 1:
        raise ValueError("rrf_k must be at least 1.")

    started = time.perf_counter()
    index, chunks, bm25, metadata = load_vector_index(storage_dir)

    if not chunks:
        raise ValueError("The saved index contains no chunks.")

    model = embedding_model or metadata.get(
        "embedding_model", DEFAULT_EMBEDDING_MODEL
    )

    client = OpenAI(api_key=api_key)
    query_vector = _embed_texts(client, [query], model=model)

    search_count = min(candidate_k, len(chunks))
    dense_scores, dense_ids = index.search(query_vector, search_count)

    dense_rank: dict[int, int] = {}
    dense_similarity: dict[int, float] = {}

    for rank, (chunk_id, score) in enumerate(
        zip(dense_ids[0].tolist(), dense_scores[0].tolist()),
        start=1,
    ):
        if chunk_id >= 0:
            dense_rank[int(chunk_id)] = rank
            dense_similarity[int(chunk_id)] = float(score)

    bm25_scores = bm25.get_scores(_tokenize(query))
    bm25_order = np.argsort(bm25_scores)[::-1][:search_count]
    bm25_rank = {
        int(chunk_id): rank
        for rank, chunk_id in enumerate(bm25_order.tolist(), start=1)
    }

    candidate_ids = set(dense_rank) | set(bm25_rank)
    fused: list[dict[str, Any]] = []

    for chunk_id in candidate_ids:
        rrf_score = 0.0

        if chunk_id in dense_rank:
            rrf_score += 1.0 / (rrf_k + dense_rank[chunk_id])
        if chunk_id in bm25_rank:
            rrf_score += 1.0 / (rrf_k + bm25_rank[chunk_id])

        record = dict(chunks[chunk_id])
        record.update(
            {
                "faiss_similarity": dense_similarity.get(chunk_id),
                "bm25_score": float(bm25_scores[chunk_id]),
                "rrf_score": rrf_score,
                "reranker_score": None,
                "retrieval_methods": [
                    method
                    for method, ranks in (
                        ("FAISS", dense_rank),
                        ("BM25", bm25_rank),
                    )
                    if chunk_id in ranks
                ],
            }
        )
        fused.append(record)

    fused.sort(key=lambda item: item["rrf_score"], reverse=True)
    candidate_limit = min(candidate_k, len(fused))
    candidates = fused[:candidate_limit]

    reranker_used = False
    reranker_error = None

    if use_reranker and candidates:
        try:
            from sentence_transformers import CrossEncoder

            cross_encoder = CrossEncoder(reranker_model)
            pairs = [(query, item["text"]) for item in candidates]
            scores = cross_encoder.predict(pairs)

            for item, score in zip(candidates, scores):
                item["reranker_score"] = float(score)

            candidates.sort(
                key=lambda item: item["reranker_score"],
                reverse=True,
            )
            reranker_used = True

        except Exception as exc:
            reranker_error = (
                "Cross-encoder reranking unavailable; using RRF order. "
                f"Details: {exc}"
            )

    results = candidates[:top_k]

    return {
        "results": results,
        "metadata": metadata,
        "reranker_used": reranker_used,
        "reranker_error": reranker_error,
        "retrieval_seconds": round(time.perf_counter() - started, 2),
        "candidate_count": len(candidates),
    }
