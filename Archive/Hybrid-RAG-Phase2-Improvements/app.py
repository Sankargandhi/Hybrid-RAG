from pathlib import Path
import os

import streamlit as st
from dotenv import load_dotenv

from scraper.playwright_scraper import scrape_to_markdown
from vector_rag.vector_pipeline import build_vector_index, retrieve_vector_context

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "data"
OUTPUT_FILE = OUTPUT_DIR / "farmerdata.md"
VECTOR_DIR = BASE_DIR / "storage" / "vector_index"
DEFAULT_URL = "https://agritech.tnau.ac.in/expert_system/paddy/Schemes.html"

load_dotenv(BASE_DIR / ".env")

st.set_page_config(page_title="Hybrid RAG", page_icon="🌾", layout="wide")
st.title("🌾 Hybrid RAG")
st.caption("Phase 1: Playwright scraping | Phase 2: VectorRAG with FAISS + BM25 + reranking")

scrape_tab, vector_tab = st.tabs(["🌐 Web Scraping", "🔎 VectorRAG"])

with scrape_tab:
    st.subheader("TNAU website scraping")
    with st.sidebar:
        st.header("Scraping configuration")
        source_url = st.text_input("Website URL", value=DEFAULT_URL)
        timeout_seconds = st.slider(
            "Navigation timeout (seconds)", 15, 120, 45, 5
        )
        headless = st.checkbox("Run browser in headless mode", value=True)
        st.info(
            "Playwright uses Chromium to extract webpage content. "
            "The output is saved as data/farmerdata.md."
        )

    left, right = st.columns(2)
    with left:
        st.write("Run Playwright and generate the Markdown source.")
        run_scrape = st.button(
            "▶ Scrape website and generate farmerdata.md",
            type="primary",
            use_container_width=True,
        )
    with right:
        st.write("Output location")
        st.code(str(OUTPUT_FILE), language="text")

    if run_scrape:
        try:
            with st.spinner("Launching Playwright and extracting webpage content..."):
                result = scrape_to_markdown(
                    url=source_url.strip(),
                    output_path=OUTPUT_FILE,
                    timeout_ms=timeout_seconds * 1000,
                    headless=headless,
                )
            st.session_state["scraped_markdown"] = result["markdown"]
            st.session_state["scrape_metadata"] = result
            st.success("Scraping completed. farmerdata.md has been generated.")
        except Exception as exc:
            st.error(f"Scraping failed: {exc}")
            st.exception(exc)

    markdown_text = st.session_state.get("scraped_markdown")
    metadata = st.session_state.get("scrape_metadata", {})

    if markdown_text:
        st.divider()
        st.subheader("Scraping results")
        m1, m2, m3 = st.columns(3)
        m1.metric(
            "Characters extracted",
            f"{metadata.get('character_count', len(markdown_text)):,}",
        )
        m2.metric(
            "Words extracted",
            f"{metadata.get('word_count', len(markdown_text.split())):,}",
        )
        m3.metric("Output size", f"{metadata.get('file_size_kb', 0):.1f} KB")
        st.caption(
            f"Page title: {metadata.get('title', 'Not available')} · "
            f"Scraped at: {metadata.get('scraped_at', 'Not available')}"
        )
        preview_tab, raw_tab = st.tabs(["Rendered preview", "Markdown source"])
        with preview_tab:
            st.markdown(markdown_text)
        with raw_tab:
            st.code(markdown_text, language="markdown")
        st.download_button(
            "⬇ Download farmerdata.md",
            data=markdown_text.encode("utf-8"),
            file_name="farmerdata.md",
            mime="text/markdown",
            use_container_width=True,
        )
    elif OUTPUT_FILE.exists():
        st.info(f"Existing Markdown file found: {OUTPUT_FILE}")
        if st.button("Load existing farmerdata.md"):
            st.session_state["scraped_markdown"] = OUTPUT_FILE.read_text(
                encoding="utf-8"
            )
            st.rerun()

with vector_tab:
    st.subheader("Build and query VectorRAG")
    st.write(
        "The VectorRAG pipeline uses OpenAI embeddings, FAISS cosine-similarity "
        "search, BM25 keyword search, Reciprocal Rank Fusion, and an optional "
        "cross-encoder reranker."
    )

    env_api_key = os.getenv("OPENAI_API_KEY", "")
    with st.expander("VectorRAG configuration", expanded=True):
        api_key = st.text_input(
            "OpenAI API key",
            value=env_api_key,
            type="password",
            help="You can also store OPENAI_API_KEY in the project .env file.",
        )
        embedding_model = st.text_input(
            "Embedding model", value="text-embedding-3-small"
        )
        chunk_size = st.number_input(
            "Chunk size (characters)", min_value=200, max_value=5000,
            value=1200, step=100
        )
        chunk_overlap = st.number_input(
            "Chunk overlap (characters)", min_value=0, max_value=1000,
            value=150, step=25
        )
        top_k = st.slider("Final chunks to retrieve", 1, 15, 5)
        candidate_k = st.slider("Candidates per retriever", 5, 40, 12)
        use_reranker = st.checkbox("Enable cross-encoder reranking", value=True)
        reranker_model = st.text_input(
            "Cross-encoder model",
            value="cross-encoder/ms-marco-MiniLM-L-6-v2",
            disabled=not use_reranker,
        )

    source_exists = OUTPUT_FILE.exists()
    source_col, index_col = st.columns(2)
    source_col.metric("Markdown source", "Available" if source_exists else "Missing")
    index_col.metric(
        "FAISS index",
        "Available" if (VECTOR_DIR / "faiss.index").exists() else "Not built",
    )
    st.caption(f"Source: {OUTPUT_FILE}")
    st.caption(f"Index storage: {VECTOR_DIR}")

    build_clicked = st.button(
        "🧱 Build / Rebuild VectorRAG index",
        type="primary",
        use_container_width=True,
        disabled=not source_exists or not api_key,
    )
    if not source_exists:
        st.warning(
            "First run the Web Scraping tab or place farmerdata.md in the data folder."
        )
    if not api_key:
        st.warning("Provide an OpenAI API key to build embeddings.")

    if build_clicked:
        try:
            with st.spinner(
                "Loading Markdown, splitting chunks, creating OpenAI embeddings, "
                "and saving FAISS + BM25 indexes..."
            ):
                build_info = build_vector_index(
                    markdown_path=OUTPUT_FILE,
                    storage_dir=VECTOR_DIR,
                    api_key=api_key,
                    embedding_model=embedding_model.strip(),
                    chunk_size=int(chunk_size),
                    chunk_overlap=int(chunk_overlap),
                )
            st.session_state["vector_build_info"] = build_info
            st.success("VectorRAG index built successfully.")
        except Exception as exc:
            st.error(f"VectorRAG build failed: {exc}")
            st.exception(exc)

    build_info = st.session_state.get("vector_build_info")
    metadata_file = VECTOR_DIR / "index_metadata.json"
    if build_info or metadata_file.exists():
        if not build_info:
            import json
            build_info = json.loads(metadata_file.read_text(encoding="utf-8"))
        st.subheader("Index information")
        c1, c2, c3 = st.columns(3)
        c1.metric("Chunks", build_info.get("chunk_count", "—"))
        c2.metric("Embedding dimensions", build_info.get("embedding_dimension", "—"))
        c3.metric("Build time (seconds)", build_info.get("build_seconds", "Saved index"))
        st.json(build_info)

    st.divider()
    st.subheader("Ask a question")
    question = st.text_area(
        "Question",
        placeholder="Example: What paddy schemes and subsidies are available to farmers?",
        height=90,
    )
    query_clicked = st.button(
        "🔍 Retrieve relevant chunks",
        use_container_width=True,
        disabled=not api_key or not question.strip() or not (VECTOR_DIR / "faiss.index").exists(),
    )

    if query_clicked:
        try:
            with st.spinner("Running FAISS + BM25 retrieval and reranking..."):
                retrieval = retrieve_vector_context(
                    query=question,
                    storage_dir=VECTOR_DIR,
                    api_key=api_key,
                    top_k=int(top_k),
                    candidate_k=int(candidate_k),
                    embedding_model=embedding_model.strip() or None,
                    use_reranker=use_reranker,
                    reranker_model=reranker_model.strip(),
                )
            st.session_state["last_vector_retrieval"] = retrieval
            st.success("Retrieval completed.")
        except Exception as exc:
            st.error(f"Retrieval failed: {exc}")
            st.exception(exc)

    retrieval = st.session_state.get("last_vector_retrieval")
    if retrieval:
        st.subheader("Retrieval results")
        r1, r2, r3 = st.columns(3)
        r1.metric("Retrieved chunks", len(retrieval["results"]))
        r2.metric("Retrieval time", f'{retrieval["retrieval_seconds"]:.2f}s')
        r3.metric(
            "Reranking",
            "Applied" if retrieval["reranker_used"] else "Not applied",
        )
        if retrieval.get("reranker_error"):
            st.warning(retrieval["reranker_error"])

        for rank, item in enumerate(retrieval["results"], start=1):
            with st.expander(
                f'Chunk {rank} | {item.get("section", "General")} | '
                f'RRF: {item.get("rrf_score", 0):.5f}'
            ):
                st.caption(
                    f'Chunk ID: {item["chunk_id"]} · Type: {item.get("chunk_type", "text")} · Source: {item["source"]} · '
                    f'Retrieved by: {", ".join(item.get("retrieval_methods", []))}'
                )
                st.write(item["text"])
                score_col1, score_col2, score_col3 = st.columns(3)
                score_col1.metric(
                    "FAISS cosine similarity",
                    f'{item["faiss_similarity"]:.4f}'
                    if item.get("faiss_similarity") is not None else "—",
                )
                score_col2.metric("BM25 score", f'{item["bm25_score"]:.4f}')
                score_col3.metric(
                    "Cross-encoder score",
                    f'{item["reranker_score"]:.4f}'
                    if item.get("reranker_score") is not None else "—",
                )

st.divider()
st.caption(
    "Hybrid-RAG development: Web scraping and VectorRAG are available. "
    "KnowledgeGraphRAG and hybrid answer generation will be added in subsequent phases."
)
