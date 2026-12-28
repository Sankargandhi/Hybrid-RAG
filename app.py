from pathlib import Path
import os

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

from scraper.playwright_scraper import scrape_to_markdown
from vector_rag.vector_pipeline import build_vector_index, retrieve_vector_context
from vector_rag.answer_generator import generate_rag_answer
from knowledge_graph.graph_retriever import retrieve_graph_context
from knowledge_graph.kg_pipeline import ask_knowledge_graph, format_graph_context


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "data"
OUTPUT_FILE = OUTPUT_DIR / "farmerdata.md"
VECTOR_DIR = BASE_DIR / "storage" / "vector_index"
DEFAULT_URL = "https://agritech.tnau.ac.in/expert_system/paddy/Schemes.html"

load_dotenv(BASE_DIR / ".env")

st.set_page_config(page_title="Hybrid RAG", page_icon="🌾", layout="wide")
st.title("🌾 Hybrid RAG")
st.caption(
    "TNAU knowledge assistant powered by VectorRAG, KnowledgeGraphRAG, and combined retrieval."
)

scrape_tab, ask_tab = st.tabs(["🌐 Web Scraping", "💬 Ask Questions"])


# ---------------------------------------------------------------------------
# Web scraping tab (preserved from the existing application)
# ---------------------------------------------------------------------------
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
        st.write("Run Playwright to collect and save the webpage content.")
        run_scrape = st.button(
            "▶ Scrape website and generate farmerdata.md",
            type="primary",
            use_container_width=True,
        )
    with right:
        st.write("Output file")
        st.code(str(OUTPUT_FILE), language="text")

    if run_scrape:
        try:
            with st.spinner("Collecting webpage content..."):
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
        st.info("An existing farmerdata.md file is available.")
        if st.button("Load existing farmerdata.md"):
            st.session_state["scraped_markdown"] = OUTPUT_FILE.read_text(
                encoding="utf-8"
            )
            st.rerun()


# ---------------------------------------------------------------------------
# Question answering tab
# ---------------------------------------------------------------------------
with ask_tab:
    st.subheader("Ask a question")
    st.write(
        "Choose a retrieval approach. VectorRAG searches the indexed Markdown, "
        "KnowledgeGraphRAG queries Neo4j, and HybridRAG combines evidence from both."
    )

    env_api_key = os.getenv("OPENAI_API_KEY", "")

    with st.expander("Settings", expanded=False):
        api_key = st.text_input(
            "OpenAI API key",
            value=env_api_key,
            type="password",
            help="You can store OPENAI_API_KEY in the project .env file.",
        )
        embedding_model = st.text_input(
            "Embedding model", value="text-embedding-3-small"
        )
        answer_model = st.text_input(
            "Answer-generation model", value="gpt-4o-mini"
        )
        chunk_size = st.number_input(
            "Chunk size (characters)",
            min_value=200,
            max_value=5000,
            value=1200,
            step=100,
        )
        chunk_overlap = st.number_input(
            "Chunk overlap (characters)",
            min_value=0,
            max_value=1000,
            value=150,
            step=25,
        )
        vector_top_k = st.slider("VectorRAG chunks to retrieve", 1, 15, 5)
        candidate_k = st.slider("Candidates per vector retriever", 5, 40, 12)
        graph_top_k = st.slider("KnowledgeGraphRAG facts to retrieve", 1, 30, 10)
        use_reranker = st.checkbox(
            "Enable cross-encoder reranking", value=True
        )
        reranker_model = st.text_input(
            "Cross-encoder model",
            value="cross-encoder/ms-marco-MiniLM-L-6-v2",
            disabled=not use_reranker,
        )

    retrieval_mode = st.radio(
        "Retrieval mode",
        options=["VectorRAG", "KnowledgeGraphRAG", "HybridRAG"],
        horizontal=True,
        help=(
            "VectorRAG uses FAISS + BM25 + RRF. KnowledgeGraphRAG uses Neo4j. "
            "HybridRAG retrieves from both and generates one combined answer."
        ),
    )

    source_exists = OUTPUT_FILE.exists()
    index_exists = (VECTOR_DIR / "faiss.index").exists()

    if not source_exists:
        st.warning(
            "The knowledge source is not available yet. Run Web Scraping first "
            "or place farmerdata.md in the data folder."
        )
    if not index_exists:
        st.info(
            "The VectorRAG index is not available. Build it before using "
            "VectorRAG or HybridRAG. KnowledgeGraphRAG does not require this index."
        )

    build_clicked = st.button(
        "🧱 Build / Rebuild VectorRAG Knowledge Index",
        use_container_width=True,
        disabled=not source_exists,
    )

    if build_clicked:
        if not api_key:
            st.error("Enter your OpenAI API key in Settings before building the index.")
        else:
            try:
                with st.spinner("Preparing the VectorRAG knowledge index..."):
                    build_info = build_vector_index(
                        markdown_path=OUTPUT_FILE,
                        storage_dir=VECTOR_DIR,
                        api_key=api_key,
                        embedding_model=embedding_model.strip(),
                        chunk_size=int(chunk_size),
                        chunk_overlap=int(chunk_overlap),
                    )
                st.session_state["vector_build_info"] = build_info
                st.success(
                    "VectorRAG index built successfully. You can now use VectorRAG "
                    "or HybridRAG."
                )
            except Exception as exc:
                st.error(f"Index creation failed: {exc}")
                st.exception(exc)

    question = st.text_area(
        "Your question",
        placeholder=(
            "Example: Who is the contact officer for the Seed Multiplication "
            "Scheme of Paddy?"
        ),
        height=100,
    )

    needs_vector = retrieval_mode in {"VectorRAG", "HybridRAG"}
    vector_ready = (VECTOR_DIR / "faiss.index").exists()
    query_disabled = (
        not api_key
        or not question.strip()
        or (needs_vector and not vector_ready)
    )

    query_clicked = st.button(
        "🔍 Get Answer",
        type="primary",
        use_container_width=True,
        disabled=query_disabled,
    )

    if query_clicked:
        # Clear the previous answer so that a failed new request cannot display stale output.
        st.session_state.pop("last_answer_payload", None)

        try:
            model_name = answer_model.strip() or "gpt-4o-mini"

            if retrieval_mode == "VectorRAG":
                with st.spinner(
                    "Running FAISS + BM25 retrieval and preparing the answer..."
                ):
                    vector_retrieval = retrieve_vector_context(
                        query=question,
                        storage_dir=VECTOR_DIR,
                        api_key=api_key,
                        top_k=int(vector_top_k),
                        candidate_k=int(candidate_k),
                        embedding_model=embedding_model.strip() or None,
                        use_reranker=use_reranker,
                        reranker_model=reranker_model.strip(),
                    )
                    answer_result = generate_rag_answer(
                        query=question,
                        retrieved_chunks=vector_retrieval["results"],
                        api_key=api_key,
                        model=model_name,
                    )

                st.session_state["last_answer_payload"] = {
                    "mode": retrieval_mode,
                    "answer": answer_result["answer"],
                    "vector_retrieval": vector_retrieval,
                    "answer_result": answer_result,
                }

            elif retrieval_mode == "KnowledgeGraphRAG":
                with st.spinner(
                    "Querying Neo4j Knowledge Graph and preparing the answer..."
                ):
                    graph_result = ask_knowledge_graph(
                        question=question,
                        top_k=int(graph_top_k),
                        api_key=api_key,
                        model=model_name,
                    )

                st.session_state["last_answer_payload"] = {
                    "mode": retrieval_mode,
                    "answer": graph_result["answer"],
                    "graph_result": graph_result,
                }

            else:
                with st.spinner(
                    "Retrieving evidence from FAISS/BM25 and Neo4j, then combining it..."
                ):
                    vector_retrieval = retrieve_vector_context(
                        query=question,
                        storage_dir=VECTOR_DIR,
                        api_key=api_key,
                        top_k=int(vector_top_k),
                        candidate_k=int(candidate_k),
                        embedding_model=embedding_model.strip() or None,
                        use_reranker=use_reranker,
                        reranker_model=reranker_model.strip(),
                    )
                    graph_retrieval = retrieve_graph_context(
                        question=question,
                        top_k=int(graph_top_k),
                    )
                    graph_context, graph_sources = format_graph_context(
                        graph_retrieval["results"]
                    )

                    vector_evidence_blocks = []
                    vector_sources = []
                    for index, item in enumerate(
                        vector_retrieval["results"], start=1
                    ):
                        citation = f"[V{index}]"
                        vector_evidence_blocks.append(
                            f"{citation} Type: VectorRAG chunk\n"
                            f"Section: {item.get('section', 'General')}\n"
                            f"Text:\n{item.get('text', '')}\n"
                            f"Source: {item.get('source', 'data/farmerdata.md')}\n"
                            f"Chunk ID: {item.get('chunk_id', 'unknown')}"
                        )
                        vector_sources.append(
                            {
                                "citation": citation,
                                "section": item.get("section", "General"),
                                "source": item.get(
                                    "source", "data/farmerdata.md"
                                ),
                                "chunk_id": str(item.get("chunk_id", "unknown")),
                            }
                        )

                    combined_evidence = (
                        "VECTORRAG EVIDENCE:\n"
                        + ("\n\n".join(vector_evidence_blocks) or "No vector evidence retrieved.")
                        + "\n\nKNOWLEDGE GRAPH EVIDENCE:\n"
                        + (graph_context or "No graph evidence retrieved.")
                    )

                    if not vector_evidence_blocks and not graph_context:
                        hybrid_answer = (
                            "I could not find matching information in either "
                            "VectorRAG or the Knowledge Graph."
                        )
                    else:
                        client = OpenAI(api_key=api_key)
                        response = client.chat.completions.create(
                            model=model_name,
                            temperature=0,
                            messages=[
                                {
                                    "role": "system",
                                    "content": (
                                        "You are a grounded HybridRAG assistant for "
                                        "Tamil Nadu paddy schemes. Answer only from "
                                        "the supplied VectorRAG and KnowledgeGraphRAG "
                                        "evidence. Use both sources where relevant, "
                                        "but do not force agreement or invent facts. "
                                        "If sources differ, clearly identify the "
                                        "difference. Cite every material factual "
                                        "statement with the exact supplied labels: "
                                        "[V1], [V2] for VectorRAG and [S1], [S2] "
                                        "for Knowledge Graph evidence. Never invent "
                                        "citation labels. If evidence is insufficient, "
                                        "state that clearly."
                                    ),
                                },
                                {
                                    "role": "user",
                                    "content": (
                                        f"Question:\n{question}\n\n"
                                        f"Combined evidence:\n{combined_evidence}\n\n"
                                        "Synthesize one answer using the relevant "
                                        "evidence from both retrieval systems."
                                    ),
                                },
                            ],
                        )
                        hybrid_answer = (
                            response.choices[0].message.content or ""
                        ).strip()

                st.session_state["last_answer_payload"] = {
                    "mode": retrieval_mode,
                    "answer": hybrid_answer,
                    "vector_retrieval": vector_retrieval,
                    "graph_retrieval": graph_retrieval,
                    "vector_sources": vector_sources,
                    "graph_sources": graph_sources,
                }

        except Exception as exc:
            st.error(f"Unable to generate an answer: {exc}")
            st.exception(exc)

    payload = st.session_state.get("last_answer_payload")
    if payload:
        st.divider()
        st.subheader(f"{payload['mode']} Answer")
        st.markdown(payload["answer"])

        if payload["mode"] == "VectorRAG":
            retrieval = payload["vector_retrieval"]
            st.caption(
                f"Retrieved {len(retrieval['results'])} vector chunks · "
                f"Reranking: {'Applied' if retrieval['reranker_used'] else 'Not applied'}"
            )

        elif payload["mode"] == "KnowledgeGraphRAG":
            retrieval = payload["graph_result"]["retrieval"]
            st.caption(
                f"Retrieved {retrieval.get('result_count', len(retrieval.get('results', [])))} "
                f"graph fact records"
            )
            if retrieval.get("matched_scheme"):
                st.caption(f"Matched scheme: {retrieval['matched_scheme']}")

        else:
            vector_retrieval = payload["vector_retrieval"]
            graph_retrieval = payload["graph_retrieval"]
            c1, c2 = st.columns(2)
            c1.metric(
                "Vector chunks",
                len(vector_retrieval["results"]),
            )
            c2.metric(
                "Graph fact records",
                graph_retrieval.get(
                    "result_count", len(graph_retrieval.get("results", []))
                ),
            )

        # Source details and retrieval diagnostics remain hidden by default.
        if payload["mode"] == "VectorRAG":
            sources = payload["answer_result"].get("sources", [])
            if sources:
                with st.expander("Sources", expanded=False):
                    for source in sources:
                        st.markdown(
                            f"**{source.get('citation', '')} "
                            f"{source.get('section', 'Source')}** — "
                            f"{source.get('source', '')}"
                        )

        elif payload["mode"] == "KnowledgeGraphRAG":
            sources = payload["graph_result"].get("sources", [])
            if sources:
                with st.expander("Sources", expanded=False):
                    for source in sources:
                        st.markdown(
                            f"**{source.get('citation', '')} "
                            f"{source.get('name', 'Graph source')}** — "
                            f"{source.get('source', '')}, "
                            f"line(s): {source.get('source_lines', 'not recorded')}"
                        )

        else:
            with st.expander("Sources", expanded=False):
                st.markdown("**VectorRAG sources**")
                for source in payload.get("vector_sources", []):
                    st.markdown(
                        f"**{source['citation']} {source['section']}** — "
                        f"{source['source']} (Chunk ID: {source['chunk_id']})"
                    )
                st.markdown("**Knowledge Graph sources**")
                for source in payload.get("graph_sources", []):
                    st.markdown(
                        f"**{source.get('citation', '')} "
                        f"{source.get('name', 'Graph source')}** — "
                        f"{source.get('source', '')}, "
                        f"line(s): {source.get('source_lines', 'not recorded')}"
                    )

st.divider()
st.caption(
    "Hybrid-RAG · Playwright scraping · FAISS + BM25 VectorRAG · "
    "Neo4j KnowledgeGraphRAG · Combined HybridRAG"
)
