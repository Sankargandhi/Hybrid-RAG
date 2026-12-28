# Hybrid-RAG Phase 2 Improvements

Replace the existing files at the same relative paths. No new dependencies are required.

The scraper now converts HTML tables explicitly to Markdown with headers and separators. The splitter is heading-aware and table-aware, keeps tables intact when possible, and repeats table headers when a large table must be split. Chunk metadata includes section and chunk_type. The Streamlit default chunk size is now 1200 characters.

After replacing files, rebuild the VectorRAG index because the chunk boundaries and metadata format have changed.
