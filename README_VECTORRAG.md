# Hybrid-RAG – Phase 2: VectorRAG

## What is included

- Markdown loader for `data/farmerdata.md`
- Character-based chunking with configurable overlap
- OpenAI embeddings (`text-embedding-3-small` by default)
- FAISS cosine-similarity index
- BM25 lexical index
- Reciprocal Rank Fusion (RRF)
- Optional CrossEncoder reranking
- Streamlit UI to build the index and inspect retrieved chunks

## Setup (Windows / VS Code)

Activate the existing virtual environment:

```powershell
.\venv\Scripts\Activate.ps1
```

Install/update dependencies:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If Playwright was not installed previously:

```powershell
python -m playwright install chromium
```

Create `.env` in the project root if it does not already exist:

```env
OPENAI_API_KEY=your_openai_api_key
```

Do not commit `.env` to Git.

Run:

```powershell
python -m streamlit run app.py
```

## Build the index

1. Ensure `data/farmerdata.md` exists (run the scraper or copy the file there).
2. Open the **VectorRAG** tab.
3. Enter the OpenAI API key (or load it from `.env`).
4. Keep the default embedding model or change it.
5. Set chunk size and overlap.
6. Click **Build / Rebuild VectorRAG index**.

The following files are created under `storage/vector_index/`:

- `faiss.index`
- `chunks.json`
- `bm25.pkl`
- `index_metadata.json`

## Query

Enter a question and click **Retrieve relevant chunks**. The application:

1. Embeds the query using the same OpenAI embedding model.
2. Retrieves candidates from FAISS and BM25.
3. Fuses rankings using Reciprocal Rank Fusion.
4. Optionally reranks candidates with a Sentence Transformers CrossEncoder.
5. Displays the selected chunks and retrieval scores.

The first cross-encoder use may download the model from Hugging Face and can take time. If model download or inference fails, the app reports the issue and returns the RRF-ranked results.

## Notes

- FAISS and BM25 are local indexes; only embedding requests go to the OpenAI API.
- The cross-encoder runs locally after its model has been downloaded.
- Rebuild the index whenever `farmerdata.md` changes.
- `text-embedding-3-small` is an embedding model, not a chat/generation model.
- This phase retrieves chunks only. LLM answer generation and KnowledgeGraphRAG are subsequent phases.
