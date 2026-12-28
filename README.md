# Hybrid RAG — Phase 1: Playwright Web Scraping

This project is named **Hybrid-RAG**. The first phase provides a Streamlit interface that runs Playwright Chromium, extracts the supplied TNAU webpage, converts its content to Markdown, and saves it as `data/farmerdata.md`. This Markdown file will later be reused by the VectorRAG and KnowledgeGraphRAG pipelines.

## Current project structure

```text
Hybrid-RAG/
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
├── data/
└── scraper/
    ├── __init__.py
    └── playwright_scraper.py
```

## 1. Requirements

- Python 3.10 or newer
- Internet access
- Playwright Chromium browser

## 2. Create and activate a virtual environment (Windows PowerShell)

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use Command Prompt:

```cmd
venv\Scripts\activate.bat
```

## 3. Install dependencies and Chromium

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m playwright install chromium
```

## 4. Run Streamlit

```powershell
streamlit run app.py
```

Open `http://localhost:8501`. The TNAU Paddy Schemes URL is prefilled. Click **Scrape website and generate farmerdata.md**.

## 5. Output

The scraper saves the extracted page as:

```text
data/farmerdata.md
```

The Streamlit UI also shows a rendered preview, Markdown source, extraction statistics, and a download option.

## Scope of this phase

- Uses Playwright to load the supplied page in Chromium.
- Extracts the rendered page content and converts it to Markdown.
- Removes common navigation and non-content elements.
- Saves the Markdown file locally.
- Does not yet crawl linked pages or download linked PDFs.
- Does not yet require OpenAI or Neo4j credentials.

## Development convention

Keep this root folder name as `Hybrid-RAG`. Future phases will add `vector_rag/`, `knowledge_graph/`, `retrieval/`, and `evaluation/` under this same project root. Existing files will be incrementally updated rather than creating a separate project.
