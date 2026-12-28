from pathlib import Path


def load_markdown(file_path: str | Path) -> str:
    """Load a UTF-8 Markdown file and validate that it contains usable text."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Markdown source not found: {path}. Run the scraper first or place farmerdata.md in data/."
        )

    text = path.read_text(encoding="utf-8-sig").strip()
    if not text:
        raise ValueError(f"Markdown source is empty: {path}")

    return text
