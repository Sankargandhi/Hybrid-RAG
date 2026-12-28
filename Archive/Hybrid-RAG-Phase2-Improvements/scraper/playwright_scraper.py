from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse
import re

from bs4 import BeautifulSoup, Tag
from markdownify import markdownify
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import sync_playwright


def _validate_url(url: str) -> str:
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("Enter a valid website URL beginning with http:// or https://")
    return url.strip()


def _cell_text(cell: Tag) -> str:
    """Extract readable text from a table cell while preserving line separation."""
    clone = BeautifulSoup(str(cell), "html.parser")
    for br in clone.find_all("br"):
        br.replace_with("\n")
    for nested in clone.find_all("table"):
        nested.decompose()
    value = clone.get_text(" ", strip=True)
    value = re.sub(r"\s+", " ", value)
    return value.replace("|", r"\|").strip()


def _table_to_markdown(table: Tag) -> str:
    """
    Convert a source HTML table to a stable Markdown table.
    Handles ordinary tables and repeated header rows; rowspan/colspan are
    represented by their visible cell text rather than expanded grid cells.
    """
    rows: list[list[str]] = []
    for tr in table.find_all("tr"):
        # Only use cells belonging directly to this row, not nested tables.
        cells = tr.find_all(["th", "td"], recursive=False)
        if not cells:
            continue
        row = [_cell_text(cell) for cell in cells]
        if any(row):
            rows.append(row)

    if not rows:
        return ""

    width = max(len(row) for row in rows)
    normalized = [row + [""] * (width - len(row)) for row in rows]

    # Identify the first row as the header when it contains <th>, otherwise
    # synthesize neutral column names and retain all source rows as data.
    first_tr = table.find("tr")
    first_cells = first_tr.find_all(["th", "td"], recursive=False) if first_tr else []
    has_header = bool(first_cells) and any(cell.name == "th" for cell in first_cells)

    if has_header:
        header = normalized[0]
        data_rows = normalized[1:]
    else:
        header = [f"Column {i + 1}" for i in range(width)]
        data_rows = normalized

    def render_row(row: list[str]) -> str:
        return "| " + " | ".join(row) + " |"

    lines = [render_row(header), render_row(["---"] * width)]
    lines.extend(render_row(row) for row in data_rows)
    return "\n".join(lines)


def _clean_html(html: str) -> tuple[str, str, Tag]:
    """Remove non-content elements and return title, description and content DOM."""
    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.get_text(" ", strip=True) if soup.title else "Untitled webpage"
    description_tag = soup.find("meta", attrs={"name": re.compile("description", re.I)})
    description = description_tag.get("content", "").strip() if description_tag else ""

    for element in soup.select(
        "script, style, noscript, iframe, svg, canvas, nav, footer, header, "
        "form, button, input, select, textarea"
    ):
        element.decompose()

    content = (
        soup.find("main")
        or soup.find("article")
        or soup.find(id=re.compile(r"content|main", re.I))
        or soup.find(class_=re.compile(r"content|main", re.I))
        or soup.body
        or soup
    )

    for element in content.select(
        ".breadcrumb, .breadcrumbs, .sidebar, .menu, .navigation, .social, .share"
    ):
        element.decompose()

    return title, description, content


def _dom_to_markdown(content: Tag) -> str:
    """
    Replace each HTML table with a Markdown placeholder before converting the
    surrounding DOM. This avoids markdownify's malformed output for legacy,
    nested and layout-heavy HTML tables.
    """
    table_markdowns: list[str] = []
    for table in list(content.find_all("table")):
        # Skip a nested table if its parent table has already been processed.
        if table.find_parent("table") is not None:
            continue
        md = _table_to_markdown(table)
        if not md:
            table.decompose()
            continue
        marker = f"HYBRIDRAGTABLEPLACEHOLDER{len(table_markdowns)}END"
        table_markdowns.append(md)
        table.replace_with(soup_string := f"\n\n{marker}\n\n")

    converted = markdownify(
        str(content),
        heading_style="ATX",
        bullets="-",
        strip=["script", "style"],
    )
    for index, table_md in enumerate(table_markdowns):
        converted = converted.replace(
            f"HYBRIDRAGTABLEPLACEHOLDER{index}END", table_md
        )
    return converted


def _normalize_markdown(text: str) -> str:
    text = text.replace("\xa0", " ").replace("\r", "")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n[ \t]+", "\n", text)
    text = re.sub(r"\[\s*\]\([^)]*\)", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Repair common bold markers split by adjacent HTML formatting.
    text = re.sub(r"\*\*\s*\*\*", "", text)
    return text.strip()


def scrape_to_markdown(
    url: str,
    output_path: str | Path,
    timeout_ms: int = 45_000,
    headless: bool = True,
) -> dict:
    """Scrape one webpage with Playwright and save readable Markdown."""
    url = _validate_url(url)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=headless)
        page = browser.new_page(
            viewport={"width": 1440, "height": 1000},
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            ),
        )
        try:
            response = page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
            try:
                page.wait_for_load_state(
                    "networkidle", timeout=min(timeout_ms, 10_000)
                )
            except PlaywrightTimeoutError:
                pass

            page.wait_for_timeout(800)
            if response is not None and response.status >= 400:
                raise RuntimeError(
                    f"Website returned HTTP {response.status} for {url}"
                )

            page_title = page.title()
            html = page.locator("body").inner_html(timeout=timeout_ms)
            final_url = page.url
        finally:
            browser.close()

    title, description, content = _clean_html(html)
    if page_title and (not title or title == "Untitled webpage"):
        title = page_title

    body_markdown = _normalize_markdown(_dom_to_markdown(content))
    if len(body_markdown) < 100:
        raise RuntimeError(
            "Very little page content was extracted. The website may require "
            "additional browser interaction or may have blocked the request."
        )

    scraped_at = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    header = [
        f"# {title}",
        "",
        f"- **Source URL:** {final_url}",
        f"- **Scraped at:** {scraped_at}",
    ]
    if description:
        header.append(f"- **Page description:** {description}")

    markdown_text = "\n".join(header) + "\n\n---\n\n" + body_markdown + "\n"
    output_path.write_text(markdown_text, encoding="utf-8")
    size_kb = output_path.stat().st_size / 1024

    return {
        "markdown": markdown_text,
        "title": title,
        "source_url": final_url,
        "scraped_at": scraped_at,
        "character_count": len(markdown_text),
        "word_count": len(markdown_text.split()),
        "file_size_kb": size_kb,
        "output_path": str(output_path.resolve()),
    }
