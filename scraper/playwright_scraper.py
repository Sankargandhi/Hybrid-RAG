from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse
import re

from bs4 import BeautifulSoup, Tag
from markdownify import markdownify
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import sync_playwright


# Words that strongly indicate a real data-table header on the TNAU schemes page.
_HEADER_TERMS = (
    "welfare scheme components",
    "eligibility and conditions",
    "officer to be contacted",
    "name of scheme",
    "project area",
    "details of works",
    "benefits offered",
    "officer to be approached",
    "particulars",
    "description",
    "sl. no",
    "sl.no",
    "name of machinery",
    "hire charges",
    "component",
    "item of works",
    "how to apply",
    "scheme details",
    "objective/facilities",
    "commodity",
    "variety",
    "minimum support price",
    "for sc/st farmers",
    "for other farmers",
)


def _validate_url(url: str) -> str:
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("Enter a valid website URL beginning with http:// or https://")
    return url.strip()


def _cell_text(cell: Tag) -> str:
    """Extract cell text, preserving meaningful line breaks and avoiding nested tables."""
    clone = BeautifulSoup(str(cell), "html.parser")
    for nested in clone.find_all("table"):
        nested.decompose()
    for br in clone.find_all("br"):
        br.replace_with("\n")
    value = clone.get_text(" ", strip=True)
    value = re.sub(r"\s+", " ", value)
    return value.replace("|", r"\|").strip()


def _expand_table_rows(table: Tag) -> list[list[str]]:
    """Expand rowspan/colspan into a rectangular logical grid."""
    grid: list[list[str]] = []
    pending: dict[int, tuple[str, int]] = {}

    for tr in table.find_all("tr"):
        if tr.find_parent("table") is not table:
            continue
        cells = tr.find_all(["th", "td"], recursive=False)
        row: list[str] = []
        col = 0

        def fill_pending() -> None:
            nonlocal col
            while col in pending:
                value, remaining = pending[col]
                row.append(value)
                if remaining <= 1:
                    del pending[col]
                else:
                    pending[col] = (value, remaining - 1)
                col += 1

        for cell in cells:
            fill_pending()
            text = _cell_text(cell)
            try:
                colspan = max(1, int(cell.get("colspan", 1)))
            except (TypeError, ValueError):
                colspan = 1
            try:
                rowspan = max(1, int(cell.get("rowspan", 1)))
            except (TypeError, ValueError):
                rowspan = 1

            for offset in range(colspan):
                row.append(text if offset == 0 else "")
                if rowspan > 1:
                    pending[col + offset] = (text if offset == 0 else "", rowspan - 1)
            col += colspan

        fill_pending()
        # Carry any remaining pending cells in their original columns.
        if row:
            grid.append(row)

    width = max((len(row) for row in grid), default=0)
    normalized = [row + [""] * (width - len(row)) for row in grid]

    # HTML colspan often creates a trailing empty physical column. Remove
    # columns that are empty for every row, without shifting populated cells.
    keep_columns = [
        column
        for column in range(width)
        if any(row[column].strip() for row in normalized)
    ]
    return [[row[column] for column in keep_columns] for row in normalized]


def _is_header_row(row: list[str], html_row: Tag | None = None) -> bool:
    nonempty = [cell.strip().lower() for cell in row if cell.strip()]
    if not nonempty:
        return False
    if html_row is not None:
        cells = html_row.find_all(["th", "td"], recursive=False)
        if cells and all(cell.name == "th" for cell in cells):
            return True
    joined = " ".join(nonempty)
    matches = sum(term in joined for term in _HEADER_TERMS)
    # Header rows generally contain multiple short labels, or one distinctive
    # multi-column header such as the Paddy scheme's three-column heading.
    return matches >= 2 or (
        "welfare scheme components" in joined
        and "eligibility and conditions" in joined
    )


def _render_markdown_table(header: list[str], rows: list[list[str]]) -> str:
    width = max(len(header), *(len(row) for row in rows)) if rows else len(header)
    header = header + [""] * (width - len(header))
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * width) + " |"]
    for row in rows:
        normalized = row + [""] * (width - len(row))
        if any(cell.strip() for cell in normalized):
            lines.append("| " + " | ".join(normalized) + " |")
    return "\n".join(lines)


def _row_as_text(row: list[str]) -> str:
    values = [value.strip() for value in row if value.strip()]
    if not values:
        return ""
    # Common key/value layout: Label | : | Value
    if len(values) >= 3 and values[1] == ":":
        return f"**{values[0]}:** {' '.join(values[2:])}"
    if len(values) == 2 and values[0].endswith(":"):
        return f"**{values[0]}** {' '.join(values[1:])}"
    return " — ".join(values)


def _table_to_markdown(table: Tag) -> str:
    """Convert legacy/layout tables without inventing generic Column N headers."""
    rows = _expand_table_rows(table)
    if not rows:
        return ""

    # Locate the actual header row. For this page it can occur well below the
    # beginning of the HTML table, after several section/title rows.
    html_rows = [tr for tr in table.find_all("tr") if tr.find_parent("table") is table]
    header_index = next(
        (i for i, row in enumerate(rows) if _is_header_row(row, html_rows[i] if i < len(html_rows) else None)),
        None,
    )

    output: list[str] = []
    if header_index is None:
        # No reliable header: preserve rows as readable prose instead of
        # fabricating Column 1/Column 2 labels.
        for row in rows:
            text = _row_as_text(row)
            if text and text.lower() != "top":
                output.append(text)
        return "\n\n".join(output)

    # Rows before the header are generally page/section/scheme titles.
    for row in rows[:header_index]:
        values = [value.strip() for value in row if value.strip()]
        if not values:
            continue
        text = _row_as_text(row)
        if not text or text.lower() == "top":
            continue
        # A single-cell row or a short title row becomes context, not table data.
        if len(values) == 1:
            output.append(f"### {values[0]}")
        else:
            output.append(text)

    # A header cell may use colspan=2 (the TNAU officer column does).
    # Merge the corresponding physical columns when the final header cell is
    # empty, so values from rowspan/colspan combinations remain in that field.
    while len(rows[header_index]) > 1 and not rows[header_index][-1].strip():
        for row in rows:
            if len(row) >= 2 and row[-1].strip():
                row[-2] = " ".join(part for part in (row[-2].strip(), row[-1].strip()) if part)
            if len(row) >= 2:
                row.pop()

    header = rows[header_index]
    data_rows: list[list[str]] = []
    for row in rows[header_index + 1:]:
        values = [value.strip() for value in row if value.strip()]
        if not values or (len(values) == 1 and values[0].lower() == "top"):
            continue
        # A repeated header is a new table section; flush current table first.
        if _is_header_row(row):
            if data_rows:
                output.append(_render_markdown_table(header, data_rows))
                data_rows = []
            header = row
            continue
        # A row with only one populated cell is a section heading within a
        # layout-heavy source table. Keep it outside the data table.
        is_title_row = (
            len(values) == 1
            and len(row) > 1
            and bool(row[0].strip())
            and not any(cell.strip() for cell in row[1:])
        )
        if is_title_row:
            if data_rows:
                output.append(_render_markdown_table(header, data_rows))
                data_rows = []
            output.append(f"### {values[0]}")
            continue
        data_rows.append(row)

    if data_rows:
        output.append(_render_markdown_table(header, data_rows))
    return "\n\n".join(output)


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

    # TNAU uses a legacy two-column table layout. The right-hand cell
    # (colspan=2) contains the actual page content and scheme tables.
    content = soup.select_one("div.content > table > tbody > tr > td[colspan]")
    if content is None:
        candidates = [
            candidate
            for candidate in (
                soup.find("main"),
                soup.find("article"),
                soup.find(id=re.compile(r"^(main|content|main-content)$", re.I)),
                soup.find(class_=re.compile(r"^(main|content|main-content)$", re.I)),
            )
            if candidate is not None
        ]
        body = soup.body or soup
        content = max(
            [body, *candidates],
            key=lambda candidate: len(candidate.get_text(" ", strip=True)),
        )

    for element in content.select(
        ".breadcrumb, .breadcrumbs, .sidebar, .menu, .navigation, .social, .share"
    ):
        element.decompose()
    return title, description, content


def _dom_to_markdown(content: Tag) -> str:
    """
    Convert nested legacy HTML tables from the inside out.

    TNAU nests scheme tables inside layout tables. Processing deepest tables
    first preserves the scheme data instead of discarding it with the wrapper.
    """
    table_markdowns: list[tuple[str, str]] = []
    tables = list(content.find_all("table"))
    tables.sort(
        key=lambda table: len(list(table.find_parents("table"))),
        reverse=True,
    )

    for table in tables:
        if table.parent is None:
            continue
        table_md = _table_to_markdown(table)
        if not table_md:
            table.decompose()
            continue
        marker = f"HYBRIDRAGTABLEPLACEHOLDER{len(table_markdowns)}END"
        table_markdowns.append((marker, table_md))
        table.replace_with(f"\n\n{marker}\n\n")

    converted = markdownify(
        str(content),
        heading_style="ATX",
        bullets="-",
        strip=["script", "style"],
    )

    # Resolve nested table placeholders, including those embedded in parent
    # table Markdown. Repeat until no markers remain.
    for _ in range(len(table_markdowns) + 1):
        changed = False
        for marker, table_md in table_markdowns:
            if marker in converted:
                converted = converted.replace(marker, table_md)
                changed = True
        if not changed:
            break
    return converted


def _normalize_markdown(text: str) -> str:
    text = text.replace("\xa0", " ").replace("\r", "")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n[ \t]+", "\n", text)
    text = re.sub(r"\[\s*\]\([^)]*\)", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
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
                page.wait_for_load_state("networkidle", timeout=min(timeout_ms, 10_000))
            except PlaywrightTimeoutError:
                pass
            page.wait_for_timeout(800)
            if response is not None and response.status >= 400:
                raise RuntimeError(f"Website returned HTTP {response.status} for {url}")
            page_title = page.title()
            # Capture the complete document, including document-level structure.
            html = page.content()
            final_url = page.url
            response_status = response.status if response is not None else None
            frame_urls = [frame.url for frame in page.frames]
        finally:
            browser.close()

    title, description, content = _clean_html(html)
    if page_title and (not title or title == "Untitled webpage"):
        title = page_title

    body_markdown = _normalize_markdown(_dom_to_markdown(content))

    # Retry against the full body if a selected wrapper produced almost no text.
    if len(body_markdown) < 100:
        fallback_soup = BeautifulSoup(html, "html.parser")
        fallback_body = fallback_soup.body or fallback_soup
        for element in fallback_body.select(
            "script, style, noscript, iframe, svg, canvas, nav, footer, "
            "form, button, input, select, textarea"
        ):
            element.decompose()
        body_markdown = _normalize_markdown(_dom_to_markdown(fallback_body))

    if len(body_markdown) < 100:
        # Save the exact browser response so we can distinguish a site response
        # problem from a parser problem. These files are written beside the
        # requested Markdown output.
        debug_html_path = output_path.with_name("debug_page.html")
        debug_report_path = output_path.with_name("debug_page_report.txt")
        debug_html_path.write_text(html, encoding="utf-8")

        diagnostic_soup = BeautifulSoup(html, "html.parser")
        diagnostic_body = diagnostic_soup.body or diagnostic_soup
        body_text = diagnostic_body.get_text(" ", strip=True)
        report = [
            f"Requested URL: {url}",
            f"Final URL: {final_url}",
            f"HTTP status: {response_status}",
            f"Page title: {page_title}",
            f"HTML character count: {len(html)}",
            f"Body text character count: {len(body_text)}",
            f"Extracted Markdown character count: {len(body_markdown)}",
            f"Frames: {frame_urls}",
            "",
            "Visible body text (first 3000 characters):",
            body_text[:3000],
            "",
            "HTML preview (first 5000 characters):",
            html[:5000],
        ]
        debug_report_path.write_text("\\n".join(report), encoding="utf-8")
        raise RuntimeError(
            "The page loaded, but fewer than 100 characters of readable content "
            f"were extracted (extracted: {len(body_markdown)}). "
            f"Debug files saved to: {debug_html_path} and {debug_report_path}. "
            "Please share debug_page_report.txt."
        )

    scraped_at = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    header = [f"# {title}", "", f"- **Source URL:** {final_url}", f"- **Scraped at:** {scraped_at}"]
    if description:
        header.append(f"- **Page description:** {description}")
    markdown_text = "\n".join(header) + "\n\n---\n\n" + body_markdown + "\n"
    output_path.write_text(markdown_text, encoding="utf-8")

    return {
        "markdown": markdown_text,
        "title": title,
        "source_url": final_url,
        "scraped_at": scraped_at,
        "character_count": len(markdown_text),
        "word_count": len(markdown_text.split()),
        "file_size_kb": output_path.stat().st_size / 1024,
        "output_path": str(output_path.resolve()),
        "extracted_body_characters": len(body_markdown),
    }
