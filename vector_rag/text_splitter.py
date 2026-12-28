from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass
class TextChunk:
    chunk_id: int
    text: str
    source: str
    section: str
    chunk_type: str = "text"


def _heading_level(line: str) -> int | None:
    match = re.match(r"^(#{1,6})\s+(.+?)\s*$", line)
    return len(match.group(1)) if match else None


def _is_scrape_metadata(line: str) -> bool:
    """Identify scraper-generated metadata that should not enter retrieval."""
    return bool(
        re.match(r"^\s*(Source URL|Scraped at)\s*:", line, flags=re.IGNORECASE)
    )


def _split_long_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split oversized prose on sentence/semicolon/whitespace boundaries."""
    output: list[str] = []
    text = text.strip()
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        if end < len(text):
            floor = start + int(chunk_size * 0.65)
            candidates = [
                text.rfind(". ", floor, end),
                text.rfind("; ", floor, end),
                text.rfind(" ", floor, end),
            ]
            boundary = max(candidates)
            if boundary > start:
                end = boundary + 1

        piece = text[start:end].strip()
        if piece:
            output.append(piece)

        if end >= len(text):
            break

        start = max(end - overlap, start + 1)

    return output


def _parse_blocks(markdown_text: str) -> list[tuple[str, str, str]]:
    """
    Return (block_type, section, text) blocks.

    Headings are returned as separate blocks but are not emitted as chunks by
    themselves. The splitter attaches them to the next prose block or table.
    Markdown tables are retained as complete rows.
    """
    lines = (
        markdown_text.replace("\r\n", "\n")
        .replace("\r", "\n")
        .split("\n")
    )

    blocks: list[tuple[str, str, str]] = []
    section_stack: list[tuple[int, str]] = []
    buffer: list[str] = []

    def current_section() -> str:
        return " > ".join(name for _, name in section_stack) or "General"

    def flush_text() -> None:
        nonlocal buffer
        value = "\n".join(buffer).strip()
        if value:
            blocks.append(("text", current_section(), value))
        buffer = []

    i = 0
    while i < len(lines):
        line = lines[i]

        if _is_scrape_metadata(line):
            flush_text()
            i += 1
            continue

        level = _heading_level(line)
        if level is not None:
            flush_text()
            heading = re.sub(r"^#{1,6}\s+", "", line).strip()

            while section_stack and section_stack[-1][0] >= level:
                section_stack.pop()

            section_stack.append((level, heading))
            blocks.append(("heading", current_section(), line.strip()))
            i += 1
            continue

        # A Markdown table starts with a pipe row followed by a separator row.
        if (
            "|" in line
            and i + 1 < len(lines)
            and re.match(r"^\s*\|?\s*:?-{3,}", lines[i + 1])
        ):
            flush_text()
            table_lines = [line.rstrip(), lines[i + 1].rstrip()]
            i += 2

            while i < len(lines):
                candidate = lines[i]
                if not candidate.strip() or "|" not in candidate:
                    break
                if _is_scrape_metadata(candidate):
                    break
                table_lines.append(candidate.rstrip())
                i += 1

            blocks.append(("table", current_section(), "\n".join(table_lines)))
            continue

        if not line.strip():
            flush_text()
            i += 1
            continue

        buffer.append(line)
        i += 1

    flush_text()
    return blocks


def _split_table(
    table_text: str,
    heading_context: list[str],
    chunk_size: int,
) -> list[str]:
    """
    Split an oversized table by complete data rows.

    Every resulting table chunk repeats its heading context and table header.
    An individual row is never fragmented, even if that row exceeds
    chunk_size, because preserving its columns is more important than the
    nominal character limit.
    """
    # Tables often need more room than prose because the heading and
    # repeated column headers are included in every table chunk. Keep small
    # scheme tables together without increasing the normal prose chunk size.
    table_chunk_size = max(chunk_size, 2000)

    lines = table_text.splitlines()
    if len(lines) < 2:
        prefix = "\n".join(heading_context)
        return [f"{prefix}\n{table_text}".strip()]

    table_header = lines[:2]
    data_rows = lines[2:]
    heading_prefix = "\n".join(heading_context).strip()
    table_header_text = "\n".join(table_header)

    def make_chunk(rows: list[str]) -> str:
        parts = []
        if heading_prefix:
            parts.append(heading_prefix)
        parts.append(table_header_text)
        if rows:
            parts.append("\n".join(rows))
        return "\n\n".join(parts).strip()

    output: list[str] = []
    current_rows: list[str] = []

    for row in data_rows:
        candidate = make_chunk(current_rows + [row])

        if len(candidate) <= table_chunk_size or not current_rows:
            current_rows.append(row)
            continue

        output.append(make_chunk(current_rows))
        current_rows = [row]

    if current_rows:
        output.append(make_chunk(current_rows))

    # A header-only table is still useful only when it has actual table rows.
    # Preserve it if the source table genuinely contains no data rows.
    if not output and not data_rows:
        output.append(make_chunk([]))

    return output


def split_markdown(
    markdown_text: str,
    source_name: str = "farmerdata.md",
    chunk_size: int = 1200,
    chunk_overlap: int = 150,
) -> list[TextChunk]:
    """
    Heading-aware and table-aware Markdown chunker.

    Improvements:
    - Attaches scheme headings to the following prose or table.
    - Avoids creating heading-only chunks.
    - Removes scraper metadata (Source URL and Scraped at) from searchable text.
    - Keeps Markdown table headers with their data rows.
    - Splits large tables only between complete rows.
    - Repeats heading context and table headers in split table chunks.
    - Splits oversized prose with overlap.
    """
    if chunk_size < 200:
        raise ValueError("Chunk size must be at least 200 characters.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "Chunk overlap must be >= 0 and smaller than chunk size."
        )

    blocks = _parse_blocks(markdown_text)
    chunks: list[TextChunk] = []

    pending_headings: list[str] = []
    pending_section = "General"
    current_text = ""
    current_section = "General"

    def emit(value: str, section: str, kind: str) -> None:
        value = value.strip()
        if not value:
            return

        chunks.append(
            TextChunk(
                chunk_id=len(chunks),
                text=value,
                source=source_name,
                section=section,
                chunk_type=kind,
            )
        )

    def flush_current() -> None:
        nonlocal current_text
        if current_text.strip():
            emit(current_text, current_section, "text")
        current_text = ""

    def consume_heading_context() -> list[str]:
        nonlocal pending_headings
        result = pending_headings
        pending_headings = []
        return result

    for block_type, section, block_text in blocks:
        if block_type == "heading":
            # A new heading starts a new content context. Any actual prose
            # already collected is emitted before switching sections.
            flush_current()
            pending_headings.append(block_text)
            pending_section = section
            continue

        if block_type == "table":
            flush_current()
            heading_context = consume_heading_context()
            table_chunks = _split_table(
                table_text=block_text,
                heading_context=heading_context,
                chunk_size=chunk_size,
            )
            for table_chunk in table_chunks:
                emit(table_chunk, section, "table")
            continue

        # Ordinary prose/list content.
        heading_context = pending_headings.copy()
        heading_prefix = "\n".join(heading_context).strip()
        combined_block = (
            f"{heading_prefix}\n\n{block_text}".strip()
            if heading_prefix
            else block_text
        )

        if len(combined_block) > chunk_size:
            flush_current()
            consume_heading_context()
            for piece in _split_long_text(
                combined_block, chunk_size, chunk_overlap
            ):
                emit(piece, section, "text")
            current_section = section
            continue

        candidate = (
            f"{current_text}\n\n{combined_block}".strip()
            if current_text
            else combined_block
        )

        if current_text and len(candidate) > chunk_size:
            flush_current()
            current_text = combined_block
        else:
            current_text = candidate

        current_section = section
        consume_heading_context()

    flush_current()

    # Deliberately do not emit pending headings at end-of-file. A heading
    # without supporting content is not a useful retrieval chunk.
    return [
        TextChunk(
            chunk_id=index,
            text=chunk.text,
            source=chunk.source,
            section=chunk.section,
            chunk_type=chunk.chunk_type,
        )
        for index, chunk in enumerate(chunks)
    ]
