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


def _split_long_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split oversized prose on sentence/whitespace boundaries with overlap."""
    output: list[str] = []
    start = 0
    text = text.strip()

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
    Markdown tables are kept intact as one block so their header and rows
    are not separated across chunks.
    """
    lines = markdown_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    blocks: list[tuple[str, str, str]] = []
    section_stack: list[tuple[int, str]] = []
    buffer: list[str] = []
    current_type = "text"

    def current_section() -> str:
        return " > ".join(name for _, name in section_stack) or "General"

    def flush() -> None:
        nonlocal buffer
        value = "\n".join(buffer).strip()
        if value:
            blocks.append((current_type, current_section(), value))
        buffer = []

    i = 0
    while i < len(lines):
        line = lines[i]
        level = _heading_level(line)
        if level is not None:
            flush()
            heading = re.sub(r"^#{1,6}\s+", "", line).strip()
            while section_stack and section_stack[-1][0] >= level:
                section_stack.pop()
            section_stack.append((level, heading))
            blocks.append(("heading", current_section(), line.strip()))
            i += 1
            continue

        # A table begins with a pipe row followed by a Markdown separator row.
        if (
            "|" in line
            and i + 1 < len(lines)
            and re.match(r"^\s*\|?\s*:?-{3,}", lines[i + 1])
        ):
            flush()
            table_lines = [line.rstrip(), lines[i + 1].rstrip()]
            i += 2
            while i < len(lines) and "|" in lines[i] and lines[i].strip():
                table_lines.append(lines[i].rstrip())
                i += 1
            blocks.append(("table", current_section(), "\n".join(table_lines)))
            continue

        if not line.strip():
            flush()
            i += 1
            continue

        if not buffer:
            current_type = "text"
        buffer.append(line)
        i += 1

    flush()
    return blocks


def split_markdown(
    markdown_text: str,
    source_name: str = "farmerdata.md",
    chunk_size: int = 1200,
    chunk_overlap: int = 150,
) -> list[TextChunk]:
    """
    Heading-aware and table-aware Markdown chunker.

    - Keeps heading context attached to following content.
    - Keeps each Markdown table together whenever it fits.
    - Splits oversized prose without cutting in the middle of words where possible.
    - Splits oversized tables by complete data rows and repeats the table header.
    """
    if chunk_size < 200:
        raise ValueError("Chunk size must be at least 200 characters.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("Chunk overlap must be >= 0 and smaller than chunk size.")

    blocks = _parse_blocks(markdown_text)
    chunks: list[TextChunk] = []
    current_text = ""
    current_section = "General"
    current_kind = "text"

    def emit(value: str, section: str, kind: str) -> None:
        value = value.strip()
        if value:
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
            emit(current_text, current_section, current_kind)
        current_text = ""

    for block_type, section, block_text in blocks:
        if block_type == "table":
            flush_current()
            lines = block_text.splitlines()
            if len(block_text) <= chunk_size:
                emit(block_text, section, "table")
                continue

            # Keep table header and separator in every split table chunk.
            header = lines[:2]
            data_rows = lines[2:]
            table_part = "\n".join(header)
            for row in data_rows:
                candidate = f"{table_part}\n{row}"
                if len(candidate) <= chunk_size:
                    table_part = candidate
                else:
                    if table_part != "\n".join(header):
                        emit(table_part, section, "table")
                    table_part = "\n".join(header + [row])
                    if len(table_part) > chunk_size:
                        for fragment in _split_long_text(row, chunk_size - len("\n".join(header)) - 1, 0):
                            emit("\n".join(header + [fragment]), section, "table")
                        table_part = "\n".join(header)
            if table_part != "\n".join(header):
                emit(table_part, section, "table")
            continue

        if block_type == "heading":
            # Preserve heading hierarchy in the next content chunk.
            if current_text and len(current_text) > chunk_size * 0.65:
                flush_current()
            current_section = section
            current_kind = "text"
            current_text = (
                f"{current_text}\n{block_text}".strip()
                if current_text
                else block_text
            )
            continue

        # Prose/list blocks.
        if len(block_text) > chunk_size:
            flush_current()
            pieces = _split_long_text(block_text, chunk_size, chunk_overlap)
            for piece in pieces:
                emit(piece, section, "text")
            continue

        candidate = f"{current_text}\n\n{block_text}".strip() if current_text else block_text
        if current_text and len(candidate) > chunk_size:
            flush_current()
            current_text = block_text
            current_section = section
            current_kind = "text"
        else:
            current_text = candidate
            current_section = section
            current_kind = "text"

    flush_current()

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
