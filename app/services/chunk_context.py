"""
Chunk context — attaches document name and nearest section heading to text sent
for embedding and reranking, while leaving stored passage text untouched.

A chunk taken from the middle of a document often omits whose document or which
section it belongs to (for example, "The notice period is 5 weeks."). Adding the
file name and the nearest preceding heading gives both the embedding model and
the reranker that context without changing what is displayed or cited.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
import re

from app.services.text_chunker import TextChunk

MAX_HEADING_CHARS = 120

_ATX_HEADING = re.compile(r"^[ \t]*(#{1,6})[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$")
_SETEXT_UNDERLINE = re.compile(r"^[ \t]*(?:={3,}|-{3,})[ \t]*$")
_HORIZONTAL_RULE = re.compile(r"^[ \t]*[-=*_]{3,}[ \t]*$")
_BRACKET_LABEL = re.compile(r"^[ \t]*\[([^\[\]\n]{1,120})\][ \t]*$")
_NON_HEADING_BRACKET = re.compile(r"^(?:csv data|page \d+|table \d+)$", re.IGNORECASE)


@dataclass(frozen=True)
class Heading:
    """A section heading and its character span in the parsed document text."""

    start: int
    end: int
    title: str


@dataclass(frozen=True)
class ContextualChunk:
    """One chunk paired with its nearest preceding heading and its search text."""

    chunk: TextChunk
    heading: str | None
    search_text: str


def _clean_line(text: str) -> str:
    return " ".join(text.split())


def extract_headings(text: str) -> list[Heading]:
    """
    Find unambiguous section headings in parsed document text.

    Recognises:
        * Markdown / DOCX ATX headings (``# Title``, ``## Section``, …).
        * Setext underlined headings (a title line followed by ``===`` or ``---``).
        * XLSX sheet headers emitted by ``file_parser`` (``[Sheet Name]``
          immediately followed by ``Columns: ...``), excluding generic markers
          such as ``[Page 1]``, ``[Table 1]`` and ``[CSV Data]``.

    Lines longer than ``MAX_HEADING_CHARS`` are ignored so mis-styled body
    paragraphs are not treated as headings.
    """
    if not text:
        return []

    raw_lines = text.splitlines(keepends=True)
    offsets: list[int] = []
    pos = 0
    for raw in raw_lines:
        offsets.append(pos)
        pos += len(raw)

    lines = [raw.rstrip("\r\n") for raw in raw_lines]
    headings: list[Heading] = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            i += 1
            continue

        lead = len(line) - len(line.lstrip(" \t"))
        line_start = offsets[i] + lead
        line_end = offsets[i] + len(line)

        # 1. ATX heading (# ..., ## ..., as in Markdown and parsed DOCX)
        atx = _ATX_HEADING.match(line)
        if atx:
            title = _clean_line(atx.group(2))
            if title and len(title) <= MAX_HEADING_CHARS:
                headings.append(Heading(start=line_start, end=line_end, title=title))
            i += 1
            continue

        # 2. XLSX sheet header: [Sheet Name] followed by Columns: ...
        bracket = _BRACKET_LABEL.match(line)
        if bracket and i + 1 < n and lines[i + 1].lstrip().startswith("Columns: "):
            title = _clean_line(bracket.group(1))
            if title and len(title) <= MAX_HEADING_CHARS and not _NON_HEADING_BRACKET.match(title):
                headings.append(Heading(start=line_start, end=line_end, title=title))
            i += 1
            continue

        # 3. Setext heading: standalone title line underlined with === or ---
        if (
            i + 1 < n
            and (i == 0 or not lines[i - 1].strip())
            and _SETEXT_UNDERLINE.match(lines[i + 1])
            and not _HORIZONTAL_RULE.match(line)
            and not stripped.startswith(("- ", "* ", "+ ", "|", "[", ">"))
        ):
            title = _clean_line(stripped)
            if title and len(title) <= MAX_HEADING_CHARS:
                underline_end = offsets[i + 1] + len(lines[i + 1])
                headings.append(Heading(start=line_start, end=underline_end, title=title))
                i += 2
                continue

        i += 1

    return headings


def chunk_headings(
    text: str,
    chunks: Sequence[TextChunk],
    chunk_overlap: int | None = None,
) -> list[str | None]:
    """
    Return the nearest preceding heading for each chunk in ``chunks``.

    If a chunk begins directly with a heading line, ``None`` is returned for
    that chunk because the heading is already present at the top of the chunk.
    If overlap cuts into the middle of a heading or a chunk starts later in a
    section, that heading's title is returned so search still sees it.
    """
    headings = extract_headings(text)
    if not headings or not chunks:
        return [None] * len(chunks)

    starts = [h.start for h in headings]
    result: list[str | None] = []
    prev_start = 0
    prev_end = 0

    for chunk in chunks:
        if not chunk.text:
            result.append(None)
            continue

        if prev_end > 0:
            lower = max(prev_start, prev_end - len(chunk.text) + 1)
            if chunk_overlap is not None:
                lower = max(lower, prev_end - chunk_overlap)
        else:
            lower = 0

        start = text.find(chunk.text, lower)
        if start == -1:
            start = text.find(chunk.text)
        if start == -1:
            result.append(None)
            continue

        prev_start = start
        prev_end = start + len(chunk.text)

        idx = bisect_right(starts, start) - 1
        if idx >= 0 and headings[idx].start < start:
            result.append(headings[idx].title)
        else:
            result.append(None)

    return result


def format_search_text(
    chunk_text: str,
    *,
    document_name: str = "",
    heading: str | None = None,
) -> str:
    """
    Build the text sent to the embedding model and reranker for one chunk.

    Prepends ``Document: <name>`` and, when available, ``Section: <heading>``
    above the chunk text. Returns ``chunk_text`` unchanged if neither is set.
    """
    header_lines: list[str] = []
    clean_name = _clean_line(document_name) if document_name else ""
    if clean_name:
        header_lines.append(f"Document: {clean_name}")
    clean_heading = _clean_line(heading) if heading else ""
    if clean_heading:
        header_lines.append(f"Section: {clean_heading}")

    if not header_lines:
        return chunk_text
    if not chunk_text:
        return "\n".join(header_lines)
    return "\n".join(header_lines) + "\n\n" + chunk_text


def search_text_from_metadata(metadata: dict) -> str:
    """Reconstruct search text from Pinecone match metadata for reranking."""
    return format_search_text(
        metadata.get("chunk_text") or "",
        document_name=metadata.get("document_name") or "",
        heading=metadata.get("section_heading") or None,
    )


def contextualize_chunks(
    text: str,
    chunks: Sequence[TextChunk],
    document_name: str,
    chunk_overlap: int | None = None,
) -> list[ContextualChunk]:
    """Attach nearest heading and search text to each chunk of ``text``."""
    headings = chunk_headings(text, chunks, chunk_overlap=chunk_overlap)
    return [
        ContextualChunk(
            chunk=chunk,
            heading=heading,
            search_text=format_search_text(
                chunk.text, document_name=document_name, heading=heading
            ),
        )
        for chunk, heading in zip(chunks, headings)
    ]


def build_chunk_metadata(
    *,
    document_id: str,
    document_name: str,
    file_type: str,
    chunk: TextChunk,
    heading: str | None = None,
) -> dict:
    """Build Pinecone vector metadata, keeping raw ``chunk_text`` and omitting empty headings."""
    metadata: dict = {
        "document_id": document_id,
        "document_name": document_name,
        "chunk_index": chunk.index,
        "chunk_text": chunk.text,
        "file_type": file_type,
    }
    if heading:
        metadata["section_heading"] = heading
    return metadata
