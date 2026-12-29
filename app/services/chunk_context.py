"""
Chunk context — attaches document name and section path to text sent for
embedding and reranking, while leaving stored passage text untouched.

A chunk taken from the middle of a document often omits whose document or which
section it belongs to (for example, "The notice period is 5 weeks."). Adding the
file name and the path of headings above the chunk ("Germany > Refunds") gives
both the embedding model and the reranker that context without changing what is
displayed or cited.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
import re

from app.services.text_chunker import TextChunk

MAX_HEADING_CHARS = 120
MAX_SECTION_PATH_CHARS = 120
SECTION_SEPARATOR = " > "

_ATX_HEADING = re.compile(r"^[ \t]*(#{1,6})[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$")
_SETEXT_UNDERLINE = re.compile(r"^[ \t]*(?:={3,}|-{3,})[ \t]*$")
_HORIZONTAL_RULE = re.compile(r"^[ \t]*[-=*_]{3,}[ \t]*$")
# An opening fence may carry a language name; a closing fence may not.
_FENCE = re.compile(r"^[ \t]*(`{3,}(?=[^`]*$)|~{3,})(.*)$")
_BRACKET_LABEL = re.compile(r"^[ \t]*\[([^\[\]\n]{1,120})\][ \t]*$")
_NON_HEADING_BRACKET = re.compile(r"^(?:csv data|page \d+|table \d+)$", re.IGNORECASE)


@dataclass(frozen=True)
class Heading:
    """A section heading, its character span, and the titles of its parent sections."""

    start: int
    end: int
    title: str
    parents: tuple[str, ...] = ()


@dataclass(frozen=True)
class ContextualChunk:
    """One chunk paired with its section path and its search text."""

    chunk: TextChunk
    heading: str | None
    search_text: str


def _clean_line(text: str) -> str:
    return " ".join(text.split())


def _fenced_blocks(lines: Sequence[str]) -> dict[int, int]:
    """
    Map each opening code fence line to the line of its matching closing fence.

    A fence is closed by a line holding only the same character, at least as
    many times. A fence that is never closed is left out, so one stray marker
    does not hide every later heading in the document.
    """
    blocks: dict[int, int] = {}
    fences = [(i, m) for i, line in enumerate(lines) if (m := _FENCE.match(line))]
    # Shortest fence of each kind known to have no closer in the rest of the text.
    unclosed: dict[str, int] = {}
    pos = 0
    while pos < len(fences):
        start, opening = fences[pos]
        char, length = opening.group(1)[0], len(opening.group(1))
        pos += 1
        if length >= unclosed.get(char, length + 1):
            continue
        for later in range(pos, len(fences)):
            end, closing = fences[later]
            marker = closing.group(1)
            if marker[0] == char and len(marker) >= length and not closing.group(2).strip():
                blocks[start] = end
                pos = later + 1
                break
        else:
            unclosed[char] = length
    return blocks


def section_path(titles: Sequence[str]) -> str:
    """
    Join heading titles, outermost first, into ``"Germany > Refunds"``.

    Paths longer than ``MAX_SECTION_PATH_CHARS`` lose whole titles from the
    left, because the nearest heading says most about the passage.
    """
    kept = list(titles)
    while len(kept) > 1 and len(SECTION_SEPARATOR.join(kept)) > MAX_SECTION_PATH_CHARS:
        kept.pop(0)
    return SECTION_SEPARATOR.join(kept)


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
    paragraphs are not treated as headings. Lines inside a closed code fence
    (three or more backticks or tildes) are ignored too, so a ``# comment`` in
    a code example is not treated as a heading.
    """
    return [heading for heading in _section_boundaries(text) if heading.title]


def _section_boundaries(text: str) -> list[Heading]:
    """Include unnamed boundaries so position lookup cannot reuse a stale label."""
    if not text:
        return []

    raw_lines = text.splitlines(keepends=True)
    offsets: list[int] = []
    pos = 0
    for raw in raw_lines:
        offsets.append(pos)
        pos += len(raw)

    lines = [raw.rstrip("\r\n") for raw in raw_lines]
    fenced = _fenced_blocks(lines)
    headings: list[Heading] = []
    open_sections: list[tuple[int, str]] = []  # (level, title), outermost first
    i = 0
    n = len(lines)

    def leave_sections(level: int) -> None:
        while open_sections and open_sections[-1][0] >= level:
            open_sections.pop()

    def add_heading(start: int, end: int, title: str, level: int) -> None:
        leave_sections(level)
        if len(title) > MAX_HEADING_CHARS:
            headings.append(Heading(start=start, end=end, title=""))
            return
        parents = tuple(parent for _, parent in open_sections)
        headings.append(Heading(start=start, end=end, title=title, parents=parents))
        open_sections.append((level, title))

    while i < n:
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            i += 1
            continue

        if i in fenced:
            i = fenced[i] + 1
            continue

        lead = len(line) - len(line.lstrip(" \t"))
        line_start = offsets[i] + lead
        line_end = offsets[i] + len(line)

        # 1. ATX heading (# ..., ## ..., as in Markdown and parsed DOCX)
        atx = _ATX_HEADING.match(line)
        if atx:
            title = _clean_line(atx.group(2))
            level = len(atx.group(1))
            if title:
                add_heading(line_start, line_end, title, level)
            i += 1
            continue

        # 2. XLSX sheet header: [Sheet Name] followed by Columns: ...
        bracket = _BRACKET_LABEL.match(line)
        if bracket and i + 1 < n and lines[i + 1].lstrip().startswith("Columns: "):
            title = _clean_line(bracket.group(1))
            if title and len(title) <= MAX_HEADING_CHARS and not _NON_HEADING_BRACKET.match(title):
                add_heading(line_start, line_end, title, level=1)
            i += 1
            continue

        # 3. Setext heading: standalone title line underlined with === or ---
        if (
            i + 1 < n
            and (i == 0 or not lines[i - 1].strip())
            and _SETEXT_UNDERLINE.match(lines[i + 1])
            and not _HORIZONTAL_RULE.match(line)
            and not stripped.startswith(("- ", "* ", "+ ", "|", "[", ">", "```", "~~~"))
        ):
            title = _clean_line(stripped)
            if title:
                underline_end = offsets[i + 1] + len(lines[i + 1])
                level = 1 if lines[i + 1].lstrip().startswith("=") else 2
                add_heading(line_start, underline_end, title, level)
                i += 2
                continue

        i += 1

    return headings


def chunk_headings(
    text: str,
    chunks: Sequence[TextChunk],
    chunk_overlap: int | None = None,
    *,
    include_parents: bool = True,
) -> list[str | None]:
    """
    Return the section path (``"Germany > Refunds"``) for each chunk in ``chunks``.

    If a chunk begins directly with a heading line, only the parent sections
    are returned (``"Germany"``), or ``None`` if there are none, because the
    heading itself is already at the top of the chunk. If overlap cuts into the
    middle of a heading or a chunk starts later in a section, the path includes
    that heading so search still sees it.

    ``include_parents=False`` returns only the nearest heading. The app always
    uses the full path; ``rag_eval`` compares the two.
    """
    headings = _section_boundaries(text)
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
        if idx < 0 or not headings[idx].title:
            result.append(None)
            continue
        titles = headings[idx].parents if include_parents else ()
        if headings[idx].start < start:
            titles += (headings[idx].title,)
        result.append(section_path(titles) or None)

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
    """Attach section path and search text to each chunk of ``text``."""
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
