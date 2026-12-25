"""
Text chunking service — splits extracted text into semantic chunks.

Uses a recursive character text splitter that preserves paragraph and sentence
boundaries for better semantic coherence in embeddings.
"""

import logging
import re
from dataclasses import dataclass

from app.config import settings

logger = logging.getLogger(__name__)

# Separators ordered by priority — we try to split on larger boundaries first
DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", ", ", " ", ""]


@dataclass
class TextChunk:
    """Represents a single chunk of text with its index."""

    index: int
    text: str
    char_count: int


def chunk_text(
    text: str,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[TextChunk]:
    """
    Split text into overlapping chunks using recursive character splitting.

    The algorithm tries to split on the largest semantic boundary first
    (paragraphs → lines → sentences → clauses → words → characters), creating
    chunks that respect natural text structure.

    Guarantees:
        * No chunk is longer than ``chunk_size``, overlap included.
        * Every chunk is an exact slice of ``text`` (outer whitespace trimmed),
          so punctuation and line breaks at boundaries are kept.
        * Only whitespace can be missing from the chunks taken together.

    To leave room for the overlap, each chunk of a split text adds at most
    ``chunk_size - chunk_overlap`` new characters.

    Args:
        text: The full text to split into chunks.
        chunk_size: Maximum characters per chunk. Defaults to config value.
        chunk_overlap: Maximum characters repeated from the previous chunk.
            Defaults to config value; 0 disables overlap.

    Returns:
        List of TextChunk objects, indexed consecutively from 0.

    Raises:
        ValueError: If not ``0 <= chunk_overlap < chunk_size``.
    """
    if chunk_size is None:
        chunk_size = settings.chunk_size
    if chunk_overlap is None:
        chunk_overlap = settings.chunk_overlap
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError(
            f"need 0 <= chunk_overlap < chunk_size, "
            f"got chunk_overlap={chunk_overlap}, chunk_size={chunk_size}"
        )

    if not text or not text.strip():
        return []

    # If the text is smaller than chunk size, return as single chunk
    if len(text) <= chunk_size:
        return [TextChunk(index=0, text=text.strip(), char_count=len(text.strip()))]

    pieces = _recursive_split(text, DEFAULT_SEPARATORS, chunk_size - chunk_overlap)

    result: list[TextChunk] = []
    previous = ""
    for piece in pieces:
        # A whitespace-only piece would yield a chunk that only repeats overlap.
        # Keep it in ``previous`` so the next overlap still matches the source.
        if not piece.strip():
            previous += piece
            continue
        content = (_overlap_tail(previous, chunk_overlap) + piece).strip()
        result.append(TextChunk(index=len(result), text=content, char_count=len(content)))
        previous = piece

    logger.info(
        f"Split text ({len(text)} chars) into {len(result)} chunks "
        f"(size={chunk_size}, overlap={chunk_overlap})"
    )
    return result


def _recursive_split(
    text: str,
    separators: list[str],
    max_len: int,
) -> list[str]:
    """
    Recursively split text using a hierarchy of separators, losing nothing.

    Each separator stays at the end of the piece before it, so joining the
    pieces gives back ``text`` exactly.

    Args:
        text: Text to split.
        separators: Ordered list of separators to try, ending with "".
        max_len: Maximum length of each piece, not counting trailing whitespace.

    Returns:
        List of consecutive pieces of ``text``.
    """
    if _fits(text, max_len):
        return [text] if text else []

    separator, *finer = separators
    if separator == "":
        # Last resort: hard split by character count
        return [text[i : i + max_len] for i in range(0, len(text), max_len)]
    if separator not in text:
        return _recursive_split(text, finer, max_len)

    *head, last = text.split(separator)
    result = []
    current = ""
    for part in [h + separator for h in head] + [last]:
        if _fits(current + part, max_len):
            current += part
            continue
        # Current piece is full — save it
        if current:
            result.append(current)
        if _fits(part, max_len):
            current = part
        else:
            # This part alone is too large, split it further
            result.extend(_recursive_split(part, finer, max_len))
            current = ""
    if current:
        result.append(current)
    return result


def _fits(text: str, max_len: int) -> bool:
    """Trailing whitespace is trimmed from chunks, so it does not count."""
    return len(text.rstrip()) <= max_len


def _overlap_tail(previous: str, overlap: int) -> str:
    """
    Return at most the last ``overlap`` characters of the previous piece.

    The tail starts at a word boundary. Text without any whitespace (such as
    Chinese or a long token) has none, so there the cut is by character.
    """
    if overlap == 0:
        return ""
    if len(previous) <= overlap:
        return previous
    tail = previous[-overlap:]
    if previous[-overlap - 1].isspace():
        return tail
    boundary = re.search(r"\s+", tail)
    return tail[boundary.end():] if boundary else tail
