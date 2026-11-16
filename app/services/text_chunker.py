"""
Text chunking service — splits extracted text into semantic chunks.

Uses a recursive character text splitter that preserves paragraph and sentence
boundaries for better semantic coherence in embeddings.
"""

import logging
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
    (paragraphs → lines → sentences → words → characters), creating
    chunks that respect natural text structure.

    Args:
        text: The full text to split into chunks.
        chunk_size: Maximum characters per chunk. Defaults to config value.
        chunk_overlap: Number of overlapping characters between chunks.

    Returns:
        List of TextChunk objects with index and text content.
    """
    chunk_size = chunk_size or settings.chunk_size
    chunk_overlap = chunk_overlap or settings.chunk_overlap

    if not text or not text.strip():
        return []

    # If the text is smaller than chunk size, return as single chunk
    if len(text) <= chunk_size:
        return [TextChunk(index=0, text=text.strip(), char_count=len(text.strip()))]

    raw_chunks = _recursive_split(text, DEFAULT_SEPARATORS, chunk_size)

    # Merge small chunks and apply overlap
    merged_chunks = _merge_with_overlap(raw_chunks, chunk_size, chunk_overlap)

    # Build final TextChunk objects
    result = []
    for i, chunk_text_content in enumerate(merged_chunks):
        cleaned = chunk_text_content.strip()
        if cleaned:
            result.append(TextChunk(index=i, text=cleaned, char_count=len(cleaned)))

    logger.info(
        f"Split text ({len(text)} chars) into {len(result)} chunks "
        f"(size={chunk_size}, overlap={chunk_overlap})"
    )
    return result


def _recursive_split(
    text: str,
    separators: list[str],
    chunk_size: int,
) -> list[str]:
    """
    Recursively split text using a hierarchy of separators.

    Tries the first separator; if resulting pieces are still too large,
    recursively applies the next separator to those pieces.

    Args:
        text: Text to split.
        separators: Ordered list of separators to try.
        chunk_size: Maximum size for each resulting piece.

    Returns:
        List of text pieces, each at most chunk_size characters.
    """
    if not text:
        return []

    # Base case: text fits in a single chunk
    if len(text) <= chunk_size:
        return [text]

    # Try each separator
    for i, separator in enumerate(separators):
        if separator == "":
            # Last resort: hard split by character count
            return _hard_split(text, chunk_size)

        if separator not in text:
            continue

        # Split on this separator
        pieces = text.split(separator)
        result = []
        current_piece = ""

        for piece in pieces:
            # Build up pieces that fit within chunk_size
            test_piece = (
                current_piece + separator + piece if current_piece else piece
            )

            if len(test_piece) <= chunk_size:
                current_piece = test_piece
            else:
                # Current piece is full — save it
                if current_piece:
                    result.append(current_piece)

                # If this individual piece is too large, split it further
                if len(piece) > chunk_size:
                    sub_pieces = _recursive_split(
                        piece, separators[i + 1 :], chunk_size
                    )
                    result.extend(sub_pieces)
                    current_piece = ""
                else:
                    current_piece = piece

        if current_piece:
            result.append(current_piece)

        return result

    return [text]


def _hard_split(text: str, chunk_size: int) -> list[str]:
    """Split text into fixed-size pieces as a last resort."""
    return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]


def _merge_with_overlap(
    chunks: list[str],
    chunk_size: int,
    overlap: int,
) -> list[str]:
    """
    Apply overlap between consecutive chunks.

    Each chunk (except the first) begins with the last `overlap` characters
    of the previous chunk, providing context continuity for embeddings.

    Args:
        chunks: List of text chunks.
        chunk_size: Maximum size per chunk (overlap may slightly exceed this).
        overlap: Number of characters to overlap.

    Returns:
        List of chunks with overlap applied.
    """
    if len(chunks) <= 1 or overlap <= 0:
        return chunks

    result = [chunks[0]]

    for i in range(1, len(chunks)):
        prev_chunk = chunks[i - 1]
        current_chunk = chunks[i]

        # Take the last `overlap` characters from the previous chunk
        overlap_text = prev_chunk[-overlap:] if len(prev_chunk) >= overlap else prev_chunk

        # Find a clean break point in the overlap (start of a word)
        clean_start = _find_word_boundary(overlap_text)
        overlap_text = overlap_text[clean_start:]

        merged = overlap_text + " " + current_chunk if overlap_text else current_chunk
        result.append(merged.strip())

    return result


def _find_word_boundary(text: str) -> int:
    """Find the index of the first word boundary (space) in the text."""
    space_index = text.find(" ")
    return space_index + 1 if space_index != -1 else 0
