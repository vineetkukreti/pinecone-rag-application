"""Property tests for the production chunker, on seeded random synthetic text."""

import os
import random

import pytest

# app.config validates API keys at import; the chunker never uses them.
os.environ.setdefault("OPENAI_API_KEY", "offline-test")
os.environ.setdefault("PINECONE_API_KEY", "offline-test")

from app.config import settings  # noqa: E402
from app.services.text_chunker import chunk_text  # noqa: E402


def _random_text(rng: random.Random) -> str:
    """Words of varied length joined by every separator the chunker knows, plus
    odd whitespace. Each word character is used once, so slices are easy to locate."""
    letters = map(chr, range(0x4E00, 0x9FFF))
    seps = [" "] * 12 + [", ", ". ", ". ", "\n", "\n\n", "\n\n\n", "   ", "\t"]
    parts = []
    for _ in range(rng.randint(1, 250)):
        length = rng.choice([1, 3, 6, 9, 9, 60 if rng.random() < 0.1 else 5])
        parts += ["".join(next(letters) for _ in range(length)), rng.choice(seps)]
    return "".join(parts)


CASES = [
    (seed, size, overlap)
    for seed in range(25)
    for size, overlap in [(1, 0), (40, 0), (40, 10), (40, 39), (120, 20), (1000, 200)]
]


def _squash(text: str) -> str:
    return "".join(text.split())


@pytest.mark.parametrize("seed,size,overlap", CASES)
def test_chunks_are_bounded_exact_slices_that_cover_the_text(seed, size, overlap):
    text = _random_text(random.Random(seed))
    chunks = chunk_text(text, chunk_size=size, chunk_overlap=overlap)

    assert [c.index for c in chunks] == list(range(len(chunks)))
    end = 0  # end of the previous chunk in the source
    for c in chunks:
        assert 0 < c.char_count == len(c.text) <= size
        # Starts no earlier than the overlap allows and leaves no text behind.
        start = text.find(c.text, max(0, end - overlap))
        assert start != -1, "chunk is not a slice of the source at this position"
        assert not text[end:start].strip(), "text skipped between chunks"
        assert start + len(c.text) > end, "chunk adds nothing new"
        end = start + len(c.text)
    assert not text[end:].strip(), "text lost at the end"


@pytest.mark.parametrize("seed", range(25))
def test_zero_overlap_repeats_nothing(seed):
    text = _random_text(random.Random(seed))
    chunks = chunk_text(text, chunk_size=60, chunk_overlap=0)
    assert _squash("".join(c.text for c in chunks)) == _squash(text)


def test_default_settings_bound_chunk_length():
    text = " ".join(f"Sentence number {i} is here." for i in range(400))
    chunks = chunk_text(text)
    assert len(chunks) > 1
    assert max(c.char_count for c in chunks) <= settings.chunk_size


def test_separators_survive_at_boundaries():
    text = "Alpha one. Beta two. Gamma three. Delta four."
    chunks = [c.text for c in chunk_text(text, chunk_size=21, chunk_overlap=0)]
    assert chunks == ["Alpha one. Beta two.", "Gamma three.", "Delta four."]


def test_overlap_starts_on_a_word_and_keeps_line_breaks():
    text = "aaaa bbbb cccc\n\ndddd eeee ffff"
    chunks = [c.text for c in chunk_text(text, chunk_size=26, chunk_overlap=12)]
    assert chunks == ["aaaa bbbb cccc", "bbbb cccc\n\ndddd eeee ffff"]


def test_text_without_whitespace_overlaps_by_character():
    chunks = [c.text for c in chunk_text("abcdefghij", chunk_size=6, chunk_overlap=2)]
    assert chunks == ["abcd", "cdefgh", "ghij"]


def test_long_whitespace_run_adds_no_duplicate_chunk():
    text = "start" + " " * 500 + "end"
    assert [c.text for c in chunk_text(text, chunk_size=20, chunk_overlap=5)] == ["start", "end"]


def test_overlap_across_a_skipped_blank_piece_matches_the_source():
    text = "aaaa bbbb cccc dddd\n\neeee ffff"
    chunks = [c.text for c in chunk_text(text, chunk_size=16, chunk_overlap=6)]
    assert chunks == ["aaaa bbbb", "bbbb cccc dddd", "dddd\n\neeee ffff"]
    assert all(c in text for c in chunks)


def test_empty_and_short_text():
    assert chunk_text("") == chunk_text(" \n ") == []
    assert [c.text for c in chunk_text("  short  ")] == ["short"]


@pytest.mark.parametrize("size,overlap", [(0, 0), (10, 10), (10, 11), (10, -1)])
def test_invalid_sizes_are_rejected(size, overlap):
    with pytest.raises(ValueError, match="chunk_overlap"):
        chunk_text("some text", chunk_size=size, chunk_overlap=overlap)
