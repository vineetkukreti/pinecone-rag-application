"""Retrieval and generation metrics. Pure functions, no network calls."""

from __future__ import annotations

import re

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = {
    "the", "a", "an", "of", "is", "in", "on", "and", "to", "it", "was", "what",
    "which", "year", "its", "at", "by", "for", "as", "that", "this", "be",
}


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def content_tokens(text: str) -> set[str]:
    return {t for t in tokenize(text) if t not in _STOP}


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Fraction of relevant ids found in the top-k retrieved ids."""
    if not relevant:
        raise ValueError("relevant set must be non-empty")
    return len(set(retrieved[:k]) & relevant) / len(relevant)


def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    for rank, rid in enumerate(retrieved, start=1):
        if rid in relevant:
            return 1.0 / rank
    return 0.0


def context_precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Fraction of the top-k retrieved ids that are relevant."""
    top = retrieved[:k]
    if not top:
        return 0.0
    return sum(1 for r in top if r in relevant) / len(top)


def answer_chunk_hit_at_k(
    hits: list[tuple[str, str]], gold_doc_id: str, gold_answer: str, k: int
) -> float:
    """Chunk-level relevance: 1.0 if a top-k chunk is from the gold document
    *and* contains the gold answer token, else 0.0.

    Document-level recall counts any chunk of the gold document as a hit, even
    one that cannot answer the question. Labelling relevance by answer-bearing
    chunk (derived exactly from the fact table, no judge) closes that gap.
    """
    for cid, text in hits[:k]:
        if cid.split("#")[0] == gold_doc_id and gold_answer.lower() in tokenize(text):
            return 1.0
    return 0.0


def faithfulness(answer: str, contexts: list[str]) -> float:
    """Lexical faithfulness proxy: share of answer sentences fully supported.

    A sentence is supported when every content token (including numbers)
    appears in the retrieved context. This is a cheap, deterministic proxy,
    not an LLM judge; it is strict on numbers, which is what catches
    plausible-but-wrong values. An empty answer scores 1.0 (no claims made).
    """
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", answer.strip()) if content_tokens(s)]
    if not sentences:
        return 1.0
    ctx = set()
    for c in contexts:
        ctx |= content_tokens(c)
    supported = sum(1 for s in sentences if content_tokens(s) <= ctx)
    return supported / len(sentences)


def answer_correct(answer: str, gold: str) -> bool:
    """Exact-match check: the gold value appears as a token in the answer."""
    return gold.lower() in tokenize(answer)
