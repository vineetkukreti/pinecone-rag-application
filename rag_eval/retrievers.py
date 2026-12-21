"""Offline retrievers and an extractive reader used by the harness.

The production stack (OpenAI embeddings + Pinecone + Cohere) needs paid APIs,
so the harness ships deterministic baselines and accepts any callable with the
``Retriever`` signature, letting the real pipeline be plugged in later.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Callable, Protocol

from rag_eval.metrics import content_tokens, tokenize


class Retriever(Protocol):
    def __call__(self, query: str, k: int) -> list[tuple[str, str]]:
        """Return up to ``k`` (chunk_id, text) pairs, best first."""


class BM25Retriever:
    """Okapi BM25 (Robertson & Zaragoza, 2009) over pre-chunked text."""

    def __init__(self, chunks: dict[str, str], k1: float = 1.5, b: float = 0.75) -> None:
        self.ids = list(chunks)
        self.texts = chunks
        self.tfs = [Counter(tokenize(chunks[i])) for i in self.ids]
        self.lens = [sum(tf.values()) for tf in self.tfs]
        self.avgdl = sum(self.lens) / max(len(self.lens), 1)
        df: Counter[str] = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        n = len(self.ids)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}
        self.k1, self.b = k1, b

    def __call__(self, query: str, k: int) -> list[tuple[str, str]]:
        q = tokenize(query)
        scores = []
        for idx, tf in enumerate(self.tfs):
            s = 0.0
            for t in q:
                f = tf.get(t, 0)
                if f:
                    norm = f + self.k1 * (1 - self.b + self.b * self.lens[idx] / self.avgdl)
                    s += self.idf[t] * f * (self.k1 + 1) / norm
            scores.append((s, idx))
        scores.sort(key=lambda x: (-x[0], x[1]))
        return [(self.ids[i], self.texts[self.ids[i]]) for s, i in scores[:k] if s > 0]


def no_context_retriever(query: str, k: int) -> list[tuple[str, str]]:
    """Ablation: retrieve nothing (tests what the reader does without context)."""
    return []


def extractive_reader(question: str, contexts: list[str]) -> str:
    """Return the context sentence with the most question-token overlap.

    A deterministic stand-in for the LLM so the harness runs offline. Returns
    an explicit abstention when there is no context.
    """
    q = content_tokens(question)
    best, best_score = "", 0
    for ctx in contexts:
        for sent in re.split(r"(?<=[.!?])\s+", ctx.strip()):
            score = len(q & content_tokens(sent))
            if score > best_score:
                best, best_score = sent, score
    return best or ""


Reader = Callable[[str, list[str]], str]
