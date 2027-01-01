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


ScoredHit = tuple[str, str, float]


class ScoredRetriever:
    """Base for retrievers that expose the score behind each hit.

    Scores are only comparable within one retriever: BM25 is unbounded, cosine
    is in [0, 1], and RRF depends on ranks alone.
    """

    def search(self, query: str, k: int) -> list[ScoredHit]:
        """Return up to ``k`` (chunk_id, text, score) hits, best first."""
        raise NotImplementedError

    def __call__(self, query: str, k: int) -> list[tuple[str, str]]:
        return [(cid, text) for cid, text, _ in self.search(query, k)]


class BM25Retriever(ScoredRetriever):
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

    def search(self, query: str, k: int) -> list[ScoredHit]:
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
        return [(self.ids[i], self.texts[self.ids[i]], s) for s, i in scores[:k] if s > 0]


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


class TfidfCosineRetriever(ScoredRetriever):
    """Offline dense-retrieval stand-in: cosine over L2-normalised TF-IDF vectors
    of word unigrams plus character 4-grams (Salton & Buckley, 1988).

    It is not a learned embedding model. It exists so the strategy sweep can
    compare a vector-similarity ranker against BM25 without paid APIs.
    """

    def __init__(self, chunks: dict[str, str], char_n: int = 4) -> None:
        self.ids = list(chunks)
        self.texts = chunks
        self.char_n = char_n
        feats = [self._features(chunks[i]) for i in self.ids]
        df: Counter[str] = Counter()
        for f in feats:
            df.update(f.keys())
        n = len(self.ids)
        self.idf = {t: math.log((1 + n) / (1 + d)) + 1 for t, d in df.items()}
        # Feature -> [(chunk position, weight)], so a search only visits chunks
        # that share a feature with the query.
        self.postings: dict[str, list[tuple[int, float]]] = {}
        for i, f in enumerate(feats):
            for t, w in self._vector(f).items():
                self.postings.setdefault(t, []).append((i, w))

    def _features(self, text: str) -> Counter[str]:
        toks = tokenize(text)
        feats: Counter[str] = Counter(f"w:{t}" for t in toks)
        for t in toks:
            padded = f"#{t}#"
            for i in range(max(len(padded) - self.char_n + 1, 1)):
                feats[f"c:{padded[i:i + self.char_n]}"] += 1
        return feats

    def _vector(self, feats: Counter[str]) -> dict[str, float]:
        v = {t: c * self.idf.get(t, 0.0) for t, c in feats.items() if t in self.idf}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / norm for t, x in v.items()}

    def search(self, query: str, k: int) -> list[ScoredHit]:
        q = self._vector(self._features(query))
        products: dict[int, list[float]] = {}
        for t, w in q.items():
            for i, v in self.postings[t]:
                products.setdefault(i, []).append(w * v)
        scores = [(sum(p), i) for i, p in products.items()]
        scores.sort(key=lambda x: (-x[0], x[1]))
        return [(self.ids[i], self.texts[self.ids[i]], s) for s, i in scores[:k] if s > 0]


class RRFHybridRetriever(ScoredRetriever):
    """Hybrid retrieval via Reciprocal Rank Fusion (Cormack, Clarke & Buettcher,
    SIGIR 2009): score(d) = sum_r 1 / (rrf_k + rank_r(d)), with rank starting at 1.

    Ties go to the retriever listed first. With two retrievers this matters: if
    they swap their top two chunks, both chunks score the same, so the first
    retriever alone decides which one ranks first.
    """

    def __init__(self, retrievers: list[Retriever], rrf_k: int = 60, depth: int = 20) -> None:
        self.retrievers, self.rrf_k, self.depth = retrievers, rrf_k, depth

    def search(self, query: str, k: int) -> list[ScoredHit]:
        return self.rank_candidates(query, k)[:k]

    def rank_candidates(self, query: str, k: int) -> list[ScoredHit]:
        """Keep the full fused ranking for the same candidate pool as search(k)."""
        scores: dict[str, float] = {}
        texts: dict[str, str] = {}
        order: dict[str, int] = {}
        for r in self.retrievers:
            for rank, (cid, text) in enumerate(r(query, max(self.depth, k)), start=1):
                scores[cid] = scores.get(cid, 0.0) + 1.0 / (self.rrf_k + rank)
                texts[cid] = text
                order.setdefault(cid, len(order))
        ranked = sorted(scores, key=lambda c: (-scores[c], order[c]))
        return [(c, texts[c], scores[c]) for c in ranked]
