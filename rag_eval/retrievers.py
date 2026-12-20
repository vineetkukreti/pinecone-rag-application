"""Offline retrievers used to benchmark retrieval strategy on the eval set.

Any callable ``retrieve(query, k) -> list[chunk_id]`` can be evaluated, so the
live Pinecone/Cohere pipeline can be plugged in with a thin adapter. The
offline ones below need no network access:

* BM25 (Robertson & Zaragoza, 2009) with k1=1.5, b=0.75
* TF-IDF cosine (a cheap stand-in for a dense retriever in CI)
* Hybrid via Reciprocal Rank Fusion (Cormack et al., SIGIR 2009), k=60
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Sequence

from rag_eval.metrics import tokenize

Retriever = Callable[[str, int], list[str]]


class BM25Retriever:
    def __init__(self, ids: Sequence[str], texts: Sequence[str], k1: float = 1.5, b: float = 0.75):
        self.ids = list(ids)
        self.docs = [Counter(tokenize(t)) for t in texts]
        self.lens = [sum(d.values()) for d in self.docs]
        self.avgdl = (sum(self.lens) / len(self.lens)) if self.lens else 0.0
        self.k1, self.b = k1, b
        df: Counter[str] = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def score(self, query: str) -> list[float]:
        q = tokenize(query)
        out = []
        for d, dl in zip(self.docs, self.lens):
            s = 0.0
            for t in q:
                tf = d.get(t, 0)
                if tf:
                    denom = tf + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1))
                    s += self.idf[t] * tf * (self.k1 + 1) / denom
            out.append(s)
        return out

    def __call__(self, query: str, k: int) -> list[str]:
        return _top_k(self.ids, self.score(query), k)


class TfidfRetriever:
    def __init__(self, ids: Sequence[str], texts: Sequence[str]):
        self.ids = list(ids)
        tfs = [Counter(tokenize(t)) for t in texts]
        df: Counter[str] = Counter()
        for tf in tfs:
            df.update(tf.keys())
        n = len(tfs)
        self.idf = {t: math.log((1 + n) / (1 + f)) + 1 for t, f in df.items()}
        self.vecs = [self._norm({t: c * self.idf[t] for t, c in tf.items()}) for tf in tfs]

    @staticmethod
    def _norm(v: dict[str, float]) -> dict[str, float]:
        n = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / n for t, x in v.items()}

    def __call__(self, query: str, k: int) -> list[str]:
        qv = self._norm({t: c * self.idf.get(t, 0.0) for t, c in Counter(tokenize(query)).items()})
        scores = [sum(w * dv.get(t, 0.0) for t, w in qv.items()) for dv in self.vecs]
        return _top_k(self.ids, scores, k)


def reciprocal_rank_fusion(retrievers: Sequence[Retriever], depth: int = 20, rrf_k: int = 60) -> Retriever:
    def fused(query: str, k: int) -> list[str]:
        scores: dict[str, float] = {}
        for r in retrievers:
            for rank, doc in enumerate(r(query, depth), start=1):
                scores[doc] = scores.get(doc, 0.0) + 1.0 / (rrf_k + rank)
        return [d for d, _ in sorted(scores.items(), key=lambda x: (-x[1], x[0]))][:k]

    return fused


def _top_k(ids: list[str], scores: list[float], k: int) -> list[str]:
    ranked = sorted(zip(ids, scores), key=lambda x: (-x[1], x[0]))
    return [i for i, s in ranked if s > 0][:k]
