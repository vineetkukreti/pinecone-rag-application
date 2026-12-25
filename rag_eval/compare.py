"""Paired comparison of retrievers, with intervals instead of bare means.

Usage:  python -m rag_eval.compare [--corpus easy|hard] [--k 1] [--chunk-sizes 120 140 160]

Every retriever answers the same questions, so differences are taken per
question. Questions about one document are not independent, so whole documents
are resampled (a cluster bootstrap), not single questions.
"""

from __future__ import annotations

import argparse
import random
import sys
from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from itertools import combinations

from rag_eval.corpus import build_corpus, build_hard_corpus
from rag_eval.retrievers import (
    BM25Retriever,
    RRFHybridRetriever,
    TfidfCosineRetriever,
    extractive_reader,
)
from rag_eval.run import DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP, chunk_corpus, score_queries

METRICS = {"recall_at_k": "Recall@{k}", "mrr": "MRR", "answer_accuracy": "Answer accuracy"}
_EPS = 1e-9


@dataclass(frozen=True)
class PairedDiff:
    """Mean of ``a - b`` over questions, with its uncertainty."""

    mean: float
    low: float
    high: float
    p_value: float
    wins: int    # clusters where a scores higher in total
    losses: int  # clusters where b scores higher in total
    ties: int
    confidence: float

    @property
    def separated(self) -> bool:
        """True only if the interval excludes zero and the sign-flip test agrees.

        The bootstrap alone is too lenient when few clusters differ: four
        clusters out of 50, all in one direction, already exclude zero at 95%,
        while the exact two-sided sign-flip p-value is 2/2**4 = 0.125.
        """
        excludes_zero = self.low > _EPS or self.high < -_EPS
        return excludes_zero and self.p_value < 1 - self.confidence


def paired_diff(
    a: Sequence[float],
    b: Sequence[float],
    clusters: Sequence[Hashable],
    *,
    confidence: float = 0.95,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> PairedDiff:
    """Compare two score lists for the same questions.

    The interval is a percentile bootstrap over clusters (Efron & Tibshirani,
    1993). The two-sided p-value comes from randomly flipping the sign of each
    cluster's difference, which is valid if a and b are interchangeable under
    the null. Neither is corrected for multiple comparisons.
    """
    if not len(a) == len(b) == len(clusters):
        raise ValueError("a, b and clusters must have the same length")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    if n_resamples < 1:
        raise ValueError("n_resamples must be positive")

    totals: dict[Hashable, tuple[float, int]] = {}
    for x, y, c in zip(a, b, clusters):
        total, size = totals.get(c, (0.0, 0))
        totals[c] = (total + x - y, size + 1)
    if len(totals) < 2:
        raise ValueError("need at least two clusters")

    groups = list(totals.values())
    diffs = [d for d, _ in groups]
    observed = sum(diffs)
    rng = random.Random(seed)

    means = []
    for _ in range(n_resamples):
        sample = rng.choices(groups, k=len(groups))
        means.append(sum(d for d, _ in sample) / sum(n for _, n in sample))
    means.sort()
    tail = int((1 - confidence) / 2 * n_resamples)

    nonzero = [abs(d) for d in diffs if abs(d) > _EPS]
    extreme = 0
    for _ in range(n_resamples):
        bits = rng.getrandbits(len(nonzero)) if nonzero else 0
        flipped = sum(d if bits >> i & 1 else -d for i, d in enumerate(nonzero))
        extreme += abs(flipped) >= abs(observed) - _EPS

    wins = sum(d > _EPS for d in diffs)
    losses = sum(d < -_EPS for d in diffs)
    return PairedDiff(
        mean=observed / len(a),
        low=means[tail],
        high=means[-1 - tail],
        p_value=(extreme + 1) / (n_resamples + 1),
        wins=wins,
        losses=losses,
        ties=len(diffs) - wins - losses,
        confidence=confidence,
    )


@dataclass(frozen=True)
class Row:
    chunk_size: int
    pair: str
    metric: str
    diff: PairedDiff


def compare(
    corpus: str, k: int, chunk_size: int, overlap: int = DEFAULT_OVERLAP, **bootstrap
) -> list[Row]:
    """Compare every pair of retrievers on every metric in ``METRICS``."""
    docs, queries = (build_hard_corpus if corpus == "hard" else build_corpus)()
    chunks = chunk_corpus(docs, chunk_size, overlap)
    bm25, tfidf = BM25Retriever(chunks), TfidfCosineRetriever(chunks)
    # Fusion order is in the label because RRF ties go to the first retriever.
    hybrid = RRFHybridRetriever([bm25, tfidf])
    retrievers = {"BM25": bm25, "TF-IDF": tfidf, "Hybrid RRF (BM25 first)": hybrid}
    scores = {n: score_queries(r, extractive_reader, queries, k) for n, r in retrievers.items()}
    clusters = [q.gold_doc_id for q in queries]
    return [
        Row(chunk_size, f"{a} − {b}", label.format(k=k), paired_diff(
            [getattr(s, field) for s in scores[a]],
            [getattr(s, field) for s in scores[b]],
            clusters,
            **bootstrap,
        ))
        for a, b in combinations(retrievers, 2)
        for field, label in METRICS.items()
    ]


def to_markdown(rows: list[Row], confidence: float) -> str:
    lines = [
        f"| Chunk size | Comparison | Metric | Difference | {confidence * 100:g}% interval "
        "| Cities won / lost / tied | p | Separated? |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        d = r.diff
        p = "<0.001" if d.p_value < 0.001 else f"{d.p_value:.3f}"
        lines.append(
            f"| {r.chunk_size} | {r.pair} | {r.metric} | {d.mean:+.3f} "
            f"| [{d.low:+.3f}, {d.high:+.3f}] | {d.wins} / {d.losses} / {d.ties} "
            f"| {p} | {'yes' if d.separated else 'no'} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--corpus", choices=["easy", "hard"], default="hard")
    p.add_argument("--k", type=int, default=1)
    p.add_argument("--chunk-sizes", type=int, nargs="+", default=[DEFAULT_CHUNK_SIZE])
    p.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    p.add_argument("--confidence", type=float, default=0.95)
    p.add_argument("--resamples", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)

    rows = [
        row
        for size in a.chunk_sizes
        for row in compare(a.corpus, a.k, size, a.overlap, confidence=a.confidence,
                           n_resamples=a.resamples, seed=a.seed)
    ]
    print(to_markdown(rows, a.confidence))
    return 0


if __name__ == "__main__":
    sys.exit(main())
