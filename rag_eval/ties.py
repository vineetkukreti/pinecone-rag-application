"""Audit document recall under alternative orderings of equal-scoring chunks."""

import argparse
from dataclasses import dataclass
from math import comb
from statistics import mean

from rag_eval.corpus import build_hard_corpus
from rag_eval.retrievers import BM25Retriever, RRFHybridRetriever, ScoredHit, TfidfCosineRetriever
from rag_eval.run import DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP, chunk_corpus


@dataclass(frozen=True)
class TieResult:
    observed: bool
    expected: float
    worst: bool
    best: bool


def tie_recall(hits: list[ScoredHit], gold_doc_id: str, k: int) -> TieResult:
    """Use the complete descending ranking, including ties beyond k."""
    if k < 1:
        raise ValueError("k must be positive")

    def relevant(hit: ScoredHit) -> bool:
        return hit[0].split("#", 1)[0] == gold_doc_id

    observed = any(map(relevant, hits[:k]))
    if len(hits) <= k or hits[k - 1][2] != hits[k][2]:
        return TieResult(observed, float(observed), observed, observed)

    cutoff = hits[k - 1][2]
    above = [hit for hit in hits if hit[2] > cutoff]
    if any(map(relevant, above)):
        return TieResult(True, 1.0, True, True)

    tied = [hit for hit in hits if hit[2] == cutoff]
    slots = k - len(above)
    misses = len(tied) - sum(map(relevant, tied))
    # Count subsets without a gold chunk, sampling without replacement.
    total = comb(len(tied), slots)
    expected = (total - comb(misses, slots)) / total
    return TieResult(observed, expected, misses < slots, misses < len(tied))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=1)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    args = parser.parse_args(argv)
    if args.k < 1 or args.chunk_size <= DEFAULT_OVERLAP:
        parser.error(f"k must be positive and chunk size must exceed {DEFAULT_OVERLAP}")

    docs, queries = build_hard_corpus()
    chunks = chunk_corpus(docs, args.chunk_size, DEFAULT_OVERLAP)
    bm25, dense = BM25Retriever(chunks), TfidfCosineRetriever(chunks)
    hybrid = RRFHybridRetriever([bm25, dense])
    print(f"Hard corpus, recall@{args.k}, {len(queries)} questions\n")
    print("| Retriever | Observed | Uniform ties | Worst | Best | Sensitive questions |")
    print("|---|---|---|---|---|---|")
    for name, model in [("BM25", bm25), ("TF-IDF", dense), ("Hybrid", hybrid)]:
        results = []
        for q in queries:
            if isinstance(model, RRFHybridRetriever):
                hits = model.rank_candidates(q.question, args.k)
            else:
                hits = model.search(q.question, len(chunks))
            results.append(tie_recall(hits, q.gold_doc_id, args.k))
        values = [mean(getattr(r, field) for r in results)
                  for field in ("observed", "expected", "worst", "best")]
        sensitive = sum(r.best != r.worst for r in results)
        print(f"| {name} | " + " | ".join(f"{v:.3f}" for v in values) + f" | {sensitive} |")


if __name__ == "__main__":
    main()
