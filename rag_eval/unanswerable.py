"""Unanswerable questions and the score threshold: does the pipeline know when to refuse?

Unanswerable questions are made by deleting the gold documents of some cities
while keeping their questions. Two conditions are compared:

* ``look-alike kept``: the "Annex Point" near-duplicate that names the same
  city stays in the index, so a tempting but wrong document is available.
* ``look-alike removed``: nothing about the city is left.

The gate mirrors ``app.services.chat_service``: hits scoring below the threshold
are dropped, and if none remain the question is refused without calling a reader.

Usage:  python -m rag_eval.unanswerable [--draws 10] [--k 3]
        python -m rag_eval.unanswerable --curve tfidf --thresholds 0,0.5,0.6,0.7
"""

from __future__ import annotations

import argparse
import random
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from rag_eval import metrics
from rag_eval.corpus import EvalQuery, build_facts, build_hard_corpus, distractor_id, doc_id
from rag_eval.retrievers import (
    BM25Retriever,
    Reader,
    RRFHybridRetriever,
    ScoredHit,
    ScoredRetriever,
    TfidfCosineRetriever,
    extractive_reader,
)
from rag_eval.run import DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP, chunk_corpus


@dataclass(frozen=True)
class UnanswerableSplit:
    docs: dict[str, str]
    answerable: list[EvalQuery]
    unanswerable: list[EvalQuery]


@dataclass(frozen=True)
class Case:
    """One question with its retrieved hits, so thresholds can be swept cheaply."""

    query: EvalQuery
    answerable: bool
    hits: list[ScoredHit]

    @property
    def top_score(self) -> float:
        return max((score for _, _, score in self.hits), default=0.0)


@dataclass(frozen=True)
class GateResult:
    threshold: float
    false_answer_rate: float  # unanswerable questions that got an answer
    false_refusal_rate: float  # answerable questions that were refused
    answer_accuracy: float  # answerable questions answered correctly


def remove_evidence(n_removed: int = 20, seed: int = 0, keep_lookalikes: bool = True) -> UnanswerableSplit:
    """Delete the gold documents of ``n_removed`` random cities from the hard corpus.

    Raises ``ValueError`` if a removed answer still appears anywhere in the
    remaining documents, since that question might still be answerable.
    """
    docs, queries = build_hard_corpus()
    facts = build_facts()
    if not 0 < n_removed < len(facts):
        raise ValueError(f"n_removed must be between 1 and {len(facts) - 1}")
    removed = random.Random(seed).sample(facts, n_removed)
    gone = {doc_id(f) for f in removed}
    dropped = gone if keep_lookalikes else gone | {distractor_id(f) for f in removed}
    kept = {d: t for d, t in docs.items() if d not in dropped}
    unanswerable = [q for q in queries if q.gold_doc_id in gone]
    check_no_leak(kept, unanswerable)
    return UnanswerableSplit(kept, [q for q in queries if q.gold_doc_id not in gone], unanswerable)


def check_no_leak(docs: dict[str, str], unanswerable: list[EvalQuery]) -> None:
    vocab = {t for text in docs.values() for t in metrics.tokenize(text)}
    leaked = [q.question for q in unanswerable if q.answer.lower() in vocab]
    if leaked:
        raise ValueError(f"gold answer still present in the corpus for: {leaked}")


def collect(split: UnanswerableSplit, retriever: ScoredRetriever, k: int) -> list[Case]:
    return [
        Case(q, answerable, retriever.search(q.question, k))
        for answerable, qs in ((True, split.answerable), (False, split.unanswerable))
        for q in qs
    ]


def gated_answer(case: Case, threshold: float, reader: Reader = extractive_reader) -> str:
    """Answer from the hits at or above ``threshold``; empty string means refused."""
    contexts = [text for _, text, score in case.hits if score >= threshold]
    return reader(case.query.question, contexts) if contexts else ""


def evaluate_gate(cases: Sequence[Case], threshold: float, reader: Reader = extractive_reader) -> GateResult:
    ans = [(c, gated_answer(c, threshold, reader)) for c in cases if c.answerable]
    unans = [gated_answer(c, threshold, reader) for c in cases if not c.answerable]
    if not ans or not unans:
        raise ValueError("need both answerable and unanswerable cases")
    return GateResult(
        threshold,
        sum(bool(a) for a in unans) / len(unans),
        sum(not a for _, a in ans) / len(ans),
        sum(metrics.answer_correct(a, c.query.answer) for c, a in ans) / len(ans),
    )


def auroc(cases: Sequence[Case]) -> float:
    """Probability that an answerable question's top score beats an unanswerable
    one's (ties count half). 0.5 means that the score carries no signal."""
    pos = [c.top_score for c in cases if c.answerable]
    neg = [c.top_score for c in cases if not c.answerable]
    if not pos or not neg:
        raise ValueError("need both answerable and unanswerable cases")
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def choose_threshold(cases: Sequence[Case]) -> float:
    """Threshold minimising false-answer rate + false-refusal rate (Youden's J, 1950).

    Candidates are 0 (gate off) and the midpoints between observed top scores.
    Ties go to the lowest threshold, so the gate is only raised if that helps.
    """
    scores = sorted({c.top_score for c in cases})
    candidates = [0.0] + [(a + b) / 2 for a, b in zip(scores, scores[1:])]

    def cost(t: float) -> float:
        r = evaluate_gate(cases, t)
        return r.false_answer_rate + r.false_refusal_rate

    return min(candidates, key=lambda t: (cost(t), t))


def split_by_city(cases: Sequence[Case], seed: int) -> tuple[list[Case], list[Case]]:
    """Halve the cities of each class into (tuning, held-out). Both questions
    about a city stay on the same side."""
    tuning_ids: set[str] = set()
    rng = random.Random(seed)
    for answerable in (True, False):
        ids = sorted({c.query.gold_doc_id for c in cases if c.answerable is answerable})
        tuning_ids |= set(rng.sample(ids, len(ids) // 2))
    return (
        [c for c in cases if c.query.gold_doc_id in tuning_ids],
        [c for c in cases if c.query.gold_doc_id not in tuning_ids],
    )


def _hybrid(chunks: dict[str, str]) -> ScoredRetriever:
    return RRFHybridRetriever([BM25Retriever(chunks), TfidfCosineRetriever(chunks)])


class HybridTfidfGate(ScoredRetriever):
    """Return the top fused hits in rank order with per-chunk cosine scores."""

    def __init__(self, chunks: dict[str, str]) -> None:
        self.tfidf = TfidfCosineRetriever(chunks)
        self.hybrid = RRFHybridRetriever([BM25Retriever(chunks), self.tfidf])

    def search(self, query: str, k: int) -> list[ScoredHit]:
        ranked = self.hybrid.search(query, k)
        scores = {cid: score for cid, _, score in self.tfidf.search(query, len(self.tfidf.ids))}
        return [(cid, text, scores.get(cid, 0.0)) for cid, text, _ in ranked]


RETRIEVERS: dict[str, tuple[str, Callable[[dict[str, str]], ScoredRetriever]]] = {
    "bm25": ("BM25", BM25Retriever),
    "tfidf": ("TF-IDF cosine", TfidfCosineRetriever),
    "hybrid": ("Hybrid RRF", _hybrid),
    "hybrid-tfidf": ("Hybrid RRF / TF-IDF gate", HybridTfidfGate),
}


def _cases_per_draw(name: str, keep_lookalikes: bool, draws: int, k: int) -> list[list[Case]]:
    out = []
    for seed in range(draws):
        split = remove_evidence(seed=seed, keep_lookalikes=keep_lookalikes)
        chunks = chunk_corpus(split.docs, DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP)
        out.append(collect(split, RETRIEVERS[name][1](chunks), k))
    return out


def summary_table(draws: int, k: int) -> str:
    """Mean over ``draws`` random removals. The threshold is tuned on half the
    cities and all rates come from the other half."""
    lines = [
        "| Retriever | Look-alike | AUROC | False answers, no gate | False answers, tuned gate "
        "| Refused, answerable | Correct, answerable | Wrong, answerable | Refused, unanswerable |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for keep in (False, True):
        for name, (label, _) in RETRIEVERS.items():
            rows = []
            for seed, cases in enumerate(_cases_per_draw(name, keep, draws, k)):
                tuning, held_out = split_by_city(cases, seed)
                gated = evaluate_gate(held_out, choose_threshold(tuning))
                rows.append((
                    auroc(held_out),
                    evaluate_gate(held_out, 0.0).false_answer_rate,
                    gated.false_answer_rate,
                    gated.false_refusal_rate,
                    gated.answer_accuracy,
                    max(0.0, 1 - (gated.false_refusal_rate + gated.answer_accuracy)),
                    1 - gated.false_answer_rate,
                ))
            means = [sum(col) / len(rows) for col in zip(*rows)]
            cells = " | ".join(f"{m:.3f}" for m in means)
            lines.append(f"| {label} | {'kept' if keep else 'removed'} | {cells} |")
    return "\n".join(lines)


def curve_table(name: str, thresholds: Sequence[float], draws: int, k: int) -> str:
    """Rates at each threshold, pooled over draws, with look-alikes kept."""
    cases = [c for draw in _cases_per_draw(name, True, draws, k) for c in draw]
    lines = [
        f"| Threshold ({RETRIEVERS[name][0]}) | False answers | False refusals | Answer accuracy |",
        "|---|---|---|---|",
    ]
    for t in thresholds:
        r = evaluate_gate(cases, t)
        lines.append(
            f"| {t:g} | {r.false_answer_rate:.3f} | {r.false_refusal_rate:.3f} | {r.answer_accuracy:.3f} |"
        )
    return "\n".join(lines)


def _positive_int(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return n


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--draws", type=_positive_int, default=10, help="random choices of removed cities")
    p.add_argument("--k", type=_positive_int, default=3)
    p.add_argument("--curve", choices=sorted(RETRIEVERS), help="print a threshold sweep for one retriever")
    p.add_argument("--thresholds", default="0,0.1,0.5,0.6,0.62,0.64,0.66,0.7,0.8",
                   help="comma-separated, on the chosen retriever's own score scale")
    a = p.parse_args(argv)
    if a.curve:
        print(curve_table(a.curve, [float(t) for t in a.thresholds.split(",")], a.draws, a.k))
    else:
        print(summary_table(a.draws, a.k))
    return 0


if __name__ == "__main__":
    sys.exit(main())
