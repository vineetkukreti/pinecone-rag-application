"""Retrieval and generation metrics.

Retrieval metrics follow standard IR definitions (Manning, Raghavan & Schütze,
*Introduction to Information Retrieval*, 2008, ch. 8): recall@k, precision@k,
reciprocal rank and nDCG@k with binary relevance.

`faithfulness` and `answer_relevancy` here are *lexical proxies* for the
RAGAS-style metrics (Es et al., 2023, arXiv:2309.15217). They are cheap and
deterministic, suitable for CI regression gates, but they are not a
substitute for LLM-judge or human evaluation.
"""

from __future__ import annotations

import math
import re

_STOPWORDS = frozenset(
    "a an the and or of to in on for with by is are was were be been it its this that "
    "as at from what which who how when where why do does did can i you your we our "
    "not no if then than so into about after before".split()
)
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SENT_RE = re.compile(r"(?<=[.!?])\s+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens with stopwords removed."""
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(retrieved[:k]) & relevant) / len(relevant)


def precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    return sum(1 for d in retrieved[:k] if d in relevant) / k


def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    for rank, doc in enumerate(retrieved, start=1):
        if doc in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    dcg = sum(1.0 / math.log2(i + 2) for i, d in enumerate(retrieved[:k]) if d in relevant)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / ideal if ideal else 0.0


def faithfulness(answer: str, contexts: list[str], support_threshold: float = 0.6) -> float:
    """Fraction of answer sentences whose content tokens are mostly found in context.

    An empty answer (or a pure abstention) scores 1.0: it makes no unsupported
    claims. This is exactly why faithfulness must be reported next to
    relevancy and a no-context ablation, never alone.
    """
    sentences = [s for s in _SENT_RE.split(answer.strip()) if tokenize(s)]
    if not sentences:
        return 1.0
    ctx_tokens = set(tokenize(" ".join(contexts)))
    supported = 0
    for sent in sentences:
        toks = tokenize(sent)
        if sum(t in ctx_tokens for t in toks) / len(toks) >= support_threshold:
            supported += 1
    return supported / len(sentences)


def answer_relevancy(question: str, answer: str) -> float:
    """Share of question content tokens addressed by the answer (0..1)."""
    q = set(tokenize(question))
    if not q:
        return 0.0
    return len(q & set(tokenize(answer))) / len(q)


def token_f1(prediction: str, reference: str) -> float:
    """SQuAD-style token F1 (Rajpurkar et al., 2016)."""
    p, r = tokenize(prediction), tokenize(reference)
    if not p or not r:
        return float(p == r)
    common: dict[str, int] = {}
    for t in p:
        common[t] = common.get(t, 0) + 1
    overlap = 0
    for t in r:
        if common.get(t, 0) > 0:
            overlap += 1
            common[t] -= 1
    if overlap == 0:
        return 0.0
    prec, rec = overlap / len(p), overlap / len(r)
    return 2 * prec * rec / (prec + rec)
