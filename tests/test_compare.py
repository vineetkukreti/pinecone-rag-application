import random

import pytest

from rag_eval.compare import compare, main, paired_diff
from rag_eval.corpus import build_hard_corpus
from rag_eval.retrievers import (
    BM25Retriever,
    RRFHybridRetriever,
    TfidfCosineRetriever,
    extractive_reader,
)
from rag_eval.run import DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP, chunk_corpus, evaluate, score_queries


def one_sided(n_clusters: int, n_different: int):
    """One question per cluster; a beats b on the first ``n_different``."""
    a = [1.0] * n_clusters
    b = [0.0] * n_different + [1.0] * (n_clusters - n_different)
    return a, b, range(n_clusters)


def test_identical_scores_are_not_separated():
    d = paired_diff([1.0, 0.0, 1.0], [1.0, 0.0, 1.0], "xyz", n_resamples=200)
    assert (d.mean, d.low, d.high, d.p_value) == (0.0, 0.0, 0.0, 1.0)
    assert (d.wins, d.losses, d.ties) == (0, 0, 3)
    assert not d.separated


def test_swapping_arguments_mirrors_the_result():
    a, b, c = one_sided(50, 20)
    x, y = paired_diff(a, b, c), paired_diff(b, a, c)
    assert x.separated and y.separated
    assert (x.mean, x.low, x.high) == pytest.approx((-y.mean, -y.high, -y.low), abs=0.03)
    assert (x.wins, x.losses) == (y.losses, y.wins)


def test_few_differing_clusters_need_more_than_the_bootstrap():
    d = paired_diff(*one_sided(50, 4))
    assert d.low > 0  # the interval alone would claim a difference
    assert d.p_value == pytest.approx(2 / 2**4, abs=0.02)
    assert not d.separated


def test_interval_matches_normal_approximation():
    rng = random.Random(1)
    a = [rng.gauss(0.5, 1) for _ in range(400)]
    d = paired_diff(a, [0.0] * 400, range(400))
    mean = sum(a) / 400
    se = (sum((x - mean) ** 2 for x in a) / 400) ** 0.5 / 400**0.5
    assert d.mean == pytest.approx(mean)
    assert d.low == pytest.approx(mean - 1.96 * se, abs=0.015)
    assert d.high == pytest.approx(mean + 1.96 * se, abs=0.015)


def test_repeating_questions_within_a_cluster_adds_no_confidence():
    a, b, _ = one_sided(20, 6)
    clusters = list(range(20))
    once = paired_diff(a, b, clusters)
    repeated = paired_diff(a * 5, b * 5, clusters * 5)
    assert (repeated.low, repeated.high) == pytest.approx((once.low, once.high))
    assert repeated.p_value == once.p_value
    # Treating the repeats as independent questions would shrink the interval.
    naive = paired_diff(a * 5, b * 5, range(100))
    assert naive.high - naive.low < 0.6 * (once.high - once.low)


def test_false_positive_rate_is_controlled():
    rng = random.Random(3)
    hits = 0
    for seed in range(200):
        a = [float(rng.random() < 0.5) for _ in range(40)]
        b = [float(rng.random() < 0.5) for _ in range(40)]
        hits += paired_diff(a, b, range(40), n_resamples=400, seed=seed).separated
    assert hits <= 20  # nominal 5% of 200 is 10


def test_same_seed_same_result():
    args = one_sided(30, 9)
    assert paired_diff(*args, seed=7) == paired_diff(*args, seed=7)


@pytest.mark.parametrize("a, b, clusters, kwargs", [
    ([1.0], [1.0, 0.0], "xy", {}),
    ([1.0, 0.0], [1.0, 0.0], "x", {}),
    ([1.0, 0.0], [1.0, 0.0], "xx", {}),
    ([1.0, 0.0], [1.0, 0.0], "xy", {"confidence": 1.0}),
    ([1.0, 0.0], [1.0, 0.0], "xy", {"n_resamples": 0}),
])
def test_invalid_input_raises(a, b, clusters, kwargs):
    with pytest.raises(ValueError):
        paired_diff(a, b, clusters, **kwargs)


def hard_setup(chunk_size=DEFAULT_CHUNK_SIZE):
    docs, queries = build_hard_corpus()
    chunks = chunk_corpus(docs, chunk_size, DEFAULT_OVERLAP)
    return BM25Retriever(chunks), TfidfCosineRetriever(chunks), queries


@pytest.mark.parametrize("chunk_size, mean, separated", [
    (120, 0.0, False), (140, 0.08, True), (200, 0.03, False),
])
def test_readme_bm25_vs_tfidf_rows(chunk_size, mean, separated):
    rows = compare("hard", 1, chunk_size, n_resamples=2000)
    [d] = [r.diff for r in rows if r.pair == "BM25 − TF-IDF" and r.metric == "Recall@1"]
    assert d.mean == pytest.approx(mean)
    assert d.separated is separated


def test_paired_mean_matches_reported_means():
    bm25, tfidf, queries = hard_setup()
    a, b = (score_queries(r, extractive_reader, queries, 1) for r in (bm25, tfidf))
    d = paired_diff([s.mrr for s in a], [s.mrr for s in b],
                    [q.gold_doc_id for q in queries], n_resamples=10)
    reports = [evaluate("", r, extractive_reader, queries, 1) for r in (bm25, tfidf)]
    assert d.mean == pytest.approx(reports[0].mrr - reports[1].mrr)


@pytest.mark.parametrize("chunk_size", [140, 160, 200])
def test_hybrid_top_hit_is_decided_by_fusion_order(chunk_size):
    """Documented in the README: the hybrid's k=1 score is a tie-break artifact."""
    bm25, tfidf, queries = hard_setup(chunk_size)
    disagreements = 0
    for q in queries:
        b, t = bm25(q.question, 1), tfidf(q.question, 1)
        assert RRFHybridRetriever([bm25, tfidf])(q.question, 1) == b
        assert RRFHybridRetriever([tfidf, bm25])(q.question, 1) == t
        if b != t:
            disagreements += 1
            first, second = RRFHybridRetriever([bm25, tfidf]).search(q.question, 2)
            assert first[2] == pytest.approx(second[2])
    assert disagreements == {140: 8, 160: 50, 200: 3}[chunk_size]


def test_cli_prints_every_pair_and_chunk_size(capsys):
    assert main(["--chunk-sizes", "120", "140", "--resamples", "200"]) == 0
    out = capsys.readouterr().out
    assert out.count("\n") == 2 + 2 * 3 * 3
    assert "| 140 | BM25 − TF-IDF | Recall@1 | +0.080 |" in out
    assert "BM25 − Hybrid RRF (BM25 first)" in out
