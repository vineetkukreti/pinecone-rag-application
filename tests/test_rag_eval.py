import pytest

from rag_eval import metrics
from rag_eval.corpus import build_corpus, build_facts
from rag_eval.retrievers import BM25Retriever, extractive_reader, no_context_retriever
from rag_eval.run import chunk_corpus, evaluate, main


def test_recall_mrr_precision():
    ret = ["a", "b", "c"]
    assert metrics.recall_at_k(ret, {"b", "z"}, 2) == 0.5
    assert metrics.recall_at_k(ret, {"c"}, 2) == 0.0
    assert metrics.reciprocal_rank(ret, {"c"}) == pytest.approx(1 / 3)
    assert metrics.reciprocal_rank(ret, {"z"}) == 0.0
    assert metrics.context_precision_at_k(ret, {"a", "c"}, 3) == pytest.approx(2 / 3)
    assert metrics.context_precision_at_k([], {"a"}, 3) == 0.0
    with pytest.raises(ValueError):
        metrics.recall_at_k(ret, set(), 1)


def test_faithfulness_catches_plausible_but_wrong_number():
    ctx = ["The population of Velora is 10000. It exports turbines."]
    assert metrics.faithfulness("The population of Velora is 10000.", ctx) == 1.0
    # Subtly altered fact (LIT-RAGBench-style): one digit changed.
    assert metrics.faithfulness("The population of Velora is 10001.", ctx) == 0.0
    assert metrics.faithfulness(
        "The population of Velora is 10000. It exports lenses.", ctx
    ) == 0.5


def test_faithfulness_empty_answer_is_vacuously_faithful():
    assert metrics.faithfulness("", []) == 1.0


def test_answer_correct_is_token_exact():
    assert metrics.answer_correct("Founded in 1237.", "1237")
    assert not metrics.answer_correct("Founded in 12370.", "1237")


def test_corpus_is_deterministic_and_unique():
    docs, queries = build_corpus()
    assert build_corpus() == (docs, queries)
    assert len(docs) == 50 and len(queries) == 100
    for q in queries:
        assert q.answer in docs[q.gold_doc_id]
    with pytest.raises(ValueError):
        build_facts(51)


def test_bm25_ranks_gold_doc_first():
    r = BM25Retriever({"x": "apples and pears", "y": "turbines from Velora"})
    assert r("Velora turbines", 2)[0][0] == "y"
    assert r("nothing matches", 2) == []


def test_reader_abstains_without_context():
    assert extractive_reader("What is it?", []) == ""


def test_end_to_end_and_no_context_ablation():
    docs, queries = build_corpus(10)
    chunks = chunk_corpus(docs, 120, 20)
    full = evaluate("bm25", BM25Retriever(chunks), extractive_reader, queries, 3)
    ablation = evaluate("none", no_context_retriever, extractive_reader, queries, 3)
    assert full.recall_at_k == 1.0 and full.answer_accuracy == 1.0
    assert ablation.answer_accuracy == 0.0
    # Faithfulness alone cannot tell these apart: that is why it is reported
    # next to accuracy and recall.
    assert ablation.faithfulness == full.faithfulness == 1.0


def test_cli_gate_fails_when_threshold_unmet(capsys):
    assert main(["--min-recall", "0.9"]) == 0
    assert main(["--k", "1", "--min-recall", "1.01"]) == 1
    assert "| BM25" in capsys.readouterr().out


def test_tfidf_cosine_ranks_matching_chunk_first():
    from rag_eval.retrievers import TfidfCosineRetriever

    r = TfidfCosineRetriever({"a#0": "the zorblat reactor runs hot", "b#0": "quiet harbour town"})
    assert r("zorblat reactor", 2)[0][0] == "a#0"
    assert r("unrelated qqqq", 2) == []


def test_rrf_hybrid_fuses_rankings():
    from rag_eval.retrievers import RRFHybridRetriever

    r1 = lambda q, k: [("x", "X"), ("y", "Y")][:k]
    r2 = lambda q, k: [("y", "Y"), ("z", "Z")][:k]
    out = RRFHybridRetriever([r1, r2], rrf_k=60)("q", 3)
    # y appears in both lists, so it outranks single-list hits.
    assert [c for c, _ in out] == ["y", "x", "z"]


def test_sweep_includes_all_strategies(capsys):
    from rag_eval.run import main

    assert main(["--k", "3", "--min-recall", "0.9"]) == 0
    out = capsys.readouterr().out
    for name in ("BM25", "TF-IDF cosine", "Hybrid RRF", "No-context"):
        assert name in out


def test_hard_corpus_structure():
    from rag_eval.corpus import build_hard_corpus, distractor_id
    from rag_eval.metrics import content_tokens

    docs, queries = build_hard_corpus()
    assert build_hard_corpus() == (docs, queries)
    assert len(docs) == 100 and len(queries) == 100
    for f in build_facts():
        d = docs[distractor_id(f)]
        assert str(f.founded) not in d and str(f.population) not in d
    for q in queries:
        assert q.answer in docs[q.gold_doc_id]
        # Paraphrased: the question must not reuse the fact keyword.
        assert not content_tokens(q.question) & {"founded", "population"}


def test_hard_corpus_separates_strategies_and_exposes_faithful_but_wrong():
    from rag_eval.corpus import build_hard_corpus
    from rag_eval.retrievers import TfidfCosineRetriever

    docs, queries = build_hard_corpus()
    chunks = chunk_corpus(docs, 120, 20)
    bm25 = evaluate("bm25", BM25Retriever(chunks), extractive_reader, queries, 1)
    tfidf = evaluate("tfidf", TfidfCosineRetriever(chunks), extractive_reader, queries, 1)
    assert bm25.recall_at_k < 1.0 and bm25.recall_at_k != tfidf.recall_at_k
    # The reader quotes context it was given, so the answers are faithful but often wrong.
    assert bm25.faithfulness == 1.0 and bm25.answer_accuracy < 0.6


def test_cli_hard_corpus_flag(capsys):
    assert main(["--corpus", "hard", "--k", "1", "--min-recall", "0.99"]) == 1
    assert "100 docs, 240 chunks" in capsys.readouterr().out


def test_answer_chunk_hit_requires_gold_doc_and_answer_token():
    hits = [("doc-a#0", "Vel founded in 1200."), ("doc-a#1", "Population is 5000."),
            ("doc-b#1", "Population is 5000.")]
    # gold doc, but top-1 chunk lacks the answer
    assert metrics.answer_chunk_hit_at_k(hits, "doc-a", "5000", 1) == 0.0
    assert metrics.answer_chunk_hit_at_k(hits, "doc-a", "5000", 2) == 1.0
    # answer token in a non-gold doc does not count
    assert metrics.answer_chunk_hit_at_k(hits[2:], "doc-a", "5000", 3) == 0.0
    # token-exact: "500" must not match "5000"
    assert metrics.answer_chunk_hit_at_k(hits, "doc-a", "500", 3) == 0.0


def test_answer_chunk_recall_exposes_wrong_chunk_of_gold_doc():
    from rag_eval.corpus import build_hard_corpus
    docs, queries = build_hard_corpus()
    bm25 = BM25Retriever(chunk_corpus(docs, 120, 20))
    rep = evaluate("bm25", bm25, extractive_reader, queries, 1)
    # Document recall overstates: the gold doc is retrieved but often its wrong chunk.
    assert rep.recall_at_k == pytest.approx(0.9)
    assert rep.answer_chunk_recall == pytest.approx(0.4)
    # The extractive reader cannot be right without the answer-bearing chunk.
    assert rep.answer_accuracy <= rep.answer_chunk_recall
    rep3 = evaluate("bm25", bm25, extractive_reader, queries, 3)
    assert rep3.answer_chunk_recall == pytest.approx(0.6)
