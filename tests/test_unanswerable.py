import pytest

from rag_eval import unanswerable as un
from rag_eval.corpus import EvalQuery, build_facts, distractor_id, doc_id
from rag_eval.retrievers import BM25Retriever, RRFHybridRetriever, TfidfCosineRetriever
from rag_eval.run import DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP, chunk_corpus


def _case(answerable, *scored_texts, answer="1200", city="x"):
    hits = [(f"{city}#{i}", text, s) for i, (text, s) in enumerate(scored_texts)]
    return un.Case(EvalQuery("When was Velora founded?", answer, f"doc-{city}"), answerable, hits)


def test_remove_evidence_drops_gold_and_controls_lookalikes():
    kept = un.remove_evidence(20, seed=1)
    bare = un.remove_evidence(20, seed=1, keep_lookalikes=False)
    assert kept == un.remove_evidence(20, seed=1)
    assert len(kept.unanswerable) == 40 and len(kept.answerable) == 60
    assert len(kept.docs) == 80 and len(bare.docs) == 60
    assert kept.unanswerable == bare.unanswerable
    gone = {q.gold_doc_id for q in kept.unanswerable}
    for f in build_facts():
        if doc_id(f) in gone:
            assert doc_id(f) not in kept.docs
            assert distractor_id(f) in kept.docs and distractor_id(f) not in bare.docs
            # Nothing at all about the city is left in the bare condition.
            assert not any(f.city in text for text in bare.docs.values())
    for q in kept.answerable:
        assert q.answer in kept.docs[q.gold_doc_id]


@pytest.mark.parametrize("n", [0, 50])
def test_remove_evidence_rejects_sizes_that_empty_a_class(n):
    with pytest.raises(ValueError, match="n_removed"):
        un.remove_evidence(n)


def test_leak_check_flags_surviving_answer():
    q = EvalQuery("When was Velora founded?", "1200", "doc-velora")
    un.check_no_leak({"other": "Founded in 12000."}, [q])
    with pytest.raises(ValueError, match="Velora"):
        un.check_no_leak({"other": "A copy: founded in 1200."}, [q])


@pytest.mark.parametrize("make", [
    BM25Retriever,
    TfidfCosineRetriever,
    lambda c: RRFHybridRetriever([BM25Retriever(c), TfidfCosineRetriever(c)]),
])
def test_search_scores_are_ordered_and_match_call(make):
    r = make(chunk_corpus(un.remove_evidence().docs, DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP))
    hits = r.search("When did Velora come into existence?", 5)
    scores = [s for _, _, s in hits]
    assert hits and scores == sorted(scores, reverse=True) and scores[-1] > 0
    assert r("When did Velora come into existence?", 5) == [(i, t) for i, t, _ in hits]


def test_gate_filters_each_hit_and_threshold_is_inclusive():
    case = _case(True, ("Annex founded later.", 0.9), ("Velora founded in 1200.", 0.5))
    assert un.gated_answer(case, 0.5) == "Velora founded in 1200."
    assert un.gated_answer(case, 0.51) == "Annex founded later."
    assert un.gated_answer(case, 0.91) == ""


def test_evaluate_gate_counts_both_error_types():
    cases = [
        _case(True, ("Velora founded in 1200.", 0.8)),
        _case(True, ("Velora founded in 1200.", 0.3)),
        _case(False, ("Velora founded in 1313.", 0.6)),
        _case(False),
    ]
    off, mid = un.evaluate_gate(cases, 0.0), un.evaluate_gate(cases, 0.7)
    assert (off.false_answer_rate, off.false_refusal_rate, off.answer_accuracy) == (0.5, 0.0, 1.0)
    assert (mid.false_answer_rate, mid.false_refusal_rate, mid.answer_accuracy) == (0.0, 0.5, 0.5)
    with pytest.raises(ValueError):
        un.evaluate_gate(cases[:2], 0.0)


def test_auroc_handles_ties_and_empty_hits():
    hit = ("Velora founded in 1200.", 0.5)
    assert un.auroc([_case(True, hit), _case(False)]) == 1.0
    assert un.auroc([_case(True, hit), _case(False, hit)]) == 0.5
    assert un.auroc([_case(True), _case(False, hit)]) == 0.0
    with pytest.raises(ValueError):
        un.auroc([_case(True, hit)])


def test_choose_threshold_separates_and_stays_off_when_useless():
    text = "Velora founded in 1200."
    good = [_case(True, (text, 0.8)), _case(False, (text, 0.4))]
    assert un.choose_threshold(good) == pytest.approx(0.6)
    inverted = [_case(True, (text, 0.4)), _case(False, (text, 0.8))]
    assert un.choose_threshold(inverted) == 0.0


def test_hybrid_gate_preserves_fused_order_and_uses_per_hit_cosine():
    split = un.remove_evidence()
    chunks = chunk_corpus(split.docs, DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP)
    retriever = un.HybridTfidfGate(chunks)
    fused = un.RETRIEVERS["hybrid"][1](chunks)
    for query in split.answerable + split.unanswerable:
        hits = retriever.search(query.question, 3)
        assert [(cid, text) for cid, text, _ in hits] == fused(query.question, 3)
        cosine = {cid: score for cid, _, score in retriever.tfidf.search(query.question, len(chunks))}
        assert [score for cid, _, score in hits] == [cosine.get(cid, 0.0) for cid, _, _ in hits]


def test_gate_tuning_uses_max_cosine_even_when_first_hit_scores_lower():
    cases = [
        _case(True, ("Velora founded in 1313.", 0.2), ("Velora founded in 1200.", 0.8)),
        _case(False, ("Velora founded in 1313.", 0.4)),
    ]
    threshold = un.choose_threshold(cases)
    assert threshold == pytest.approx(0.6)
    result = un.evaluate_gate(cases, threshold)
    assert (result.answer_accuracy, result.false_answer_rate, result.false_refusal_rate) == (1, 0, 0)


def test_constant_gate_score_stays_off_and_empty_hits_still_refuse():
    hit = ("Velora founded in 1200.", 0.5)
    cases = [_case(True, hit), _case(False, hit)]
    threshold = un.choose_threshold(cases)
    assert threshold == 0.0
    assert un.evaluate_gate(cases, threshold).false_answer_rate == 1.0
    assert un.gated_answer(_case(False), threshold) == ""


def test_tuning_and_held_out_share_no_city():
    split = un.remove_evidence()
    cases = un.collect(split, BM25Retriever(chunk_corpus(split.docs, DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP)), 3)
    tuning, held_out = un.split_by_city(cases, seed=0)
    assert len(tuning) + len(held_out) == len(cases)
    assert not {c.query.gold_doc_id for c in tuning} & {c.query.gold_doc_id for c in held_out}
    for part in (tuning, held_out):
        assert {c.answerable for c in part} == {True, False}


def test_lookalikes_break_the_score_gate():
    """The headline result: scores separate the classes only without look-alikes."""
    for make, ceiling in ((BM25Retriever, 0.5), (TfidfCosineRetriever, 0.9)):
        aucs = {}
        for keep in (True, False):
            split = un.remove_evidence(keep_lookalikes=keep)
            cases = un.collect(split, make(chunk_corpus(split.docs, DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP)), 3)
            aucs[keep] = un.auroc(cases)
            assert un.evaluate_gate(cases, 0.0).false_answer_rate == float(keep)
        assert aucs[False] == 1.0 and aucs[True] < ceiling


def test_cli_prints_summary_and_curve(capsys):
    assert un.main(["--draws", "1"]) == 0
    out = capsys.readouterr().out
    assert out.count("| kept |") == out.count("| removed |") == 4
    assert "Hybrid RRF / TF-IDF gate" in out
    assert "Correct, answerable | Wrong, answerable | Refused, unanswerable" in out
    assert un.main(["--draws", "1", "--curve", "tfidf", "--thresholds", "0,2"]) == 0
    out = capsys.readouterr().out
    assert "| 0 | 1.000 | 0.000 |" in out and "| 2 | 0.000 | 1.000 | 0.000 |" in out
    with pytest.raises(SystemExit):
        un.main(["--draws", "0"])
