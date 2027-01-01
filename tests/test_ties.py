from itertools import permutations

import pytest

from rag_eval.retrievers import RRFHybridRetriever
from rag_eval.ties import TieResult, main, tie_recall


def test_multiple_gold_chunks_and_slots_match_exhaustive_orderings():
    above = [("other#0", "", 2)]
    tied = [(cid, "", 1) for cid in ("x#0", "y#0", "gold#0", "gold#1")]
    outcomes = [any(cid.startswith("gold#") for cid, _, _ in order[:2])
                for order in permutations(tied)]
    assert tie_recall(above + tied, "gold", 3) == TieResult(
        False, sum(outcomes) / len(outcomes), all(outcomes), any(outcomes)
    )


def test_only_ties_that_change_recall_count():
    gold = ("gold#0", "", 1)
    other = ("other#0", "", 1)
    certain = TieResult(True, 1, True, True)
    assert tie_recall([gold, other, ("gold#1", "", 1)], "gold", 2) == certain
    assert tie_recall([("gold#1", "", 2), other, gold], "gold", 2) == certain
    assert tie_recall([gold], "gold", 3) == certain
    assert tie_recall([], "gold", 1) == TieResult(False, 0, False, False)
    assert tie_recall([("other#0", "", 1.00000001), gold], "gold", 1).best is False
    with pytest.raises(ValueError):
        tie_recall([], "gold", 0)


def test_fusion_preserves_candidate_depth_and_exposes_cutoff_ties():
    def forward(query, k):
        return [("gold#0", ""), ("other#0", ""), ("extra#0", "")][:k]

    def reverse(query, k):
        return [("other#0", ""), ("gold#0", ""), ("extra#0", "")][:k]

    for models, observed in [([forward, reverse], True), ([reverse, forward], False)]:
        hybrid = RRFHybridRetriever(models, depth=2)
        hits = hybrid.rank_candidates("q", 1)
        assert len(hits) == 2
        assert hits[:1] == hybrid.search("q", 1)
        assert tie_recall(hits, "gold", 1) == TieResult(observed, 0.5, False, True)
        assert len(hybrid.search("q", 3)) == 3


def test_hard_corpus_report(capsys):
    main([])
    assert "| Hybrid | 0.900 | 0.860 | 0.820 | 0.900 | 8 |" in capsys.readouterr().out
