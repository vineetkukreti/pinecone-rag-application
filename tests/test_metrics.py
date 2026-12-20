import math

import pytest

from rag_eval import metrics as M


def test_recall_precision_mrr():
    retrieved, relevant = ["a", "b", "c", "d"], {"b", "d"}
    assert M.recall_at_k(retrieved, relevant, 2) == 0.5
    assert M.recall_at_k(retrieved, relevant, 4) == 1.0
    assert M.precision_at_k(retrieved, relevant, 2) == 0.5
    assert M.reciprocal_rank(retrieved, relevant) == 0.5
    assert M.reciprocal_rank(["x"], relevant) == 0.0
    assert M.recall_at_k(retrieved, set(), 3) == 0.0


def test_ndcg():
    assert M.ndcg_at_k(["a", "b"], {"a"}, 2) == 1.0
    assert M.ndcg_at_k(["b", "a"], {"a"}, 2) == pytest.approx(1 / math.log2(3))
    assert M.ndcg_at_k(["x"], {"a"}, 1) == 0.0


def test_faithfulness_supported_vs_hallucinated():
    ctx = ["Invoices are generated on the first day of each month."]
    assert M.faithfulness("Invoices are generated on the first day.", ctx) == 1.0
    assert M.faithfulness("Penguins migrate across Antarctic glaciers.", ctx) == 0.0
    mixed = "Invoices are generated on the first day. Penguins migrate across glaciers."
    assert M.faithfulness(mixed, ctx) == 0.5


def test_abstention_is_trivially_faithful_but_irrelevant():
    # The core reason faithfulness must not be reported alone.
    assert M.faithfulness("", ["anything"]) == 1.0
    assert M.answer_relevancy("When are invoices generated?", "") == 0.0


def test_token_f1():
    assert M.token_f1("invoices monthly", "invoices monthly") == 1.0
    assert M.token_f1("cats", "dogs") == 0.0
    assert 0 < M.token_f1("invoices are monthly", "invoices are generated monthly") < 1
