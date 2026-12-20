from rag_eval.retrievers import BM25Retriever, TfidfRetriever, reciprocal_rank_fusion

IDS = ["billing", "security", "storage"]
TEXTS = [
    "Invoices are generated monthly and payment is due in 30 days.",
    "Data is encrypted with AES-256 and keys are rotated every 90 days.",
    "Objects up to 5 terabytes can be stored in buckets.",
]


def test_bm25_ranks_lexical_match_first():
    r = BM25Retriever(IDS, TEXTS)
    assert r("when is payment due for invoices", 3)[0] == "billing"
    assert r("zebra", 3) == []  # no zero-score padding


def test_tfidf_ranks_match_first():
    assert TfidfRetriever(IDS, TEXTS)("encryption keys rotated", 1) == ["security"]


def test_rrf_fuses_and_respects_k():
    fixed_a = lambda q, k: ["a", "b", "c"][:k]
    fixed_b = lambda q, k: ["b", "c", "a"][:k]
    fused = reciprocal_rank_fusion([fixed_a, fixed_b])
    assert fused("q", 2) == ["b", "a"]
    assert len(fused("q", 1)) == 1
