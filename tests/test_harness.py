import json

from rag_eval import harness


def test_dataset_is_consistent():
    corpus = {d["doc_id"] for d in harness.load_jsonl(harness.DATA_DIR / "corpus.jsonl")}
    queries = harness.load_jsonl(harness.DATA_DIR / "queries.jsonl")
    assert len(queries) >= 20
    assert len({q["qid"] for q in queries}) == len(queries)
    for q in queries:
        assert set(q["relevant_doc_ids"]) <= corpus, q["qid"]
        assert q["reference_answer"]


def test_chunks_use_app_chunker_and_map_to_docs():
    corpus = harness.load_jsonl(harness.DATA_DIR / "corpus.jsonl")
    chunks = harness.build_chunks(corpus, 200, 40)
    assert len(chunks) > len(corpus)  # docs actually get split
    assert all(c.chunk_id.startswith(c.doc_id + "#") for c in chunks)


def test_dedupe_docs_preserves_order():
    mapping = {"a#0": "a", "a#1": "a", "b#0": "b"}
    assert harness.dedupe_docs(["a#1", "b#0", "a#0"], mapping) == ["a", "b"]


def test_run_meets_baseline_and_ablation_exposes_faithfulness_trap():
    results = harness.run()
    for name in ("bm25", "tfidf", "hybrid_rrf"):
        assert results[name]["recall@k"] >= 0.85, name
        assert 0.0 <= results[name]["faithfulness"] <= 1.0
    ablation, rag = results["no_context_ablation"], results["hybrid_rrf"]
    # No-context abstention looks perfectly "faithful"...
    assert ablation["faithfulness"] == 1.0
    # ...but answers nothing, which relevancy and F1 reveal.
    assert ablation["answer_relevancy"] < rag["answer_relevancy"]
    assert ablation["answer_f1"] < rag["answer_f1"]


def test_cli_gate_and_json(tmp_path, capsys):
    out = tmp_path / "r.json"
    assert harness.main(["--json", str(out), "--min-recall", "0.5"]) == 0
    assert "hybrid_rrf" in json.loads(out.read_text())
    assert "| config |" in capsys.readouterr().out
    assert harness.main(["--min-recall", "1.01"]) == 1


def test_extractive_generator_falls_back_to_abstention():
    assert harness.extractive_generator("unrelated zebra", ["Invoices are monthly."]) == harness.NO_ANSWER
