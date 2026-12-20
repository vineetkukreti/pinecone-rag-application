"""Run the offline RAG evaluation.

Usage:
    python -m rag_eval.harness                 # markdown results table
    python -m rag_eval.harness --min-recall 0.8 --json results.json

Exits non-zero if any retriever's recall@k falls below ``--min-recall`` so it
can be used as a CI regression gate. Uses the application's real chunker
(``app.services.text_chunker.chunk_text``); no network calls are made.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

# The app's Settings validates API keys at import time; the harness never
# calls those APIs, so placeholders are sufficient.
os.environ.setdefault("OPENAI_API_KEY", "offline-eval-placeholder")
os.environ.setdefault("PINECONE_API_KEY", "offline-eval-placeholder")

from app.services.text_chunker import chunk_text  # noqa: E402
from rag_eval import metrics as M  # noqa: E402
from rag_eval.retrievers import (  # noqa: E402
    BM25Retriever,
    Retriever,
    TfidfRetriever,
    reciprocal_rank_fusion,
)

DATA_DIR = Path(__file__).parent / "data"
Generator = Callable[[str, list[str]], str]
NO_ANSWER = "I don't have enough information in the provided documents to answer that."


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str


def load_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def build_chunks(corpus: list[dict], chunk_size: int, overlap: int) -> list[Chunk]:
    out = []
    for doc in corpus:
        for c in chunk_text(doc["text"], chunk_size=chunk_size, chunk_overlap=overlap):
            out.append(Chunk(f"{doc['doc_id']}#{c.index}", doc["doc_id"], c.text))
    return out


def dedupe_docs(chunk_ids: list[str], chunk_to_doc: dict[str, str]) -> list[str]:
    seen, docs = set(), []
    for cid in chunk_ids:
        d = chunk_to_doc[cid]
        if d not in seen:
            seen.add(d)
            docs.append(d)
    return docs


def extractive_generator(question: str, contexts: list[str]) -> str:
    """Deterministic stand-in for the LLM: return the context sentence that
    best overlaps the question. Lets the harness run in CI without API keys."""
    q = set(M.tokenize(question))
    best, best_score = "", 0
    for ctx in contexts:
        for sent in re.split(r"(?<=[.!?])\s+", ctx):
            score = len(q & set(M.tokenize(sent)))
            if score > best_score:
                best, best_score = sent.strip(), score
    return best or NO_ANSWER


def no_context_generator(question: str, contexts: list[str]) -> str:
    """Ablation: the model receives no retrieved context and abstains."""
    return NO_ANSWER


def evaluate(
    retriever: Retriever,
    queries: list[dict],
    chunks: list[Chunk],
    k: int,
    generator: Generator | None = None,
    use_context: bool = True,
) -> dict[str, float]:
    chunk_to_doc = {c.chunk_id: c.doc_id for c in chunks}
    chunk_text_by_id = {c.chunk_id: c.text for c in chunks}
    rows = []
    for q in queries:
        relevant = set(q["relevant_doc_ids"])
        chunk_ids = retriever(q["question"], k * 3)
        docs = dedupe_docs(chunk_ids, chunk_to_doc)
        row = {
            "recall@k": M.recall_at_k(docs, relevant, k),
            "precision@k": M.precision_at_k(docs, relevant, k),
            "mrr": M.reciprocal_rank(docs, relevant),
            "ndcg@k": M.ndcg_at_k(docs, relevant, k),
        }
        if generator is not None:
            contexts = [chunk_text_by_id[c] for c in chunk_ids[:k]] if use_context else []
            answer = generator(q["question"], contexts)
            # Faithfulness is judged against what the generator actually saw.
            row["faithfulness"] = M.faithfulness(answer, contexts) if contexts else (
                1.0 if answer == NO_ANSWER else 0.0
            )
            row["answer_relevancy"] = M.answer_relevancy(q["question"], answer)
            row["answer_f1"] = M.token_f1(answer, q["reference_answer"])
        rows.append(row)
    return {key: sum(r[key] for r in rows) / len(rows) for key in rows[0]}


def run(k: int = 3, chunk_size: int = 200, overlap: int = 40, data_dir: Path = DATA_DIR) -> dict[str, dict]:
    corpus = load_jsonl(data_dir / "corpus.jsonl")
    queries = load_jsonl(data_dir / "queries.jsonl")
    chunks = build_chunks(corpus, chunk_size, overlap)
    ids, texts = [c.chunk_id for c in chunks], [c.text for c in chunks]
    bm25, tfidf = BM25Retriever(ids, texts), TfidfRetriever(ids, texts)
    hybrid = reciprocal_rank_fusion([bm25, tfidf])
    return {
        "bm25": evaluate(bm25, queries, chunks, k, extractive_generator),
        "tfidf": evaluate(tfidf, queries, chunks, k, extractive_generator),
        "hybrid_rrf": evaluate(hybrid, queries, chunks, k, extractive_generator),
        "no_context_ablation": evaluate(hybrid, queries, chunks, k, no_context_generator, use_context=False),
    }


def to_markdown(results: dict[str, dict], k: int) -> str:
    cols = ["recall@k", "precision@k", "mrr", "ndcg@k", "faithfulness", "answer_relevancy", "answer_f1"]
    head = "| config | " + " | ".join(c.replace("@k", f"@{k}") for c in cols) + " |"
    sep = "|---|" + "---:|" * len(cols)
    lines = [head, sep]
    for name, m in results.items():
        lines.append(f"| {name} | " + " | ".join(f"{m[c]:.3f}" for c in cols) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--chunk-size", type=int, default=200)
    p.add_argument("--overlap", type=int, default=40)
    p.add_argument("--min-recall", type=float, default=None, help="fail if any retriever's recall@k is below this")
    p.add_argument("--json", type=Path, default=None, help="write raw results to this path")
    args = p.parse_args(argv)

    results = run(args.k, args.chunk_size, args.overlap)
    print(to_markdown(results, args.k))
    if args.json:
        args.json.write_text(json.dumps(results, indent=2))
    if args.min_recall is not None:
        failing = [n for n, m in results.items() if n != "no_context_ablation" and m["recall@k"] < args.min_recall]
        if failing:
            print(f"FAIL: recall@{args.k} below {args.min_recall} for {failing}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
