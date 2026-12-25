"""Run the offline RAG evaluation and print a markdown results table.

Usage:  python -m rag_eval.run [--corpus easy|hard] [--k 3] [--chunk-size 140] [--min-recall 0.9]
Exits non-zero if recall@k falls below ``--min-recall`` (for CI gating).
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass

from rag_eval import metrics
from rag_eval.corpus import build_corpus, build_hard_corpus
from rag_eval.retrievers import (
    BM25Retriever,
    Reader,
    Retriever,
    RRFHybridRetriever,
    TfidfCosineRetriever,
    extractive_reader,
    no_context_retriever,
)


# Chunk length includes the overlap. The hard corpus only separates retrievers
# when a look-alike's first paragraph fits in one chunk (see README).
DEFAULT_CHUNK_SIZE = 140
DEFAULT_OVERLAP = 20


@dataclass
class Report:
    name: str
    recall_at_k: float
    mrr: float
    context_precision: float
    faithfulness: float
    answer_accuracy: float


def chunk_corpus(docs: dict[str, str], chunk_size: int, overlap: int) -> dict[str, str]:
    """Chunk documents with the app's own chunker; chunk ids are ``doc#i``."""
    # app.config validates API keys at import; the chunker never uses them.
    os.environ.setdefault("OPENAI_API_KEY", "offline-eval")
    os.environ.setdefault("PINECONE_API_KEY", "offline-eval")
    from app.services.text_chunker import chunk_text

    chunks = {}
    for did, text in docs.items():
        for c in chunk_text(text, chunk_size=chunk_size, chunk_overlap=overlap):
            chunks[f"{did}#{c.index}"] = c.text
    return chunks


def evaluate(name: str, retriever: Retriever, reader: Reader, queries, k: int) -> Report:
    r = rr = cp = f = acc = 0.0
    for q in queries:
        hits = retriever(q.question, k)
        doc_ids = [cid.split("#")[0] for cid, _ in hits]
        rel = {q.gold_doc_id}
        r += metrics.recall_at_k(doc_ids, rel, k)
        rr += metrics.reciprocal_rank(doc_ids, rel)
        cp += metrics.context_precision_at_k(doc_ids, rel, k)
        contexts = [t for _, t in hits]
        answer = reader(q.question, contexts)
        f += metrics.faithfulness(answer, contexts)
        acc += metrics.answer_correct(answer, q.answer)
    n = len(queries)
    return Report(name, r / n, rr / n, cp / n, f / n, acc / n)


def to_markdown(reports: list[Report], k: int) -> str:
    lines = [
        f"| Config | Recall@{k} | MRR | Context precision@{k} | Faithfulness | Answer accuracy |",
        "|---|---|---|---|---|---|",
    ]
    for r in reports:
        lines.append(
            f"| {r.name} | {r.recall_at_k:.3f} | {r.mrr:.3f} | {r.context_precision:.3f} "
            f"| {r.faithfulness:.3f} | {r.answer_accuracy:.3f} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    p.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    p.add_argument("--min-recall", type=float, default=0.0)
    p.add_argument("--corpus", choices=["easy", "hard"], default="easy",
                   help="hard = paraphrased questions + near-duplicate distractor docs")
    a = p.parse_args(argv)

    docs, queries = (build_hard_corpus if a.corpus == "hard" else build_corpus)()
    chunks = chunk_corpus(docs, a.chunk_size, a.overlap)
    bm25, dense = BM25Retriever(chunks), TfidfCosineRetriever(chunks)
    reports = [
        evaluate("BM25 + extractive reader", bm25, extractive_reader, queries, a.k),
        evaluate("TF-IDF cosine (dense stand-in)", dense, extractive_reader, queries, a.k),
        evaluate("Hybrid RRF (BM25 + TF-IDF)", RRFHybridRetriever([bm25, dense]), extractive_reader, queries, a.k),
        evaluate("No-context ablation", no_context_retriever, extractive_reader, queries, a.k),
    ]
    print(f"{len(docs)} docs, {len(chunks)} chunks, {len(queries)} queries\n")
    print(to_markdown(reports, a.k))
    if reports[0].recall_at_k < a.min_recall:
        print(f"\nFAIL: recall@{a.k} {reports[0].recall_at_k:.3f} < {a.min_recall}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
