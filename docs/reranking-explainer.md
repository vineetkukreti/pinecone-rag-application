# Reranking with Cohere in the RAG Pipeline

## Why Rerank?

Standard vector search (Pinecone) uses **bi-encoder** embeddings. The query and each document are encoded *independently* into vectors, then compared via cosine similarity. This is fast but shallow — it can surface chunks that are lexically similar but not truly relevant to the question.

**Reranking** adds a second pass using a **cross-encoder** model (Cohere `rerank-english-v3.0`). A cross-encoder feeds the query and document *together* into a single transformer, allowing full attention between them. This captures nuance that cosine similarity misses — negation, entity specificity, contextual meaning — producing far more accurate relevance scores.

The tradeoff: cross-encoders are slower, so they're only run on a small candidate set retrieved by the fast bi-encoder stage.

## Pipeline Overview

```
User Question
      │
      ▼
┌─────────────────────────────────┐
│ 1. Embed query (OpenAI)         │  text-embedding-3-small
└──────────────┬──────────────────┘
               │
               ▼
┌─────────────────────────────────┐
│ 2. Vector search (Pinecone)     │  top_k = 10 candidates
└──────────────┬──────────────────┘
               │
               ▼
┌─────────────────────────────────┐
│ 3. Score threshold filter       │  drop matches < 0.1
└──────────────┬──────────────────┘
               │
               ▼
┌─────────────────────────────────┐
│ 4. Rerank (Cohere)              │  cross-encoder, keep top 3
└──────────────┬──────────────────┘
               │
               ▼
┌─────────────────────────────────┐
│ 5. Assemble context + generate  │  GPT-4o-mini
└─────────────────────────────────┘
```

## Bi-Encoder vs Cross-Encoder

| Property | Bi-Encoder (Pinecone) | Cross-Encoder (Cohere) |
|---|---|---|
| **How it works** | Encodes query and document separately, compares vectors | Encodes query + document together in one pass |
| **Speed** | Fast (vector lookup) | Slower (inference per pair) |
| **Accuracy** | Good approximate match | High-precision relevance |
| **Use case** | Broad candidate retrieval | Precise re-scoring of candidates |

### Example

Query: *"What are the side effects of aspirin?"*

| Chunk | Bi-Encoder Score | Cross-Encoder Score | Explanation |
|---|---|---|---|
| "Aspirin manufacturing involves..." | 0.82 | 0.12 | Mentions aspirin heavily, but wrong topic |
| "Common adverse reactions to aspirin include..." | 0.78 | 0.95 | Directly answers the question |
| "Aspirin was first synthesized in..." | 0.75 | 0.08 | Historical, not about side effects |

The bi-encoder ranks the manufacturing chunk highest because it shares many terms with the query. The cross-encoder understands the query is asking about *side effects* and promotes the adverse reactions chunk.

## Code Walkthrough

### Configuration (`app/config.py`)

```python
# Search
top_k_results: int = 10          # broad retrieval from Pinecone
score_threshold: float = 0.1     # pre-filter before reranking

# Reranker (Cohere)
cohere_api_key: str = ...        # from COHERE_API_KEY env var
rerank_model: str = "rerank-english-v3.0"
rerank_top_n: int = 3            # final number of chunks kept
```

### Reranker Service (`app/services/reranker_service.py`)

The `rerank()` function:

1. **Extracts text** — pulls `chunk_text` from each Pinecone match's metadata.
2. **Calls Cohere** — sends the query + all document texts to the `rerank` endpoint.
3. **Maps results back** — Cohere returns indices and relevance scores; these are mapped back to the original match objects.
4. **Returns top N** — the `top_n` parameter tells Cohere to only return the highest-scoring results.

```python
def rerank(query: str, matches: list[dict], top_n: int | None = None) -> RerankResult:
    documents = [m["metadata"].get("chunk_text", "") for m in matches]

    try:
        response = _get_client().rerank(
            model=settings.rerank_model,
            query=query,
            documents=documents,
            top_n=top_n,
        )
        reranked = [
            {**matches[result.index], "rerank_score": result.relevance_score}
            for result in response.results
        ]
    except Exception as error:
        return RerankResult(matches[:top_n], _failure_status(error))  # keep vector-search order

    return RerankResult(reranked, "reranked")
```

Each result from Cohere contains:
- `result.index` — position in the original `documents` list
- `result.relevance_score` — the cross-encoder's relevance score (0 to 1)

### When Cohere Is Unavailable

Reranking is optional. If `COHERE_API_KEY` is empty, the `cohere` package is missing, or the call fails or times out, `rerank()` returns the first `top_n` matches in vector-search order, without a `rerank_score`. Ordering may be worse, but the question is still answered. `RerankResult.status` records what happened; the API returns it as `rerank_status` and the page shows a note (values are listed in the README).

### Integration Point (`app/services/chat_service.py`)

Reranking sits between vector search and context assembly in `_retrieve_context()`:

```python
matches = query_vectors(query_embedding, top_k=10)          # Step 2
filtered = [m for m in matches if m["score"] >= 0.1]        # Step 3
reranking = rerank(question, filtered)                       # Step 4: .matches and .status
# Step 5: build context string from reranking.matches
```

Both `process_query()` (blocking) and `process_query_stream()` (SSE) use this shared retrieval function.

## Configuration Reference

| Setting | Default | Env Var | Description |
|---|---|---|---|
| `cohere_api_key` | `""` | `COHERE_API_KEY` | Cohere API key for reranking; reranking is skipped if empty |
| `rerank_model` | `rerank-english-v3.0` | — | Cohere cross-encoder model |
| `rerank_top_n` | `3` | — | Number of chunks to keep after reranking |
| `rerank_timeout_seconds` | `10.0` | — | Time limit per Cohere request before falling back |
| `top_k_results` | `10` | — | Initial candidates retrieved from Pinecone |
| `score_threshold` | `0.1` | — | Minimum cosine similarity to pass to reranker |

## Tuning Tips

- **Increase `top_k_results`** if the reranker frequently discards all candidates — give it more to work with.
- **Increase `rerank_top_n`** if answers feel incomplete — more context chunks means more information for the LLM, but also more noise and token cost.
- **Lower `score_threshold`** if relevant documents are being filtered out before they reach the reranker.
- **Do not rely on `score_threshold` alone to refuse unanswerable questions.** In the offline tests, similar-looking documents score as high as real evidence. See "Unanswerable questions and the score threshold" in the README.
- **Switch to `rerank-multilingual-v3.0`** if your documents contain non-English text.
