"""
Reranker service — re-scores retrieved chunks using Cohere's rerank API.

Uses Cohere's rerank endpoint to compute query-document relevance scores
that are more accurate than cosine similarity from bi-encoder embeddings.
"""

import logging

import cohere

from app.config import settings

logger = logging.getLogger(__name__)

_client = cohere.Client(api_key=settings.cohere_api_key)


def rerank(query: str, matches: list[dict], top_n: int | None = None) -> list[dict]:
    """
    Rerank Pinecone matches using Cohere's rerank API.

    Args:
        query: The user's original question.
        matches: List of Pinecone match dicts with 'metadata.chunk_text' and 'score'.
        top_n: Number of top results to return after reranking.
               Defaults to settings.rerank_top_n.

    Returns:
        Reranked list of match dicts, trimmed to top_n, with 'rerank_score' added.
    """
    if not matches:
        return []

    top_n = top_n or settings.rerank_top_n

    documents = [m["metadata"].get("chunk_text", "") for m in matches]

    response = _client.rerank(
        model=settings.rerank_model,
        query=query,
        documents=documents,
        top_n=top_n,
    )

    reranked = []
    for result in response.results:
        match = matches[result.index]
        match["rerank_score"] = result.relevance_score
        reranked.append(match)

    logger.info(
        f"Reranked {len(matches)} chunks -> top {len(reranked)} "
        f"(scores: {[round(m['rerank_score'], 4) for m in reranked]})"
    )

    return reranked
