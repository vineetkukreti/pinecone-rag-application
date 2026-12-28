"""
Reranker service — re-scores retrieved chunks using Cohere's rerank API.

Uses Cohere's rerank endpoint to compute query-document relevance scores
that are more accurate than cosine similarity from bi-encoder embeddings.

Reranking improves ordering but is not needed to answer a question, so it is
optional: with no API key, no `cohere` package, or a failing API call, matches
keep their vector-search order instead of failing the query.
"""

import logging
from functools import lru_cache

from app.config import settings
from app.services.chunk_context import search_text_from_metadata

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _get_client():
    """Create the Cohere client on first use, so the app starts without it."""
    import cohere

    return cohere.Client(
        api_key=settings.cohere_api_key,
        timeout=settings.rerank_timeout_seconds,
    )


def rerank(query: str, matches: list[dict], top_n: int | None = None) -> list[dict]:
    """
    Rerank Pinecone matches using Cohere's rerank API.

    Args:
        query: The user's original question.
        matches: List of Pinecone match dicts with 'metadata.chunk_text' and 'score'.
                 Each passage sent to Cohere includes 'document_name' and
                 'section_heading' when present, while the returned matches keep
                 their original metadata unchanged.
        top_n: Number of top results to return after reranking.
               Defaults to settings.rerank_top_n.

    Returns:
        Reranked list of match dicts, trimmed to top_n, with 'rerank_score' added.
        If reranking is unavailable, the first top_n matches in their original
        order, without 'rerank_score'.
    """
    if not matches:
        return []

    top_n = top_n or settings.rerank_top_n

    if not settings.cohere_api_key:
        logger.info("COHERE_API_KEY is not set; keeping vector-search order")
        return matches[:top_n]

    documents = [search_text_from_metadata(m.get("metadata", {})) for m in matches]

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
    except Exception:
        logger.warning("Reranking failed; keeping vector-search order", exc_info=True)
        return matches[:top_n]

    logger.info(
        f"Reranked {len(matches)} chunks -> top {len(reranked)} "
        f"(scores: {[round(m['rerank_score'], 4) for m in reranked]})"
    )

    return reranked
