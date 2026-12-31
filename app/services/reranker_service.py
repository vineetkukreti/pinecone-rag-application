"""
Reranker service — re-scores retrieved chunks using Cohere's rerank API.

Uses Cohere's rerank endpoint to compute query-document relevance scores
that are more accurate than cosine similarity from bi-encoder embeddings.

Reranking improves ordering but is not needed to answer a question, so it is
optional: with no API key, no `cohere` package, or a failing API call, matches
keep their vector-search order instead of failing the query. The result says
whether reranking ran, so the caller can tell the user.
"""

import logging
from dataclasses import dataclass
from functools import lru_cache

import httpx  # always installed: the openai and cohere SDKs both need it

from app.config import settings
from app.schemas.document import RerankStatus
from app.services.chunk_context import search_text_from_metadata

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RerankResult:
    """The passages to use, and whether their order came from the reranker."""

    matches: list[dict]
    status: RerankStatus | None  # None when there was nothing to rerank


@lru_cache(maxsize=1)
def _get_client():
    """Create the Cohere client on first use, so the app starts without it."""
    import cohere

    return cohere.Client(
        api_key=settings.cohere_api_key,
        timeout=settings.rerank_timeout_seconds,
    )


def rerank(query: str, matches: list[dict], top_n: int | None = None) -> RerankResult:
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
        RerankResult. With status 'reranked', the matches are in the reranker's
        order, trimmed to top_n, with 'rerank_score' added. With any other
        status, they are the first top_n matches in their original order,
        without 'rerank_score'.
    """
    if not matches:
        return RerankResult([], None)

    top_n = top_n or settings.rerank_top_n

    if not settings.cohere_api_key:
        logger.info("COHERE_API_KEY is not set; keeping vector-search order")
        return RerankResult(matches[:top_n], "no_key")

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
        if not reranked:
            raise ValueError("the reranker returned no results")
    except Exception as error:
        logger.warning("Reranking failed; keeping vector-search order", exc_info=True)
        return RerankResult(matches[:top_n], _failure_status(error))

    logger.info(
        f"Reranked {len(matches)} chunks -> top {len(reranked)} "
        f"(scores: {[round(m['rerank_score'], 4) for m in reranked]})"
    )

    return RerankResult(reranked, "reranked")


def _failure_status(error: Exception) -> RerankStatus:
    """Sort a failure into a fixed label, so its raw text never leaves the log."""
    if isinstance(error, ImportError):
        return "not_installed"
    # Cohere lets httpx's own timeout through, which is not a TimeoutError. A 408
    # or 504 reply is an ApiError that carries the HTTP status.
    if isinstance(error, (TimeoutError, httpx.TimeoutException)) or (
        getattr(error, "status_code", None) in (408, 504)
    ):
        return "timeout"
    return "error"
