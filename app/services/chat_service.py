"""
Chat service — orchestrates RAG query pipeline.

Handles the full flow: follow-up rewriting → query embedding → vector search → context assembly → LLM response.
Supports both blocking and streaming (SSE) response modes for fast perceived latency.
"""

import json
import logging
from collections.abc import Generator
from dataclasses import dataclass

from openai import OpenAI

from app.config import settings
from app.schemas.document import (
    ChatResponse,
    ChatTurn,
    NoAnswerReason,
    RerankStatus,
    SourceReference,
)
from app.services.answer_prompt import build_messages, find_unlisted_files
from app.services.embedding_service import generate_embedding
from app.services.index_health import diagnose_no_answer, read_store_state
from app.services.pinecone_service import get_index_vector_count, query_vectors
from app.services.question_rewriter import to_standalone_question
from app.services.reranker_service import rerank
from app.utils.helpers import timed

logger = logging.getLogger(__name__)

# Initialize OpenAI client for chat completions
_client = OpenAI(api_key=settings.openai_api_key)


@dataclass(frozen=True)
class _RetrievalResult:
    sources: list[SourceReference]
    matches: list[dict]
    raw_match_count: int
    rerank_status: RerankStatus | None = None


@timed
def _retrieve_context(question: str) -> _RetrievalResult:
    """
    Shared retrieval logic: embed the question, search Pinecone, rerank.

    Returns:
        _RetrievalResult with source references, matches in prompt order,
        the raw match count returned by Pinecone before threshold filtering,
        and whether the reranker chose that order.
    """
    # Step 1: Generate query embedding (cached via LRU)
    query_embedding = generate_embedding(question)

    # Step 2: Search for relevant chunks in Pinecone
    matches = query_vectors(
        query_embedding=list(query_embedding),  # convert tuple back to list
        top_k=settings.top_k_results,
    )

    raw_match_count = len(matches)

    # Step 3: Filter by score threshold — skip low-relevance results
    filtered_matches = [
        m for m in matches if m["score"] >= settings.score_threshold
    ]

    if not filtered_matches:
        return _RetrievalResult(sources=[], matches=[], raw_match_count=raw_match_count)

    # Step 4: Rerank using cross-encoder for more accurate relevance scoring
    reranking = rerank(question, filtered_matches)

    # Step 5: Describe each match for the user
    sources = []

    for match in reranking.matches:
        metadata = match["metadata"]
        chunk_text = metadata.get("chunk_text", "")
        doc_name = metadata.get("document_name", "Unknown")
        chunk_index = metadata.get("chunk_index", 0)
        # Prefer the cross-encoder score: it is what decided this ordering.
        # Fall back to the Pinecone cosine score if reranking did not run.
        score = match.get("rerank_score", match["score"])

        sources.append(SourceReference(
            document_name=doc_name,
            chunk_index=chunk_index,
            relevance_score=round(score, 4),
            text_preview=chunk_text[:200] + "..." if len(chunk_text) > 200 else chunk_text,
        ))

    return _RetrievalResult(
        sources=sources,
        matches=reranking.matches,
        raw_match_count=raw_match_count,
        rerank_status=reranking.status,
    )


def _no_answer_reply(raw_match_count: int) -> tuple[NoAnswerReason, str]:
    """Explain why retrieval produced no usable passages."""
    if raw_match_count > 0:
        return diagnose_no_answer(raw_match_count=raw_match_count)
    store_state = read_store_state()
    return diagnose_no_answer(
        raw_match_count=0,
        store_state=store_state,
        get_vector_count=get_index_vector_count,
    )


@timed
def process_query(question: str, history: list[ChatTurn] | None = None) -> ChatResponse:
    """
    Process a user's question using the full RAG pipeline (blocking mode).

    Steps:
        1. If there are earlier turns, rewrite the question to stand alone.
        2. Generate embedding for the question.
        3. Search Pinecone for relevant document chunks.
        4. Send the chunks and the question to GPT for answer generation.
        5. Check that every file named in the answer is one of the sources.

    Args:
        question: The user's question string.
        history: Earlier turns, oldest first, used only to understand a follow-up.

    Returns:
        ChatResponse with generated answer and source references.
    """
    logger.info(f"Processing query: '{question[:100]}...'")

    standalone = to_standalone_question(question, history or [])
    rewritten = standalone if standalone != question else None

    retrieval = _retrieve_context(standalone)

    if not retrieval.matches:
        reason, message = _no_answer_reply(retrieval.raw_match_count)
        return ChatResponse(
            answer=message,
            sources=[],
            tokens_used=0,
            rewritten_question=rewritten,
            no_answer_reason=reason,
        )

    sources, matches = retrieval.sources, retrieval.matches

    try:
        response = _client.chat.completions.create(
            model=settings.chat_model,
            messages=build_messages(standalone, matches),
            temperature=settings.chat_temperature,
            max_tokens=settings.chat_max_tokens,
        )

        answer = response.choices[0].message.content
        tokens_used = response.usage.total_tokens if response.usage else None

        logger.info(
            f"Generated answer ({tokens_used} tokens) with {len(sources)} sources"
        )

        return ChatResponse(
            answer=answer,
            sources=sources,
            tokens_used=tokens_used,
            rewritten_question=rewritten,
            unlisted_files=_unlisted_files(answer, sources),
            rerank_status=retrieval.rerank_status,
        )

    except Exception as e:
        logger.exception("Failed to generate chat response")
        raise RuntimeError(f"Chat completion failed: {str(e)}") from e


def process_query_stream(
    question: str, history: list[ChatTurn] | None = None
) -> Generator[str, None, None]:
    """
    Process a user's question using SSE streaming for instant token display.

    Yields Server-Sent Event (SSE) formatted strings:
        - "data: {"type": "rewrite", "question": "..."}\n\n" (only if rewritten)
        - "data: {"type": "sources", "sources": [...]}\n\n"  (before the answer)
        - "data: {"type": "token", "content": "..."}\n\n"    (each token)
        - "data: {"type": "unlisted_files", "names": [...]}\n\n" (only if there are any)
        - "data: {"type": "done", "rerank_status": ...}\n\n" (final event; without passages it
          has "tokens_used" and "no_answer_reason" instead)
        - "data: {"type": "error", "message": "..."}\n\n"    (on error)

    Args:
        question: The user's question string.
        history: Earlier turns, oldest first, used only to understand a follow-up.

    Yields:
        SSE-formatted event strings.
    """
    logger.info(f"Processing streaming query: '{question[:100]}...'")

    standalone = to_standalone_question(question, history or [])
    if standalone != question:
        yield _sse_event({"type": "rewrite", "question": standalone})

    # The HTTP 200 is already sent by the time this generator runs, so a
    # retrieval failure can only reach the client as an SSE error event.
    try:
        retrieval = _retrieve_context(standalone)
    except Exception as e:
        logger.exception("Retrieval failed during streaming query")
        yield _sse_event({"type": "error", "message": str(e)})
        return

    if not retrieval.matches:
        reason, message = _no_answer_reply(retrieval.raw_match_count)
        yield _sse_event({
            "type": "token",
            "content": message,
        })
        yield _sse_event({
            "type": "done",
            "tokens_used": 0,
            "no_answer_reason": reason,
        })
        return

    sources, matches = retrieval.sources, retrieval.matches

    # Send sources first so the frontend can display them
    yield _sse_event({
        "type": "sources",
        "sources": [s.model_dump() for s in sources],
    })

    try:
        stream = _client.chat.completions.create(
            model=settings.chat_model,
            messages=build_messages(standalone, matches),
            temperature=settings.chat_temperature,
            max_tokens=settings.chat_max_tokens,
            stream=True,
        )

        answer = ""
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                token = chunk.choices[0].delta.content
                answer += token
                yield _sse_event({"type": "token", "content": token})

        if unlisted := _unlisted_files(answer, sources):
            yield _sse_event({"type": "unlisted_files", "names": unlisted})
        yield _sse_event({"type": "done", "rerank_status": retrieval.rerank_status})
        logger.info(f"Streaming complete with {len(sources)} sources")

    except Exception as e:
        logger.exception("Streaming chat completion failed")
        yield _sse_event({"type": "error", "message": str(e)})


def _unlisted_files(answer: str | None, sources: list[SourceReference]) -> list[str]:
    """Names of files the answer mentions although no passage came from them."""
    unlisted = find_unlisted_files(answer or "", [s.document_name for s in sources])
    if unlisted:
        logger.warning(f"Answer names {len(unlisted)} file(s) that are not among its sources")
    return unlisted


def _sse_event(data: dict) -> str:
    """Format a dict as an SSE event string."""
    return f"data: {json.dumps(data)}\n\n"
