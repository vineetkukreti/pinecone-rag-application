"""
Chat service — orchestrates RAG query pipeline.

Handles the full flow: follow-up rewriting → query embedding → vector search → context assembly → LLM response.
Supports both blocking and streaming (SSE) response modes for fast perceived latency.
"""

import json
import logging
from collections.abc import Generator

from openai import OpenAI

from app.config import settings
from app.schemas.document import ChatResponse, ChatTurn, SourceReference
from app.services.embedding_service import generate_embedding
from app.services.pinecone_service import query_vectors
from app.services.question_rewriter import to_standalone_question
from app.services.reranker_service import rerank
from app.utils.helpers import timed

logger = logging.getLogger(__name__)

# Initialize OpenAI client for chat completions
_client = OpenAI(api_key=settings.openai_api_key)

# System prompt for the RAG chatbot
SYSTEM_PROMPT = """You are an intelligent document assistant. Your role is to answer 
questions ONLY based on the provided context from uploaded documents.

Rules:
1. Answer ONLY using information found in the provided context.
2. If the context doesn't contain enough information, say so clearly.
3. When referencing information, mention which document it came from.
4. Be concise, accurate, and well-structured in your responses.
5. Use bullet points or numbered lists when appropriate.
6. Do NOT make up information that is not in the context.
7. If asked about something completely unrelated to the documents, politely redirect 
   the user to ask about their uploaded documents."""


@timed
def _retrieve_context(question: str) -> tuple[str, list[SourceReference], list[dict]]:
    """
    Shared retrieval logic: embed the question, search Pinecone, build context.

    Returns:
        Tuple of (context_string, source_references, raw_matches).
    """
    # Step 1: Generate query embedding (cached via LRU)
    query_embedding = generate_embedding(question)

    # Step 2: Search for relevant chunks in Pinecone
    matches = query_vectors(
        query_embedding=list(query_embedding),  # convert tuple back to list
        top_k=settings.top_k_results,
    )

    # Step 3: Filter by score threshold — skip low-relevance results
    filtered_matches = [
        m for m in matches if m["score"] >= settings.score_threshold
    ]

    if not filtered_matches:
        return "", [], []

    # Step 4: Rerank using cross-encoder for more accurate relevance scoring
    reranked_matches = rerank(question, filtered_matches)

    # Step 5: Build context from reranked matches
    context_parts = []
    sources = []

    for match in reranked_matches:
        metadata = match["metadata"]
        chunk_text = metadata.get("chunk_text", "")
        doc_name = metadata.get("document_name", "Unknown")
        chunk_index = metadata.get("chunk_index", 0)
        score = match["score"]

        context_parts.append(
            f"[Source: {doc_name}, Chunk {chunk_index + 1}]\n{chunk_text}"
        )

        sources.append(SourceReference(
            document_name=doc_name,
            chunk_index=chunk_index,
            relevance_score=round(score, 4),
            text_preview=chunk_text[:200] + "..." if len(chunk_text) > 200 else chunk_text,
        ))

    context = "\n\n---\n\n".join(context_parts)
    return context, sources, reranked_matches


def _build_user_message(question: str, context: str) -> str:
    """Build the user message with context for the LLM."""
    return f"""Context from uploaded documents:

{context}

---

Question: {question}

Please provide a comprehensive answer based on the context above."""


@timed
def process_query(question: str, history: list[ChatTurn] | None = None) -> ChatResponse:
    """
    Process a user's question using the full RAG pipeline (blocking mode).

    Steps:
        1. If there are earlier turns, rewrite the question to stand alone.
        2. Generate embedding for the question.
        3. Search Pinecone for relevant document chunks.
        4. Build context from retrieved chunks.
        5. Send context + question to GPT for answer generation.

    Args:
        question: The user's question string.
        history: Earlier turns, oldest first, used only to understand a follow-up.

    Returns:
        ChatResponse with generated answer and source references.
    """
    logger.info(f"Processing query: '{question[:100]}...'")

    standalone = to_standalone_question(question, history or [])
    rewritten = standalone if standalone != question else None

    context, sources, matches = _retrieve_context(standalone)

    if not matches:
        return ChatResponse(
            answer="I couldn't find any relevant information in the uploaded documents. "
                   "Please make sure you've uploaded documents related to your question.",
            sources=[],
            tokens_used=0,
            rewritten_question=rewritten,
        )

    user_message = _build_user_message(standalone, context)

    try:
        response = _client.chat.completions.create(
            model=settings.chat_model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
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
        - "data: {"type": "done", "tokens_used": N}\n\n"     (final event)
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
        context, sources, matches = _retrieve_context(standalone)
    except Exception as e:
        logger.exception("Retrieval failed during streaming query")
        yield _sse_event({"type": "error", "message": str(e)})
        return

    if not matches:
        yield _sse_event({
            "type": "token",
            "content": "I couldn't find any relevant information in the uploaded documents. "
                       "Please make sure you've uploaded documents related to your question.",
        })
        yield _sse_event({"type": "done", "tokens_used": 0})
        return

    # Send sources first so the frontend can display them
    yield _sse_event({
        "type": "sources",
        "sources": [s.model_dump() for s in sources],
    })

    user_message = _build_user_message(standalone, context)

    try:
        stream = _client.chat.completions.create(
            model=settings.chat_model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            temperature=settings.chat_temperature,
            max_tokens=settings.chat_max_tokens,
            stream=True,
        )

        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                token = chunk.choices[0].delta.content
                yield _sse_event({"type": "token", "content": token})

        yield _sse_event({"type": "done"})
        logger.info(f"Streaming complete with {len(sources)} sources")

    except Exception as e:
        logger.exception("Streaming chat completion failed")
        yield _sse_event({"type": "error", "message": str(e)})


def _sse_event(data: dict) -> str:
    """Format a dict as an SSE event string."""
    return f"data: {json.dumps(data)}\n\n"
