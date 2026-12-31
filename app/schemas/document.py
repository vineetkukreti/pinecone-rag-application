"""
Pydantic schemas for request validation and response serialization.
"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


# ─── Document Schemas ────────────────────────────────────────────


class DocumentResponse(BaseModel):
    """Schema for a single document in API responses."""

    id: str
    filename: str
    file_type: str
    file_size: int
    chunk_count: int
    status: str
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


class DocumentListResponse(BaseModel):
    """Schema for listing all documents."""

    total: int
    documents: list[DocumentResponse]


class DocumentUploadResponse(BaseModel):
    """Schema returned after a successful document upload."""

    message: str
    document: DocumentResponse


class DocumentDeleteResponse(BaseModel):
    """Schema returned after a successful document deletion."""

    message: str
    document_id: str
    vectors_deleted: int


# ─── Chat Schemas ────────────────────────────────────────────────


MAX_QUESTION_CHARS = 2000


class ChatTurn(BaseModel):
    """One earlier question and the answer it received."""

    question: str = Field(..., min_length=1, max_length=MAX_QUESTION_CHARS)
    answer: str = Field(..., max_length=20_000)


class ChatRequest(BaseModel):
    """Schema for incoming chat/query requests."""

    question: str = Field(
        ...,
        min_length=1,
        max_length=MAX_QUESTION_CHARS,
        description="The question to ask against uploaded documents.",
    )
    history: list[ChatTurn] = Field(
        default_factory=list,
        max_length=20,
        description="Earlier turns, oldest first, used only to understand a follow-up "
                    "question. The server keeps no conversation state.",
    )


class SourceReference(BaseModel):
    """A source chunk that contributed to the answer."""

    document_name: str
    chunk_index: int
    relevance_score: float
    text_preview: str


NoAnswerReason = Literal["no_documents", "index_missing_data", "no_match"]
RerankStatus = Literal["reranked", "no_key", "not_installed", "timeout", "error"]
HealthStatus = Literal["healthy", "degraded"]


class ChatResponse(BaseModel):
    """Schema for chat/query responses."""

    answer: str
    sources: list[SourceReference]
    tokens_used: int | None = Field(
        None, description="Tokens used to write the answer. Excludes rewriting a follow-up."
    )
    rewritten_question: str | None = Field(
        None,
        description="The question that was searched for and answered, if it differs from "
                    "the one sent.",
    )
    unlisted_files: list[str] = Field(
        default_factory=list,
        description="File names in the answer that are not among the sources. A document may "
                    "mention another file, so this is a prompt to check, not proof of an error.",
    )
    no_answer_reason: NoAnswerReason | None = Field(
        None,
        description=(
            "Why no answer could be generated from the uploaded documents: "
            "'no_documents' (nothing ready in the database), "
            "'index_missing_data' (database has ready chunks, but Pinecone has no vectors), "
            "or 'no_match' (search found nothing above the relevance threshold)."
        ),
    )
    rerank_status: RerankStatus | None = Field(
        None,
        description=(
            "Whether the reranker ordered the sources: 'reranked' if it did. Otherwise they are "
            "in vector-search order because there is no Cohere key ('no_key'), the package is "
            "missing ('not_installed'), or the call timed out ('timeout') or failed ('error'). "
            "Null when no passage was found."
        ),
    )


# ─── Health Check ────────────────────────────────────────────────


class HealthResponse(BaseModel):
    """Schema for the health check endpoint."""

    status: HealthStatus
    pinecone_connected: bool
    total_documents: int
    total_chunks: int
    pinecone_vector_count: int | None = Field(
        None,
        description="Vector count reported by the Pinecone index, or null when unreachable.",
    )
    issues: list[str] = Field(
        default_factory=list,
        description="Reasons why status is 'degraded'; empty when 'healthy'.",
    )
