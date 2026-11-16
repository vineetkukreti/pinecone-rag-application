"""
Pydantic schemas for request validation and response serialization.
"""

from datetime import datetime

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


class ChatRequest(BaseModel):
    """Schema for incoming chat/query requests."""

    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The question to ask against uploaded documents.",
    )


class SourceReference(BaseModel):
    """A source chunk that contributed to the answer."""

    document_name: str
    chunk_index: int
    relevance_score: float
    text_preview: str


class ChatResponse(BaseModel):
    """Schema for chat/query responses."""

    answer: str
    sources: list[SourceReference]
    tokens_used: int | None = None


# ─── Health Check ────────────────────────────────────────────────


class HealthResponse(BaseModel):
    """Schema for the health check endpoint."""

    status: str
    pinecone_connected: bool
    total_documents: int
    total_chunks: int
