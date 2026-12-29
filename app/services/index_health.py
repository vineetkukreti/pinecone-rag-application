"""
Index health and no-answer diagnostics.

Compares the app's SQLite document/chunk inventory against Pinecone so the app
can tell three distinct "no answer" states apart (`no_documents`,
`index_missing_data`, `no_match`) and report an honest `/api/health` status
(`healthy` vs `degraded`).

Only chunks belonging to documents with ``status == "ready"`` count as expected
in Pinecone, so an upload still in progress (``status == "processing"``) or a
failed upload (``status == "error"``) is never mistaken for missing index data.
"""

from __future__ import annotations

import logging
import sqlite3
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import app.config as app_config
from app.schemas.document import HealthResponse, HealthStatus, NoAnswerReason

logger = logging.getLogger(__name__)

NO_DOCUMENTS_MESSAGE = (
    "No documents have been uploaded yet. "
    "Please upload a document before asking questions."
)
PROCESSING_DOCUMENTS_MESSAGE = (
    "Your uploaded documents are still being processed. "
    "Please wait a moment and ask again."
)
INDEX_MISSING_DATA_MESSAGE = (
    "Your documents are listed in the database, but their vectors are missing "
    "from the Pinecone index. Please re-upload your documents to rebuild the search index."
)
NO_MATCH_MESSAGE = (
    "I couldn't find any relevant information in the uploaded documents for that question. "
    "Try rephrasing or asking about a different topic covered in your files."
)


@dataclass(frozen=True)
class DocumentStoreState:
    """Snapshot of documents and chunks recorded in the app's own database."""

    total_documents: int = 0
    ready_documents: int = 0
    processing_documents: int = 0
    total_chunks: int = 0
    ready_chunks: int = 0


def read_store_state_from_session(db) -> DocumentStoreState:
    """Read document and chunk counts using an open SQLAlchemy session."""
    from app.models.document import Chunk, Document

    total_documents = db.query(Document).count()
    ready_documents = db.query(Document).filter(Document.status == "ready").count()
    processing_documents = db.query(Document).filter(Document.status == "processing").count()
    total_chunks = db.query(Chunk).count()
    ready_chunks = (
        db.query(Chunk)
        .join(Document, Chunk.document_id == Document.id)
        .filter(Document.status == "ready")
        .count()
    )
    return DocumentStoreState(
        total_documents=total_documents,
        ready_documents=ready_documents,
        processing_documents=processing_documents,
        total_chunks=total_chunks,
        ready_chunks=ready_chunks,
    )


def _sqlite_path_from_url(database_url: str) -> Path | None:
    """Extract a filesystem path from a SQLite URL, or None for in-memory/other URLs."""
    prefix = "sqlite:///"
    if not database_url.startswith(prefix):
        return None
    raw_path = database_url[len(prefix):]
    if not raw_path or raw_path == ":memory:":
        return None
    return Path(raw_path)


def _read_sqlite_store_state(database_url: str) -> DocumentStoreState:
    """Read counts directly from a SQLite file without creating it if absent."""
    db_path = _sqlite_path_from_url(database_url)
    if db_path is None or not db_path.exists():
        return DocumentStoreState()

    conn = sqlite3.connect(str(db_path))
    try:
        cursor = conn.cursor()
        try:
            doc_row = cursor.execute(
                """
                SELECT
                    COUNT(*),
                    COALESCE(SUM(CASE WHEN status = 'ready' THEN 1 ELSE 0 END), 0),
                    COALESCE(SUM(CASE WHEN status = 'processing' THEN 1 ELSE 0 END), 0)
                FROM documents
                """
            ).fetchone()
            chunk_row = cursor.execute(
                """
                SELECT
                    COUNT(*),
                    COALESCE(SUM(CASE WHEN d.status = 'ready' THEN 1 ELSE 0 END), 0)
                FROM chunks c
                LEFT JOIN documents d ON c.document_id = d.id
                """
            ).fetchone()
        except sqlite3.OperationalError as exc:
            if "no such table" in str(exc).lower():
                return DocumentStoreState()
            raise
    finally:
        conn.close()

    return DocumentStoreState(
        total_documents=int(doc_row[0]),
        ready_documents=int(doc_row[1]),
        processing_documents=int(doc_row[2]),
        total_chunks=int(chunk_row[0]),
        ready_chunks=int(chunk_row[1]),
    )


def read_store_state(database_url: str | None = None) -> DocumentStoreState:
    """
    Read document and chunk counts from the app's database.

    Reuses ``app.database.SessionLocal`` when ``app.database`` is already loaded
    and points at the same URL; otherwise reads the SQLite file directly via
    ``sqlite3``.
    """
    target_url = database_url if database_url is not None else app_config.settings.database_url

    if database_url is None:
        app_database = sys.modules.get("app.database")
        if app_database is not None and str(app_database.engine.url) == target_url:
            db = app_database.SessionLocal()
            try:
                return read_store_state_from_session(db)
            except Exception as exc:
                if "no such table" in str(exc).lower():
                    return DocumentStoreState()
                raise
            finally:
                db.close()

    return _read_sqlite_store_state(target_url)


def diagnose_no_answer(
    *,
    raw_match_count: int,
    store_state: DocumentStoreState | None = None,
    get_vector_count: Callable[[], int | None] | None = None,
) -> tuple[NoAnswerReason, str]:
    """
    Determine why retrieval produced no usable passages for a question.

    Returns ``(reason, user_message)`` where ``reason`` is one of:
    - ``"no_match"``: Pinecone has vectors (or returned low-scoring hits),
      but nothing met the relevance threshold.
    - ``"no_documents"``: No ready chunks exist in the database (including when
      all uploads are still processing or failed).
    - ``"index_missing_data"``: The database has ready chunks, but Pinecone
      returned no matches and reports 0 vectors (or unavailable stats).
    """
    if raw_match_count > 0:
        return "no_match", NO_MATCH_MESSAGE

    state = store_state if store_state is not None else read_store_state()

    if state.ready_chunks == 0:
        if state.processing_documents > 0:
            return "no_documents", PROCESSING_DOCUMENTS_MESSAGE
        return "no_documents", NO_DOCUMENTS_MESSAGE

    vector_count = get_vector_count() if get_vector_count is not None else None
    if vector_count is not None and vector_count > 0:
        return "no_match", NO_MATCH_MESSAGE

    logger.error(
        "Pinecone index appears empty (vector_count=%s) while database has %d ready chunk(s)",
        vector_count,
        state.ready_chunks,
    )
    return "index_missing_data", INDEX_MISSING_DATA_MESSAGE


def evaluate_health(
    *,
    pinecone_connected: bool,
    store_state: DocumentStoreState,
    pinecone_vector_count: int | None,
) -> HealthResponse:
    """Compute an honest HealthResponse from Pinecone status and database counts."""
    issues: list[str] = []

    if not pinecone_connected:
        issues.append("Pinecone is unreachable or the configured index does not exist.")
    elif pinecone_vector_count is None:
        issues.append("Could not read vector statistics from the Pinecone index.")
    elif store_state.ready_chunks > 0 and pinecone_vector_count == 0:
        issues.append(
            f"Database has {store_state.ready_chunks} ready chunk(s), "
            "but the Pinecone index has 0 vectors."
        )

    status: HealthStatus = "degraded" if issues else "healthy"

    return HealthResponse(
        status=status,
        pinecone_connected=pinecone_connected,
        total_documents=store_state.total_documents,
        total_chunks=store_state.total_chunks,
        pinecone_vector_count=pinecone_vector_count,
        issues=issues,
    )


def build_health_report(
    *,
    store_state: DocumentStoreState | None = None,
    db=None,
) -> HealthResponse:
    """Inspect database and Pinecone state and build a HealthResponse."""
    from app.services.pinecone_service import check_connection, get_index_vector_count

    if store_state is None:
        store_state = (
            read_store_state_from_session(db) if db is not None else read_store_state()
        )

    connected = check_connection()
    vector_count = get_index_vector_count() if connected else None

    return evaluate_health(
        pinecone_connected=connected,
        store_state=store_state,
        pinecone_vector_count=vector_count,
    )
