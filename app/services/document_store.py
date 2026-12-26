"""
Document store — SQLite lookups needed by the retrieval pipeline.

Kept apart from chat_service so the RAG pipeline does not depend on SQLAlchemy
directly.
"""

from app.database import SessionLocal
from app.models.document import Document


def unready_document_ids() -> list[str]:
    """
    Return the IDs of documents whose vectors must not be used in answers.

    That is every document that is not "ready": still processing, failed, or
    failed with vectors that could not be removed from Pinecone.
    """
    with SessionLocal() as db:
        rows = db.query(Document.id).filter(Document.status != "ready").all()
    return [row.id for row in rows]
