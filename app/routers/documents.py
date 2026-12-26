"""
Document router — handles file upload, listing, and deletion endpoints.

Orchestrates the full document processing pipeline:
upload → parse → chunk → embed → store in Pinecone + SQLite.
"""

import logging
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from app.config import settings
from app.database import get_db
from app.models.document import Chunk, Document
from app.schemas.document import (
    DocumentDeleteResponse,
    DocumentListResponse,
    DocumentResponse,
    DocumentUploadResponse,
)
from app.services.embedding_service import generate_embeddings_batch
from app.services.file_parser import FileParserError, get_file_type, parse_file
from app.services.pinecone_service import (
    VectorRecord,
    delete_vectors_by_document,
    upsert_vectors,
)
from app.services.text_chunker import chunk_text
from app.utils.helpers import ALLOWED_FILE_TYPES

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/documents", tags=["Documents"])


def _clean_up_failed_upload(db: Session, doc_id: str, vectors_sent: bool) -> bool:
    """
    Undo a failed upload: delete its vectors, then record the outcome.

    The document ends as "error" if nothing is left in Pinecone, or as
    "cleanup_failed" if the vectors could not be deleted. Deleting the document
    through the API retries the vector deletion. Never raises, so the caller can
    report the original error.

    Returns:
        True if no vectors were left behind.
    """
    cleaned = True
    if vectors_sent:
        try:
            delete_vectors_by_document(doc_id)
        except Exception:
            logger.exception(f"Vectors of failed upload {doc_id} are still in Pinecone")
            cleaned = False

    try:
        # A failed commit leaves the session unusable until it is rolled back.
        db.rollback()
        document = db.get(Document, doc_id)
        if document is not None:
            document.status = "error" if cleaned else "cleanup_failed"
            db.commit()
    except Exception:
        # The document stays "processing", which also keeps it out of retrieval.
        db.rollback()
        logger.exception(f"Could not record the failure of upload {doc_id}")

    return cleaned


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a document for RAG processing",
)
async def upload_document(
    file: UploadFile,
    db: Session = Depends(get_db),
):
    """
    Upload a document, extract text, create chunks, generate embeddings,
    and store vectors in Pinecone.

    Supported formats: TXT, PDF, DOCX, XLSX, CSV
    """
    # ── Validate file type ────────────────────────────────────
    try:
        file_type = get_file_type(file.filename)
    except FileParserError as e:
        raise HTTPException(status_code=400, detail=str(e))

    if file_type not in ALLOWED_FILE_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Allowed: {', '.join(sorted(ALLOWED_FILE_TYPES))}",
        )

    # ── Save file to disk ─────────────────────────────────────
    doc_id = str(uuid.uuid4())
    file_extension = Path(file.filename).suffix
    saved_filename = f"{doc_id}{file_extension}"
    file_path = settings.upload_dir / saved_filename

    try:
        content = await file.read()
        file_size = len(content)
        file_path.write_bytes(content)
        logger.info(f"Saved file: {file.filename} ({file_size} bytes) → {saved_filename}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save file: {str(e)}")

    # ── Create document record (status: processing) ──────────
    document = Document(
        id=doc_id,
        filename=file.filename,
        file_type=file_type,
        file_size=file_size,
        status="processing",
    )
    db.add(document)
    db.commit()

    vectors_sent = False

    try:
        # ── Parse file content ────────────────────────────────
        extracted_text = parse_file(file_path, file.filename)

        # ── Chunk the text ────────────────────────────────────
        chunks = chunk_text(extracted_text)

        if not chunks:
            raise FileParserError("No text chunks could be created from the document.")

        # ── Generate embeddings for all chunks ────────────────
        chunk_texts = [c.text for c in chunks]
        embeddings = generate_embeddings_batch(chunk_texts)

        # ── Prepare Pinecone vectors ──────────────────────────
        vector_records = []
        chunk_models = []

        for chunk, embedding in zip(chunks, embeddings):
            vector_id = str(uuid.uuid4())

            record = VectorRecord(
                id=vector_id,
                values=embedding,
                metadata={
                    "document_id": doc_id,
                    "document_name": file.filename,
                    "chunk_index": chunk.index,
                    "chunk_text": chunk.text,
                    "file_type": file_type,
                },
            )
            vector_records.append(record.to_dict())

            chunk_model = Chunk(
                id=str(uuid.uuid4()),
                document_id=doc_id,
                chunk_index=chunk.index,
                text=chunk.text,
                char_count=chunk.char_count,
                vector_id=vector_id,
            )
            chunk_models.append(chunk_model)

        # ── Upsert vectors to Pinecone ────────────────────────
        # Set before the call: a batch can be stored even if the call fails.
        vectors_sent = True
        upsert_vectors(vector_records)

        # ── Save chunks to SQLite ─────────────────────────────
        db.add_all(chunk_models)
        document.chunk_count = len(chunk_models)
        document.status = "ready"
        db.commit()

    except Exception as e:
        logger.exception(f"Failed to process document: {file.filename}")
        detail = f"Document processing failed: {str(e)}"
        if not _clean_up_failed_upload(db, doc_id, vectors_sent):
            detail += " Some of its vectors could not be removed; delete the document to retry."
        raise HTTPException(status_code=500, detail=detail)

    finally:
        # Clean up the temporary file
        if file_path.exists():
            file_path.unlink()

    # Outside the try block: once committed, the document must not be cleaned up.
    db.refresh(document)
    logger.info(
        f"Document '{file.filename}' processed successfully: "
        f"{len(chunk_models)} chunks, {len(vector_records)} vectors"
    )

    return DocumentUploadResponse(
        message=f"Document '{file.filename}' uploaded and processed successfully.",
        document=DocumentResponse.model_validate(document),
    )


@router.get(
    "",
    response_model=DocumentListResponse,
    summary="List all uploaded documents",
)
def list_documents(db: Session = Depends(get_db)):
    """Retrieve a list of all uploaded documents with their metadata."""
    documents = db.query(Document).order_by(Document.created_at.desc()).all()
    return DocumentListResponse(
        total=len(documents),
        documents=[DocumentResponse.model_validate(doc) for doc in documents],
    )


@router.get(
    "/{document_id}",
    response_model=DocumentResponse,
    summary="Get a single document by ID",
)
def get_document(document_id: str, db: Session = Depends(get_db)):
    """Retrieve details of a specific document."""
    document = db.query(Document).filter(Document.id == document_id).first()
    if not document:
        raise HTTPException(status_code=404, detail="Document not found.")
    return DocumentResponse.model_validate(document)


@router.delete(
    "/{document_id}",
    response_model=DocumentDeleteResponse,
    summary="Delete a document and its vectors",
)
def delete_document(document_id: str, db: Session = Depends(get_db)):
    """
    Delete a document, its chunks from SQLite, and all associated
    vectors from Pinecone.

    This ensures that deleted documents no longer appear in search results.
    """
    document = db.query(Document).filter(Document.id == document_id).first()
    if not document:
        raise HTTPException(status_code=404, detail="Document not found.")

    filename = document.filename
    chunk_count = document.chunk_count

    try:
        # Step 1: Delete vectors from Pinecone
        delete_vectors_by_document(document_id)

        # Step 2: Delete document (cascades to chunks) from SQLite
        db.delete(document)
        db.commit()

        logger.info(f"Deleted document '{filename}' (id={document_id}, chunks={chunk_count})")

        return DocumentDeleteResponse(
            message=f"Document '{filename}' and all associated data deleted successfully.",
            document_id=document_id,
            vectors_deleted=chunk_count,
        )

    except Exception as e:
        db.rollback()
        logger.exception(f"Failed to delete document: {document_id}")
        raise HTTPException(status_code=500, detail=f"Deletion failed: {str(e)}")
