"""
Pinecone RAG Chatbot — FastAPI Application Entry Point

A production-grade RAG (Retrieval-Augmented Generation) chatbot that enables
users to upload documents, process them into vector embeddings, and chat with
their content using OpenAI GPT and Pinecone vector search.
"""

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.config import BASE_DIR, settings
from app.database import create_tables, get_db
from app.models.document import Chunk, Document
from app.routers import chat, documents
from app.schemas.document import HealthResponse
from app.services.pinecone_service import check_connection
from app.utils.helpers import setup_logging

# Configure logging
setup_logging()
logger = logging.getLogger(__name__)

# ─── Application Factory ────────────────────────────────────────

app = FastAPI(
    title="📎 Pinecone RAG Chatbot",
    description=(
        "Upload documents (PDF, TXT, DOCX, XLSX, CSV) and chat with their "
        "content using AI-powered semantic search and GPT responses."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# ─── Middleware ──────────────────────────────────────────────────

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Static Files ───────────────────────────────────────────────

app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")

# ─── Routers ────────────────────────────────────────────────────

app.include_router(documents.router)
app.include_router(chat.router)


# ─── Lifecycle Events ───────────────────────────────────────────

@app.on_event("startup")
def on_startup():
    """Initialize database tables and ensure Pinecone index exists."""
    logger.info("🚀 Starting Pinecone RAG Chatbot...")
    create_tables()
    logger.info("✅ Database tables initialized.")

    try:
        from app.services.pinecone_service import get_or_create_index
        # proactively create/verify index
        get_or_create_index()
        logger.info(f"✅ Pinecone index '{settings.pinecone_index_name}' verified/created.")
    except Exception as e:
        logger.exception("⚠️  Failed to initialize Pinecone index.")


# ─── Root & Health Endpoints ────────────────────────────────────

@app.get("/", include_in_schema=False)
def root():
    """Serve the frontend application."""
    from fastapi.responses import FileResponse
    return FileResponse(str(BASE_DIR / "static" / "index.html"))


@app.get("/api/health", response_model=HealthResponse, tags=["System"])
def health_check():
    """Check system health: database connectivity, Pinecone status, and stats."""
    db = next(get_db())
    try:
        total_docs = db.query(Document).count()
        total_chunks = db.query(Chunk).count()
    finally:
        db.close()

    return HealthResponse(
        status="healthy",
        pinecone_connected=check_connection(),
        total_documents=total_docs,
        total_chunks=total_chunks,
    )
