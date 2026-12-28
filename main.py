"""
Pinecone RAG Chatbot — FastAPI Application Entry Point

A production-grade RAG (Retrieval-Augmented Generation) chatbot that enables
users to upload documents, process them into vector embeddings, and chat with
their content using OpenAI GPT and Pinecone vector search.
"""

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import BASE_DIR, Settings, settings
from app.database import create_tables, get_db
from app.models.document import Chunk, Document
from app.routers import chat, documents
from app.schemas.document import HealthResponse
from app.services.pinecone_service import check_connection
from app.utils.helpers import setup_logging

# Configure logging
setup_logging()
logger = logging.getLogger(__name__)

# CORS policy when CORS_ALLOWED_ORIGINS is explicitly configured.
# Credentials are always disabled (the app has no login) and methods/headers
# are restricted to what the API actually accepts.
CORS_ALLOWED_METHODS = ("GET", "POST", "DELETE")
CORS_ALLOWED_HEADERS = ("Content-Type",)


# ─── Application Factory ────────────────────────────────────────

def create_app(app_settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    active_settings = settings if app_settings is None else app_settings

    application = FastAPI(
        title="📎 Pinecone RAG Chatbot",
        description=(
            "Upload documents (PDF, TXT, DOCX, XLSX, CSV) and chat with their "
            "content using AI-powered semantic search and GPT responses."
        ),
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # ─── Middleware ──────────────────────────────────────────────
    # The frontend is served from the same origin, so cross-origin access is
    # disabled unless CORS_ALLOWED_ORIGINS explicitly lists trusted origins.
    if active_settings.cors_allowed_origins:
        application.add_middleware(
            CORSMiddleware,
            allow_origins=list(active_settings.cors_allowed_origins),
            allow_credentials=False,
            allow_methods=list(CORS_ALLOWED_METHODS),
            allow_headers=list(CORS_ALLOWED_HEADERS),
        )

    # ─── Static Files ───────────────────────────────────────────
    application.mount(
        "/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static"
    )

    # ─── Routers ────────────────────────────────────────────────
    application.include_router(documents.router)
    application.include_router(chat.router)

    # ─── Lifecycle Events ───────────────────────────────────────
    @application.on_event("startup")
    def on_startup():
        """Initialize database tables and ensure Pinecone index exists."""
        logger.info("🚀 Starting Pinecone RAG Chatbot...")
        create_tables()
        logger.info("✅ Database tables initialized.")

        try:
            from app.services.pinecone_service import get_or_create_index
            # proactively create/verify index
            get_or_create_index()
            logger.info(
                f"✅ Pinecone index '{active_settings.pinecone_index_name}' verified/created."
            )
        except Exception:
            logger.exception("⚠️  Failed to initialize Pinecone index.")

    # ─── Root & Health Endpoints ────────────────────────────────
    @application.get("/", include_in_schema=False)
    def root():
        """Serve the frontend application."""
        return FileResponse(str(BASE_DIR / "static" / "index.html"))

    @application.get("/api/health", response_model=HealthResponse, tags=["System"])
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

    return application


app = create_app()
