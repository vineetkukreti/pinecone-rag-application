"""
Application configuration module.
Loads environment variables and provides typed settings for the application.
"""

import math
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Base directory of the project
BASE_DIR = Path(__file__).resolve().parent.parent


def _timeout(name: str, default: float) -> float:
    try:
        value = float(os.getenv(name, str(default)))
        if math.isfinite(value) and value > 0:
            return value
    except ValueError:
        pass
    raise ValueError(f"{name} must be a positive finite number of seconds.")


@dataclass(frozen=True)
class Settings:
    """Immutable application settings loaded from environment variables."""

    # OpenAI
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    embedding_timeout_seconds: float = field(
        default_factory=lambda: _timeout("EMBEDDING_TIMEOUT_SECONDS", 30)
    )
    answer_timeout_seconds: float = field(
        default_factory=lambda: _timeout("ANSWER_TIMEOUT_SECONDS", 45)
    )
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = 1536
    chat_model: str = "gpt-4o-mini"
    chat_temperature: float = 0.3
    chat_max_tokens: int = 1024

    # Pinecone
    pinecone_api_key: str = field(default_factory=lambda: os.getenv("PINECONE_API_KEY", ""))
    pinecone_index_name: str = field(default_factory=lambda: os.getenv("INDEX_NAME", "dev-rag-index"))

    # Chunking
    chunk_size: int = 1000
    chunk_overlap: int = 200

    # Search
    top_k_results: int = 10  # retrieve more candidates for reranking
    score_threshold: float = 0.1

    # Reranker (Cohere)
    cohere_api_key: str = field(default_factory=lambda: os.getenv("COHERE_API_KEY", ""))
    rerank_model: str = "rerank-english-v3.0"
    rerank_top_n: int = 3  # keep top N after reranking
    rerank_timeout_seconds: float = 10.0  # then fall back to vector order

    # Follow-up questions: earlier turns are used to make a question stand alone
    history_turns: int = 3  # most recent turns shown to the rewriter
    history_answer_chars: int = 2000  # of each earlier answer
    rewrite_max_tokens: int = 512
    rewrite_timeout_seconds: float = 10.0  # then use the question as typed

    # Streaming
    stream_enabled: bool = True

    # Paths
    upload_dir: Path = field(default_factory=lambda: BASE_DIR / "uploads")
    database_url: str = field(
        default_factory=lambda: f"sqlite:///{BASE_DIR / 'data' / 'rag_app.db'}"
    )

    def __post_init__(self) -> None:
        """Validate required settings and ensure directories exist."""
        if not self.openai_api_key:
            raise ValueError("OPENAI_API_KEY environment variable is not set.")
        if not self.pinecone_api_key:
            raise ValueError("PINECONE_API_KEY environment variable is not set.")

        # Ensure upload directory exists
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        (BASE_DIR / "data").mkdir(parents=True, exist_ok=True)


# Singleton instance — import this across the application
settings = Settings()
