"""
Application configuration module.
Loads environment variables and provides typed settings for the application.
"""

import os
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Base directory of the project
BASE_DIR = Path(__file__).resolve().parent.parent


def _validate_cors_origin(raw_origin: str) -> str:
    """Validate and normalize a single HTTP(S) origin (scheme://host[:port])."""
    origin = raw_origin.strip()
    if origin == "*" or "*" in origin:
        raise ValueError(
            "Wildcard '*' is not allowed in CORS_ALLOWED_ORIGINS; "
            "list exact origins (e.g. https://app.example) instead."
        )
    if origin.lower() == "null":
        raise ValueError("Opaque origin 'null' is not allowed in CORS_ALLOWED_ORIGINS.")

    if any(ch.isspace() for ch in origin):
        raise ValueError(f"Invalid CORS origin {raw_origin!r}: whitespace is not allowed.")

    normalized = origin.removesuffix("/")
    parsed = urlsplit(normalized)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(
            f"Invalid CORS origin {raw_origin!r}: scheme must be http or https."
        )
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(
            f"Invalid CORS origin {raw_origin!r}: credentials are not allowed."
        )
    if not parsed.hostname or parsed.netloc.endswith(":"):
        raise ValueError(f"Invalid CORS origin {raw_origin!r}: host is required.")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"Invalid CORS origin {raw_origin!r}: {exc}") from exc
    if port is not None and not (1 <= port <= 65535):
        raise ValueError(
            f"Invalid CORS origin {raw_origin!r}: port must be between 1 and 65535."
        )
    if parsed.path or parsed.query or parsed.fragment:
        raise ValueError(
            f"Invalid CORS origin {raw_origin!r}: must not include a path, query, or fragment."
        )

    host = parsed.hostname
    if ":" in host:
        host = f"[{host}]"
    netloc = f"{host}:{port}" if port is not None else host
    return f"{parsed.scheme}://{netloc}"


def validate_cors_origins(origins: Iterable[str]) -> tuple[str, ...]:
    """Validate, normalize, and deduplicate an iterable of CORS origins."""
    if isinstance(origins, (str, bytes)):
        raise TypeError(
            "cors_allowed_origins must be an iterable of origin strings, not a single str."
        )
    validated: list[str] = []
    for entry in origins:
        cleaned = entry.strip()
        if cleaned:
            validated.append(_validate_cors_origin(cleaned))
    return tuple(dict.fromkeys(validated))


def parse_cors_origins(raw: str) -> tuple[str, ...]:
    """Parse a comma-separated CORS_ALLOWED_ORIGINS string into validated origins."""
    if not raw or not raw.strip():
        return ()
    return validate_cors_origins(raw.split(","))


@dataclass(frozen=True)
class Settings:
    """Immutable application settings loaded from environment variables."""

    # OpenAI
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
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

    # CORS: empty by default because the web UI is served from the same origin
    cors_allowed_origins: tuple[str, ...] = field(
        default_factory=lambda: parse_cors_origins(os.getenv("CORS_ALLOWED_ORIGINS", ""))
    )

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

        object.__setattr__(
            self,
            "cors_allowed_origins",
            validate_cors_origins(self.cors_allowed_origins),
        )

        # Ensure upload directory exists
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        (BASE_DIR / "data").mkdir(parents=True, exist_ok=True)


# Singleton instance — import this across the application
settings = Settings()
