"""
Shared utility functions used across the application.
"""

import functools
import logging
import sys
import time

logger = logging.getLogger(__name__)


def timed(func):
    """
    Decorator that logs the execution time of a function.

    Outputs a log line like:
        ⏱️  generate_embedding took 0.342s
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        logger.info(f"⏱️  {func.__qualname__} took {elapsed:.3f}s")
        return result
    return wrapper

ALLOWED_FILE_TYPES = {"txt", "pdf", "docx", "xlsx", "csv"}

FILE_TYPE_ICONS = {
    "txt": "📝",
    "pdf": "📄",
    "docx": "📃",
    "xlsx": "📊",
    "csv": "📈",
}


def format_file_size(size_bytes: int) -> str:
    """Convert bytes to a human-readable file size string."""
    for unit in ["B", "KB", "MB", "GB"]:
        if size_bytes < 1024:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f} TB"


def setup_logging() -> None:
    """Configure application-wide logging."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout),
        ],
    )

    # Suppress noisy third-party loggers
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
