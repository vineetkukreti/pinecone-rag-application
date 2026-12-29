"""
Pinecone service — manages vector storage and retrieval.

Handles index initialization, vector upsert, similarity search,
and vector deletion operations.
"""

import logging
from dataclasses import dataclass

from pinecone import Pinecone, ServerlessSpec

from app.config import settings
from app.utils.helpers import timed

logger = logging.getLogger(__name__)

# Initialize Pinecone client
_pc = Pinecone(api_key=settings.pinecone_api_key)

# Cached index handle — avoids list_indexes() API call on every request
_cached_index = None


def get_or_create_index():
    """
    Get the Pinecone index, creating it if it doesn't exist.

    Uses a module-level cache to avoid the expensive list_indexes()
    API roundtrip (~200-500ms) on every single request.

    Returns:
        A Pinecone index instance ready for operations.
    """
    global _cached_index

    if _cached_index is not None:
        return _cached_index

    existing_indexes = [idx.name for idx in _pc.list_indexes()]

    if settings.pinecone_index_name not in existing_indexes:
        logger.info(f"Creating Pinecone index: {settings.pinecone_index_name}")
        _pc.create_index(
            name=settings.pinecone_index_name,
            dimension=settings.embedding_dimensions,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        logger.info(f"Index '{settings.pinecone_index_name}' created successfully.")

    _cached_index = _pc.Index(settings.pinecone_index_name)
    return _cached_index


@timed
def upsert_vectors(
    vectors: list[dict],
    namespace: str = "",
) -> int:
    """
    Upsert (insert or update) vectors into Pinecone.

    Args:
        vectors: List of dicts with keys: 'id', 'values', 'metadata'.
        namespace: Optional namespace for multi-tenant isolation.

    Returns:
        Number of vectors upserted.
    """
    index = get_or_create_index()

    # Pinecone recommends batches of 100 vectors
    batch_size = 100
    total_upserted = 0

    for i in range(0, len(vectors), batch_size):
        batch = vectors[i : i + batch_size]
        index.upsert(vectors=batch, namespace=namespace)
        total_upserted += len(batch)
        logger.info(
            f"Upserted batch {i // batch_size + 1}: {len(batch)} vectors "
            f"(total: {total_upserted}/{len(vectors)})"
        )

    return total_upserted


@timed
def query_vectors(
    query_embedding: list[float],
    top_k: int | None = None,
    filter_dict: dict | None = None,
    namespace: str = "",
) -> list[dict]:
    """
    Query Pinecone for similar vectors.

    Args:
        query_embedding: The query vector to search with.
        top_k: Number of results to return. Defaults to config value.
        filter_dict: Optional metadata filter (e.g., {"file_type": "pdf"}).
        namespace: Optional namespace.

    Returns:
        List of match dicts with keys: 'id', 'score', 'metadata'.
    """
    index = get_or_create_index()
    top_k = top_k or settings.top_k_results

    results = index.query(
        vector=query_embedding,
        top_k=top_k,
        include_metadata=True,
        filter=filter_dict,
        namespace=namespace,
    )

    matches = []
    for match in results.get("matches", []):
        matches.append({
            "id": match["id"],
            "score": match["score"],
            "metadata": match.get("metadata", {}),
        })

    logger.info(f"Query returned {len(matches)} matches (top_k={top_k})")
    return matches


@timed
def delete_vectors_by_document(document_id: str, namespace: str = "") -> int:
    """
    Delete all vectors associated with a specific document.

    Uses metadata filtering to find and delete vectors belonging
    to the given document_id.

    Args:
        document_id: The document ID whose vectors should be deleted.
        namespace: Optional namespace.

    Returns:
        Number of vectors targeted for deletion.
    """
    index = get_or_create_index()

    try:
        # Delete by metadata filter
        index.delete(
            filter={"document_id": {"$eq": document_id}},
            namespace=namespace,
        )
        logger.info(f"Deleted vectors for document_id={document_id}")
        return 1  # Pinecone doesn't return exact count for filter deletes
    except Exception as e:
        logger.exception(f"Failed to delete vectors for document_id={document_id}")
        raise RuntimeError(f"Vector deletion failed: {str(e)}") from e


def check_connection() -> bool:
    """Check if Pinecone is reachable and the index exists."""
    try:
        indexes = _pc.list_indexes()
        return any(idx.name == settings.pinecone_index_name for idx in indexes)
    except Exception:
        logger.exception("Pinecone connection check failed")
        return False


def _read_field(obj, key: str, default=None):
    """Read a field from either a dict-like Pinecone response or an attribute object."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    if hasattr(obj, key):
        return getattr(obj, key)
    getter = getattr(obj, "get", None)
    if callable(getter):
        return getter(key, default)
    return default


def _extract_vector_count(stats, namespace: str = "") -> int | None:
    """Extract the vector count for ``namespace`` from a describe_index_stats() reply."""
    if stats is None:
        return None

    namespaces = _read_field(stats, "namespaces")
    if isinstance(namespaces, dict) and namespaces:
        if namespace in namespaces:
            ns_count = _read_field(namespaces[namespace], "vector_count")
            if ns_count is not None:
                return int(ns_count)
        else:
            return 0
    elif namespace:
        return 0

    total = _read_field(stats, "total_vector_count")
    return int(total) if total is not None else None


def get_index_vector_count(namespace: str = "") -> int | None:
    """
    Return the number of vectors currently stored in the Pinecone index,
    or ``None`` if stats cannot be read.

    Uses the cached index handle or opens a handle directly without calling
    ``create_index`` so diagnostics and health checks never mutate Pinecone.
    """
    try:
        index = _cached_index if _cached_index is not None else _pc.Index(settings.pinecone_index_name)
        stats = index.describe_index_stats()
        return _extract_vector_count(stats, namespace=namespace)
    except Exception:
        logger.exception("Failed to read Pinecone index stats")
        return None


@dataclass
class VectorRecord:
    """Helper to construct a vector record for upserting."""

    id: str
    values: list[float]
    metadata: dict

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "values": self.values,
            "metadata": self.metadata,
        }
