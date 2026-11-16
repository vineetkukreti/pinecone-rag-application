"""
Embedding service — generates vector embeddings using OpenAI's API.

Uses OpenAI's text-embedding-3-small model for cost-effective,
high-quality embeddings with 1536 dimensions.

Includes LRU caching for query embeddings to skip API calls on
repeated identical questions.
"""

import logging
from functools import lru_cache

from openai import OpenAI

from app.config import settings
from app.utils.helpers import timed

logger = logging.getLogger(__name__)

# Initialize OpenAI client
_client = OpenAI(api_key=settings.openai_api_key)


@lru_cache(maxsize=128)
@timed
def generate_embedding(text: str) -> tuple[float, ...]:
    """
    Generate a vector embedding for a single text string.

    Results are cached (LRU, 128 entries) so repeated identical queries
    skip the OpenAI API call entirely (~200-400ms saved per cache hit).

    Args:
        text: The text to embed.

    Returns:
        A tuple of floats representing the embedding vector.
        (Tuple is used instead of list for hashability / caching.)

    Raises:
        RuntimeError: If the API call fails.
    """
    try:
        response = _client.embeddings.create(
            input=text,
            model=settings.embedding_model,
        )
        # Return as tuple for LRU cache hashability
        return tuple(response.data[0].embedding)
    except Exception as e:
        logger.exception(f"Failed to generate embedding for text ({len(text)} chars)")
        raise RuntimeError(f"Embedding generation failed: {str(e)}") from e


@timed
def generate_embeddings_batch(texts: list[str]) -> list[list[float]]:
    """
    Generate vector embeddings for a batch of texts.

    OpenAI's API supports batching — sending multiple texts in one call
    is more efficient than calling one at a time.

    Args:
        texts: List of text strings to embed.

    Returns:
        List of embedding vectors, one per input text.

    Raises:
        RuntimeError: If the API call fails.
    """
    if not texts:
        return []

    # OpenAI recommends batches of ~2048 texts max
    max_batch_size = 2048
    all_embeddings = []

    for i in range(0, len(texts), max_batch_size):
        batch = texts[i : i + max_batch_size]

        try:
            response = _client.embeddings.create(
                input=batch,
                model=settings.embedding_model,
            )
            # Sort by index to maintain order
            sorted_data = sorted(response.data, key=lambda x: x.index)
            batch_embeddings = [item.embedding for item in sorted_data]
            all_embeddings.extend(batch_embeddings)

            logger.info(
                f"Generated embeddings for batch {i // max_batch_size + 1} "
                f"({len(batch)} texts)"
            )
        except Exception as e:
            logger.exception(f"Failed to generate embeddings for batch starting at index {i}")
            raise RuntimeError(f"Batch embedding generation failed: {str(e)}") from e

    return all_embeddings
