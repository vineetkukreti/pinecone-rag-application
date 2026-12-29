"""
Embedding service — generates vector embeddings using OpenAI's API.

Uses OpenAI's text-embedding-3-small model for cost-effective,
high-quality embeddings with 1536 dimensions.

Includes LRU caching for query embeddings to skip API calls on
repeated identical questions.
"""

import logging
from collections.abc import Iterator
from functools import lru_cache

from openai import APITimeoutError, OpenAI

from app.config import settings
from app.utils.helpers import timed

logger = logging.getLogger(__name__)

# Initialize OpenAI client
_client = OpenAI(
    api_key=settings.openai_api_key,
    timeout=settings.embedding_timeout_seconds,
    max_retries=0,
)

# Limits OpenAI documents for one embeddings request:
# https://developers.openai.com/api/reference/resources/embeddings/methods/create/
MAX_INPUTS_PER_REQUEST = 2048
MAX_TOKENS_PER_REQUEST = 300_000


def _max_tokens(text: str) -> int:
    """
    Return an upper bound on the number of tokens in ``text``.

    Every token of a byte-level BPE tokenizer covers at least one UTF-8 byte, so
    the byte length can never be too low. English averages about four bytes per
    token, so requests end up around a quarter full. That costs a few extra
    requests on large files, but needs no tokenizer dependency or download.
    """
    return len(text.encode("utf-8", errors="surrogatepass"))


def _request_batches(texts: list[str]) -> Iterator[list[str]]:
    """Split ``texts``, in order, into batches that respect both request limits."""
    batch: list[str] = []
    batch_tokens = 0
    for text in texts:
        tokens = _max_tokens(text)
        if batch and (
            len(batch) == MAX_INPUTS_PER_REQUEST
            or batch_tokens + tokens > MAX_TOKENS_PER_REQUEST
        ):
            yield batch
            batch, batch_tokens = [], 0
        batch.append(text)
        batch_tokens += tokens
    if batch:
        yield batch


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
    except APITimeoutError as e:
        raise RuntimeError("Embedding request timed out. Please try again.") from e
    except Exception as e:
        logger.exception(f"Failed to generate embedding for text ({len(text)} chars)")
        raise RuntimeError(f"Embedding generation failed: {str(e)}") from e


@timed
def generate_embeddings_batch(texts: list[str]) -> list[list[float]]:
    """
    Generate vector embeddings for a batch of texts.

    Sending many texts per request is more efficient than one at a time. Texts
    are split over several requests so that none exceeds OpenAI's limits on the
    number of inputs or on their total tokens.

    Args:
        texts: List of text strings to embed.

    Returns:
        List of embedding vectors, one per input text, in input order.

    Raises:
        RuntimeError: If an API call fails or does not return exactly one
            embedding per text.
    """
    all_embeddings: list[list[float]] = []

    for number, batch in enumerate(_request_batches(texts), start=1):
        try:
            response = _client.embeddings.create(
                input=batch,
                model=settings.embedding_model,
            )
            # Sort by index to maintain order
            sorted_data = sorted(response.data, key=lambda x: x.index)
            # A gap would pair later chunks with the wrong vectors, or drop them
            if [item.index for item in sorted_data] != list(range(len(batch))):
                raise ValueError(
                    f"expected one embedding for each of {len(batch)} texts, "
                    f"got {len(sorted_data)}"
                )
            all_embeddings.extend(item.embedding for item in sorted_data)
            logger.info(f"Generated embeddings for batch {number} ({len(batch)} texts)")
        except APITimeoutError as e:
            raise RuntimeError("Embedding request timed out. Please try again.") from e
        except Exception as e:
            logger.exception(
                f"Failed to generate embeddings for batch {number} "
                f"(starting at index {len(all_embeddings)})"
            )
            raise RuntimeError(f"Batch embedding generation failed: {str(e)}") from e

    return all_embeddings
