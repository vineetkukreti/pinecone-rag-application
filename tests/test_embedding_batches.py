"""Tests that batch embedding stays within OpenAI's per-request limits.

The fake client enforces the documented limits (2,048 inputs and 300,000 tokens
per request) and rejects a request that breaks either, as the API is documented
to. Nothing here calls OpenAI.
"""

import importlib
import os
import random
import sys
from types import ModuleType, SimpleNamespace as NS

import pytest

# app.config validates API keys at import; the fake client never uses them.
os.environ.setdefault("OPENAI_API_KEY", "offline-test")
os.environ.setdefault("PINECONE_API_KEY", "offline-test")

from app.services.text_chunker import chunk_text  # noqa: E402

MAX_INPUTS = 2048
MAX_TOKENS = 300_000


def english_tokens(text):
    """About four bytes per token, typical of English prose."""
    return -(-len(text.encode()) // 4)


def worst_case_tokens(text):
    """One token per byte, the most a byte-level BPE tokenizer can produce."""
    return len(text.encode())


class FakeEmbeddings:
    def __init__(self):
        self.count_tokens = english_tokens
        self.requests = []
        self.tamper = lambda data: data

    def create(self, *, input, model):
        tokens = sum(map(self.count_tokens, input))
        if not 1 <= len(input) <= MAX_INPUTS:
            raise ValueError(f"invalid number of inputs: {len(input)}")
        if tokens > MAX_TOKENS:
            raise ValueError(f"max {MAX_TOKENS} tokens per request, got {tokens}")
        self.requests.append(list(input))
        # The "vector" is the text itself, so any reordering is visible.
        # Items come back reversed to check that the index is honoured.
        data = [NS(index=i, embedding=[text]) for i, text in enumerate(input)]
        return NS(data=self.tamper(data[::-1]))


@pytest.fixture
def embedder(monkeypatch):
    """Yield (generate_embeddings_batch, fake client) with the SDK faked."""
    fake = FakeEmbeddings()
    sdk = ModuleType("openai")
    sdk.APITimeoutError = TimeoutError
    sdk.OpenAI = lambda **kwargs: NS(embeddings=fake)
    monkeypatch.setitem(sys.modules, "openai", sdk)

    name = "app.services.embedding_service"
    sys.modules.pop(name, None)
    yield importlib.import_module(name).generate_embeddings_batch, fake
    sys.modules.pop(name, None)  # it holds the fake client


def _prose(size, words):
    rng = random.Random(0)
    parts, length = [], 0
    while length < size:
        sentence = " ".join(rng.choices(words, k=12)) + ". "
        parts.append(sentence)
        length += len(sentence)
    return "".join(parts)


@pytest.mark.parametrize(
    "words, count_tokens",
    [
        (["refund", "policy", "covers", "every", "order", "within", "days"], english_tokens),
        (["返金", "規定", "注文", "日以内", "🚚", "配送"], worst_case_tokens),
    ],
    ids=["english", "one-token-per-byte"],
)
def test_large_document_is_embedded_within_both_limits(embedder, words, count_tokens):
    embed, fake = embedder
    fake.count_tokens = count_tokens
    texts = [chunk.text for chunk in chunk_text(_prose(1_200_000, words), 1000, 200)]
    # One request for everything would be rejected.
    assert len(texts) < MAX_INPUTS and sum(map(count_tokens, texts)) > MAX_TOKENS

    assert embed(texts) == [[text] for text in texts]
    assert len(fake.requests) > 1


def test_input_count_limit_applies_to_short_texts(embedder):
    embed, fake = embedder
    texts = [str(i) for i in range(MAX_INPUTS * 2 + 1)]
    assert embed(texts) == [[text] for text in texts]
    assert [len(r) for r in fake.requests] == [MAX_INPUTS, MAX_INPUTS, 1]


def test_batch_may_reach_the_token_limit_exactly(embedder):
    embed, fake = embedder
    fake.count_tokens = worst_case_tokens
    embed(["x" * 1000] * 301)
    assert [len(r) for r in fake.requests] == [300, 1]


def test_small_document_uses_one_request_and_empty_input_none(embedder):
    embed, fake = embedder
    assert embed([]) == []
    assert fake.requests == []
    embed(["a", "b"])
    assert fake.requests == [["a", "b"]]


@pytest.mark.parametrize(
    "tamper",
    [lambda data: data[1:], lambda data: data + data[:1]],
    ids=["missing", "duplicate"],
)
def test_incomplete_response_is_an_error(embedder, tamper):
    embed, fake = embedder
    fake.tamper = tamper
    with pytest.raises(RuntimeError, match="expected one embedding for each of 3 texts"):
        embed(["a", "b", "c"])


def test_failure_in_a_later_batch_is_reported(embedder):
    embed, fake = embedder

    def fail_second_request(data):
        if len(fake.requests) == 2:
            raise ConnectionError("boom")
        return data

    fake.tamper = fail_second_request
    with pytest.raises(RuntimeError, match="Batch embedding generation failed: boom"):
        embed(["x"] * (MAX_INPUTS + 1))
