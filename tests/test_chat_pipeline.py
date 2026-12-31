"""Tests for the production chat pipeline, with every vendor SDK faked.

The fakes replace `openai`, `pinecone` and `cohere` in ``sys.modules`` even when
the real packages are installed, so these tests can never reach a paid API.
"""

import dataclasses
import importlib
import json
import re
import sys
from types import ModuleType, SimpleNamespace as NS

import httpx
import pytest

SERVICES = (
    "embedding_service",
    "pinecone_service",
    "reranker_service",
    "question_rewriter",
    "chat_service",
)


class FakeVendors:
    """Scripted vendor responses plus a record of the calls made."""

    def __init__(self):
        self.matches = [_match("a", 0.9), _match("b", 0.8), _match("c", 0.7), _match("d", 0.6)]
        self.rerank_order = [3, 0, 1]
        self.embed_error = self.query_error = self.rerank_error = self.chat_error = None
        self.chat_calls, self.rerank_calls, self.cohere_clients = [], [], []
        self.answer = "Hello"
        self.rewrite = ("standalone question", "stop")  # reply text, finish reason
        self.rewrite_error = None
        self.rewrite_calls, self.embedded = [], []

    def embed(self, **kwargs):
        self.embedded.append(kwargs["input"])
        if self.embed_error:
            raise self.embed_error
        return NS(data=[NS(embedding=[0.1, 0.2], index=0)])

    def query(self, **kwargs):
        if self.query_error:
            raise self.query_error
        return {"matches": self.matches[: kwargs["top_k"]]}

    def rerank(self, **kwargs):
        self.rerank_calls.append(kwargs)
        if self.rerank_error:
            raise self.rerank_error
        order = self.rerank_order[: kwargs["top_n"]]
        return NS(results=[NS(index=i, relevance_score=0.99 - n / 10) for n, i in enumerate(order)])

    def chat(self, **kwargs):
        if "search engine" in kwargs["messages"][0]["content"]:
            return self.rewrite_reply(**kwargs)
        self.chat_calls.append(kwargs)
        if self.chat_error:
            raise self.chat_error
        if kwargs.get("stream"):
            parts = (self.answer[:3], None, self.answer[3:])
            return iter([NS(choices=[NS(delta=NS(content=t))]) for t in parts])
        return NS(choices=[NS(message=NS(content=self.answer))], usage=NS(total_tokens=7))

    def rewrite_reply(self, **kwargs):
        self.rewrite_calls.append(kwargs)
        if self.rewrite_error:
            raise self.rewrite_error
        text, reason = self.rewrite
        return NS(choices=[NS(message=NS(content=text), finish_reason=reason)])

    def cohere_client(self, **kwargs):
        self.cohere_clients.append(kwargs)
        return NS(rerank=self.rerank)


def _match(name, score):
    return {
        "id": name,
        "score": score,
        "metadata": {"chunk_text": f"text-{name}", "document_name": f"{name}.txt", "chunk_index": 0},
    }


def _module(name, **attrs):
    module = ModuleType(name)
    module.__dict__.update(attrs)
    return module


@pytest.fixture
def pipeline(monkeypatch):
    """Import the services against fake SDKs; yields (chat, reranker, vendors, set_key)."""
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("PINECONE_API_KEY", "test")
    vendors = FakeVendors()
    openai_client = NS(
        embeddings=NS(create=vendors.embed),
        chat=NS(completions=NS(create=vendors.chat)),
    )
    pinecone_client = NS(
        list_indexes=lambda: [],
        create_index=lambda **kw: None,
        Index=lambda name: NS(query=vendors.query),
    )
    monkeypatch.setitem(sys.modules, "openai", _module("openai", OpenAI=lambda **kw: openai_client))
    monkeypatch.setitem(
        sys.modules,
        "pinecone",
        _module("pinecone", Pinecone=lambda **kw: pinecone_client, ServerlessSpec=lambda **kw: kw),
    )
    monkeypatch.setitem(sys.modules, "cohere", _module("cohere", Client=vendors.cohere_client))

    def forget_services():
        for name in SERVICES:
            sys.modules.pop(f"app.services.{name}", None)

    forget_services()
    chat = importlib.import_module("app.services.chat_service")
    reranker = importlib.import_module("app.services.reranker_service")

    def set_cohere_key(key):
        monkeypatch.setattr(
            reranker, "settings", dataclasses.replace(reranker.settings, cohere_api_key=key)
        )

    set_cohere_key("test")
    yield NS(chat=chat, reranker=reranker, vendors=vendors, set_cohere_key=set_cohere_key)
    forget_services()


def _names(response):
    return [s.document_name for s in response.sources]


def _events(pipeline, question="q"):
    raw = list(pipeline.chat.process_query_stream(question))
    assert all(e.startswith("data: ") and e.endswith("\n\n") for e in raw)
    return [json.loads(e[len("data: "):]) for e in raw]


def test_reranked_order_reaches_sources_and_prompt(pipeline):
    response = pipeline.chat.process_query("q")
    assert response.answer == "Hello" and response.tokens_used == 7
    assert _names(response) == ["d.txt", "a.txt", "b.txt"]
    prompt = pipeline.vendors.chat_calls[0]["messages"][1]["content"]
    assert prompt.index("text-d") < prompt.index("text-a") < prompt.index("text-b")
    assert "text-c" not in prompt


def test_rerank_adds_score_without_mutating_input(pipeline):
    matches = [_match("a", 0.9), _match("b", 0.8), _match("c", 0.7), _match("d", 0.6)]
    out = pipeline.reranker.rerank("q", matches, top_n=2).matches
    assert [m["id"] for m in out] == ["d", "a"]
    assert [m["rerank_score"] for m in out] == pytest.approx([0.99, 0.89])
    assert all("rerank_score" not in m for m in matches)


def test_missing_cohere_key_keeps_vector_order(pipeline):
    pipeline.set_cohere_key("")
    response = pipeline.chat.process_query("q")
    assert response.answer == "Hello"
    assert _names(response) == ["a.txt", "b.txt", "c.txt"]
    assert pipeline.vendors.cohere_clients == []


def test_rerank_api_failure_keeps_vector_order(pipeline, caplog):
    pipeline.vendors.rerank_error = TimeoutError("cohere timed out")
    response = pipeline.chat.process_query("q")
    assert len(pipeline.vendors.rerank_calls) == 1
    assert response.answer == "Hello"
    assert _names(response) == ["a.txt", "b.txt", "c.txt"]
    assert "Reranking failed" in caplog.text


def test_missing_cohere_package_keeps_vector_order(pipeline, monkeypatch):
    monkeypatch.setitem(sys.modules, "cohere", None)  # makes `import cohere` raise ImportError
    assert _names(pipeline.chat.process_query("q")) == ["a.txt", "b.txt", "c.txt"]


class FakeApiError(Exception):
    """Like cohere's ApiError: an HTTP error reply that carries its status."""

    def __init__(self, status_code):
        super().__init__(f"SECRET status {status_code}")
        self.status_code = status_code


@pytest.mark.parametrize(
    "error, status",
    [
        (None, "reranked"),
        # What cohere 5.21.1 raised for a silent server and for each HTTP status.
        (httpx.ReadTimeout("SECRET"), "timeout"),
        (FakeApiError(504), "timeout"),
        (FakeApiError(408), "timeout"),
        (FakeApiError(401), "error"),
        (FakeApiError(429), "error"),
        (httpx.ConnectError("SECRET"), "error"),
        (TimeoutError("SECRET"), "timeout"),
    ],
)
def test_both_modes_say_whether_reranking_ran(pipeline, error, status):
    pipeline.vendors.rerank_error = error
    response = pipeline.chat.process_query("q")
    events = _events(pipeline)
    assert response.rerank_status == events[-1]["rerank_status"] == status
    assert response.answer == "Hello"
    assert "".join(e["content"] for e in events if e["type"] == "token") == "Hello"
    expected = ["d.txt", "a.txt", "b.txt"] if error is None else ["a.txt", "b.txt", "c.txt"]
    assert _names(response) == expected
    assert "SECRET" not in response.model_dump_json() + json.dumps(events)


def test_missing_key_and_missing_package_are_told_apart(pipeline, monkeypatch):
    monkeypatch.setitem(sys.modules, "cohere", None)
    assert pipeline.chat.process_query("q").rerank_status == "not_installed"
    pipeline.set_cohere_key("")
    assert pipeline.chat.process_query("q").rerank_status == "no_key"
    assert _events(pipeline)[-1] == {"type": "done", "rerank_status": "no_key"}


@pytest.mark.parametrize("order", [[], [99]])
def test_unusable_reranker_reply_keeps_vector_order(pipeline, order):
    # An empty reply used to drop every passage and claim that nothing matched.
    pipeline.vendors.rerank_order = order
    response = pipeline.chat.process_query("q")
    assert _names(response) == ["a.txt", "b.txt", "c.txt"]
    assert (response.rerank_status, response.no_answer_reason) == ("error", None)


def test_no_rerank_status_when_no_passage_was_found(pipeline):
    pipeline.vendors.matches = [_match("noise", 0.05)]
    assert pipeline.chat.process_query("q").rerank_status is None
    assert pipeline.vendors.rerank_calls == []


def test_cohere_client_is_reused_and_has_a_timeout(pipeline):
    pipeline.chat.process_query("one")
    pipeline.chat.process_query("two")
    assert len(pipeline.vendors.cohere_clients) == 1
    assert pipeline.vendors.cohere_clients[0]["timeout"] == 10.0


def test_low_scores_are_dropped_before_reranking(pipeline):
    pipeline.vendors.matches = [_match("a", 0.9), _match("noise", 0.05)]
    pipeline.vendors.rerank_order = [0]
    assert _names(pipeline.chat.process_query("q")) == ["a.txt"]
    assert pipeline.vendors.rerank_calls[0]["documents"] == ["Document: a.txt\n\ntext-a"]


def test_no_relevant_match_abstains_without_calling_llm(pipeline):
    pipeline.vendors.matches = [_match("noise", 0.05)]
    response = pipeline.chat.process_query("q")
    assert "couldn't find" in response.answer and response.sources == []
    assert [e["type"] for e in _events(pipeline)] == ["token", "done"]
    assert pipeline.vendors.chat_calls == []


def test_stream_sends_sources_then_tokens_then_done(pipeline):
    events = _events(pipeline)
    assert [e["type"] for e in events] == ["sources", "token", "token", "done"]
    assert "".join(e["content"] for e in events if e["type"] == "token") == "Hello"


@pytest.mark.parametrize("failure", ["embed_error", "query_error"])
def test_retrieval_failure_is_a_stream_error_event(pipeline, failure):
    setattr(pipeline.vendors, failure, RuntimeError("retrieval down"))
    events = _events(pipeline)
    assert [e["type"] for e in events] == ["error"]
    assert "retrieval down" in events[0]["message"]
    with pytest.raises(RuntimeError):
        pipeline.chat.process_query("q")


def test_llm_failure_is_reported_in_both_modes(pipeline):
    pipeline.vendors.chat_error = ValueError("llm down")
    assert [e["type"] for e in _events(pipeline)] == ["sources", "error"]
    with pytest.raises(RuntimeError, match="llm down"):
        pipeline.chat.process_query("q")


def test_both_modes_wrap_passages_with_a_new_code_each_time(pipeline):
    pipeline.chat.process_query("q")
    _events(pipeline)
    codes = []
    for call in pipeline.vendors.chat_calls:
        system, user = (m["content"] for m in call["messages"])
        code = re.search(r"<passage-(\w+)>", system).group(1)
        assert user.count(f"<passage-{code} ") == user.count(f"</passage-{code}>") == 3
        codes.append(code)
    assert len(set(codes)) == 2


def test_file_that_is_not_a_source_is_reported_in_both_modes(pipeline):
    # "ref" and "und-policy.pdf" arrive as separate tokens, so the check must see the whole answer.
    pipeline.vendors.answer = "refund-policy.pdf says 90 days, d.txt says 30."
    assert pipeline.chat.process_query("q").unlisted_files == ["refund-policy.pdf"]
    events = _events(pipeline)
    assert [e["type"] for e in events] == ["sources", "token", "token", "unlisted_files", "done"]
    assert events[3]["names"] == ["refund-policy.pdf"]


def test_answer_naming_only_its_sources_is_not_reported(pipeline):
    pipeline.vendors.answer = "According to d.txt and a.txt, 30 days."
    assert pipeline.chat.process_query("q").unlisted_files == []
    assert "unlisted_files" not in [e["type"] for e in _events(pipeline)]
