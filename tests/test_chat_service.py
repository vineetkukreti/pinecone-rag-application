"""Offline tests for the production RAG pipeline in app.services.chat_service.

The OpenAI, Pinecone and Cohere SDKs are replaced with stubs in sys.modules,
so no network call or paid API is ever made, and the SDKs need not be installed.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
import types
from types import SimpleNamespace

import pytest


def _install_sdk_stubs(monkeypatch):
    for name, attrs in {
        "openai": {"OpenAI": lambda **kw: SimpleNamespace()},
        "pinecone": {"Pinecone": lambda **kw: SimpleNamespace(), "ServerlessSpec": object},
        "cohere": {"Client": lambda **kw: SimpleNamespace()},
    }.items():
        mod = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(mod, k, v)
        monkeypatch.setitem(sys.modules, name, mod)


@pytest.fixture
def chat(monkeypatch):
    _install_sdk_stubs(monkeypatch)
    for k in ("OPENAI_API_KEY", "PINECONE_API_KEY", "COHERE_API_KEY"):
        monkeypatch.setenv(k, os.environ.get(k, "test-key"))
    for m in [m for m in sys.modules if m.startswith("app.services") or m == "app.config"]:
        monkeypatch.delitem(sys.modules, m)
    return importlib.import_module("app.services.chat_service")


def _match(text, score, name="facts.txt", idx=0):
    return {"score": score, "metadata": {"chunk_text": text, "document_name": name, "chunk_index": idx}}


class FakeCompletions:
    def __init__(self, answer="Velora was founded in 1200.", tokens=(), fail=False):
        self.answer, self.tokens, self.fail, self.calls = answer, tokens, fail, []

    def create(self, **kw):
        self.calls.append(kw)
        if self.fail:
            raise ConnectionError("upstream down")
        if kw.get("stream"):
            return iter(
                SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=t))])
                for t in self.tokens
            )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.answer))],
            usage=SimpleNamespace(total_tokens=42),
        )


def _wire(monkeypatch, chat, matches, completions, rerank=None):
    monkeypatch.setattr(chat, "generate_embedding", lambda q: (0.1, 0.2))
    monkeypatch.setattr(chat, "query_vectors", lambda query_embedding, top_k: matches)
    monkeypatch.setattr(chat, "rerank", rerank or (lambda q, ms: ms))
    monkeypatch.setattr(chat, "_client", SimpleNamespace(chat=SimpleNamespace(completions=completions)))


def test_context_and_sources_follow_rerank_order(chat, monkeypatch):
    a, b = _match("Velora was founded in 1200.", 0.30, idx=0), _match("Annex text.", 0.90, idx=1)

    def rerank(q, ms):
        a["rerank_score"], b["rerank_score"] = 0.97, 0.05
        return [a, b]

    comp = FakeCompletions()
    _wire(monkeypatch, chat, [b, a], comp, rerank)
    resp = chat.process_query("When was Velora founded?")

    assert resp.answer == "Velora was founded in 1200." and resp.tokens_used == 42
    assert [s.chunk_index for s in resp.sources] == [0, 1]
    # Reported relevance is the reranker's score, not the Pinecone cosine score.
    assert [s.relevance_score for s in resp.sources] == [0.97, 0.05]
    user_msg = comp.calls[0]["messages"][1]["content"]
    assert user_msg.index("Velora was founded") < user_msg.index("Annex text")
    assert "[Source: facts.txt, Chunk 1]" in user_msg
    assert comp.calls[0]["messages"][0]["content"] == chat.SYSTEM_PROMPT


def test_score_threshold_filters_before_rerank(chat, monkeypatch):
    seen = []
    low = _match("noise", chat.settings.score_threshold - 0.01)
    comp = FakeCompletions()
    _wire(monkeypatch, chat, [low], comp, lambda q, ms: seen.append(ms) or ms)
    resp = chat.process_query("anything?")

    assert resp.sources == [] and resp.tokens_used == 0
    assert "couldn't find" in resp.answer
    assert comp.calls == [] and seen == []  # no LLM or reranker spend on empty context


def test_long_chunk_preview_is_truncated(chat, monkeypatch):
    _wire(monkeypatch, chat, [_match("x" * 500, 0.8)], FakeCompletions())
    src = chat.process_query("q").sources[0]
    assert src.text_preview == "x" * 200 + "..."
    assert src.relevance_score == 0.8  # falls back to cosine when no rerank score


def test_llm_failure_is_wrapped(chat, monkeypatch):
    _wire(monkeypatch, chat, [_match("ctx", 0.8)], FakeCompletions(fail=True))
    with pytest.raises(RuntimeError, match="Chat completion failed: upstream down"):
        chat.process_query("q")


def _events(gen):
    out = []
    for raw in gen:
        assert raw.startswith("data: ") and raw.endswith("\n\n")
        out.append(json.loads(raw[len("data: "):]))
    return out


def test_stream_emits_sources_then_tokens_then_done(chat, monkeypatch):
    _wire(monkeypatch, chat, [_match("ctx", 0.8)], FakeCompletions(tokens=["Hel", None, "lo"]))
    ev = _events(chat.process_query_stream("q"))
    assert [e["type"] for e in ev] == ["sources", "token", "token", "done"]
    assert "".join(e["content"] for e in ev if e["type"] == "token") == "Hello"


def test_stream_no_context_and_error_paths(chat, monkeypatch):
    _wire(monkeypatch, chat, [], FakeCompletions())
    assert [e["type"] for e in _events(chat.process_query_stream("q"))] == ["token", "done"]

    _wire(monkeypatch, chat, [_match("ctx", 0.8)], FakeCompletions(fail=True))
    ev = _events(chat.process_query_stream("q"))
    assert [e["type"] for e in ev] == ["sources", "error"]
    assert ev[-1]["message"] == "upstream down"
