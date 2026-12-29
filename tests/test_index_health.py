"""Offline tests for no-answer diagnostics and honest /api/health reporting.

Exercises all three no-answer reasons (``no_documents``, ``index_missing_data``,
``no_match``), health degradation checks, and the in-progress upload edge case
against a real temporary SQLite database and a fake Pinecone client.
"""

from __future__ import annotations

import dataclasses
import importlib
import json
import sqlite3
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS

import pytest

SERVICES = (
    "embedding_service",
    "pinecone_service",
    "reranker_service",
    "question_rewriter",
    "index_health",
    "chat_service",
)


def _create_app_schema(db_path: Path) -> None:
    """Create the same ``documents`` and ``chunks`` tables defined in app/models/document.py."""
    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(
            """
            CREATE TABLE documents (
                id VARCHAR(36) PRIMARY KEY,
                filename VARCHAR(255) NOT NULL,
                file_type VARCHAR(10) NOT NULL,
                file_size INTEGER NOT NULL,
                chunk_count INTEGER DEFAULT 0,
                status VARCHAR(20) DEFAULT 'processing',
                created_at DATETIME,
                updated_at DATETIME
            );
            CREATE TABLE chunks (
                id VARCHAR(36) PRIMARY KEY,
                document_id VARCHAR(36) NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                chunk_index INTEGER NOT NULL,
                text TEXT NOT NULL,
                char_count INTEGER NOT NULL,
                vector_id VARCHAR(36) NOT NULL,
                created_at DATETIME
            );
            """
        )
        conn.commit()
    finally:
        conn.close()


def _insert_document(db_path: Path, doc_id: str, *, status: str, num_chunks: int) -> None:
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            """
            INSERT INTO documents (id, filename, file_type, file_size, chunk_count, status)
            VALUES (?, ?, 'txt', 100, ?, ?)
            """,
            (doc_id, f"{doc_id}.txt", num_chunks, status),
        )
        for i in range(num_chunks):
            conn.execute(
                """
                INSERT INTO chunks (id, document_id, chunk_index, text, char_count, vector_id)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (f"{doc_id}-c{i}", doc_id, i, f"chunk {i}", 7, f"{doc_id}-v{i}"),
            )
        conn.commit()
    finally:
        conn.close()


def _module(name: str, **attrs) -> ModuleType:
    module = ModuleType(name)
    module.__dict__.update(attrs)
    return module


def _match(name: str, score: float) -> dict:
    return {
        "id": name,
        "score": score,
        "metadata": {
            "chunk_text": f"text-{name}",
            "document_name": f"{name}.txt",
            "chunk_index": 0,
        },
    }


class FakePinecone:
    """In-memory Pinecone fake recording index-stat and create_index calls."""

    def __init__(self, index_name: str = "dev-rag-index"):
        self.index_name = index_name
        self.index_exists = True
        self.list_error: Exception | None = None
        self.stats_error: Exception | None = None
        self.matches: list[dict] = []
        self.stats: object = {"total_vector_count": 0, "namespaces": {}}
        self.create_index_calls: list[dict] = []
        self.stats_calls: int = 0

    def list_indexes(self):
        if self.list_error:
            raise self.list_error
        if not self.index_exists:
            return [NS(name="some-other-index")]
        return [NS(name=self.index_name)]

    def create_index(self, **kwargs):
        self.create_index_calls.append(kwargs)

    def query(self, **kwargs):
        return {"matches": self.matches[: kwargs["top_k"]]}

    def describe_index_stats(self):
        self.stats_calls += 1
        if self.stats_error:
            raise self.stats_error
        return self.stats

    def Index(self, name: str):
        return NS(query=self.query, describe_index_stats=self.describe_index_stats)


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Fresh app services wired to a temporary SQLite DB and fake OpenAI/Pinecone/Cohere."""
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("PINECONE_API_KEY", "test")

    db_path = tmp_path / "test_rag.db"
    _create_app_schema(db_path)

    import app.config as app_config

    monkeypatch.setattr(
        app_config,
        "settings",
        dataclasses.replace(app_config.settings, database_url=f"sqlite:///{db_path}"),
    )

    fake_pc = FakePinecone(index_name=app_config.settings.pinecone_index_name)
    chat_calls: list[dict] = []

    def fake_embed(**kwargs):
        return NS(data=[NS(embedding=[0.1, 0.2], index=0)])

    def fake_chat(**kwargs):
        chat_calls.append(kwargs)
        if kwargs.get("stream"):
            return iter([NS(choices=[NS(delta=NS(content="Answered."))])])
        return NS(choices=[NS(message=NS(content="Answered."))], usage=NS(total_tokens=5))

    openai_client = NS(
        embeddings=NS(create=fake_embed),
        chat=NS(completions=NS(create=fake_chat)),
    )

    monkeypatch.setitem(sys.modules, "openai", _module("openai", OpenAI=lambda **kw: openai_client))
    monkeypatch.setitem(
        sys.modules,
        "pinecone",
        _module("pinecone", Pinecone=lambda **kw: fake_pc, ServerlessSpec=lambda **kw: kw),
    )
    monkeypatch.setitem(sys.modules, "cohere", _module("cohere", Client=lambda **kw: None))

    def forget():
        for name in SERVICES:
            sys.modules.pop(f"app.services.{name}", None)

    forget()
    chat = importlib.import_module("app.services.chat_service")
    health = importlib.import_module("app.services.index_health")
    pinecone_svc = importlib.import_module("app.services.pinecone_service")
    reranker = importlib.import_module("app.services.reranker_service")
    monkeypatch.setattr(
        reranker, "settings", dataclasses.replace(reranker.settings, cohere_api_key="")
    )

    yield NS(
        db_path=db_path,
        pc=fake_pc,
        chat=chat,
        health=health,
        pinecone=pinecone_svc,
        chat_calls=chat_calls,
    )
    forget()


def _stream_events(chat_service, question: str = "What is the refund policy?") -> list[dict]:
    raw = list(chat_service.process_query_stream(question))
    assert all(line.startswith("data: ") and line.endswith("\n\n") for line in raw)
    return [json.loads(line[len("data: "):]) for line in raw]


# ─── No-answer reasons in blocking and streaming chat ────────────


def test_no_documents_when_database_is_empty(env):
    env.pc.matches = []
    env.pc.stats = {"total_vector_count": 0, "namespaces": {}}

    response = env.chat.process_query("What is the refund policy?")
    assert response.no_answer_reason == "no_documents"
    assert response.sources == []
    assert response.tokens_used == 0
    assert "No documents" in response.answer
    assert env.chat_calls == []
    assert env.pc.stats_calls == 0

    events = _stream_events(env.chat)
    assert [e["type"] for e in events] == ["token", "done"]
    assert events[0]["content"] == response.answer
    assert events[1]["no_answer_reason"] == "no_documents"


def test_index_missing_data_when_db_has_ready_chunks_but_pinecone_is_empty(env, caplog):
    _insert_document(env.db_path, "doc-1", status="ready", num_chunks=4)
    env.pc.matches = []
    env.pc.stats = {"total_vector_count": 0, "namespaces": {}}

    response = env.chat.process_query("What is the refund policy?")
    assert response.no_answer_reason == "index_missing_data"
    assert response.sources == []
    assert response.tokens_used == 0
    assert "missing" in response.answer.lower()
    assert env.chat_calls == []
    assert env.pc.stats_calls == 1
    assert "4 ready chunk" in caplog.text

    events = _stream_events(env.chat)
    assert [e["type"] for e in events] == ["token", "done"]
    assert events[0]["content"] == response.answer
    assert events[1]["no_answer_reason"] == "index_missing_data"


def test_no_match_when_pinecone_returns_only_below_threshold_hits(env):
    _insert_document(env.db_path, "doc-1", status="ready", num_chunks=4)
    env.pc.matches = [_match("doc-1", 0.05)]
    env.pc.stats = {"total_vector_count": 4, "namespaces": {"": {"vector_count": 4}}}

    response = env.chat.process_query("Completely unrelated question")
    assert response.no_answer_reason == "no_match"
    assert response.sources == []
    assert "couldn't find" in response.answer.lower()
    assert env.chat_calls == []
    assert env.pc.stats_calls == 0  # raw_match_count > 0 already proves index is populated

    events = _stream_events(env.chat, "Completely unrelated question")
    assert [e["type"] for e in events] == ["token", "done"]
    assert events[1]["no_answer_reason"] == "no_match"


def test_no_match_when_query_returns_empty_but_pinecone_has_vectors(env):
    _insert_document(env.db_path, "doc-1", status="ready", num_chunks=4)
    env.pc.matches = []
    env.pc.stats = {"total_vector_count": 4, "namespaces": {"": {"vector_count": 4}}}

    response = env.chat.process_query("Unmatched query")
    assert response.no_answer_reason == "no_match"
    assert env.pc.stats_calls == 1

    events = _stream_events(env.chat, "Unmatched query")
    assert events[-1]["no_answer_reason"] == "no_match"


@pytest.mark.parametrize("staged_chunks", [0, 3])
def test_upload_in_progress_does_not_count_as_missing_data_in_chat(env, staged_chunks):
    _insert_document(env.db_path, "uploading-doc", status="processing", num_chunks=staged_chunks)
    env.pc.matches = []
    env.pc.stats = {"total_vector_count": 0, "namespaces": {}}

    response = env.chat.process_query("Is it ready yet?")
    assert response.no_answer_reason == "no_documents"
    assert "still being processed" in response.answer.lower()
    assert env.pc.stats_calls == 0

    events = _stream_events(env.chat, "Is it ready yet?")
    assert events[-1]["no_answer_reason"] == "no_documents"


def test_failed_upload_does_not_count_as_missing_data_in_chat(env):
    _insert_document(env.db_path, "failed-doc", status="error", num_chunks=2)
    env.pc.matches = []
    env.pc.stats = {"total_vector_count": 0, "namespaces": {}}

    response = env.chat.process_query("Anything here?")
    assert response.no_answer_reason == "no_documents"
    assert env.pc.stats_calls == 0


def test_answered_query_has_no_reason(env):
    _insert_document(env.db_path, "doc-1", status="ready", num_chunks=1)
    env.pc.matches = [_match("doc-1", 0.9)]
    env.pc.stats = {"total_vector_count": 1, "namespaces": {"": {"vector_count": 1}}}

    response = env.chat.process_query("What does doc-1 say?")
    assert response.answer == "Answered."
    assert response.no_answer_reason is None

    events = _stream_events(env.chat, "What does doc-1 say?")
    assert events[-1]["type"] == "done"
    assert "no_answer_reason" not in events[-1]


# ─── /api/health reporting ───────────────────────────────────────


def test_health_is_healthy_when_both_db_and_pinecone_are_empty(env):
    env.pc.stats = {"total_vector_count": 0, "namespaces": {}}

    report = env.health.build_health_report()
    assert report.status == "healthy"
    assert report.pinecone_connected is True
    assert report.total_documents == 0
    assert report.total_chunks == 0
    assert report.pinecone_vector_count == 0
    assert report.issues == []


def test_health_is_healthy_when_ready_chunks_and_vectors_both_exist(env):
    _insert_document(env.db_path, "doc-1", status="ready", num_chunks=5)
    env.pc.stats = {"total_vector_count": 5, "namespaces": {"": {"vector_count": 5}}}

    report = env.health.build_health_report()
    assert report.status == "healthy"
    assert report.pinecone_connected is True
    assert report.total_documents == 1
    assert report.total_chunks == 5
    assert report.pinecone_vector_count == 5
    assert report.issues == []


def test_health_is_degraded_when_pinecone_is_unreachable(env):
    env.pc.list_error = ConnectionError("pinecone down")

    report = env.health.build_health_report()
    assert report.status == "degraded"
    assert report.pinecone_connected is False
    assert report.pinecone_vector_count is None
    assert len(report.issues) == 1
    assert env.pc.stats_calls == 0
    assert env.pc.create_index_calls == []


def test_health_is_degraded_when_index_does_not_exist_and_does_not_create_it(env):
    env.pc.index_exists = False

    report = env.health.build_health_report()
    assert report.status == "degraded"
    assert report.pinecone_connected is False
    assert report.pinecone_vector_count is None
    assert env.pc.create_index_calls == []


def test_health_is_degraded_when_index_stats_fail(env):
    env.pc.stats_error = RuntimeError("stats timeout")

    report = env.health.build_health_report()
    assert report.status == "degraded"
    assert report.pinecone_connected is True
    assert report.pinecone_vector_count is None
    assert len(report.issues) == 1


def test_health_is_degraded_when_db_has_ready_chunks_and_pinecone_has_none(env):
    _insert_document(env.db_path, "doc-1", status="ready", num_chunks=6)
    env.pc.stats = {"total_vector_count": 0, "namespaces": {}}

    report = env.health.build_health_report()
    assert report.status == "degraded"
    assert report.pinecone_connected is True
    assert report.total_documents == 1
    assert report.total_chunks == 6
    assert report.pinecone_vector_count == 0
    assert any("6 ready chunk" in issue and "0 vectors" in issue for issue in report.issues)


@pytest.mark.parametrize("staged_chunks", [0, 4])
def test_health_is_healthy_while_upload_is_in_progress(env, staged_chunks):
    _insert_document(env.db_path, "uploading-doc", status="processing", num_chunks=staged_chunks)
    env.pc.stats = {"total_vector_count": 0, "namespaces": {}}

    report = env.health.build_health_report()
    assert report.status == "healthy"
    assert report.pinecone_connected is True
    assert report.total_documents == 1
    assert report.total_chunks == staged_chunks
    assert report.pinecone_vector_count == 0
    assert report.issues == []


def test_health_is_healthy_when_only_failed_uploads_exist(env):
    _insert_document(env.db_path, "failed-doc", status="error", num_chunks=2)
    env.pc.stats = {"total_vector_count": 0, "namespaces": {}}

    report = env.health.build_health_report()
    assert report.status == "healthy"
    assert report.issues == []


def test_health_is_degraded_if_ready_doc_lost_vectors_even_while_another_uploads(env):
    _insert_document(env.db_path, "ready-doc", status="ready", num_chunks=5)
    _insert_document(env.db_path, "uploading-doc", status="processing", num_chunks=2)
    env.pc.stats = {"total_vector_count": 0, "namespaces": {}}

    report = env.health.build_health_report()
    assert report.status == "degraded"
    assert any("5 ready chunk" in issue for issue in report.issues)


# ─── Pinecone stats parsing & SQLite safety ──────────────────────


def test_get_index_vector_count_handles_response_shapes_and_namespaces(env):
    env.pc.stats = {"total_vector_count": 12}
    assert env.pinecone.get_index_vector_count() == 12

    env.pc.stats = NS(total_vector_count=8, namespaces={"": NS(vector_count=8)})
    assert env.pinecone.get_index_vector_count() == 8

    # Vectors in a different namespace must not mask an empty default namespace
    env.pc.stats = {"total_vector_count": 5, "namespaces": {"tenant-b": {"vector_count": 5}}}
    assert env.pinecone.get_index_vector_count("") == 0
    assert env.pinecone.get_index_vector_count("tenant-b") == 5


def test_read_store_state_missing_file_returns_zeros_without_creating_file(env, tmp_path):
    missing = tmp_path / "does_not_exist.db"
    state = env.health.read_store_state(f"sqlite:///{missing}")
    assert state == env.health.DocumentStoreState()
    assert not missing.exists()


def test_read_store_state_empty_sqlite_without_tables_returns_zeros(env, tmp_path):
    blank = tmp_path / "blank.db"
    sqlite3.connect(str(blank)).close()
    assert env.health.read_store_state(f"sqlite:///{blank}") == env.health.DocumentStoreState()


def test_index_missing_data_when_stats_unavailable_after_empty_query(env):
    _insert_document(env.db_path, "doc-1", status="ready", num_chunks=3)
    env.pc.matches = []
    env.pc.stats_error = RuntimeError("stats timeout")

    response = env.chat.process_query("Anything?")
    assert response.no_answer_reason == "index_missing_data"


def test_read_store_state_from_sqlalchemy_session(env):
    sqlalchemy = pytest.importorskip("sqlalchemy")
    from sqlalchemy.orm import sessionmaker

    from app.database import Base
    from app.models.document import Chunk, Document

    engine = sqlalchemy.create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)

    with Session() as db:
        ready_doc = Document(
            id="doc-ready", filename="a.txt", file_type="txt", file_size=10, chunk_count=2, status="ready"
        )
        proc_doc = Document(
            id="doc-proc", filename="b.txt", file_type="txt", file_size=10, chunk_count=1, status="processing"
        )
        db.add_all([
            ready_doc,
            proc_doc,
            Chunk(id="c1", document_id="doc-ready", chunk_index=0, text="x", char_count=1, vector_id="v1"),
            Chunk(id="c2", document_id="doc-ready", chunk_index=1, text="y", char_count=1, vector_id="v2"),
            Chunk(id="c3", document_id="doc-proc", chunk_index=0, text="z", char_count=1, vector_id="v3"),
        ])
        db.commit()

        state = env.health.read_store_state_from_session(db)
        assert state == env.health.DocumentStoreState(
            total_documents=2,
            ready_documents=1,
            processing_documents=1,
            total_chunks=3,
            ready_chunks=2,
        )

        env.pc.stats = {"total_vector_count": 0, "namespaces": {}}
        report = env.health.build_health_report(db=db)
        assert report.status == "degraded"
        assert report.total_documents == 2
        assert report.total_chunks == 3
        assert report.pinecone_vector_count == 0
