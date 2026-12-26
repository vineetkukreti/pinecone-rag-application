"""Failed uploads must not leave vectors that chat can cite.

Runs the real upload/delete routes and chat retrieval on a temporary SQLite
database. OpenAI and Pinecone are faked, so no paid API can be reached.
"""

import asyncio
import dataclasses
import importlib
import io
import sys
from types import ModuleType, SimpleNamespace as NS

import pytest

for package in ("fastapi", "multipart", "sqlalchemy", "PyPDF2", "docx", "pandas"):
    pytest.importorskip(package)

from fastapi import HTTPException, UploadFile  # noqa: E402
from sqlalchemy import create_engine, event  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402

RELOADED = (
    "app.services.embedding_service",
    "app.services.pinecone_service",
    "app.services.reranker_service",
    "app.services.document_store",
    "app.services.chat_service",
    "app.routers.documents",
)


class FakeIndex:
    """In-memory index supporting the two metadata filters the app uses."""

    def __init__(self):
        self.vectors = {}
        self.upserts = self.deletes = 0
        self.fail_on_batch = None
        self.store_failed_batch = False
        self.delete_error = None

    def upsert(self, vectors, namespace):
        self.upserts += 1
        failing = self.upserts == self.fail_on_batch
        if not failing or self.store_failed_batch:
            self.vectors.update({v["id"]: v for v in vectors})
        if failing:
            raise ConnectionError("pinecone down")

    def delete(self, filter, namespace):
        self.deletes += 1
        if self.delete_error:
            raise self.delete_error
        doc_id = filter["document_id"]["$eq"]
        self.vectors = {
            k: v for k, v in self.vectors.items() if v["metadata"]["document_id"] != doc_id
        }

    def query(self, top_k, filter=None, **_):
        excluded = filter["document_id"]["$nin"] if filter else []
        hits = [v for v in self.vectors.values() if v["metadata"]["document_id"] not in excluded]
        return {"matches": [{"id": v["id"], "score": 0.9, "metadata": v["metadata"]} for v in hits[:top_k]]}


def _module(name, **attrs):
    module = ModuleType(name)
    module.__dict__.update(attrs)
    return module


@pytest.fixture
def app_env(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("PINECONE_API_KEY", "test")
    index = FakeIndex()

    def embed(input, model):
        texts = [input] if isinstance(input, str) else input
        return NS(data=[NS(embedding=[0.1, 0.2], index=i) for i in range(len(texts))])

    openai_client = NS(embeddings=NS(create=embed))
    pinecone_client = NS(
        list_indexes=lambda: [], create_index=lambda **kw: None, Index=lambda name: index
    )
    monkeypatch.setitem(sys.modules, "openai", _module("openai", OpenAI=lambda **kw: openai_client))
    monkeypatch.setitem(
        sys.modules,
        "pinecone",
        _module("pinecone", Pinecone=lambda **kw: pinecone_client, ServerlessSpec=lambda **kw: kw),
    )
    monkeypatch.setitem(sys.modules, "cohere", None)  # reranker falls back to vector order

    def forget():
        for name in RELOADED:
            sys.modules.pop(name, None)

    forget()
    store = importlib.import_module("app.services.document_store")
    chat = importlib.import_module("app.services.chat_service")
    routes = importlib.import_module("app.routers.documents")
    monkeypatch.setattr(routes, "settings", dataclasses.replace(routes.settings, upload_dir=tmp_path))

    from app.database import Base

    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    sessions = sessionmaker(bind=engine, autocommit=False, autoflush=False)
    monkeypatch.setattr(store, "SessionLocal", sessions)

    def upload(name="report.txt", chunks=250):
        # Each paragraph is over half the chunk size, so it becomes its own chunk.
        text = "\n\n".join(f"{name} {i} " + "word " * 150 for i in range(chunks))
        with sessions() as db:
            file = UploadFile(io.BytesIO(text.encode()), filename=name)
            return asyncio.run(routes.upload_document(file, db)).document

    def documents():
        with sessions() as db:
            return routes.list_documents(db).documents

    def delete(doc_id):
        with sessions() as db:
            return routes.delete_document(doc_id, db)

    def cited():
        return {s.document_name for s in chat._retrieve_context("q")[1]}

    yield NS(index=index, engine=engine, upload=upload, documents=documents,
             delete=delete, cited=cited, tmp_path=tmp_path)
    engine.dispose()
    forget()


def _fail_chunk_inserts(engine):
    @event.listens_for(engine, "before_cursor_execute")
    def fail(conn, cursor, statement, *_):
        if statement.startswith("INSERT INTO chunks"):
            raise OSError("disk full")


def _chunk_rows(engine):
    with engine.connect() as conn:
        return conn.exec_driver_sql("SELECT COUNT(*) FROM chunks").scalar()


def test_successful_upload_is_ready_and_citable(app_env):
    document = app_env.upload()
    assert document.status == "ready"
    assert document.chunk_count == len(app_env.index.vectors) == _chunk_rows(app_env.engine)
    assert app_env.index.upserts >= 3  # the failure tests below rely on several batches
    assert app_env.index.deletes == 0
    assert app_env.cited() == {"report.txt"}


@pytest.mark.parametrize("stored", [False, True], ids=["batch-lost", "batch-stored-but-errored"])
@pytest.mark.parametrize("batch", [1, 2])
def test_failed_batch_leaves_no_vectors(app_env, batch, stored):
    app_env.index.fail_on_batch = batch
    app_env.index.store_failed_batch = stored
    with pytest.raises(HTTPException, match="pinecone down") as error:
        app_env.upload()
    assert error.value.status_code == 500
    assert app_env.index.vectors == {}
    [document] = app_env.documents()
    assert (document.status, document.chunk_count) == ("error", 0)


def test_failed_final_commit_leaves_no_vectors_or_chunks(app_env):
    _fail_chunk_inserts(app_env.engine)
    with pytest.raises(HTTPException, match="disk full"):
        app_env.upload()
    assert app_env.index.upserts >= 3 and app_env.index.vectors == {}
    [document] = app_env.documents()
    assert (document.status, document.chunk_count) == ("error", 0)
    assert _chunk_rows(app_env.engine) == 0


def test_failure_before_upsert_does_not_call_pinecone(app_env):
    with pytest.raises(HTTPException):
        app_env.upload(chunks=0)
    assert app_env.index.upserts == app_env.index.deletes == 0
    assert app_env.documents()[0].status == "error"


def test_failed_cleanup_is_recorded_hidden_and_retryable(app_env):
    app_env.index.fail_on_batch = 2
    app_env.index.delete_error = ConnectionError("still down")
    with pytest.raises(HTTPException, match="pinecone down.*delete the document to retry"):
        app_env.upload("broken.txt")
    assert len(app_env.index.vectors) == 100
    [broken] = app_env.documents()
    assert broken.status == "cleanup_failed"
    assert app_env.cited() == set()

    # The 100 leftovers come first in the index; they must not crowd out top_k.
    app_env.upload("good.txt", chunks=3)
    assert app_env.cited() == {"good.txt"}

    # A retry that fails keeps the record; one that works removes everything.
    with pytest.raises(HTTPException, match="still down"):
        app_env.delete(broken.id)
    assert "cleanup_failed" in {d.status for d in app_env.documents()}
    app_env.index.delete_error = None
    app_env.delete(broken.id)
    assert [d.filename for d in app_env.documents()] == ["good.txt"]
    assert {v["metadata"]["document_name"] for v in app_env.index.vectors.values()} == {"good.txt"}


def test_unrecordable_failure_stays_hidden_and_reports_the_first_error(app_env):
    app_env.index.fail_on_batch = 2
    app_env.index.delete_error = ConnectionError("still down")

    @event.listens_for(app_env.engine, "before_cursor_execute")
    def fail(conn, cursor, statement, *_):
        if statement.startswith("UPDATE documents"):
            raise OSError("disk full")

    with pytest.raises(HTTPException, match="pinecone down"):
        app_env.upload()
    assert app_env.documents()[0].status == "processing"
    assert app_env.cited() == set()


def test_temporary_file_is_removed_after_failure(app_env):
    app_env.index.fail_on_batch = 1
    with pytest.raises(HTTPException):
        app_env.upload()
    assert list(app_env.tmp_path.glob("*.txt")) == []
