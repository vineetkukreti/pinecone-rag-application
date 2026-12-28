"""Tests for CORS policy and CORS_ALLOWED_ORIGINS configuration.

Verifies that:
- By default, other websites cannot read API responses or preflight DELETE/POST
  requests, while the app's own page continues to work from the same origin.
- When CORS_ALLOWED_ORIGINS is configured, only listed origins are granted
  cross-origin access, never with credentials and never with wildcards.
- Invalid or wildcard origins fail fast when loading settings.

Uses real FastAPI when installed, and otherwise drives ``main.py`` through the
real Starlette ``CORSMiddleware``, ``StaticFiles``, ``FileResponse`` and
``TestClient`` with fake DB/router modules so no external services are touched.
"""

import dataclasses
import importlib
import sys
from types import ModuleType

import pytest
from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Route
from starlette.staticfiles import StaticFiles
from starlette.testclient import TestClient

EVIL_ORIGIN = "https://evil.example"
ALLOWED_ORIGIN = "https://trusted.example"
SECOND_ALLOWED_ORIGIN = "http://localhost:3000"


def _module(name, **attrs):
    mod = ModuleType(name)
    mod.__dict__.update(attrs)
    return mod


def _has_real_fastapi():
    try:
        import fastapi  # noqa: F401
    except ImportError:
        return False
    return True


def _install_fastapi_shim(monkeypatch):
    """Minimal Starlette-backed FastAPI shim for environments without fastapi."""

    class _Router:
        def __init__(self, routes):
            self.routes = routes

    class _FastAPI(Starlette):
        def __init__(self, **_kwargs):
            super().__init__()

        def include_router(self, router):
            self.routes.extend(router.routes)

        def on_event(self, _event_type):
            return lambda fn: fn

        def get(self, path, **_kwargs):
            def decorator(fn):
                def endpoint(_request):
                    result = fn()
                    if isinstance(result, Response):
                        return result
                    if hasattr(result, "model_dump"):
                        return JSONResponse(result.model_dump())
                    return JSONResponse(result)

                self.routes.append(Route(path, endpoint, methods=["GET"]))
                return fn

            return decorator

    fastapi_mod = _module("fastapi", FastAPI=_FastAPI)
    cors_mod = _module("fastapi.middleware.cors", CORSMiddleware=CORSMiddleware)
    mw_mod = _module("fastapi.middleware", cors=cors_mod)
    resp_mod = _module("fastapi.responses", FileResponse=FileResponse)
    static_mod = _module("fastapi.staticfiles", StaticFiles=StaticFiles)

    monkeypatch.setitem(sys.modules, "fastapi", fastapi_mod)
    monkeypatch.setitem(sys.modules, "fastapi.middleware", mw_mod)
    monkeypatch.setitem(sys.modules, "fastapi.middleware.cors", cors_mod)
    monkeypatch.setitem(sys.modules, "fastapi.responses", resp_mod)
    monkeypatch.setitem(sys.modules, "fastapi.staticfiles", static_mod)
    return _Router


def _make_stub_routers(use_real_fastapi, router_cls, docs_store):
    if use_real_fastapi:
        from fastapi import APIRouter

        docs_router = APIRouter(prefix="/api/documents")

        @docs_router.get("")
        def list_documents():
            return {"total": len(docs_store), "documents": list(docs_store)}

        @docs_router.delete("/{document_id}")
        def delete_document(document_id: str):
            docs_store[:] = [d for d in docs_store if d["id"] != document_id]
            return {"message": "deleted", "document_id": document_id, "vectors_deleted": 1}

        chat_router = APIRouter(prefix="/api/chat")

        @chat_router.post("/query")
        def query():
            return {"answer": "ok", "sources": []}

        @chat_router.post("/stream")
        def stream():
            return {"ok": True}

        return docs_router, chat_router

    def list_documents(_request):
        return JSONResponse({"total": len(docs_store), "documents": list(docs_store)})

    def delete_document(request):
        doc_id = request.path_params["document_id"]
        docs_store[:] = [d for d in docs_store if d["id"] != doc_id]
        return JSONResponse(
            {"message": "deleted", "document_id": doc_id, "vectors_deleted": 1}
        )

    def chat_query(_request):
        return JSONResponse({"answer": "ok", "sources": []})

    def chat_stream(_request):
        return JSONResponse({"ok": True})

    docs_router = router_cls([
        Route("/api/documents", list_documents, methods=["GET"]),
        Route("/api/documents/{document_id}", delete_document, methods=["DELETE"]),
    ])
    chat_router = router_cls([
        Route("/api/chat/query", chat_query, methods=["POST"]),
        Route("/api/chat/stream", chat_stream, methods=["POST"]),
    ])
    return docs_router, chat_router


@pytest.fixture
def app_factory(monkeypatch):
    """Load ``main.create_app`` offline and return a builder ``make_client(origins)``."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("PINECONE_API_KEY", "test-key")
    monkeypatch.delenv("CORS_ALLOWED_ORIGINS", raising=False)

    use_real_fastapi = _has_real_fastapi()
    router_cls = None if use_real_fastapi else _install_fastapi_shim(monkeypatch)

    docs_store = [{"id": "doc-1", "filename": "secret.pdf"}]
    docs_router, chat_router = _make_stub_routers(use_real_fastapi, router_cls, docs_store)

    class _FakeQuery:
        def count(self):
            return len(docs_store)

    class _FakeSession:
        def query(self, _model):
            return _FakeQuery()

        def close(self):
            pass

    def _get_db():
        yield _FakeSession()

    monkeypatch.setitem(
        sys.modules,
        "app.database",
        _module("app.database", create_tables=lambda: None, get_db=_get_db),
    )
    monkeypatch.setitem(
        sys.modules,
        "app.models.document",
        _module("app.models.document", Document=object, Chunk=object),
    )
    monkeypatch.setitem(
        sys.modules,
        "app.routers.documents",
        _module("app.routers.documents", router=docs_router),
    )
    monkeypatch.setitem(
        sys.modules,
        "app.routers.chat",
        _module("app.routers.chat", router=chat_router),
    )
    monkeypatch.setitem(
        sys.modules,
        "app.routers",
        _module(
            "app.routers",
            documents=sys.modules["app.routers.documents"],
            chat=sys.modules["app.routers.chat"],
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "app.services.pinecone_service",
        _module("app.services.pinecone_service", check_connection=lambda: True),
    )

    monkeypatch.delitem(sys.modules, "app.config", raising=False)
    monkeypatch.delitem(sys.modules, "main", raising=False)
    config_mod = importlib.import_module("app.config")
    main_mod = importlib.import_module("main")

    def make_client(origins=None):
        if origins is None:
            application = main_mod.app
        else:
            custom_settings = dataclasses.replace(
                config_mod.settings, cors_allowed_origins=tuple(origins)
            )
            application = main_mod.create_app(custom_settings)
        return TestClient(application), docs_store

    yield make_client, config_mod


# ─── Default behaviour (no CORS_ALLOWED_ORIGINS) ────────────────


def test_default_blocks_unknown_site_from_reading_or_deleting(app_factory):
    make_client, _ = app_factory
    client, _ = make_client()

    # Cross-origin read (even with cookies) gets no CORS approval headers.
    for path in ("/api/documents", "/api/health"):
        resp = client.get(path, headers={"Origin": EVIL_ORIGIN, "Cookie": "sid=secret"})
        assert "access-control-allow-origin" not in resp.headers
        assert "access-control-allow-credentials" not in resp.headers

    # Preflight for DELETE is not approved.
    preflight_delete = client.options(
        "/api/documents/doc-1",
        headers={
            "Origin": EVIL_ORIGIN,
            "Access-Control-Request-Method": "DELETE",
        },
    )
    assert preflight_delete.status_code == 405
    assert "access-control-allow-origin" not in preflight_delete.headers
    assert "access-control-allow-methods" not in preflight_delete.headers
    assert "access-control-allow-credentials" not in preflight_delete.headers

    # Preflight for JSON chat endpoints is not approved.
    for path in ("/api/chat/query", "/api/chat/stream"):
        preflight_post = client.options(
            path,
            headers={
                "Origin": EVIL_ORIGIN,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )
        assert preflight_post.status_code == 405
        assert "access-control-allow-origin" not in preflight_post.headers
        assert "access-control-allow-methods" not in preflight_post.headers


def test_default_allows_apps_own_page_and_same_origin_calls(app_factory):
    make_client, _ = app_factory
    client, docs_store = make_client()

    page = client.get("/")
    assert page.status_code == 200
    assert "text/html" in page.headers["content-type"]
    assert "/static/js/app.js" in page.text

    script = client.get("/static/js/app.js")
    assert script.status_code == 200
    assert "/api/documents" in script.text

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "healthy"

    # Same-origin API calls (no Origin, or same-origin Origin header) work normally.
    listing = client.get("/api/documents")
    assert listing.status_code == 200
    assert listing.json()["total"] == 1

    chat_resp = client.post(
        "/api/chat/query",
        json={"question": "hello"},
        headers={"Origin": "http://testserver"},
    )
    assert chat_resp.status_code == 200
    assert chat_resp.json()["answer"] == "ok"

    deleted = client.delete(
        "/api/documents/doc-1",
        headers={"Origin": "http://testserver"},
    )
    assert deleted.status_code == 200
    assert docs_store == []


# ─── Explicit allowlist (CORS_ALLOWED_ORIGINS configured) ───────


def test_configured_allowlist_permits_only_listed_origins_without_credentials(app_factory):
    make_client, _ = app_factory
    client, _ = make_client([ALLOWED_ORIGIN, SECOND_ALLOWED_ORIGIN])

    for origin in (ALLOWED_ORIGIN, SECOND_ALLOWED_ORIGIN):
        resp = client.get(
            "/api/documents",
            headers={"Origin": origin, "Cookie": "sid=secret"},
        )
        assert resp.status_code == 200
        assert resp.headers.get("access-control-allow-origin") == origin
        assert "Origin" in resp.headers.get("vary", "")
        assert "access-control-allow-credentials" not in resp.headers

        preflight_delete = client.options(
            "/api/documents/doc-1",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "DELETE",
            },
        )
        assert preflight_delete.status_code == 200
        assert preflight_delete.headers.get("access-control-allow-origin") == origin
        assert "DELETE" in preflight_delete.headers.get("access-control-allow-methods", "")
        assert "access-control-allow-credentials" not in preflight_delete.headers

        preflight_chat = client.options(
            "/api/chat/query",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )
        assert preflight_chat.status_code == 200
        assert preflight_chat.headers.get("access-control-allow-origin") == origin
        assert "POST" in preflight_chat.headers.get("access-control-allow-methods", "")
        assert "access-control-allow-credentials" not in preflight_chat.headers

    # Methods and headers the API does not use are rejected even for allowed origins.
    bad_method = client.options(
        "/api/documents/doc-1",
        headers={"Origin": ALLOWED_ORIGIN, "Access-Control-Request-Method": "PUT"},
    )
    assert bad_method.status_code == 400

    bad_header = client.options(
        "/api/chat/query",
        headers={
            "Origin": ALLOWED_ORIGIN,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "x-custom-secret",
        },
    )
    assert bad_header.status_code == 400


@pytest.mark.parametrize(
    "untrusted_origin",
    [
        EVIL_ORIGIN,
        f"{ALLOWED_ORIGIN}.evil.example",
        "http://trusted.example",
        f"{ALLOWED_ORIGIN}:8443",
        "null",
    ],
)
def test_configured_allowlist_still_blocks_unknown_and_spoofed_origins(
    app_factory, untrusted_origin
):
    make_client, _ = app_factory
    client, _ = make_client([ALLOWED_ORIGIN])

    resp = client.get(
        "/api/documents",
        headers={"Origin": untrusted_origin, "Cookie": "sid=secret"},
    )
    assert "access-control-allow-origin" not in resp.headers
    assert "access-control-allow-credentials" not in resp.headers

    preflight_delete = client.options(
        "/api/documents/doc-1",
        headers={
            "Origin": untrusted_origin,
            "Access-Control-Request-Method": "DELETE",
        },
    )
    assert preflight_delete.status_code == 400
    assert "access-control-allow-origin" not in preflight_delete.headers
    assert "access-control-allow-credentials" not in preflight_delete.headers


def test_configured_allowlist_keeps_apps_own_page_working(app_factory):
    make_client, _ = app_factory
    client, _ = make_client([ALLOWED_ORIGIN])

    assert client.get("/").status_code == 200
    assert client.get("/static/js/app.js").status_code == 200
    assert client.get("/api/documents").status_code == 200
    assert client.delete("/api/documents/doc-1").status_code == 200


# ─── Settings parsing and validation ────────────────────────────


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("", ()),
        ("   ", ()),
        (", , ", ()),
        ("https://trusted.example", ("https://trusted.example",)),
        (
            " HTTPS://Trusted.Example/ , http://localhost:3000 , https://trusted.example ",
            ("https://trusted.example", "http://localhost:3000"),
        ),
        ("http://[::1]:3000/", ("http://[::1]:3000",)),
    ],
)
def test_parse_cors_origins_normalizes_valid_values(app_factory, raw, expected):
    _, config_mod = app_factory
    assert config_mod.parse_cors_origins(raw) == expected


@pytest.mark.parametrize(
    "bad_raw",
    [
        "*",
        "https://trusted.example, *",
        "https://*.trusted.example",
        "null",
        "trusted.example",
        "ftp://trusted.example",
        "https://trusted.example/app",
        "https://trusted.example//",
        "https://trusted.example?x=1",
        "https://trusted.example#section",
        "https://user:pass@trusted.example",
        "https://",
        "https://trusted.example:",
        "https://trusted.example:0",
        "https://trusted.example:99999",
        "https://trusted .example",
    ],
)
def test_parse_cors_origins_rejects_wildcards_and_malformed_values(app_factory, bad_raw):
    _, config_mod = app_factory
    with pytest.raises(ValueError):
        config_mod.parse_cors_origins(bad_raw)


def test_settings_loads_and_validates_cors_allowed_origins(app_factory, monkeypatch):
    _, config_mod = app_factory

    monkeypatch.delenv("CORS_ALLOWED_ORIGINS", raising=False)
    default_settings = config_mod.Settings(openai_api_key="k", pinecone_api_key="k")
    assert default_settings.cors_allowed_origins == ()

    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", "https://trusted.example/, http://localhost:3000")
    env_settings = config_mod.Settings(openai_api_key="k", pinecone_api_key="k")
    assert env_settings.cors_allowed_origins == (
        "https://trusted.example",
        "http://localhost:3000",
    )

    with pytest.raises(ValueError):
        config_mod.Settings(
            openai_api_key="k",
            pinecone_api_key="k",
            cors_allowed_origins=("*",),
        )

    with pytest.raises(TypeError):
        config_mod.Settings(
            openai_api_key="k",
            pinecone_api_key="k",
            cors_allowed_origins="https://trusted.example",  # type: ignore[arg-type]
        )


def test_env_var_configures_module_level_app(app_factory, monkeypatch):
    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", f"{ALLOWED_ORIGIN}/")
    monkeypatch.delitem(sys.modules, "app.config", raising=False)
    monkeypatch.delitem(sys.modules, "main", raising=False)

    main_mod = importlib.import_module("main")
    client = TestClient(main_mod.app)

    allowed = client.get("/api/documents", headers={"Origin": ALLOWED_ORIGIN})
    assert allowed.status_code == 200
    assert allowed.headers.get("access-control-allow-origin") == ALLOWED_ORIGIN
    assert "access-control-allow-credentials" not in allowed.headers

    blocked = client.options(
        "/api/documents/doc-1",
        headers={"Origin": EVIL_ORIGIN, "Access-Control-Request-Method": "DELETE"},
    )
    assert blocked.status_code == 400
    assert "access-control-allow-origin" not in blocked.headers
