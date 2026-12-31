"""Browser tests for the frontend: untrusted text is never markup, and follow-ups carry history.

Serves the real ``static/`` files next to a stub API and drives them in headless
Chromium, because only a real HTML parser shows how a quote in a file name is
read. No keys, no internet access and no extra Python packages are needed.

Skipped if no Chromium-based browser is found; set ``RAG_TEST_BROWSER`` to the
path of one to choose it.
"""

import json
import mimetypes
import os
import queue
import shutil
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DRIVER = Path(__file__).with_name("frontend_driver.js")
BROWSERS = (
    "chromium",
    "chromium-browser",
    "google-chrome-stable",
    "google-chrome",
    "brave",
    "microsoft-edge",
)

FILENAMES = [
    "plain.txt",
    "Priya's notes.pdf",
    "a&b &amp; &#39;c&#39;.txt",
    "back\\slash\\'s.txt",
    'say "hi".txt',
    "');window.pwned=1;('.txt",
    '" onfocus="window.pwned=1" autofocus x=".txt',
    "<img src=x onerror=window.pwned=1>.txt",
    '"><svg onload=window.pwned=1>.txt',
    "${window.pwned=1}`.txt",
    "résumé ಕನ್ನಡ 📎.txt",
]
HOSTILE = "<img src=x onerror=window.pwned=1>\"'"


# Sent with the answer to each question; "question" gets a server without the field.
RERANK_STATUS = {
    "streamed": "timeout",
    "blocking": "no_key",
    "fourth": "reranked",
    "fifth": HOSTILE,
}
SOURCE = {
    "document_name": HOSTILE,
    "chunk_index": 0,
    "relevance_score": 0.9,
    "text_preview": HOSTILE,
}


def _find_browser():
    if configured := os.environ.get("RAG_TEST_BROWSER"):
        return configured
    if installed := next(filter(None, map(shutil.which, BROWSERS)), None):
        return installed
    cached = Path.home().glob(".cache/ms-playwright/chromium-*/chrome-linux*/chrome")
    return max(map(str, cached), default=None)


def _document(index, filename):
    return {
        "id": f"doc-{index}",
        "filename": filename,
        "file_type": "txt",
        "file_size": 10,
        "chunk_count": 1,
        "status": "ready",
        "created_at": "2026-01-01T00:00:00",
        "updated_at": "2026-01-01T00:00:00",
    }


def _make_handler(documents, deleted, results, chats):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, body, content_type="application/json", status=200):
            if not isinstance(body, bytes):
                body = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                page = (ROOT / "static/index.html").read_text(encoding="utf-8")
                app_tag = '<script src="/static/js/app.js"></script>'
                assert app_tag in page
                page = page.replace(app_tag, f'<script src="/test/driver.js"></script>{app_tag}')
                self.reply(page.encode(), "text/html; charset=utf-8")
            elif self.path == "/test/driver.js":
                self.reply(DRIVER.read_bytes(), "text/javascript; charset=utf-8")
            elif self.path in ("/static/js/app.js", "/static/css/styles.css"):
                self.reply((ROOT / self.path[1:]).read_bytes(), mimetypes.guess_type(self.path)[0])
            elif self.path == "/api/documents":
                self.reply({"total": len(documents), "documents": documents})
            elif self.path == "/api/health":
                self.reply({"pinecone_connected": True, "total_documents": 0, "total_chunks": 0})
            else:
                self.reply({"detail": "not found"}, status=404)

        def do_DELETE(self):
            doc_id = self.path.rsplit("/", 1)[-1]
            deleted.append(doc_id)
            documents[:] = [d for d in documents if d["id"] != doc_id]
            self.reply({"message": f"deleted {HOSTILE}"})

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            if self.path == "/test/result":
                results.put(json.loads(body))
                self.reply({})
                return
            request = json.loads(body)
            chats.append((self.path, request))
            if request["question"] == "broken":
                self.reply({"detail": "stub failure"}, status=500)
            elif self.path == "/api/chat/query":
                self.reply({
                    "answer": "blocking answer",
                    "sources": [SOURCE],
                    "rerank_status": RERANK_STATUS[request["question"]],
                    "rewritten_question": HOSTILE,
                    "unlisted_files": [HOSTILE],
                })
            elif request["question"] == "blocking":
                self.reply({"detail": "no streaming"}, status=500)
            elif self.path == "/api/chat/stream":
                events = [{"type": "rewrite", "question": HOSTILE}] if request["history"] else []
                events += [
                    {"type": "sources", "sources": [SOURCE]},
                    {"type": "token", "content": HOSTILE},
                    *([{"type": "unlisted_files", "names": [HOSTILE, "b.pdf"]}]
                      if request["question"] == "streamed" else []),
                    {"type": "done", **({"rerank_status": RERANK_STATUS[request["question"]]}
                                        if request["question"] in RERANK_STATUS else {})},
                ]
                stream = "".join(f"data: {json.dumps(e)}\n\n" for e in events)
                self.reply(stream.encode(), "text/event-stream")
            else:
                self.reply({"detail": "not found"}, status=404)

    return Handler


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    """One scripted visit: (what the page saw, ids asked to be deleted, chat requests sent)."""
    browser = _find_browser()
    if not browser:
        pytest.skip("no Chromium-based browser found; set RAG_TEST_BROWSER")

    documents = [_document(i, name) for i, name in enumerate(FILENAMES)]
    deleted, chats, results = [], [], queue.Queue()
    handler = _make_handler(documents, deleted, results, chats)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    log_path = tmp_path_factory.mktemp("browser") / "browser.log"
    command = [
        browser,
        "--headless",
        "--disable-gpu",
        "--no-first-run",
        "--disable-background-networking",
        "--host-resolver-rules=MAP * ~NOTFOUND , EXCLUDE 127.0.0.1",
        f"--user-data-dir={log_path.parent / 'profile'}",
    ]
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        command.append("--no-sandbox")  # Chromium refuses to start as root otherwise
    command.append(f"http://127.0.0.1:{server.server_port}/")

    with log_path.open("wb") as log:
        process = subprocess.Popen(command, stdout=log, stderr=log)
        try:
            result = results.get(timeout=60)
        except queue.Empty:
            pytest.fail(f"no result from {browser}:\n{log_path.read_text(errors='replace')[-2000:]}")
        finally:
            process.terminate()
            process.wait(timeout=10)
            server.shutdown()
            server.server_close()

    assert "failure" not in result, result
    return result, deleted, chats


def test_file_names_are_shown_exactly(session):
    result, _, _ = session
    assert [c["text"] for c in result["cards"]] == FILENAMES
    assert [c["title"] for c in result["cards"]] == FILENAMES
    assert [c["label"] for c in result["cards"]] == [f"Delete {name}" for name in FILENAMES]


def test_every_document_can_be_deleted_from_the_ui(session):
    result, deleted, _ = session
    expected = [f"doc-{i}" for i in range(len(FILENAMES))]
    assert deleted == expected
    assert [d["id"] for d in result["deletions"]] == expected
    for deletion, name in zip(result["deletions"], FILENAMES):
        assert f'delete "{name}"?' in deletion["prompt"]


def test_names_and_answers_cannot_add_markup_or_code(session):
    result, _, _ = session
    assert result["pwned"] is False
    # A name must not be able to add attributes to the button either.
    assert {tuple(c["attributes"]) for c in result["cards"]} == {("aria-label", "class", "title")}
    for field in ("answer", "sourceName", "sourcePreview"):
        assert result[field] == HOSTILE
    assert result["notification"] == f"deleted {HOSTILE}"


def test_content_security_policy_blocks_inline_code_but_not_the_app(session):
    result, _, _ = session
    assert result["errors"] == []
    assert result["violations"] == []
    assert result["notificationClosed"] is True
    assert result["inlineHandlerRan"] is False


def test_follow_ups_send_the_answered_turns(session):
    _, _, chats = session
    streamed = {r["question"]: r["history"] for path, r in chats if path.endswith("/stream")}
    asked = {q: [turn["question"] for turn in history] for q, history in streamed.items()}
    assert asked == {
        "question": [],
        "streamed": ["question"],
        "broken": ["question", "streamed"],
        "blocking": ["question", "streamed"],  # the failed question is left out
        "fourth": ["question", "streamed", "blocking"],
        "fifth": ["streamed", "blocking", "fourth"],  # only the last three
    }
    assert [turn["answer"] for turn in streamed["fourth"]] == [HOSTILE, HOSTILE, "blocking answer"]
    # The blocking fallback sends the same history as the stream it replaces.
    fallback = {r["question"]: r["history"] for path, r in chats if path.endswith("/query")}
    assert fallback == {q: streamed[q] for q in ("broken", "blocking")}


def test_rewritten_question_is_shown_as_text(session):
    result, _, _ = session
    # streamed, blocking, fourth and fifth; not the first question or the failed one
    assert result["rewrites"] == [f"Searched for: {HOSTILE}"] * 4
    assert result["rewriteElements"] == 0


def test_files_that_are_not_sources_are_shown_as_text(session):
    result, _, _ = session
    # Only the streamed and the blocking answer report any.
    assert result["unlisted"] == [f"{HOSTILE}, b.pdf", HOSTILE]
    assert result["unlistedElements"] == 0


def test_sources_say_when_they_were_not_reranked(session):
    result, _, _ = session
    assert result["rerankNotes"] == [
        None,  # a server that does not send the status
        "In search order: the reranker took too long.",
        "In search order: no reranker is set up.",  # blocking mode
        None,  # reranked
        None,  # an unknown status is not shown, so it cannot add markup either
    ]
