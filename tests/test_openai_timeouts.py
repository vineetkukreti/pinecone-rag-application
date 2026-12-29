"""Exercise SDK timeout handling against a loopback server with no vendor access."""

import importlib
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from tests.test_chat_pipeline import _events, pipeline  # noqa: F401

openai = pytest.importorskip("openai")


@pytest.fixture
def stalled_server():
    release = threading.Event()
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append(self.path)
            body = self.rfile.read(int(self.headers["Content-Length"]))
            if b'"stream"' in body:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n')
            release.wait(3)  # Safety bound if a timeout regresses.

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = threading.Thread(target=server.serve_forever, args=(0.02,))
        worker.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1", requests
        finally:
            release.set()
            server.shutdown()
            worker.join()


def test_stalled_openai_requests(pipeline, stalled_server, monkeypatch):
    url, requests = stalled_server
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("EMBEDDING_TIMEOUT_SECONDS", "0.2")
    monkeypatch.setenv("ANSWER_TIMEOUT_SECONDS", "0.3")
    import app.config as config

    monkeypatch.setattr(config, "settings", config.Settings(openai_api_key="test"))
    # Keep the pipeline's fake vector store and reranker. Route only OpenAI to localhost.
    sdk = sys.modules["openai"]
    monkeypatch.setattr(sdk, "APITimeoutError", openai.APITimeoutError)
    monkeypatch.setattr(sdk, "OpenAI", lambda **kw: openai.OpenAI(base_url=url, **kw))
    embed = importlib.reload(sys.modules["app.services.embedding_service"])
    chat = importlib.reload(pipeline.chat)
    monkeypatch.setitem(sys.modules, "openai", openai)  # SDK resources load lazily.
    with embed._client, chat._client:
        assert embed._client.timeout == 0.2
        assert chat._client.timeout == 0.3
        with pytest.raises(RuntimeError, match="Embedding request timed out"):
            chat.process_query("question")
        with pytest.raises(RuntimeError, match="Embedding request timed out"):
            embed.generate_embeddings_batch(["text"])

        monkeypatch.setattr(chat, "generate_embedding", lambda text: (0.1,))
        with pytest.raises(RuntimeError, match="Answer generation timed out"):
            chat.process_query("question")
        events = _events(pipeline)
        assert [event["type"] for event in events] == ["sources", "token", "error"]
        assert events[1]["content"] == "Hello"
        assert "timed out" in events[-1]["message"]
    assert requests == ["/v1/embeddings"] * 2 + ["/v1/chat/completions"] * 2


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "slow"])
def test_invalid_timeout(monkeypatch, value):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("PINECONE_API_KEY", "test")
    from app.config import Settings

    monkeypatch.setenv("ANSWER_TIMEOUT_SECONDS", value)
    with pytest.raises(ValueError, match="ANSWER_TIMEOUT_SECONDS"):
        Settings()
