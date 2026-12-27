"""Follow-up questions: the rewriter in the chat pipeline, and its offline evaluation."""

import asyncio
import importlib
import json
import sys
from types import SimpleNamespace as NS

import pytest
from pydantic import ValidationError

from rag_eval import follow_up as ev
from rag_eval.corpus import build_corpus
from rag_eval.metrics import tokenize
from tests.test_chat_pipeline import _match, pipeline  # noqa: F401 (fixture)

FOLLOW_UP = "And how long does it last?"
REWRITTEN = "How long does Plan B last?"


@pytest.fixture
def chat(pipeline):  # noqa: F811
    from app.schemas.document import ChatTurn

    pipeline.vendors.rewrite = (REWRITTEN, "stop")

    def turns(*pairs):
        return [ChatTurn(question=q, answer=a) for q, a in pairs]

    history = turns(("What does Plan B cost?", "Plan B costs 40 euros."))

    def stream(question, history):
        raw = pipeline.chat.process_query_stream(question, history)
        return [json.loads(e.removeprefix("data: ")) for e in raw]

    return NS(
        query=pipeline.chat.process_query, stream=stream, vendors=pipeline.vendors,
        turns=turns, history=history,
    )


def _prompt(vendors):
    return vendors.chat_calls[-1]["messages"][1]["content"]


def test_first_question_costs_no_extra_call(chat):
    response = chat.query("What does Plan B cost?", [])
    assert response.rewritten_question is None
    assert "rewrite" not in [e["type"] for e in chat.stream("What does Plan B cost?", [])]
    assert chat.vendors.rewrite_calls == []


def test_rewrite_is_used_for_search_rerank_and_answer(chat):
    response = chat.query(FOLLOW_UP, chat.history)
    assert response.rewritten_question == REWRITTEN
    assert chat.vendors.embedded == [REWRITTEN]
    assert chat.vendors.rerank_calls[0]["query"] == REWRITTEN
    assert f"Question: {REWRITTEN}" in _prompt(chat.vendors)
    # Earlier answers help to understand the question; they are not evidence.
    assert "40 euros" not in _prompt(chat.vendors)


def test_stream_reports_the_rewrite_before_anything_else(chat):
    events = chat.stream(FOLLOW_UP, chat.history)
    assert [e["type"] for e in events] == ["rewrite", "sources", "token", "token", "done"]
    assert events[0]["question"] == REWRITTEN
    assert f"Question: {REWRITTEN}" in _prompt(chat.vendors)


def test_rewrite_is_reported_when_nothing_is_found(chat):
    chat.vendors.matches = [_match("noise", 0.05)]
    assert chat.query(FOLLOW_UP, chat.history).rewritten_question == REWRITTEN
    assert [e["type"] for e in chat.stream(FOLLOW_UP, chat.history)] == ["rewrite", "token", "done"]


def test_unchanged_question_is_not_reported_as_rewritten(chat):
    chat.vendors.rewrite = ("Who wrote the report?", "stop")
    assert chat.query("Who wrote the report?", chat.history).rewritten_question is None
    events = chat.stream("Who wrote the report?", chat.history)
    assert "rewrite" not in [e["type"] for e in events]


@pytest.mark.parametrize("reply", [
    ("", "stop"), (None, "stop"), ("  \n", "stop"), ("x" * 2001, "stop"), ("How long does Pl", "length"),
])
def test_unusable_rewrite_falls_back_to_the_typed_question(chat, reply, caplog):
    chat.vendors.rewrite = reply
    response = chat.query(FOLLOW_UP, chat.history)
    assert response.answer == "Hello" and response.rewritten_question is None
    assert chat.vendors.embedded == [FOLLOW_UP]
    assert "rewrite failed" in caplog.text


def test_failed_rewrite_call_still_answers(chat):
    chat.vendors.rewrite_error = TimeoutError("slow")
    assert chat.query(FOLLOW_UP, chat.history).answer == "Hello"
    assert [e["type"] for e in chat.stream(FOLLOW_UP, chat.history)][-1] == "done"
    assert chat.vendors.embedded == [FOLLOW_UP]  # the second lookup is cached


def test_rewriter_sees_recent_turns_in_order_and_long_answers_cut(chat):
    history = chat.turns(*[(f"question-{i}", f"answer-{i} " + "z" * 5000) for i in range(5)])
    chat.query(FOLLOW_UP, history)
    call = chat.vendors.rewrite_calls[0]
    message = call["messages"][1]["content"]
    positions = [message.index(f"question-{i}") for i in (2, 3, 4)] + [message.index(FOLLOW_UP)]
    assert positions == sorted(positions)
    assert "question-1" not in message
    assert message.count("z") < 3 * 2000
    assert call["temperature"] == 0 and call["timeout"] == 10.0


def test_request_limits_on_history():
    from app.schemas.document import ChatRequest

    assert ChatRequest(question="q").history == []  # existing clients keep working
    turn = {"question": "q", "answer": "a"}
    ChatRequest(question="q", history=[turn] * 20)
    for bad in ([turn] * 21, [{**turn, "answer": "a" * 20_001}], [{**turn, "question": ""}]):
        with pytest.raises(ValidationError):
            ChatRequest(question="q", history=bad)


def test_routes_pass_the_history_on(chat):
    pytest.importorskip("fastapi")
    sys.modules.pop("app.routers.chat", None)
    router = importlib.import_module("app.routers.chat")
    del sys.modules["app.routers.chat"]  # it is bound to the fake services
    request = router.ChatRequest(question=FOLLOW_UP, history=[t.model_dump() for t in chat.history])
    assert router.ask_question(request).rewritten_question == REWRITTEN

    async def body():
        return [part async for part in router.ask_question_stream(request).body_iterator]

    assert json.loads(asyncio.run(body())[0].removeprefix("data: "))["type"] == "rewrite"


# ─── Offline evaluation ─────────────────────────────────────────


def test_conversations_are_consistent_with_the_corpus():
    docs, _ = build_corpus()
    conversations = ev.build_conversations()
    assert len(conversations) == len({c.old_city for c in conversations}) == 20
    for c in conversations:
        assert c.answer in tokenize(docs[c.gold_doc_id])
        names_old_city = c.old_city.lower() in tokenize(c.reference_rewrite)
        assert names_old_city == (c.kind == "reference")
        assert c.old_city.lower() not in tokenize(c.follow_up)
        assert c.answer not in tokenize(c.first_answer)  # the answer is not given away


def test_results_quoted_in_the_readme():
    results = {(r.retriever, r.strategy): r for r in ev.compare("easy", k=1)}
    typed = results["BM25", "Follow-up as typed"]
    pasted = results["BM25", "Earlier question added"]
    rewritten = results["BM25", "Standalone rewrite (by hand)"]
    assert typed.recall == {"reference": 0.0, "ellipsis": 1.0, "new topic": 1.0}
    assert pasted.recall == {"reference": 1.0, "ellipsis": 0.0, "new topic": 0.4}
    assert rewritten.recall == {"reference": 1.0, "ellipsis": 1.0, "new topic": 1.0}
    assert (typed.old_topic, pasted.old_topic, rewritten.old_topic) == (0.0, 1.0, 0.0)


def test_live_mode_scores_the_apps_rewriter_and_surfaces_errors(chat, capsys):
    chat.vendors.rewrite = ("What is the population of Velora?", "stop")
    assert ev.main(["--live"]) == 0
    assert "Standalone rewrite (app)" in capsys.readouterr().out
    assert len(chat.vendors.rewrite_calls) == 20
    assert "Latest message: And how many people live there?" in (
        chat.vendors.rewrite_calls[0]["messages"][1]["content"]
    )
    chat.vendors.rewrite_error = TimeoutError("slow")
    with pytest.raises(TimeoutError):  # a hidden fallback would score as "as typed"
        ev.main(["--live"])
