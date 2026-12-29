"""Tests for contextual chunk search text: headings, upload, reranking and eval."""

from __future__ import annotations

import asyncio
import importlib
import io
import os
import random
import sys
from types import SimpleNamespace as NS

import pytest

# app.config validates API keys at import; nothing here calls external APIs.
os.environ.setdefault("OPENAI_API_KEY", "offline-test")
os.environ.setdefault("PINECONE_API_KEY", "offline-test")

from app.services.chunk_context import (  # noqa: E402
    MAX_HEADING_CHARS,
    MAX_SECTION_PATH_CHARS,
    build_chunk_metadata,
    chunk_headings,
    contextualize_chunks,
    extract_headings,
    format_search_text,
    search_text_from_metadata,
    section_path,
)
from app.services.text_chunker import TextChunk, chunk_text  # noqa: E402
from rag_eval import contextual_chunks as ev  # noqa: E402
from rag_eval.metrics import tokenize  # noqa: E402
from tests.test_chat_pipeline import _match, pipeline  # noqa: F401, E402


# ─── Heading extraction ──────────────────────────────────────────


def test_extract_headings_recognises_atx_setext_and_xlsx_sheets():
    text = "\n".join([
        "# Employee Handbook",
        "Intro paragraph.",
        "",
        "## Leave and Notice ##",
        "Details here.",
        "",
        "Severance Terms",
        "---------------",
        "More details.",
        "",
        "[Sales Q4]",
        "Columns: Region, Revenue",
        "Row 1: Region: North | Revenue: 500",
    ])
    headings = extract_headings(text)
    assert [h.title for h in headings] == [
        "Employee Handbook",
        "Leave and Notice",
        "Severance Terms",
        "Sales Q4",
    ]
    for h in headings:
        assert text[h.start : h.end].strip()


def test_extract_headings_ignores_page_table_csv_markers_rules_and_long_lines():
    long_heading = "# " + "word " * 40
    assert len(long_heading) > MAX_HEADING_CHARS
    text = "\n".join([
        "[Page 1]",
        "Columns: not a sheet because Page 1 is excluded",
        "[Table 2]",
        "Columns: also excluded",
        "[CSV Data]",
        "Columns: ColA, ColB",
        "[Plain bracketed note]",
        "Next line is not a Columns line.",
        "---",
        "---",
        "- bullet item",
        "---",
        long_heading,
        "Body sentence.",
    ])
    assert extract_headings(text) == []
    assert extract_headings("") == []


def test_chunk_headings_attaches_nearest_preceding_without_duplicating_start():
    text = (
        "# Handbook\n"
        "Welcome to Acme Corp. " + "General intro words. " * 6 + "\n\n"
        "## Notice Period\n"
        "First paragraph about handing in a letter. " * 4 + "\n\n"
        "The notice period is 5 weeks for all staff."
    )
    chunks = chunk_text(text, chunk_size=120, chunk_overlap=20)
    headings = chunk_headings(text, chunks, chunk_overlap=20)

    # Chunk 0 begins directly with "# Handbook", so it does not repeat it.
    assert chunks[0].text.startswith("# Handbook")
    assert headings[0] is None

    # The final chunk with "5 weeks" has no heading inside it and gets the full path.
    notice_chunks = [
        (c, h) for c, h in zip(chunks, headings) if "5 weeks" in c.text
    ]
    assert notice_chunks
    for chunk, heading in notice_chunks:
        if not chunk.text.startswith("## Notice Period"):
            assert heading == "Handbook > Notice Period"


def test_chunk_starting_cleanly_at_new_heading_does_not_inherit_previous_section():
    text = (
        "## First Section\n"
        "aaaa bbbb cccc.\n\n"
        "## Second Section\n"
        "dddd eeee ffff."
    )
    chunks = [
        TextChunk(index=0, text="## First Section\naaaa bbbb cccc.", char_count=32),
        TextChunk(index=1, text="## Second Section\ndddd eeee ffff.", char_count=33),
        TextChunk(index=2, text="dddd eeee ffff.", char_count=15),
    ]
    assert chunk_headings(text, chunks, chunk_overlap=0) == [None, None, "Second Section"]


def test_chunk_overlap_slicing_into_heading_recovers_full_heading():
    text = "## Termination and Notice\nThe notice period is 5 weeks."
    chunks = [
        TextChunk(index=0, text="## Termination and Notice", char_count=25),
        TextChunk(index=1, text="Notice\nThe notice period is 5 weeks.", char_count=36),
    ]
    assert chunk_headings(text, chunks, chunk_overlap=10) == [None, "Termination and Notice"]


def test_chunk_headings_handles_empty_or_unmatched_chunks():
    text = "# Title\nBody text here."
    assert chunk_headings(text, []) == []
    assert chunk_headings("No headings at all.", chunk_text("No headings at all.")) == [None]
    custom = [
        TextChunk(index=0, text="", char_count=0),
        TextChunk(index=1, text="not in source", char_count=13),
    ]
    assert chunk_headings(text, custom) == [None, None]


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("size,overlap", [(80, 0), (80, 20), (150, 30)])
def test_chunk_headings_matches_exact_positions_on_random_structured_docs(seed, size, overlap):
    rng = random.Random(seed)
    sections = []
    for i in range(6):
        body = " ".join(
            f"tok{i}_{j}" for j in range(rng.randint(15, 40))
        )
        sections.append(f"## Section {i}\n{body}.")
    text = "\n\n".join(sections)

    chunks = chunk_text(text, chunk_size=size, chunk_overlap=overlap)
    headings = chunk_headings(text, chunks, chunk_overlap=overlap)
    extracted = extract_headings(text)
    assert len(headings) == len(chunks)

    prev_end = 0
    for chunk, heading in zip(chunks, headings):
        start = text.find(chunk.text, max(0, prev_end - overlap))
        assert start != -1
        prev_end = start + len(chunk.text)
        active = [h for h in extracted if h.start <= start]
        if active and active[-1].start < start:
            assert heading == active[-1].title
        else:
            assert heading is None


# ─── Code fences ─────────────────────────────────────────────────


def _titles(*lines: str) -> list[str]:
    return [h.title for h in extract_headings("\n".join(lines))]


@pytest.mark.parametrize("fence", ["```", "~~~", "`````"])
def test_comments_inside_code_fences_are_not_headings(fence):
    assert _titles(
        "## Refund policy",
        f"{fence}python",
        "# drop empty rows",
        "Output",
        "------",
        "[Sheet]",
        "Columns: a, b",
        fence,
        "## Straight after the block",
    ) == ["Refund policy", "Straight after the block"]


def test_fence_closes_only_on_same_character_and_sufficient_length():
    assert _titles(
        "````markdown", "```python", "# a", "```", "~~~~", "# b", "````", "# Real",
    ) == ["Real"]
    # A line with a language name opens a block and cannot close one.
    assert _titles("```", "# a", "```python", "# b", "```", "# Real") == ["Real"]
    # Inline code on its own line is not a fence.
    assert _titles("```x``` is inline", "# Real", "```") == ["Real"]


@pytest.mark.parametrize("fence", ["```", "~~~"])
def test_unclosed_fence_does_not_hide_later_headings(fence):
    assert _titles("# Guide", fence, "some text", "## Refunds") == ["Guide", "Refunds"]
    # The stray marker does not stop a later, properly closed block being skipped.
    other = "~~~" if fence == "```" else "```"
    assert _titles(fence, "# Guide", other, "# comment", other, "# End") == ["Guide", "End"]
    # Nor does it become a heading itself when followed by a rule.
    assert _titles(fence, "---", "text") == []


def test_code_example_does_not_change_section_labels_after_parsing():
    prose = "Refunds are paid to the original card. " * 12
    code = "```python\nfor row in rows:\n    # drop empty rows\n    keep(row)\n```\n\n"

    def labels(example: str) -> set[str | None]:
        text = f"## Refund policy\n{prose}\n\n{example}{prose}"
        # The file parser strips indentation from every line of an upload.
        text = "\n".join(line.strip() for line in text.splitlines())
        chunks = chunk_text(text, chunk_size=200, chunk_overlap=20)
        return set(chunk_headings(text, chunks, chunk_overlap=20))

    assert labels(code) == labels("") == {None, "Refund policy"}


# ─── Section paths ───────────────────────────────────────────────


def _labels_by_body(text: str, *bodies: str, **kwargs) -> list[str | None]:
    chunks = [TextChunk(index=i, text=b, char_count=len(b)) for i, b in enumerate(bodies)]
    return chunk_headings(text, chunks, **kwargs)


def test_repeated_subsections_are_told_apart_by_their_parent():
    text = (
        "# Guide\n\n## Germany\n\n### Refunds\nThirty days.\n\n"
        "## France\n\n### Refunds\nForty days.\n\n## Contact\nBy email."
    )
    bodies = ("Thirty days.", "Forty days.", "By email.")
    assert _labels_by_body(text, *bodies) == [
        "Guide > Germany > Refunds",
        "Guide > France > Refunds",
        "Guide > Contact",
    ]
    assert _labels_by_body(text, *bodies, include_parents=False) == [
        "Refunds", "Refunds", "Contact",
    ]


def test_chunk_starting_at_a_heading_still_gets_its_parents():
    text = "## Germany\n\n### Refunds\nThirty days."
    chunk = "### Refunds\nThirty days."
    assert _labels_by_body(text, chunk) == ["Germany"]
    assert _labels_by_body(text, chunk, include_parents=False) == [None]


def test_parents_follow_levels_for_skips_setext_and_sheets():
    text = "\n".join([
        "Guide", "=====", "", "Germany", "-------", "", "#### Refunds", "### Delivery", "",
        "[Prices]", "Columns: a, b", "", "## Notes",
    ])
    assert [(h.title, h.parents) for h in extract_headings(text)] == [
        ("Guide", ()),
        ("Germany", ("Guide",)),
        ("Refunds", ("Guide", "Germany")),
        ("Delivery", ("Guide", "Germany")),
        ("Prices", ()),
        ("Notes", ("Prices",)),
    ]


@pytest.mark.parametrize(("marker", "next_path"), [
    ("## {}", "Guide > Refunds"),
    ("### {}", "Guide > Germany > Refunds"),
    ("# {}", "Refunds"),
    ("{}\n---", "Guide > Refunds"),
    ("{}\n===", "Refunds"),
])
def test_oversized_heading_clears_passage_label_until_next_heading(marker, next_path):
    title = "x" * (MAX_HEADING_CHARS + 1)
    body = "Refunds take 30 days."
    text = f"# Guide\n## Germany\nOld terms.\n\n{marker.format(title)}\n{body}\n#### Refunds\nNew terms."
    assert _labels_by_body(text, "Old terms.", body, "New terms.") == [
        "Guide > Germany", None, next_path,
    ]
    chunk = TextChunk(index=0, text=body, char_count=len(body))
    [item] = contextualize_chunks(text, [chunk], "terms.txt")
    assert item.search_text == f"Document: terms.txt\n\n{body}"
    assert chunk_headings(text, [chunk], include_parents=False) == [None]


def test_heading_too_long_to_label_does_not_leave_a_wrong_parent():
    text = "# Guide\n## Germany\n## " + "France " * 30 + "\n### Refunds\nForty days."
    assert _labels_by_body(text, "Forty days.") == ["Guide > Refunds"]


def test_section_path_is_shortened_from_the_left_by_whole_titles():
    assert section_path([]) == ""
    assert section_path(["Germany", "Refunds"]) == "Germany > Refunds"
    assert section_path(["x" * 100, "Germany", "Refunds"]) == "x" * 100 + " > Germany > Refunds"
    assert section_path(["x" * 101, "Germany", "Refunds"]) == "Germany > Refunds"
    longest = "y" * MAX_HEADING_CHARS
    assert section_path(["Germany", longest]) == longest
    assert len(longest) <= MAX_SECTION_PATH_CHARS


# ─── Search text formatting ──────────────────────────────────────


def test_format_search_text_and_metadata_reconstruction():
    assert format_search_text("The notice period is 5 weeks.", document_name="acme.pdf") == (
        "Document: acme.pdf\n\nThe notice period is 5 weeks."
    )
    assert (
        format_search_text(
            "The notice period is 5 weeks.",
            document_name="acme.pdf",
            heading="Termination and Notice",
        )
        == "Document: acme.pdf\nSection: Termination and Notice\n\nThe notice period is 5 weeks."
    )
    assert format_search_text("Plain body") == "Plain body"
    assert format_search_text("", document_name="acme.pdf") == "Document: acme.pdf"
    # Multiline or extra whitespace in names/headings is collapsed to one line.
    assert (
        format_search_text("Body", document_name="evil\nname.pdf", heading="Sec\ntion  A")
        == "Document: evil name.pdf\nSection: Sec tion A\n\nBody"
    )

    assert search_text_from_metadata({
        "document_name": "acme.pdf",
        "section_heading": "Notice",
        "chunk_text": "5 weeks.",
    }) == "Document: acme.pdf\nSection: Notice\n\n5 weeks."
    # Legacy vectors have no section_heading.
    assert search_text_from_metadata({
        "document_name": "legacy.pdf",
        "chunk_text": "Old passage.",
    }) == "Document: legacy.pdf\n\nOld passage."
    assert search_text_from_metadata({"chunk_text": "Bare passage.", "document_name": None}) == (
        "Bare passage."
    )


# ─── Pipeline integration: rerank, chat, and upload ──────────────


def test_embedding_and_rerank_see_identical_contextual_text_while_metadata_stays_raw(pipeline):
    """End-to-end invariant: upload metadata reconstructs the exact embedded text for reranking."""
    text = (
        "# Handbook\n"
        + "Welcome to Driftstone. " * 6
        + "\n\n## Termination and Notice\n"
        + "Submit a written notice letter to HR. " * 4
        + "\n\nThe notice period is 5 weeks."
    )
    chunks = chunk_text(text, chunk_size=120, chunk_overlap=20)
    contextual = contextualize_chunks(
        text, chunks, document_name="driftstone_handbook.pdf", chunk_overlap=20
    )
    metadatas = [
        build_chunk_metadata(
            document_id="doc-1",
            document_name="driftstone_handbook.pdf",
            file_type="pdf",
            chunk=item.chunk,
            heading=item.heading,
        )
        for item in contextual
    ]

    # Exact parity between text embedded at upload and text reranked at query time.
    assert [search_text_from_metadata(m) for m in metadatas] == [
        item.search_text for item in contextual
    ]
    # Pinecone rejects None metadata values, and chunk_text stays raw.
    for m, c in zip(metadatas, chunks):
        assert m["chunk_text"] == c.text
        assert all(v is not None for v in m.values())
    assert "section_heading" not in metadatas[0]

    # Feeding those stored records into the chat pipeline passes contextual text to
    # Cohere while keeping citations and prompt passages raw.
    pipeline.vendors.matches = [
        {"id": f"v{i}", "score": 0.9 - i * 0.01, "metadata": m}
        for i, m in enumerate(metadatas)
    ]
    pipeline.vendors.rerank_order = list(range(min(3, len(metadatas))))
    response = pipeline.chat.process_query("What is Driftstone's notice period?")
    assert pipeline.vendors.rerank_calls[0]["documents"] == [
        item.search_text for item in contextual
    ]
    for source, meta in zip(response.sources, metadatas):
        assert source.text_preview == (
            meta["chunk_text"][:200] + "..."
            if len(meta["chunk_text"]) > 200
            else meta["chunk_text"]
        )


def test_reranker_sees_document_name_and_heading_while_display_and_prompt_stay_raw(pipeline):
    pipeline.vendors.matches = [
        {
            "id": "c1",
            "score": 0.9,
            "metadata": {
                "chunk_text": "The notice period is 5 weeks.",
                "document_name": "driftstone_handbook.pdf",
                "section_heading": "Termination and Notice",
                "chunk_index": 2,
            },
        },
        {
            "id": "c2",
            "score": 0.8,
            "metadata": {
                "chunk_text": "Legacy chunk without heading.",
                "document_name": "legacy.txt",
                "chunk_index": 0,
            },
        },
    ]
    pipeline.vendors.rerank_order = [0, 1]

    response = pipeline.chat.process_query("What is Driftstone's notice period?")

    # Reranker receives contextualized search text.
    assert pipeline.vendors.rerank_calls[0]["documents"] == [
        "Document: driftstone_handbook.pdf\nSection: Termination and Notice\n\nThe notice period is 5 weeks.",
        "Document: legacy.txt\n\nLegacy chunk without heading.",
    ]
    # Citations / display keep original passage text without the header prefix.
    assert response.sources[0].text_preview == "The notice period is 5 weeks."
    assert response.sources[1].text_preview == "Legacy chunk without heading."
    # Prompt keeps the raw passage inside its tagged block (no duplicated Document:/Section: header).
    user_prompt = pipeline.vendors.chat_calls[0]["messages"][1]["content"]
    assert "Document: driftstone_handbook.pdf" not in user_prompt
    assert "Section: Termination and Notice" not in user_prompt
    assert "The notice period is 5 weeks." in user_prompt


def test_upload_embeds_contextual_text_but_stores_original_chunk_text(monkeypatch, tmp_path):
    fastapi = pytest.importorskip("fastapi")
    sqlalchemy = pytest.importorskip("sqlalchemy")
    from sqlalchemy.orm import sessionmaker

    from app.database import Base
    from app.models.document import Chunk

    # Load documents router with mocked embedding & pinecone calls (no external APIs).
    sys.modules.pop("app.routers.documents", None)
    router = importlib.import_module("app.routers.documents")

    embedded_batches: list[list[str]] = []
    upserted_records: list[dict] = []

    def fake_embed_batch(texts):
        embedded_batches.append(list(texts))
        return [[0.1, 0.2] for _ in texts]

    def fake_upsert(records):
        upserted_records.extend(records)
        return len(records)

    monkeypatch.setattr(router, "generate_embeddings_batch", fake_embed_batch)
    monkeypatch.setattr(router, "upsert_vectors", fake_upsert)
    monkeypatch.setattr(
        router,
        "settings",
        NS(upload_dir=tmp_path, chunk_size=120, chunk_overlap=20),
    )
    monkeypatch.setattr(
        router,
        "chunk_text",
        lambda text: chunk_text(text, chunk_size=120, chunk_overlap=20),
    )

    engine = sqlalchemy.create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    db = sessionmaker(bind=engine)()

    content = (
        "# Handbook\n"
        + "Welcome to Driftstone. " * 6
        + "\n\n## Termination and Notice\n"
        + "Submit a written notice letter to HR. " * 4
        + "\n\nThe notice period is 5 weeks."
    )
    upload = fastapi.UploadFile(
        filename="driftstone_handbook.txt",
        file=io.BytesIO(content.encode("utf-8")),
    )

    try:
        res = asyncio.run(router.upload_document(file=upload, db=db))
        assert res.document.status == "ready"
        assert len(embedded_batches) == 1
        embedded = embedded_batches[0]
        assert len(embedded) == len(upserted_records) >= 3

        # Every embedded string starts with Document: driftstone_handbook.txt.
        assert all(t.startswith("Document: driftstone_handbook.txt\n") for t in embedded)
        # The notice-period continuation chunk carries its full section path.
        notice_idx = next(i for i, r in enumerate(upserted_records) if "5 weeks" in r["metadata"]["chunk_text"])
        assert "Section: Handbook > Termination and Notice\n\n" in embedded[notice_idx]
        assert upserted_records[notice_idx]["metadata"]["section_heading"] == (
            "Handbook > Termination and Notice"
        )

        # Stored Pinecone chunk_text and SQLite Chunk.text stay completely raw.
        for rec in upserted_records:
            meta = rec["metadata"]
            assert not meta["chunk_text"].startswith("Document:")
            assert not meta["chunk_text"].startswith("Section:")
            # Pinecone rejects None metadata values, so absent headings must be omitted.
            assert all(v is not None for v in meta.values())
        assert "section_heading" not in upserted_records[0]["metadata"]

        db_chunks = db.query(Chunk).order_by(Chunk.chunk_index).all()
        assert [c.text for c in db_chunks] == [r["metadata"]["chunk_text"] for r in upserted_records]
        assert all(c.char_count == len(c.text) for c in db_chunks)
    finally:
        db.close()
        sys.modules.pop("app.routers.documents", None)


# ─── Offline evaluation harness ──────────────────────────────────


def test_contextual_corpus_structure_and_unmentioned_company_in_answer_chunks():
    docs, queries = ev.build_contextual_corpus()
    assert ev.build_contextual_corpus() == (docs, queries)
    assert len(queries) == 77
    counts = {cat: sum(q.category == cat for q in queries) for cat in ev.CATEGORIES}
    assert counts == {"handbook": 10, "heading": 6, "opaque": 6, "misleading": 5, "nested": 50}

    for q in queries:
        assert q.gold_doc_id in docs
        assert q.answer.lower() in tokenize(docs[q.gold_doc_id])

    # Confirm the failure mode is real at all tested chunk sizes: the handbook chunk
    # containing the notice period never names the company itself.
    for size in (300, 500, 1000):
        _, raw = ev.build_chunks(docs, size, "plain")
        for q in [q for q in queries if q.category == "handbook"]:
            company = q.gold_doc_id.split("_")[0]
            answer_chunks = [
                text
                for cid, text in raw.items()
                if cid.startswith(f"{q.gold_doc_id}#") and q.answer in tokenize(text)
            ]
            assert answer_chunks
            assert all(company not in tokenize(text) for text in answer_chunks)
        # Nested answers never name their own country, so only the parent heading can.
        for q in [q for q in queries if q.category == "nested"]:
            country = q.question.split(" customers in ")[1].split()[0].lower()
            answer_chunks = [
                text
                for cid, text in raw.items()
                if cid.startswith(f"{q.gold_doc_id}#") and q.answer in tokenize(text)
            ]
            assert answer_chunks
            assert all(country not in tokenize(text) for text in answer_chunks)


def test_contextual_eval_improves_handbooks_and_headings_without_hurting_opaque_or_misleading():
    results = {(r.chunk_size, r.retriever, r.mode): r for r in ev.run_sweep([300, 500, 1000], k=3)}

    for size in (300, 500, 1000):
        for retriever in ("BM25", "TF-IDF"):
            plain = results[size, retriever, "plain"].recall_by_category
            fname = results[size, retriever, "filename"].recall_by_category
            both = results[size, retriever, "filename+heading"].recall_by_category
            path = results[size, retriever, "filename+path"].recall_by_category

            # Handbooks jump from low recall to 1.00 once the file name is included.
            assert plain["handbook"] <= 0.30
            assert fname["handbook"] == 1.00
            assert both["handbook"] == 1.00

            # Multi-section heading continuations need the heading; file name alone is not enough.
            assert plain["heading"] <= 0.50
            assert fname["heading"] <= 0.50
            assert both["heading"] == 1.00

            # Unhelpful ("scan_004.pdf") and misleading filenames do not regress.
            assert plain["opaque"] == fname["opaque"] == both["opaque"] == 1.00
            assert plain["misleading"] == fname["misleading"] == both["misleading"] == 1.00

            # Only the full path says which country a repeated subsection belongs to,
            # and it costs nothing at k=3 in the other cases.
            assert both["nested"] <= 0.40
            assert path["nested"] >= 0.60
            assert all(path[c] == 1.00 for c in ("handbook", "heading", "opaque", "misleading"))


def test_contextual_eval_cli_and_invalid_mode(capsys):
    assert ev.main(["--chunk-sizes", "300", "500", "--k", "3"]) == 0
    out = capsys.readouterr().out
    assert "37 docs, 77 queries (passage-level Recall@3)" in out
    assert "| 300 | BM25 | File name + full path | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |" in out
    with pytest.raises(ValueError, match="unknown mode"):
        ev.build_chunks({"a.txt": "hello"}, 100, "bogus")
