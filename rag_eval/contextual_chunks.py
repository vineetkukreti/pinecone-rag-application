"""Evaluate adding file names and section headings to chunk search text.

Usage:  python -m rag_eval.contextual_chunks [--k 3] [--chunk-sizes 300 500 1000]

Tests five synthetic cases in one index:
  - handbook:   10 near-identical company handbooks whose notice period sits in
                a later chunk that does not repeat the company name.
  - heading:    1 multi-section benefits guide whose duration sentences sit in
                continuation chunks after their section headings.
  - opaque:     6 documents with unhelpful names (such as ``scan_004.pdf``)
                where the passage already names the entity.
  - misleading: 5 questions whose answer lives in an opaque file
                (``scan_021.pdf`` .. ``scan_025.pdf``) while another file with
                a misleading company-named filename discusses a different topic.
  - nested:     10 customer guides with the same five countries, each holding
                the same "Refunds" subsection. The refund period sits in a
                chunk that names neither the country nor the guide.

Scoring is passage-level: a retrieved chunk counts as a hit only if it comes
from the gold document *and* contains the gold answer value in its original
chunk text. Returning a handbook's cover chunk without the notice period does
not count.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass

from rag_eval.metrics import tokenize
from rag_eval.retrievers import BM25Retriever, Retriever, TfidfCosineRetriever

CATEGORIES = ("handbook", "heading", "opaque", "misleading", "nested")
MODES = ("plain", "filename", "filename+heading", "filename+path")
MODE_LABELS = {
    "plain": "Plain chunk",
    "filename": "File name",
    "filename+heading": "File name + nearest heading",
    "filename+path": "File name + full path",
}

_COMPANIES: list[tuple[str, int]] = [
    ("Alderworks", 2),
    ("Brambletech", 3),
    ("Cinderleaf", 4),
    ("Driftstone", 5),
    ("Emberline", 6),
    ("Fernbridge", 7),
    ("Galehart", 8),
    ("Hearthstone", 9),
    ("Ironcrest", 10),
    ("Juniperbay", 12),
]

_HANDBOOK_ONBOARDING = (
    "## Onboarding and Equipment\n"
    "New starters collect an access badge at reception on their first morning and "
    "complete the security briefing before receiving a laptop. All company devices "
    "must run full-disk encryption, lock automatically after five minutes of "
    "inactivity, and use the managed password vault. Hardware replacements or "
    "monitor requests are logged through the internal help desk and fulfilled "
    "within five business days once approved by a line manager."
)

_HANDBOOK_HOURS = (
    "## Working Hours and Attendance\n"
    "Standard full-time hours are forty hours per week across Monday to Friday, "
    "with core collaboration hours from ten in the morning to four in the "
    "afternoon. Staff record attendance and planned absences in the shared portal "
    "before Friday evening. Public holidays follow the calendar of the employee's "
    "primary office location, and any weekend maintenance work requires written "
    "sign-off from the department lead in advance."
)

_HANDBOOK_LEAVE = (
    "## Annual Leave and Expenses\n"
    "Annual vacation requests covering more than three consecutive days should be "
    "submitted at least two weeks ahead of departure so teams can plan coverage. "
    "Up to five unused vacation days carry over into the first quarter of the "
    "following calendar year. Business travel and client meal receipts must be "
    "uploaded within thirty days of purchase so finance can include approved "
    "reimbursements in the next monthly payroll run."
)

_HANDBOOK_SEPARATION_INTRO = (
    "## Termination and Notice\n"
    "Employees who decide to resign should deliver a signed letter to their line "
    "manager and human resources so the handover schedule can be agreed promptly. "
    "During the final days of employment, staff document active projects, transfer "
    "repository ownership, complete the exit interview questionnaire, and return "
    "access badges, keys, and laptops to the operations desk before final payroll "
    "settlement is released."
)

_BENEFIT_SECTIONS: list[tuple[str, str, int]] = [
    ("Parental Leave", "parental leave", 75),
    ("Bereavement Leave", "bereavement leave", 14),
    ("Study Leave", "study leave", 18),
    ("Sabbatical Program", "the sabbatical program", 45),
    ("Jury Duty", "jury duty", 22),
    ("Volunteer Time", "volunteer time", 11),
]

_SECTION_ADMIN_BOILERPLATE = (
    "Eligibility applies to regular employees who have completed their initial "
    "orientation period and hold an active full-time or pro-rata contract. "
    "Requests must be logged in the human resources portal with supporting "
    "dates so payroll can code the absence accurately and managers can arrange "
    "interim cover across ongoing projects. Approvals are confirmed in writing "
    "within five working days of submission, and any adjustments to scheduled "
    "dates should be updated in the portal before the payroll cut-off.\n\n"
    "During an approved absence, standard health insurance, pension contributions, "
    "and seniority accrual continue under the usual terms of employment. Staff "
    "should list a primary deputy for urgent inquiries before stepping away and "
    "confirm their return date with their manager during the final week. "
    "Documentation submitted for verification is stored solely in the confidential "
    "personnel archive and is never shared outside the administration team.\n\n"
    "Managers review team scheduling conflicts in order of submission and escalate "
    "unusual timing requests to the regional operations partner when needed."
)

_OPAQUE_DOCS: list[tuple[str, str, str, str]] = [
    (
        "scan_004.pdf",
        "Project Kestrel operates under a strict annual budget cap of 420000 euros "
        "and reports quarterly progress to the Zurich engineering laboratory. "
        "Equipment procurement above ten thousand euros requires dual sign-off.",
        "What is the annual budget cap for Project Kestrel?",
        "420000",
    ),
    (
        "scan_011.pdf",
        "Vendor Marigold Supplies requires every commercial invoice to be settled "
        "within 45 calendar days of dispatch. Late balances accrue a flat service "
        "charge after a ten-day grace window.",
        "Within how many calendar days must Vendor Marigold Supplies invoices be settled?",
        "45",
    ),
    (
        "IMG_20260412.pdf",
        "The Coldwater Warehouse maintains cold-chain storage rooms at a target "
        "temperature of 4 degrees Celsius and logs sensor readings every fifteen "
        "minutes for quality audits.",
        "What target temperature does the Coldwater Warehouse maintain?",
        "4",
    ),
    (
        "attachment_07.pdf",
        "Software release Falcon 9 drops support for legacy TLS connections and "
        "sets the default session expiry to 36 hours for browser clients.",
        "What is the default session expiry in software release Falcon 9?",
        "36",
    ),
    (
        "export_final_v2.txt",
        "The Harborline Ferry departs Pier Nine every 25 minutes during weekday "
        "commuter service and switches to hourly crossings after eight in the evening.",
        "How often does the Harborline Ferry depart during weekday commuter service?",
        "25",
    ),
    (
        "untitled_notes.txt",
        "Calibration kit Orion-7 must be returned to the metrology bench for "
        "recertification every 180 days to remain valid for flight-line inspections.",
        "How often must calibration kit Orion-7 be returned for recertification?",
        "180",
    ),
]

_MISLEADING_CASES: list[tuple[str, str, str, str, str, str]] = [
    (
        "scan_021.pdf",
        "Cobalt Systems reimburses domestic travel meals up to 85 dollars per day "
        "when itemized receipts are attached to the trip claim.",
        "cobalt_systems_parking_memo.pdf",
        "Cobalt Systems headquarters parking permits are renewed every January. "
        "Monthly garage access costs 140 dollars and requires license plate registration.",
        "What is Cobalt Systems' daily domestic travel meal reimbursement limit?",
        "85",
    ),
    (
        "scan_022.pdf",
        "Quartzline Freight insures fragile parcel shipments up to a declared value "
        "of 7500 dollars per crate without requiring a separate rider.",
        "quartzline_freight_cafeteria.pdf",
        "Quartzline Freight depot cafeteria serves hot lunches from eleven to two. "
        "Staff meal vouchers are loaded with 120 dollars at the start of each month.",
        "Up to what declared value does Quartzline Freight insure fragile parcel shipments?",
        "7500",
    ),
    (
        "scan_023.pdf",
        "Vespera Labs archives raw telemetry logs for 24 months in encrypted cold "
        "storage before scheduled purge jobs remove expired partitions.",
        "vespera_labs_shuttle_guide.pdf",
        "Vespera Labs operates a commuter shuttle between North Station and the campus. "
        "Buses run on a 15 minute headway throughout the morning peak.",
        "For how many months does Vespera Labs archive raw telemetry logs?",
        "24",
    ),
    (
        "scan_024.pdf",
        "Redwood Robotics grants a home-office ergonomics stipend of 950 dollars "
        "to each engineer upon completing ninety days of service.",
        "redwood_robotics_gym_rules.pdf",
        "Redwood Robotics fitness center opens at six in the morning on weekdays. "
        "Locker rentals renew every 6 months through the facilities desk.",
        "What is the home-office ergonomics stipend at Redwood Robotics?",
        "950",
    ),
    (
        "scan_025.pdf",
        "Solstice Energy sets the minimum backup battery reserve for rural microgrids "
        "at 32 percent state of charge during winter storm alerts.",
        "solstice_energy_visitor_wifi.pdf",
        "Solstice Energy guest wireless passes expire automatically after 8 hours. "
        "Reception prints replacement codes for multi-day site visits.",
        "What minimum backup battery reserve does Solstice Energy set during winter storm alerts?",
        "32",
    ),
]

_GUIDE_BRANDS = (
    "Tallowmere", "Pinecrest", "Oakhaven", "Silverbrook", "Marshgate",
    "Copperfield", "Windermoor", "Larkspur", "Stonebridge", "Foxglove",
)
_GUIDE_COUNTRIES = ("Germany", "France", "Spain", "Italy", "Poland")

_REFUND_STEPS = (
    "Customers start by opening the order page and choosing the items they want "
    "to send back. The confirmation email contains a prepaid label, which goes on "
    "the outside of the original box. Items should be unused, with tags attached "
    "and all accessories included, so the returns desk can put them back in stock.\n\n"
    "Once the parcel arrives, the returns desk checks the contents and sends a "
    "message with the outcome. Money goes back to the card or account used for the "
    "purchase, and the bank may need a little longer to show it. Gift orders are "
    "credited to the person who paid unless the recipient asks for a voucher.\n\n"
    "Damaged or incorrect goods follow the same steps, with photographs added to "
    "the request so the warehouse can look into the cause. Large furniture is "
    "collected by a courier who calls ahead to agree a time. Personalised goods "
    "and opened hygiene products are excluded unless they arrive faulty."
)
_DELIVERY_NOTE = (
    "Parcels leave the warehouse on the next working day. Tracking links are sent "
    "by email, and a neighbour may accept the parcel if nobody is at home."
)


@dataclass(frozen=True)
class ContextQuery:
    category: str
    question: str
    answer: str
    gold_doc_id: str


@dataclass(frozen=True)
class ChunkEvalResult:
    chunk_size: int
    retriever: str
    mode: str
    recall_by_category: dict[str, float]
    mrr_by_category: dict[str, float]


def build_contextual_corpus() -> tuple[dict[str, str], list[ContextQuery]]:
    """Build the deterministic synthetic corpus across all five evaluation categories."""
    docs: dict[str, str] = {}
    queries: list[ContextQuery] = []

    # 1. Ten near-identical company handbooks
    for company, weeks in _COMPANIES:
        filename = f"{company.lower()}_handbook.pdf"
        docs[filename] = "\n\n".join([
            f"# Employee Handbook\n"
            f"Welcome to {company}. This handbook sets out general workplace standards, "
            f"equipment rules, working hours, leave entitlements, and separation "
            f"procedures for regular full-time staff.",
            _HANDBOOK_ONBOARDING,
            _HANDBOOK_HOURS,
            _HANDBOOK_LEAVE,
            _HANDBOOK_SEPARATION_INTRO,
            f"The standard notice period is {weeks} weeks for all permanent employees, "
            f"unless a shorter hand-off is agreed in writing by both parties.",
        ])
        queries.append(ContextQuery(
            category="handbook",
            question=f"What is {company}'s notice period?",
            answer=str(weeks),
            gold_doc_id=filename,
        ))

    # 2. One multi-section benefits guide whose answers sit in continuation chunks
    guide_parts = [
        "# Shared Benefits Guide\n"
        "This guide outlines paid leave and time-off allowances for all eligible staff."
    ]
    for heading, label, days in _BENEFIT_SECTIONS:
        guide_parts.append(
            f"## {heading}\n{_SECTION_ADMIN_BOILERPLATE}\n\n"
            f"The maximum paid duration is {days} working days in any twelve-month "
            f"period, subject to standard payroll approval."
        )
        queries.append(ContextQuery(
            category="heading",
            question=f"What is the maximum paid duration for {label}?",
            answer=str(days),
            gold_doc_id="shared_benefits_guide.pdf",
        ))
    docs["shared_benefits_guide.pdf"] = "\n\n".join(guide_parts)

    # 3. Unhelpful / opaque filenames
    for filename, text, question, answer in _OPAQUE_DOCS:
        docs[filename] = text
        queries.append(ContextQuery(
            category="opaque",
            question=question,
            answer=answer,
            gold_doc_id=filename,
        ))

    # 4. Misleading filenames (answer in scan_02x.pdf, decoy named after company)
    for gold_file, gold_text, decoy_file, decoy_text, question, answer in _MISLEADING_CASES:
        docs[gold_file] = gold_text
        docs[decoy_file] = decoy_text
        queries.append(ContextQuery(
            category="misleading",
            question=question,
            answer=answer,
            gold_doc_id=gold_file,
        ))

    # 5. Guides that repeat the same subsection under several countries
    for b, brand in enumerate(_GUIDE_BRANDS):
        filename = f"{brand.lower()}_customer_guide.pdf"
        parts = [f"# Customer Guide\nThis guide explains how {brand} serves shoppers abroad."]
        for c, country in enumerate(_GUIDE_COUNTRIES):
            days = 200 + b * len(_GUIDE_COUNTRIES) + c  # unique to this guide and country
            parts.append(
                f"## {country}\n\n### Delivery\n{_DELIVERY_NOTE}\n\n"
                f"### Refunds\n{_REFUND_STEPS}\n\n"
                f"A refund can be requested within {days} days of delivery, "
                f"counted from the date on the courier receipt."
            )
            queries.append(ContextQuery(
                category="nested",
                question=f"Within how many days can {brand} customers in {country} request a refund?",
                answer=str(days),
                gold_doc_id=filename,
            ))
        docs[filename] = "\n\n".join(parts)

    return docs, queries


def _overlap_for(chunk_size: int) -> int:
    return min(200, chunk_size // 5)


def build_chunks(
    docs: dict[str, str],
    chunk_size: int,
    mode: str,
    overlap: int | None = None,
) -> tuple[dict[str, str], dict[str, str]]:
    """
    Chunk ``docs`` with the app's own chunker and return ``(indexed_chunks, raw_chunks)``.

    ``indexed_chunks`` holds the text fed to the retriever according to ``mode``
    (one of ``MODES``), while ``raw_chunks``
    always holds the original passage text for answer verification.
    """
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")

    os.environ.setdefault("OPENAI_API_KEY", "offline-eval")
    os.environ.setdefault("PINECONE_API_KEY", "offline-eval")
    from app.services.chunk_context import chunk_headings, format_search_text
    from app.services.text_chunker import chunk_text

    eff_overlap = _overlap_for(chunk_size) if overlap is None else overlap
    indexed: dict[str, str] = {}
    raw: dict[str, str] = {}

    for filename, text in docs.items():
        chunks = chunk_text(text, chunk_size=chunk_size, chunk_overlap=eff_overlap)
        headings = (
            chunk_headings(
                text,
                chunks,
                chunk_overlap=eff_overlap,
                include_parents=mode == "filename+path",
            )
            if mode in ("filename+heading", "filename+path")
            else [None] * len(chunks)
        )
        for chunk, heading in zip(chunks, headings):
            cid = f"{filename}#{chunk.index}"
            raw[cid] = chunk.text
            if mode == "plain":
                indexed[cid] = chunk.text
            else:
                indexed[cid] = format_search_text(
                    chunk.text, document_name=filename, heading=heading
                )
    return indexed, raw


def _is_answer_chunk(cid: str, raw_text: str, query: ContextQuery) -> bool:
    doc_name = cid.rsplit("#", 1)[0]
    return doc_name == query.gold_doc_id and query.answer.lower() in tokenize(raw_text)


def evaluate_mode(
    chunk_size: int,
    retriever_name: str,
    retriever: Retriever,
    raw_chunks: dict[str, str],
    queries: list[ContextQuery],
    mode: str,
    k: int,
) -> ChunkEvalResult:
    """Compute passage-level recall@k and MRR per category."""
    recalls: dict[str, list[float]] = {cat: [] for cat in CATEGORIES}
    mrrs: dict[str, list[float]] = {cat: [] for cat in CATEGORIES}

    for q in queries:
        hits = retriever(q.question, k)
        rr = 0.0
        for rank, (cid, _) in enumerate(hits, start=1):
            if _is_answer_chunk(cid, raw_chunks[cid], q):
                rr = 1.0 / rank
                break
        recalls[q.category].append(1.0 if rr > 0 else 0.0)
        mrrs[q.category].append(rr)

    return ChunkEvalResult(
        chunk_size=chunk_size,
        retriever=retriever_name,
        mode=mode,
        recall_by_category={c: sum(v) / len(v) for c, v in recalls.items()},
        mrr_by_category={c: sum(v) / len(v) for c, v in mrrs.items()},
    )


def run_sweep(
    chunk_sizes: list[int] = [300, 500, 1000],
    k: int = 3,
) -> list[ChunkEvalResult]:
    """Run all indexing modes across chunk sizes for BM25 and TF-IDF cosine."""
    docs, queries = build_contextual_corpus()
    results: list[ChunkEvalResult] = []
    for size in chunk_sizes:
        for mode in MODES:
            indexed, raw = build_chunks(docs, size, mode)
            for name, make in (("BM25", BM25Retriever), ("TF-IDF", TfidfCosineRetriever)):
                results.append(
                    evaluate_mode(size, name, make(indexed), raw, queries, mode, k)
                )
    return results


def to_markdown(results: list[ChunkEvalResult], k: int) -> str:
    _, queries = build_contextual_corpus()
    counts = {cat: sum(q.category == cat for q in queries) for cat in CATEGORIES}
    lines = [
        f"| Chunk size | Retriever | Indexed text | "
        f"Handbooks R@{k} ({counts['handbook']}) | "
        f"Headings R@{k} ({counts['heading']}) | "
        f"Opaque names R@{k} ({counts['opaque']}) | "
        f"Misleading names R@{k} ({counts['misleading']}) | "
        f"Nested sections R@{k} ({counts['nested']}) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        rc = r.recall_by_category
        lines.append(
            f"| {r.chunk_size} | {r.retriever} | {MODE_LABELS[r.mode]} | "
            f"{rc['handbook']:.2f} | {rc['heading']:.2f} | "
            f"{rc['opaque']:.2f} | {rc['misleading']:.2f} | "
            f"{rc['nested']:.2f} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--chunk-sizes", type=int, nargs="+", default=[300, 500, 1000])
    a = p.parse_args(argv)

    docs, queries = build_contextual_corpus()
    print(f"{len(docs)} docs, {len(queries)} queries (passage-level Recall@{a.k})\n")
    print(to_markdown(run_sweep(a.chunk_sizes, a.k), a.k))
    return 0


if __name__ == "__main__":
    sys.exit(main())
