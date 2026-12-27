"""Follow-up questions: what should be searched for on the second turn?

Usage:  python -m rag_eval.follow_up [--corpus easy|hard] [--k 1] [--live]

Runs 20 two-turn conversations and compares searching with the follow-up as
typed, with the earlier turn pasted in front, and with a standalone rewrite.

By default the rewrites are written by hand. They show what a correct rewrite is
worth, not how often a model writes one. ``--live`` adds a row that uses the
app's own rewriter; it calls the paid OpenAI API once per conversation.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from dataclasses import dataclass

from rag_eval.corpus import Fact, build_corpus, build_facts, build_hard_corpus, doc_id
from rag_eval.metrics import tokenize
from rag_eval.retrievers import BM25Retriever, Retriever, TfidfCosineRetriever, extractive_reader
from rag_eval.run import DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP, chunk_corpus, score_queries

# Kinds of second turn:
#   reference  names the city only through a pronoun
#   ellipsis   names a new city but leaves out what is asked about it
#   new topic  is a complete question about a new city
KINDS = ("reference", "ellipsis", "new topic")

# (kind, what the first turn asks, what the second turn asks, second turn as typed)
_SCRIPT = [
    ("reference", "founded", "population", "And how many people live there?"),
    ("reference", "founded", "population", "What's its population?"),
    ("reference", "founded", "population", "How big is it?"),
    ("reference", "founded", "population", "Do you know the population of that city?"),
    ("reference", "founded", "population", "And the population?"),
    ("reference", "population", "founded", "When was it founded?"),
    ("reference", "population", "founded", "And how old is it?"),
    ("reference", "population", "founded", "What year was that place founded?"),
    ("reference", "population", "founded", "Since when has it existed?"),
    ("reference", "population", "founded", "And the founding year?"),
    ("ellipsis", "founded", "founded", "What about {new}?"),
    ("ellipsis", "population", "population", "And {new}?"),
    ("ellipsis", "founded", "founded", "Same question for {new}."),
    ("ellipsis", "population", "population", "How does that look for {new}?"),
    ("ellipsis", "population", "population", "{new} too, please."),
    ("new topic", "founded", "population", "What is the population of {new}?"),
    ("new topic", "population", "founded", "In what year was {new} founded?"),
    ("new topic", "founded", "founded", "Now tell me when {new} was founded."),
    ("new topic", "population", "population", "Different subject: what is the population of {new}?"),
    ("new topic", "founded", "population", "Forget that. What is {new}'s population?"),
]


@dataclass(frozen=True)
class Conversation:
    kind: str
    first_question: str
    first_answer: str
    follow_up: str
    reference_rewrite: str
    answer: str
    gold_doc_id: str
    old_city: str


@dataclass(frozen=True)
class SearchCase:
    """A second turn in the shape ``score_queries`` expects."""

    question: str
    answer: str
    gold_doc_id: str


def _ask(prop: str, fact: Fact) -> tuple[str, str]:
    """Return ``(standalone question, gold value)``."""
    if prop == "founded":
        return f"In what year was {fact.city} founded?", str(fact.founded)
    return f"What is the population of {fact.city}?", str(fact.population)


def build_conversations() -> list[Conversation]:
    """Build the 20 conversations; no city appears in more than one of them."""
    facts = build_facts()
    conversations = []
    for i, (kind, first, second, text) in enumerate(_SCRIPT):
        old, new = facts[i], facts[i + len(_SCRIPT)]
        target = old if kind == "reference" else new
        first_question, first_value = _ask(first, old)
        verb = "was founded in" if first == "founded" else "has a population of"
        rewrite, answer = _ask(second, target)
        follow_up = text.format(new=new.city)
        conversations.append(Conversation(
            kind=kind,
            first_question=first_question,
            first_answer=f"{old.city} {verb} {first_value}.",
            follow_up=follow_up,
            # A complete question must come back untouched.
            reference_rewrite=follow_up if kind == "new topic" else rewrite,
            answer=answer,
            gold_doc_id=doc_id(target),
            old_city=old.city,
        ))
    return conversations


Strategy = Callable[[Conversation], str]

STRATEGIES: dict[str, Strategy] = {
    "Follow-up as typed": lambda c: c.follow_up,
    "Earlier question added": lambda c: f"{c.first_question} {c.follow_up}",
    "Earlier question and answer added": lambda c: f"{c.first_question} {c.first_answer} {c.follow_up}",
    "Standalone rewrite (by hand)": lambda c: c.reference_rewrite,
}


def live_rewrite(conversation: Conversation) -> str:
    """Use the app's rewriter. Paid; errors are raised, not hidden by a fallback."""
    from app.schemas.document import ChatTurn
    from app.services.question_rewriter import rewrite_question

    turn = ChatTurn(question=conversation.first_question, answer=conversation.first_answer)
    return rewrite_question(conversation.follow_up, [turn])


@dataclass(frozen=True)
class Result:
    retriever: str
    strategy: str
    recall: dict[str, float]  # by kind
    answer_accuracy: float
    old_topic: float  # share of second turns about a new city whose search text names the old one


def evaluate(name: str, retriever: Retriever, strategy: str, texts: list[str], k: int) -> Result:
    """Score the search texts, one per conversation, in order."""
    conversations = build_conversations()
    cases = [SearchCase(t, c.answer, c.gold_doc_id) for t, c in zip(texts, conversations, strict=True)]
    scores = score_queries(retriever, extractive_reader, cases, k)

    def mean(values):
        values = list(values)
        return sum(values) / len(values)

    return Result(
        retriever=name,
        strategy=strategy,
        recall={
            kind: mean(s.recall_at_k for s, c in zip(scores, conversations) if c.kind == kind)
            for kind in KINDS
        },
        answer_accuracy=mean(s.answer_accuracy for s in scores),
        old_topic=mean(
            c.old_city.lower() in tokenize(t)
            for t, c in zip(texts, conversations) if c.kind != "reference"
        ),
    )


def compare(corpus: str, k: int, strategies: dict[str, Strategy] = STRATEGIES) -> list[Result]:
    texts = {name: [s(c) for c in build_conversations()] for name, s in strategies.items()}
    docs, _ = (build_hard_corpus if corpus == "hard" else build_corpus)()
    chunks = chunk_corpus(docs, DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP)
    retrievers = {"BM25": BM25Retriever(chunks), "TF-IDF": TfidfCosineRetriever(chunks)}
    return [
        evaluate(name, retriever, strategy, texts[strategy], k)
        for name, retriever in retrievers.items()
        for strategy in strategies
    ]


def to_markdown(results: list[Result], k: int) -> str:
    counts = {kind: sum(row[0] == kind for row in _SCRIPT) for kind in KINDS}
    headers = " | ".join(f"Recall@{k}, {kind} ({counts[kind]})" for kind in KINDS)
    lines = [
        f"| Retriever | Search text | {headers} | Answer accuracy | Old city searched |",
        "|" + "---|" * (len(KINDS) + 4),
    ]
    for r in results:
        recall = " | ".join(f"{r.recall[kind]:.2f}" for kind in KINDS)
        lines.append(
            f"| {r.retriever} | {r.strategy} | {recall} | {r.answer_accuracy:.2f} | {r.old_topic:.2f} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--corpus", choices=["easy", "hard"], default="easy")
    p.add_argument("--k", type=int, default=1)
    p.add_argument("--live", action="store_true",
                   help="also run the app's rewriter (calls the paid OpenAI API, needs real keys)")
    a = p.parse_args(argv)

    strategies = dict(STRATEGIES)
    if a.live:
        rewrites = {c: live_rewrite(c) for c in build_conversations()}
        for c, text in rewrites.items():
            print(f"[{c.kind}] {c.follow_up} -> {text}")
        print()
        strategies["Standalone rewrite (app)"] = rewrites.__getitem__
    print(to_markdown(compare(a.corpus, a.k, strategies), a.k))
    return 0


if __name__ == "__main__":
    sys.exit(main())
