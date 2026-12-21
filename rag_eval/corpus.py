"""Synthetic ground-truth corpus generated from a known fact table.

Following the RIKER idea (https://arxiv.org/abs/2601.08847), documents are
rendered from a fictional fact table, so every query has an exact gold answer
and a known gold document. All entities are invented; no real data is used.
"""

from __future__ import annotations

from dataclasses import dataclass

_PREFIXES = ["Vel", "Mor", "Tal", "Quen", "Bri", "Sor", "Kel", "Dun", "Ard", "Lys"]
_SUFFIXES = ["ora", "andis", "ethra", "umbar", "ivale"]
_PRODUCTS = ["turbines", "lenses", "ceramics", "textiles", "algae fuel", "clockwork"]
_RIVERS = ["Asp", "Brenn", "Cold", "Dray", "Elm", "Fen", "Gorse", "Hollow"]


@dataclass(frozen=True)
class Fact:
    city: str
    founded: int
    population: int
    product: str
    river: str


@dataclass(frozen=True)
class EvalQuery:
    question: str
    answer: str
    gold_doc_id: str


def build_facts(n: int = 50) -> list[Fact]:
    """Deterministically build ``n`` fictional city facts (max 50)."""
    facts = []
    for i in range(n):
        city = _PREFIXES[i % len(_PREFIXES)] + _SUFFIXES[(i // len(_PREFIXES)) % len(_SUFFIXES)]
        facts.append(
            Fact(
                city=city,
                founded=1200 + (i * 37) % 700,
                population=10_000 + (i * 7919) % 900_000,
                product=_PRODUCTS[i % len(_PRODUCTS)],
                river=_RIVERS[(i * 3) % len(_RIVERS)],
            )
        )
    if len({f.city for f in facts}) != len(facts):
        raise ValueError("n too large: city names would collide")
    return facts


def doc_id(fact: Fact) -> str:
    return f"doc-{fact.city.lower()}"


def render_document(fact: Fact) -> str:
    return (
        f"{fact.city} is a fictional city founded in {fact.founded}. "
        f"It sits on the banks of the {fact.river} River.\n\n"
        f"The population of {fact.city} is {fact.population}. "
        f"The main export of {fact.city} is {fact.product}."
    )


def build_corpus(n: int = 50) -> tuple[dict[str, str], list[EvalQuery]]:
    """Return ``(documents by id, queries)`` with two queries per document."""
    docs: dict[str, str] = {}
    queries: list[EvalQuery] = []
    for fact in build_facts(n):
        did = doc_id(fact)
        docs[did] = render_document(fact)
        queries.append(EvalQuery(f"In what year was {fact.city} founded?", str(fact.founded), did))
        queries.append(EvalQuery(f"What is the population of {fact.city}?", str(fact.population), did))
    return docs, queries


def distractor_id(fact: Fact) -> str:
    return f"doc-{fact.city.lower()}-annex"


def render_distractor(fact: Fact) -> str:
    """A near-duplicate document about a *different* settlement sharing the
    city's name, with plausible but wrong figures. It exists to confuse
    retrievers that match on the entity name alone."""
    return (
        f"Annex Point is a separate fictional settlement near {fact.city}, founded in "
        f"{fact.founded + 113}. Visitors to {fact.city} often confuse the two.\n\n"
        f"The population of Annex Point is {fact.population + 4321}. "
        f"The main export of Annex Point is salt."
    )


def build_hard_corpus(n: int = 50) -> tuple[dict[str, str], list[EvalQuery]]:
    """Harder variant: one near-duplicate distractor per document, and
    paraphrased questions that share no content word with the answer sentence
    apart from the city name (no "founded" or "population" in the question).
    Gold answers and gold documents are unchanged from :func:`build_corpus`."""
    docs: dict[str, str] = {}
    queries: list[EvalQuery] = []
    for fact in build_facts(n):
        did = doc_id(fact)
        docs[did] = render_document(fact)
        docs[distractor_id(fact)] = render_distractor(fact)
        queries.append(EvalQuery(f"When did {fact.city} come into existence?", str(fact.founded), did))
        queries.append(EvalQuery(f"How many residents live in {fact.city}?", str(fact.population), did))
    return docs, queries
