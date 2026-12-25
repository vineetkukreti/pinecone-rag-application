"""Plausible-but-wrong stress test for the faithfulness proxy.

Each correct answer sentence is altered in a controlled way and scored
against the retrieved context. A perturbation is "detected" when
faithfulness drops below 1.0. This measures the metric itself, so its blind
spots are reported rather than hidden (cf. LIT-RAGBench, arXiv:2603.06198,
which flags subtly altered facts as hard to detect).

Run: python -m rag_eval.perturb
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass

from rag_eval.corpus import Fact, build_facts, render_document
from rag_eval.metrics import faithfulness


@dataclass(frozen=True)
class Case:
    answer: str
    contexts: list[str]


def _change_digit(n: int) -> int:
    s = str(n)
    last = (int(s[-1]) + 1) % 10
    return int(s[:-1] + str(last))


def _faithful(f: Fact, other: Fact) -> Case:
    return Case(f"{f.city} was founded in {f.founded}.", [render_document(f)])


def _digit_change(f: Fact, other: Fact) -> Case:
    return Case(f"{f.city} was founded in {_change_digit(f.founded)}.", [render_document(f)])


def _entity_swap_out_of_context(f: Fact, other: Fact) -> Case:
    return Case(f"{other.city} was founded in {f.founded}.", [render_document(f)])


def _negation(f: Fact, other: Fact) -> Case:
    return Case(f"{f.city} was not founded in {f.founded}.", [render_document(f)])


def _attribute_swap_same_doc(f: Fact, other: Fact) -> Case:
    # The population figure stated as the founding year: every token is in context.
    return Case(f"{f.city} was founded in {f.population}.", [render_document(f)])


def _cross_doc_value_swap(f: Fact, other: Fact) -> Case:
    # Another city's year, with that city's document also retrieved.
    return Case(
        f"{f.city} was founded in {other.founded}.",
        [render_document(f), render_document(other)],
    )


PERTURBATIONS: dict[str, Callable[[Fact, Fact], Case]] = {
    "digit_change": _digit_change,
    "entity_swap_out_of_context": _entity_swap_out_of_context,
    "negation": _negation,
    "attribute_swap_same_doc": _attribute_swap_same_doc,
    "cross_doc_value_swap": _cross_doc_value_swap,
}


def detection_rates(n: int = 50) -> dict[str, float]:
    """Share of cases flagged (faithfulness < 1.0) per perturbation.

    ``faithful_control`` is the false-positive rate on unaltered answers.
    """
    facts = build_facts(n)
    pairs = [(f, facts[(i + 1) % len(facts)]) for i, f in enumerate(facts)]
    rates = {}
    for name, make in {"faithful_control": _faithful, **PERTURBATIONS}.items():
        flagged = sum(1 for f, o in pairs if faithfulness(make(f, o).answer, make(f, o).contexts) < 1.0)
        rates[name] = flagged / len(pairs)
    return rates


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=50)
    args = parser.parse_args(argv)
    print("| Perturbation | Flagged by faithfulness proxy |")
    print("|---|---|")
    for name, rate in detection_rates(args.n).items():
        print(f"| {name} | {rate:.3f} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
