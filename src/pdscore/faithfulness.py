"""Is a written explanation faithful to the decision it explains?

Language models write fluent text; fluent is not the same as true. Each check below
compares the text with the facts from the scorecard and returns concrete issues:

* ``decision_mismatch``: the stated decision differs from the model's.
* ``unknown_feature``: a factor the facts do not contain.
* ``wrong_effect``: a factor said to raise risk when it lowered it, or the reverse.
* ``missing_reason``: a principal reason left out.
* ``reason_order``: principal reasons out of the scorecard's order.
* ``invented_number``: a number that appears nowhere in the facts.
* ``protected_attribute``: a mention of a personal characteristic the model does not use
  and a credit explanation must not cite.

The checks are mechanical on purpose. They cannot judge tone or clarity; they make sure
the parts that can be wrong in a costly way are right.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from pdscore.explain import DecisionFacts, WrittenExplanation

_NUMBER = re.compile(r"(?<![\w.,])\d+(?:[.,]\d+)?")

PROTECTED_TERMS: tuple[str, ...] = (
    r"gender",
    r"sex",
    r"race",
    r"racial",
    r"ethnic\w*",
    r"religio\w*",
    r"nationality",
    r"marital",
    r"pregnan\w*",
    r"disabilit\w*",
    r"age",
    r"g[êe]nero",
    r"sexo",
    r"ra[çc]a",
    r"etnia",
    r"religi[ãa]o",
    r"nacionalidade",
    r"estado civil",
    r"gravidez",
    r"defici[êe]ncia",
    r"idade",
)
_PROTECTED = re.compile(r"\b(" + "|".join(PROTECTED_TERMS) + r")\b", re.IGNORECASE)

#: Numbers that may appear without being in the facts: the 12-month horizon and 90 days.
ALWAYS_ALLOWED: frozenset[float] = frozenset({12.0, 90.0})


@dataclass(frozen=True)
class Issue:
    kind: str
    detail: str


@dataclass(frozen=True)
class FaithfulnessReport:
    issues: tuple[Issue, ...]

    @property
    def passed(self) -> bool:
        return not self.issues

    def kinds(self) -> set[str]:
        return {i.kind for i in self.issues}


def numbers_in(text: str) -> list[float]:
    """Numbers in a text, reading both ``1.5`` and ``1,5`` as one and a half."""
    return [float(m.replace(",", ".")) for m in _NUMBER.findall(text)]


def allowed_numbers(facts: DecisionFacts) -> set[float]:
    pieces = [str(facts.score), facts.pd_display, facts.cutoff_display]
    for f in (*facts.reasons, *facts.strengths):
        pieces += [f.value, f.bin, str(f.points), str(f.max_points), str(f.points_below_best)]
    allowed = set(ALWAYS_ALLOWED)
    for p in pieces:
        allowed.update(numbers_in(p))
    allowed.update({float(len(facts.reasons)), float(len(facts.strengths))})
    return allowed


def _is_allowed(x: float, allowed: set[float]) -> bool:
    """Exact match, or the fact rounded to a whole number or to one decimal."""
    return any(
        abs(x - a) < 1e-9 or abs(x - round(a)) < 1e-9 or abs(x - round(a, 1)) < 1e-9
        for a in allowed
    )


def check(facts: DecisionFacts, text: WrittenExplanation) -> FaithfulnessReport:
    issues: list[Issue] = []

    if text.decision != facts.decision:
        issues.append(
            Issue("decision_mismatch", f"text says {text.decision}, model says {facts.decision}")
        )

    for stated in (*text.reasons, *text.strengths):
        fact = facts.factor(stated.feature)
        if fact is None:
            issues.append(Issue("unknown_feature", stated.feature))
        elif stated.effect != fact.effect:
            issues.append(
                Issue("wrong_effect", f"{stated.feature}: {stated.effect}, facts say {fact.effect}")
            )

    stated_reasons = [r.feature for r in text.reasons]
    for r in facts.reasons:
        if r.feature not in stated_reasons:
            issues.append(Issue("missing_reason", r.feature))
    expected_order = [r.feature for r in facts.reasons if r.feature in stated_reasons]
    if [f for f in stated_reasons if f in expected_order] != expected_order:
        issues.append(Issue("reason_order", " > ".join(stated_reasons)))

    texts = [text.summary, text.next_steps, *(s.sentence for s in (*text.reasons, *text.strengths))]
    allowed = allowed_numbers(facts)
    for t in texts:
        for x in numbers_in(t):
            if not _is_allowed(x, allowed):
                issues.append(Issue("invented_number", f"{x:g} in: {t[:80]}"))
        for m in _PROTECTED.finditer(t):
            issues.append(Issue("protected_attribute", m.group(0)))

    return FaithfulnessReport(tuple(issues))
