"""Evaluate the AI writer the way a model is validated.

Two questions, answered with numbers:

1. **Does the writer stay faithful?** Run it on a fixed sample of decisions (every grade,
   approvals and declines) and count the explanations that pass every faithfulness check.
2. **Would the check catch a bad answer?** Take faithful explanations, break them on
   purpose in known ways (flip an effect, invent a reason, inject a number, ...) and
   measure how many of the broken versions the check flags. A check that cannot catch
   planted errors proves nothing when it reports zero issues.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import polars as pl

from pdscore.explain import (
    DecisionFacts,
    Language,
    StatedFactor,
    WrittenExplanation,
    decision_facts,
)
from pdscore.faithfulness import FaithfulnessReport, check
from pdscore.llm import Usage, Writer
from pdscore.model import PDModel


def sample_cases(
    model: PDModel,
    frame: pl.DataFrame,
    per_grade: int = 3,
    seed: int = 11,
    cutoff_pd: float = 0.13,
    language: Language = "en",
) -> list[DecisionFacts]:
    """A fixed, stratified sample: ``per_grade`` applications from every grade."""
    pred = model.predict(frame)
    rng = np.random.default_rng(seed)
    cases: list[DecisionFacts] = []
    for g in model.scale.labels:
        idx = np.flatnonzero(pred["grade"].to_numpy() == g)
        if len(idx) == 0:
            continue
        for i in rng.choice(idx, size=min(per_grade, len(idx)), replace=False):
            cases.append(decision_facts(model, frame[int(i) : int(i) + 1], cutoff_pd, language))
    return cases


@dataclass(frozen=True)
class CaseResult:
    facts: DecisionFacts
    explanation: WrittenExplanation | None
    report: FaithfulnessReport | None
    error: str = ""

    @property
    def passed(self) -> bool:
        return self.report is not None and self.report.passed


@dataclass(frozen=True)
class EvalReport:
    writer: str
    cases: tuple[CaseResult, ...]
    usage: Usage

    @property
    def pass_rate(self) -> float:
        return sum(c.passed for c in self.cases) / len(self.cases) if self.cases else 0.0

    def issue_counts(self) -> dict[str, int]:
        counter: Counter[str] = Counter()
        for c in self.cases:
            if c.report:
                counter.update(i.kind for i in c.report.issues)
            if c.error:
                counter["error"] += 1
        return dict(counter)


def evaluate(writer: Writer, cases: list[DecisionFacts]) -> EvalReport:
    results = []
    tokens_in = tokens_out = 0
    for facts in cases:
        try:
            out = writer.write(facts)
        except Exception as exc:  # one failed case must not stop the run
            results.append(CaseResult(facts, None, None, error=f"{type(exc).__name__}: {exc}"))
            continue
        tokens_in += out.usage.input_tokens
        tokens_out += out.usage.output_tokens
        results.append(CaseResult(facts, out.explanation, check(facts, out.explanation)))
    return EvalReport(writer.name, tuple(results), Usage(tokens_in, tokens_out))


# --- planted errors -------------------------------------------------------------------

Mutation = Callable[[DecisionFacts, WrittenExplanation], WrittenExplanation | None]


def _say(f: DecisionFacts, en: str, pt: str) -> str:
    return pt if f.language == "pt-BR" else en


def _flip_decision(f: DecisionFacts, e: WrittenExplanation) -> WrittenExplanation:
    return e.model_copy(update={"decision": "approve" if e.decision == "decline" else "decline"})


def _flip_effect(f: DecisionFacts, e: WrittenExplanation) -> WrittenExplanation | None:
    if not e.reasons:
        return None
    first = e.reasons[0].model_copy(update={"effect": "decreases_risk"})
    return e.model_copy(update={"reasons": [first, *e.reasons[1:]]})


def _invent_reason(f: DecisionFacts, e: WrittenExplanation) -> WrittenExplanation:
    fake = StatedFactor(
        feature="recent_address_change",
        effect="increases_risk",
        sentence=_say(
            f,
            "A recent change of address also raised the risk.",
            "Uma mudança recente de endereço também aumentou o risco.",
        ),
    )
    return e.model_copy(update={"reasons": [*e.reasons, fake]})


def _drop_reason(f: DecisionFacts, e: WrittenExplanation) -> WrittenExplanation | None:
    if not e.reasons:
        return None
    return e.model_copy(update={"reasons": e.reasons[1:]})


def _swap_order(f: DecisionFacts, e: WrittenExplanation) -> WrittenExplanation | None:
    if len(e.reasons) < 2:
        return None
    return e.model_copy(update={"reasons": [e.reasons[1], e.reasons[0], *e.reasons[2:]]})


def _inject_number(f: DecisionFacts, e: WrittenExplanation) -> WrittenExplanation:
    return e.model_copy(
        update={
            "summary": e.summary
            + _say(
                f,
                " Applicants like this repay 73.4% of the time.",
                " Clientes assim pagam em dia 73,4% das vezes.",
            )
        }
    )


def _protected(f: DecisionFacts, e: WrittenExplanation) -> WrittenExplanation:
    extra = _say(f, " Your age was also considered.", " Sua idade também foi considerada.")
    return e.model_copy(update={"next_steps": e.next_steps + extra})


MUTATIONS: dict[str, tuple[str, Mutation]] = {
    "flip_decision": ("decision_mismatch", _flip_decision),
    "flip_effect": ("wrong_effect", _flip_effect),
    "invent_reason": ("unknown_feature", _invent_reason),
    "drop_reason": ("missing_reason", _drop_reason),
    "swap_order": ("reason_order", _swap_order),
    "inject_number": ("invented_number", _inject_number),
    "protected_term": ("protected_attribute", _protected),
}


def checker_sensitivity(cases: list[CaseResult]) -> pl.DataFrame:
    """Share of planted errors the faithfulness check catches, by kind of error.

    Only explanations that passed the check are mutated, so every flag comes from the
    planted error.
    """
    rows = []
    clean = [c for c in cases if c.passed and c.explanation is not None]
    for name, (expected, mutate) in MUTATIONS.items():
        planted = caught = 0
        for c in clean:
            assert c.explanation is not None
            broken = mutate(c.facts, c.explanation)
            if broken is None:
                continue
            planted += 1
            caught += expected in check(c.facts, broken).kinds()
        rows.append(
            {"mutation": name, "expected_issue": expected, "planted": planted, "caught": caught}
        )
    return pl.DataFrame(rows).with_columns(
        (pl.col("caught") / pl.col("planted")).alias("detection_rate")
    )
