"""Reason codes: the facts behind one decision, and a template explanation.

The reasons come from the scorecard, never from a language model. For each feature the
applicant earned some points; the gap to the best bin of that feature is what the feature
cost them. The features with the largest gaps are the principal reasons, in order. The
same facts feed the template below and the AI writer in :mod:`pdscore.llm`, and the
faithfulness check in :mod:`pdscore.faithfulness` compares any written explanation
against them.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict

from pdscore.model import PDModel

Language = Literal["en", "pt-BR"]
Effect = Literal["increases_risk", "decreases_risk"]
DecisionLabel = Literal["approve", "decline"]

LABELS: dict[str, tuple[str, str]] = {
    "bureau_score": ("Bureau score", "Score de bureau"),
    "inquiries_90d": ("Credit inquiries in the last 90 days", "Consultas de crédito em 90 dias"),
    "revolving_utilization": (
        "Use of revolving credit limits",
        "Uso do limite de crédito rotativo",
    ),
    "credit_history_months": ("Length of credit history", "Tempo de histórico de crédito"),
    "months_at_job": ("Time at current job", "Tempo no emprego atual"),
    "debt_to_income": (
        "Share of income committed to debt, new loan included",
        "Parte da renda comprometida com dívidas, já com o novo empréstimo",
    ),
    "employment": ("Type of occupation", "Tipo de ocupação"),
    "channel": ("Application channel", "Canal da proposta"),
    "housing": ("Housing", "Moradia"),
    "monthly_income": ("Monthly income", "Renda mensal"),
    "active_loans": ("Active loans", "Empréstimos ativos"),
    "registry_past_due_ratio": (
        "Past-due share in the credit registry",
        "Parcela em atraso no registro de crédito",
    ),
    "negative_records": ("Negative records", "Restrições cadastrais"),
    "requested_amount": ("Requested amount", "Valor pedido"),
    "term_months": ("Term", "Prazo"),
}

CATEGORY_PT: dict[str, str] = {
    "salaried": "assalariado",
    "public_servant": "servidor público",
    "self_employed": "autônomo",
    "retired": "aposentado",
    "branch": "agência",
    "partner": "parceiro",
    "digital": "digital",
    "owner": "casa própria",
    "renter": "aluguel",
    "family": "mora com a família",
}

_PERCENT = {"revolving_utilization", "debt_to_income", "registry_past_due_ratio"}
_MONTHS = {"credit_history_months", "months_at_job", "term_months"}
_MONEY = {"monthly_income", "requested_amount"}


class Factor(BaseModel):
    """One scorecard feature as it applied to one applicant."""

    model_config = ConfigDict(frozen=True)

    feature: str
    label: str
    value: str
    bin: str
    points: int
    max_points: int
    points_below_best: int
    effect: Effect


class DecisionFacts(BaseModel):
    """Everything a written explanation is allowed to say."""

    model_config = ConfigDict(frozen=True)

    application_id: str
    language: Language
    score: int
    pd: float
    pd_display: str
    grade: str
    decision: DecisionLabel
    cutoff_display: str
    reasons: tuple[Factor, ...]
    strengths: tuple[Factor, ...]

    def factor(self, feature: str) -> Factor | None:
        return next((f for f in (*self.reasons, *self.strengths) if f.feature == feature), None)


class StatedFactor(BaseModel):
    model_config = ConfigDict(extra="forbid")

    feature: str
    effect: Effect
    sentence: str


class WrittenExplanation(BaseModel):
    """The text of an explanation, by a template or by a language model."""

    model_config = ConfigDict(extra="forbid")

    decision: DecisionLabel
    summary: str
    reasons: list[StatedFactor]
    strengths: list[StatedFactor]
    next_steps: str


def _pct(x: float, language: Language, digits: int = 1) -> str:
    s = f"{100 * x:.{digits}f}%"
    return s.replace(".", ",") if language == "pt-BR" else s


def format_value(feature: str, value: object, language: Language) -> str:
    pt = language == "pt-BR"
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "não informado" if pt else "not available"
    if isinstance(value, str):
        return CATEGORY_PT.get(value, value) if pt else value.replace("_", " ")
    x = float(value)  # type: ignore[arg-type]
    if feature in _PERCENT:
        return _pct(x, language, 0)
    if feature in _MONTHS:
        return f"{x:.0f} meses" if pt else f"{x:.0f} months"
    if feature in _MONEY:
        s = f"{x:,.0f}"
        return "R$ " + s.replace(",", ".") if pt else "BRL " + s
    return f"{x:.0f}"


def decision_facts(
    model: PDModel,
    row: pl.DataFrame,
    cutoff_pd: float = 0.13,
    language: Language = "en",
    max_reasons: int = 4,
    max_strengths: int = 2,
) -> DecisionFacts:
    """Facts for the single application in ``row``."""
    if row.height != 1:
        raise ValueError("row must hold exactly one application")
    sc = model.scorecard
    points = sc.points_matrix(row)[0]
    pd = float(model.pd(row)[0])
    grade = str(model.scale.grade(np.asarray([pd]))[0])
    lang_idx = 1 if language == "pt-BR" else 0

    factors: list[Factor] = []
    better_than_average: set[str] = set()
    for j, f in enumerate(sc.features):
        idx = int(sc.binnings[f].bin_index(row[f])[0])
        if sc.binnings[f].bins[idx].woe > 0:
            better_than_average.add(f)
        best = sc.max_points(f)
        factors.append(
            Factor(
                feature=f,
                label=LABELS.get(f, (f, f))[lang_idx],
                value=format_value(f, row[f][0], language),
                bin=sc.binnings[f].bins[idx].label,
                points=int(points[j]),
                max_points=best,
                points_below_best=best - int(points[j]),
                effect="increases_risk",
            )
        )
    # Principal reasons: the features that cost the most points against their best bin.
    # Strengths: features where the applicant sits in a better-than-average bin.
    ranked = sorted(factors, key=lambda x: -x.points_below_best)
    reasons = tuple(x for x in ranked if x.points_below_best > 0)[:max_reasons]
    strengths = tuple(
        x.model_copy(update={"effect": "decreases_risk"})
        for x in sorted(factors, key=lambda x: x.points_below_best)
        if x not in reasons and x.feature in better_than_average
    )[:max_strengths]
    return DecisionFacts(
        application_id=str(row["application_id"][0]),
        language=language,
        score=int(points.sum()),
        pd=pd,
        pd_display=_pct(pd, language),
        grade=grade,
        decision="decline" if pd >= cutoff_pd else "approve",
        cutoff_display=_pct(cutoff_pd, language),
        reasons=reasons,
        strengths=strengths,
    )


def template_explanation(facts: DecisionFacts) -> WrittenExplanation:
    """A deterministic explanation: no model, no network, always faithful by construction."""
    pt = facts.language == "pt-BR"
    if pt:
        verb = "aprovar" if facts.decision == "approve" else "recusar"
        summary = (
            f"Score {facts.score}, chance de inadimplência de {facts.pd_display} "
            f"(rating {facts.grade}). Decisão: {verb}, com corte de {facts.cutoff_display}."
        )
        reason = "{label}: {value}. Este fator ficou {gap} pontos abaixo da melhor faixa."
        strength = "{label}: {value}. Neste fator, o resultado está melhor que a média."
        nxt = (
            "Os motivos acima foram os que mais pesaram. Uma nova proposta pode ser avaliada "
            "se eles mudarem."
            if facts.decision == "decline"
            else "A proposta está dentro da política; o rating define o preço."
        )
    else:
        verb = "approve" if facts.decision == "approve" else "decline"
        summary = (
            f"Score {facts.score}, probability of default {facts.pd_display} "
            f"(grade {facts.grade}). Decision: {verb}, with a cut-off of {facts.cutoff_display}."
        )
        reason = "{label}: {value}. This factor scored {gap} points below its best range."
        strength = "{label}: {value}. On this factor the applicant is better than average."
        nxt = (
            "The reasons above weighed the most. A new application can be assessed if they change."
            if facts.decision == "decline"
            else "The application is within policy; the grade sets the price."
        )
    return WrittenExplanation(
        decision=facts.decision,
        summary=summary,
        reasons=[
            StatedFactor(
                feature=r.feature,
                effect="increases_risk",
                sentence=reason.format(label=r.label, value=r.value, gap=r.points_below_best),
            )
            for r in facts.reasons
        ],
        strengths=[
            StatedFactor(
                feature=s.feature,
                effect="decreases_risk",
                sentence=strength.format(label=s.label, value=s.value),
            )
            for s in facts.strengths
        ],
        next_steps=nxt,
    )
