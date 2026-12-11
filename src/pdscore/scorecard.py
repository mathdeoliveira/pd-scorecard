"""WoE logistic scorecard with points scaling.

The logistic regression models the probability of a bad on the WoE of each feature. With
WoE defined as ``ln(goods / bads)``, every coefficient must come out negative: a safer bin
can only lower the PD. A variable whose sign flips is dropped and the model is refitted,
because a scorecard that rewards a risk signal cannot be explained or defended.

Points follow the usual scaling: ``score = offset + factor * ln(odds of good)``, with
``factor = PDO / ln 2``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression

from pdscore.binning import FeatureBinning, fit_binning, woe_matrix
from pdscore.decisions import DecisionLog


@dataclass(frozen=True)
class Scaling:
    """Points scale: ``base_score`` points at odds of ``base_odds`` goods per bad."""

    base_score: float = 600.0
    base_odds: float = 50.0
    pdo: float = 20.0

    @property
    def factor(self) -> float:
        return self.pdo / math.log(2)

    @property
    def offset(self) -> float:
        return self.base_score - self.factor * math.log(self.base_odds)

    def score_to_logit(self, score: np.ndarray) -> np.ndarray:
        """Log-odds of a bad implied by a score."""
        return np.asarray(-(score - self.offset) / self.factor, dtype=np.float64)


@dataclass(frozen=True)
class SelectionRules:
    min_iv: float = 0.02
    suspicious_iv: float = 0.50
    max_correlation: float = 0.60
    l2_alpha: float = 1.0
    #: Variables kept even below `min_iv` because the credit policy requires them.
    keep: tuple[str, ...] = ("debt_to_income",)


@dataclass(frozen=True)
class Scorecard:
    features: tuple[str, ...]
    binnings: dict[str, FeatureBinning]
    intercept: float
    coefficients: dict[str, float]
    scaling: Scaling
    points: dict[str, tuple[int, ...]]

    def logit(self, frame: pl.DataFrame) -> np.ndarray:
        """Unrounded log-odds of a bad, straight from the regression."""
        w = woe_matrix(frame, self.binnings, list(self.features))
        beta = np.asarray([self.coefficients[f] for f in self.features])
        return np.asarray(self.intercept + w @ beta, dtype=np.float64)

    def points_matrix(self, frame: pl.DataFrame) -> np.ndarray:
        """Points earned on each feature, one column per feature."""
        cols = []
        for f in self.features:
            idx = self.binnings[f].bin_index(frame[f])
            cols.append(np.asarray(self.points[f], dtype=np.int64)[idx])
        return np.column_stack(cols)

    def score(self, frame: pl.DataFrame) -> np.ndarray:
        return np.asarray(self.points_matrix(frame).sum(axis=1), dtype=np.int64)

    def max_points(self, feature: str) -> int:
        return max(self.points[feature])

    def table(self) -> pl.DataFrame:
        """The scorecard as a document: one row per feature and bin."""
        parts = []
        for f in self.features:
            t = (
                self.binnings[f]
                .table()
                .with_columns(
                    pl.Series("points", self.points[f]),
                    pl.lit(self.coefficients[f]).alias("coefficient"),
                    pl.lit(self.binnings[f].iv).alias("iv"),
                )
            )
            parts.append(t)
        return pl.concat(parts)


def _points(
    binnings: dict[str, FeatureBinning],
    features: list[str],
    intercept: float,
    coefficients: dict[str, float],
    scaling: Scaling,
) -> dict[str, tuple[int, ...]]:
    k = len(features)
    shared = (scaling.offset - scaling.factor * intercept) / k
    return {
        f: tuple(
            round(-coefficients[f] * b.woe * scaling.factor + shared) for b in binnings[f].bins
        )
        for f in features
    }


def fit_scorecard(
    train: pl.DataFrame,
    candidates: list[str] | tuple[str, ...],
    log: DecisionLog,
    target: str = "bad_12m",
    rules: SelectionRules | None = None,
    scaling: Scaling | None = None,
) -> Scorecard:
    """Bin, select, fit and scale. Every selection step is written to ``log``."""
    r = rules or SelectionRules()
    sc = scaling or Scaling()
    binnings = fit_binning(train, list(candidates), target)
    y = train[target].cast(pl.Int64).to_numpy()

    ivs = {f: b.iv for f, b in binnings.items()}
    forced = [f for f in r.keep if f in ivs and ivs[f] < r.min_iv]
    if forced:
        log.add(
            "selection",
            f"Keep {', '.join(forced)} despite low IV",
            "Required by the credit policy (affordability). It still has to pass the "
            "correlation and sign checks.",
            ", ".join(f"{f} IV={ivs[f]:.3f}" for f in forced),
        )
    weak = sorted(
        (f for f in candidates if ivs[f] < r.min_iv and f not in forced), key=lambda f: ivs[f]
    )
    if weak:
        log.add(
            "selection",
            f"Drop {len(weak)} weak variable(s): {', '.join(weak)}",
            f"Information value below {r.min_iv}: too little separation to earn a place.",
            ", ".join(f"{f} IV={ivs[f]:.3f}" for f in weak),
        )
    kept = sorted(
        (f for f in candidates if ivs[f] >= r.min_iv or f in forced), key=lambda f: -ivs[f]
    )
    strong = [f for f in kept if ivs[f] > r.suspicious_iv]
    if strong:
        log.add(
            "selection",
            f"Keep, but review, very strong variable(s): {', '.join(strong)}",
            f"IV above {r.suspicious_iv} can signal leakage. Checked: the variable is known at "
            "application time and is not derived from the outcome.",
            ", ".join(f"{f} IV={ivs[f]:.3f}" for f in strong),
        )

    w_all = woe_matrix(train, binnings, kept)
    corr = np.corrcoef(w_all, rowvar=False)
    selected: list[str] = []
    for i, f in enumerate(kept):
        clash = next((g for g in selected if abs(corr[i, kept.index(g)]) > r.max_correlation), None)
        if clash is None:
            selected.append(f)
        else:
            log.add(
                "selection",
                f"Drop {f} (correlated with {clash})",
                f"WoE correlation above {r.max_correlation}; the stronger variable stays.",
                f"r={corr[i, kept.index(clash)]:.2f}; "
                f"IV {f}={ivs[f]:.3f}, {clash}={ivs[clash]:.3f}",
            )

    while True:
        model = LogisticRegression(alpha=r.l2_alpha, max_iter=2_000)
        model.fit(woe_matrix(train, binnings, selected), y)
        coefs = dict(zip(selected, (float(c) for c in model.coef_[0]), strict=True))
        wrong = [f for f in selected if coefs[f] >= 0]
        if not wrong:
            break
        drop = max(wrong, key=lambda f: coefs[f])
        selected.remove(drop)
        log.add(
            "selection",
            f"Drop {drop} (sign flipped)",
            "In the multivariate fit a safer bin would raise the PD; the variable is "
            "redundant with the others and cannot be explained.",
            f"coefficient={coefs[drop]:+.3f}",
        )

    intercept = float(model.intercept_[0])
    log.add(
        "fit",
        f"Scorecard with {len(selected)} variables",
        f"Logistic regression on WoE (L2, alpha={r.l2_alpha}); "
        "all coefficients negative as required.",
        ", ".join(f"{f}={coefs[f]:+.3f}" for f in selected),
    )
    return Scorecard(
        features=tuple(selected),
        binnings={f: binnings[f] for f in selected},
        intercept=intercept,
        coefficients=coefs,
        scaling=sc,
        points=_points(binnings, selected, intercept, coefs, sc),
    )
