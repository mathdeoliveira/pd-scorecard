"""From score to PD, and from PD to a rating grade.

The scorecard orders applicants; calibration sets the level. Two steps:

1. **Platt scaling** on a sample the scorecard did not see: ``logit(PD) = a + b * s``,
   where ``s`` is the log-odds implied by the score. ``b`` near 1 means the scorecard's
   slope already holds out of sample.
2. **Anchoring** the intercept so that the average PD equals a chosen central tendency,
   such as the average bad rate across development vintages. That keeps the PD from
   following only the latest months of the cycle.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from sklearn.linear_model import LogisticRegression


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return np.asarray(1.0 / (1.0 + np.exp(-x)), dtype=np.float64)


@dataclass(frozen=True)
class Calibration:
    intercept: float
    slope: float

    def pd(self, score_logit: np.ndarray) -> np.ndarray:
        return _sigmoid(self.intercept + self.slope * score_logit)


def fit_platt(score_logit: np.ndarray, y: np.ndarray) -> Calibration:
    model = LogisticRegression(alpha=1e-6, max_iter=1_000)
    model.fit(score_logit.reshape(-1, 1), y)
    return Calibration(float(model.intercept_[0]), float(model.coef_[0][0]))


def anchor(cal: Calibration, score_logit: np.ndarray, target: float) -> Calibration:
    """Shift the intercept so that the mean PD on ``score_logit`` equals ``target``."""
    if not 0.0 < target < 1.0:
        raise ValueError("target must be between 0 and 1")

    def gap(shift: float) -> float:
        return float(np.mean(_sigmoid(cal.intercept + shift + cal.slope * score_logit))) - target

    shift = brentq(gap, -10.0, 10.0)
    return Calibration(cal.intercept + float(shift), cal.slope)


@dataclass(frozen=True)
class MasterScale:
    """Rating grades by PD. ``upper[i]`` is the exclusive upper bound of grade ``labels[i]``."""

    labels: tuple[str, ...] = ("A", "B", "C", "D", "E", "F", "G")
    upper: tuple[float, ...] = (0.02, 0.035, 0.055, 0.085, 0.13, 0.20, 1.0)

    def __post_init__(self) -> None:
        if len(self.labels) != len(self.upper):
            raise ValueError("labels and upper must have the same length")
        if list(self.upper) != sorted(self.upper) or self.upper[-1] < 1.0:
            raise ValueError("upper bounds must increase and end at 1.0")

    def grade(self, pd: np.ndarray) -> np.ndarray:
        idx = np.searchsorted(np.asarray(self.upper[:-1]), pd, side="right")
        return np.asarray(self.labels, dtype=object)[idx]

    def lower(self, label: str) -> float:
        i = self.labels.index(label)
        return 0.0 if i == 0 else self.upper[i - 1]
