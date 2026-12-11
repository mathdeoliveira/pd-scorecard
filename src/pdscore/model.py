"""The PD model: scorecard, calibration and master scale, built in one call."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import polars as pl

from pdscore.calibration import Calibration, MasterScale, anchor, fit_platt
from pdscore.data import FEATURES, Split
from pdscore.decisions import DecisionLog
from pdscore.scorecard import Scorecard, SelectionRules, fit_scorecard


@dataclass(frozen=True)
class PDModel:
    scorecard: Scorecard
    calibration: Calibration
    scale: MasterScale = field(default_factory=MasterScale)

    def score(self, frame: pl.DataFrame) -> np.ndarray:
        return self.scorecard.score(frame)

    def pd(self, frame: pl.DataFrame) -> np.ndarray:
        s = self.scorecard.scaling.score_to_logit(self.score(frame).astype(np.float64))
        return self.calibration.pd(s)

    def predict(self, frame: pl.DataFrame) -> pl.DataFrame:
        """Score, PD and grade for every row, next to the application id."""
        score = self.score(frame)
        pd = self.calibration.pd(self.scorecard.scaling.score_to_logit(score.astype(np.float64)))
        return frame.select("application_id").with_columns(
            pl.Series("score", score),
            pl.Series("pd", pd),
            pl.Series("grade", self.scale.grade(pd).tolist(), dtype=pl.String),
        )


def central_tendency(frame: pl.DataFrame, target: str = "bad_12m") -> float:
    """Average of the bad rates of each vintage, every vintage with the same weight."""
    rates = frame.group_by("vintage").agg(pl.col(target).cast(pl.Float64).mean())
    return float(rates[target].mean())  # type: ignore[arg-type]


def build_model(
    split: Split,
    log: DecisionLog,
    features: tuple[str, ...] = FEATURES,
    rules: SelectionRules | None = None,
    target: str = "bad_12m",
) -> PDModel:
    """Fit the scorecard on train, calibrate on test, anchor on all development vintages."""
    sc = fit_scorecard(split.train, features, log, target=target, rules=rules)

    test_logit = sc.scaling.score_to_logit(sc.score(split.test).astype(np.float64))
    platt = fit_platt(test_logit, split.test[target].cast(pl.Int64).to_numpy())
    log.add(
        "calibration",
        "Platt scaling on the test sample",
        "The scorecard is fitted on train; the slope and level are re-estimated on data it "
        "did not see.",
        f"intercept={platt.intercept:+.3f}, slope={platt.slope:.3f}",
    )

    dev = pl.concat([split.train, split.test])
    ct = central_tendency(dev, target)
    dev_logit = sc.scaling.score_to_logit(sc.score(dev).astype(np.float64))
    cal = anchor(platt, dev_logit, ct)
    log.add(
        "calibration",
        "Anchor the PD to the development central tendency",
        "Average of the vintage bad rates, each vintage weighted equally, so the PD does not "
        "follow only the latest months.",
        f"central tendency={ct:.2%}; intercept shift={cal.intercept - platt.intercept:+.3f}",
    )
    return PDModel(sc, cal)


def recalibrate(model: PDModel, frame: pl.DataFrame, target_rate: float) -> PDModel:
    """Re-calibrated PD: same variables, points and slope; only the level moves.

    The intercept is shifted so that the mean PD on ``frame`` equals ``target_rate``, the
    default rate observed on the latest matured vintages. Changing variables or
    coefficients would be a redevelopment, not a re-calibration.
    """
    logit = model.scorecard.scaling.score_to_logit(model.score(frame).astype(np.float64))
    return PDModel(model.scorecard, anchor(model.calibration, logit, target_rate), model.scale)
