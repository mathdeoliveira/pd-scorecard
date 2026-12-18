"""Two explanations of the same decision: the scorecard's reason codes and TreeSHAP.

Risk, policy and audit ask the same question of any model: why this decision? The
scorecard answers with points: each variable's gap to its best bin is a reason code, exact
by construction. A gradient-boosting challenger answers with SHAP values: each variable's
additive contribution to the log-odds, against the average applicant (Lundberg et al., 2020).

This module puts the two side by side on the out-of-time applicants. Globally, it compares
how much each variable moves the log-odds in each model. For the applicants the policy
declines, it checks whether the two models give the same main reasons. Agreement means the
challenger could be explained with the reasons customers already receive; disagreement shows
where it relies on variables the scorecard dropped. The two answers use different
references (the best bin against the average applicant), so the comparison is on the
ranking of the reasons, not on their size.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from pdscore.challengers import LightGBMChallenger
from pdscore.data import FEATURES
from pdscore.model import PDModel

TOP = 3


@dataclass(frozen=True)
class ExplanationComparison:
    #: Mean absolute contribution to the log-odds by variable, in each model, and the ranks
    #: (null where the scorecard does not use the variable).
    importance: pl.DataFrame
    #: Out-of-time applicants declined by the policy, on which the reasons are compared.
    declined: int
    #: Share of declines whose main scorecard reason is among the challenger's top 3.
    main_reason_in_top3: float
    #: Mean share of the scorecard's top 3 reasons that are also in the challenger's top 3.
    top3_overlap: float
    #: Share of declines whose main SHAP driver is a variable the scorecard does not use.
    main_driver_outside: float
    #: Largest gap between the summed SHAP values plus base value and the model's log-odds.
    additivity_error: float


def _top(matrix: np.ndarray, k: int) -> np.ndarray:
    """Column indices of the ``k`` largest positive entries per row (-1 where fewer)."""
    order = np.argsort(-matrix, axis=1, kind="stable")[:, :k]
    picked = np.take_along_axis(matrix, order, axis=1)
    return np.where(picked > 0, order, -1)


def compare_explanations(
    champion: PDModel,
    challenger: LightGBMChallenger,
    frame: pl.DataFrame,
    cutoff_pd: float,
) -> ExplanationComparison:
    """Reason codes of the scorecard against TreeSHAP of the LightGBM challenger on ``frame``."""
    sc = champion.scorecard
    factor = sc.scaling.factor

    # Scorecard: each variable's points, in log-odds of a bad (fewer points, more risk).
    points = sc.points_matrix(frame).astype(np.float64)
    sc_logodds = -(points - points.mean(axis=0)) / factor
    gaps = np.asarray([sc.max_points(f) for f in sc.features]) - points

    shap = challenger.contributions(frame)
    contrib = shap.select(FEATURES).to_numpy()
    raw = np.log(np.clip(challenger.predict(frame), 1e-12, 1 - 1e-12))
    raw -= np.log(np.clip(1 - challenger.predict(frame), 1e-12, 1))
    additivity = float(np.max(np.abs(contrib.sum(axis=1) + shap["base_value"].to_numpy() - raw)))

    sc_importance = {
        f: float(v) for f, v in zip(sc.features, np.abs(sc_logodds).mean(axis=0), strict=True)
    }
    shap_importance = dict(zip(FEATURES, np.abs(contrib).mean(axis=0), strict=True))
    importance = (
        pl.DataFrame(
            {
                "variable": list(FEATURES),
                "in_scorecard": [f in sc.features for f in FEATURES],
                "scorecard": [sc_importance.get(f) for f in FEATURES],
                "shap": [float(shap_importance[f]) for f in FEATURES],
            }
        )
        .with_columns(
            pl.col("scorecard").rank("ordinal", descending=True).alias("rank_scorecard"),
            pl.col("shap").rank("ordinal", descending=True).alias("rank_shap"),
        )
        .sort("shap", descending=True)
    )

    declined = champion.pd(frame) >= cutoff_pd
    sc_top = _top(gaps[declined], TOP)
    # Map the scorecard's columns to positions in FEATURES, so both rankings share an index.
    to_all = np.asarray([FEATURES.index(f) for f in sc.features])
    sc_top = np.where(sc_top >= 0, to_all[np.clip(sc_top, 0, None)], -1)
    shap_top = _top(contrib[declined], TOP)

    main = sc_top[:, 0]
    in_top3 = np.asarray([m >= 0 and m in row for m, row in zip(main, shap_top, strict=True)])
    overlap = np.asarray(
        [
            len({a for a in s if a >= 0} & {b for b in h if b >= 0}) / max(1, int((s >= 0).sum()))
            for s, h in zip(sc_top, shap_top, strict=True)
        ]
    )
    used = set(to_all.tolist())
    outside = np.asarray([h[0] >= 0 and h[0] not in used for h in shap_top])
    n = int(declined.sum())
    return ExplanationComparison(
        importance=importance,
        declined=n,
        main_reason_in_top3=float(in_top3.mean()) if n else float("nan"),
        top3_overlap=float(overlap.mean()) if n else float("nan"),
        main_driver_outside=float(outside.mean()) if n else float("nan"),
        additivity_error=additivity,
    )
