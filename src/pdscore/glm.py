"""The scorecard as a statistical model: the GLM behind the points, with its tests.

The scorecard is fitted with a small L2 penalty (scikit-learn), which is what goes to
production. A validator also wants the classical reading of the same regression: the
unpenalized binomial GLM on the same WoE columns, with standard errors, Wald tests,
confidence intervals and a likelihood-ratio test for dropping each variable, plus the
variance inflation factor (VIF) to show that no variable is a near copy of the others.
The Hosmer-Lemeshow test checks calibration by PD decile, next to the Jeffreys test by grade.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.stats import chi2

from pdscore.binning import woe_matrix
from pdscore.scorecard import Scorecard


@dataclass(frozen=True)
class GLMReport:
    """One row per scorecard variable, and the fit statistics of the whole model."""

    coefficients: pl.DataFrame
    n: int
    deviance: float
    null_deviance: float
    aic: float
    #: McFadden's pseudo R2: 1 - deviance / null deviance.
    pseudo_r2: float
    #: Largest gap between the GLM and the production (L2) coefficients.
    max_penalty_shift: float


def _design(sc: Scorecard, frame: pl.DataFrame, features: list[str]) -> np.ndarray:
    w = woe_matrix(frame, sc.binnings, features)
    return np.column_stack([np.ones(len(w)), w])


def glm_report(sc: Scorecard, train: pl.DataFrame, target: str = "bad_12m") -> GLMReport:
    """Refit the scorecard as an unpenalized binomial GLM on ``train`` and test each variable."""
    import statsmodels.api as sm
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    features = list(sc.features)
    y = train[target].cast(pl.Int64).to_numpy()
    x = _design(sc, train, features)
    full = sm.GLM(y, x, family=sm.families.Binomial()).fit()
    params = np.asarray(full.params)
    se = np.asarray(full.bse)
    pvalues = np.asarray(full.pvalues)
    ci = np.asarray(full.conf_int(alpha=0.05))

    rows = []
    for j, f in enumerate(features, start=1):
        reduced = sm.GLM(y, np.delete(x, j, axis=1), family=sm.families.Binomial()).fit()
        lr = float(reduced.deviance - full.deviance)
        rows.append(
            {
                "variable": f,
                "coefficient": float(params[j]),
                "production_coefficient": sc.coefficients[f],
                "std_error": float(se[j]),
                "z": float(params[j] / se[j]),
                "p_value": float(pvalues[j]),
                "ci_low": float(ci[j, 0]),
                "ci_high": float(ci[j, 1]),
                "lr_statistic": lr,
                "lr_p_value": float(chi2.sf(lr, df=1)),
                "vif": float(variance_inflation_factor(x, j)),
            }
        )
    table = pl.DataFrame(rows)
    shift = (table["coefficient"] - table["production_coefficient"]).abs().max()
    return GLMReport(
        coefficients=table,
        n=len(y),
        deviance=float(full.deviance),
        null_deviance=float(full.null_deviance),
        aic=float(full.aic),
        pseudo_r2=float(1 - full.deviance / full.null_deviance),
        max_penalty_shift=float(shift),  # type: ignore[arg-type]
    )


@dataclass(frozen=True)
class HosmerLemeshow:
    statistic: float
    dof: int
    p_value: float
    groups: pl.DataFrame


def hosmer_lemeshow(y: np.ndarray, pd: np.ndarray, groups: int = 10) -> HosmerLemeshow:
    """Hosmer-Lemeshow test: observed against expected defaults by PD decile.

    A small p-value means the PD does not match the observed rates across the deciles.
    On the development sample it checks the fit; out of time it checks whether the level
    still holds, with ``groups`` degrees of freedom (the model was not fitted there).
    """
    order = np.argsort(pd, kind="stable")
    bins = np.array_split(order, groups)
    rows = []
    stat = 0.0
    for k, idx in enumerate(bins, start=1):
        n = len(idx)
        observed = float(y[idx].sum())
        expected = float(pd[idx].sum())
        mean_pd = expected / n
        stat += (observed - expected) ** 2 / (n * mean_pd * (1 - mean_pd))
        rows.append(
            {
                "decile": k,
                "loans": n,
                "mean_pd": mean_pd,
                "observed_rate": observed / n,
                "expected_defaults": expected,
                "observed_defaults": observed,
            }
        )
    return HosmerLemeshow(
        statistic=stat, dof=groups, p_value=float(chi2.sf(stat, groups)), groups=pl.DataFrame(rows)
    )
