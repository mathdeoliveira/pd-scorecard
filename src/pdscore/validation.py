"""Validation metrics: discrimination, calibration and stability.

Discrimination (AUC, Gini, KS) says whether the model orders applicants. Calibration
(Brier, log-loss, Jeffreys test by grade) says whether the PD has the right level. Stability
(PSI) says whether the population still looks like the one the model was built on. A model
can pass the first and fail the second, and in pricing and provisioning the second is the
one that costs money.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.stats import beta, rankdata


def auc(y: np.ndarray, risk: np.ndarray) -> float:
    """Area under the ROC curve, with ``risk`` higher for riskier applicants."""
    y = np.asarray(y, dtype=bool)
    n_bad, n_good = int(y.sum()), int((~y).sum())
    if n_bad == 0 or n_good == 0:
        raise ValueError("need at least one bad and one good")
    ranks = rankdata(risk)
    return float((ranks[y].sum() - n_bad * (n_bad + 1) / 2) / (n_bad * n_good))


def gini(y: np.ndarray, risk: np.ndarray) -> float:
    return 2.0 * auc(y, risk) - 1.0


def ks(y: np.ndarray, risk: np.ndarray) -> float:
    """Largest gap between the cumulative distributions of bads and goods."""
    y = np.asarray(y, dtype=bool)
    order = np.argsort(-np.asarray(risk), kind="mergesort")
    ys, rs = y[order], np.asarray(risk)[order]
    cum_bad = np.cumsum(ys) / ys.sum()
    cum_good = np.cumsum(~ys) / (~ys).sum()
    last_of_tie = np.r_[rs[1:] != rs[:-1], True]
    return float(np.max(np.abs(cum_bad - cum_good)[last_of_tie]))


def brier(y: np.ndarray, pd: np.ndarray) -> float:
    return float(np.mean((np.asarray(pd) - np.asarray(y, dtype=np.float64)) ** 2))


def log_loss(y: np.ndarray, pd: np.ndarray) -> float:
    p = np.clip(np.asarray(pd, dtype=np.float64), 1e-12, 1 - 1e-12)
    yy = np.asarray(y, dtype=np.float64)
    return float(-np.mean(yy * np.log(p) + (1 - yy) * np.log(1 - p)))


def psi(expected: np.ndarray, actual: np.ndarray) -> float:
    """Population stability index between two distributions of shares (same bins)."""
    e = np.clip(np.asarray(expected, dtype=np.float64), 1e-6, None)
    a = np.clip(np.asarray(actual, dtype=np.float64), 1e-6, None)
    e, a = e / e.sum(), a / a.sum()
    return float(np.sum((a - e) * np.log(a / e)))


def psi_by_label(expected: pl.Series, actual: pl.Series) -> float:
    """PSI between two samples of a categorical label, such as the rating grade."""
    labels = sorted(set(expected.to_list()) | set(actual.to_list()))
    e = expected.value_counts().to_dict(as_series=False)
    a = actual.value_counts().to_dict(as_series=False)
    ce = dict(zip(e[expected.name], e["count"], strict=True))
    ca = dict(zip(a[actual.name], a["count"], strict=True))
    return psi(
        np.asarray([ce.get(k, 0) for k in labels], dtype=np.float64),
        np.asarray([ca.get(k, 0) for k in labels], dtype=np.float64),
    )


@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float

    def excludes_zero(self) -> bool:
        return self.low > 0 or self.high < 0


def bootstrap_gini(
    y: np.ndarray, risk: np.ndarray, n_boot: int = 300, seed: int = 0, level: float = 0.95
) -> Interval:
    rng = np.random.default_rng(seed)
    n = len(y)
    stats = [gini(y[i], risk[i]) for i in (rng.integers(0, n, n) for _ in range(n_boot))]
    q = (1 - level) / 2
    return Interval(gini(y, risk), float(np.quantile(stats, q)), float(np.quantile(stats, 1 - q)))


def bootstrap_gini_gain(
    y: np.ndarray,
    risk_new: np.ndarray,
    risk_old: np.ndarray,
    n_boot: int = 300,
    seed: int = 0,
    level: float = 0.95,
) -> Interval:
    """Paired bootstrap of ``gini(new) - gini(old)``: both scored on the same resample."""
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        diffs.append(gini(y[i], risk_new[i]) - gini(y[i], risk_old[i]))
    q = (1 - level) / 2
    return Interval(
        gini(y, risk_new) - gini(y, risk_old),
        float(np.quantile(diffs, q)),
        float(np.quantile(diffs, 1 - q)),
    )


def bootstrap_logloss_gain(
    y: np.ndarray,
    pd_new: np.ndarray,
    pd_old: np.ndarray,
    n_boot: int = 300,
    seed: int = 0,
    level: float = 0.95,
) -> Interval:
    """Paired bootstrap of ``logloss(old) - logloss(new)``: positive means the new is better."""
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        diffs.append(log_loss(y[i], pd_old[i]) - log_loss(y[i], pd_new[i]))
    q = (1 - level) / 2
    return Interval(
        log_loss(y, pd_old) - log_loss(y, pd_new),
        float(np.quantile(diffs, q)),
        float(np.quantile(diffs, 1 - q)),
    )


def jeffreys_pvalue(defaults: int, n: int, pd: float) -> float:
    """One-sided Jeffreys test of PD underestimation.

    The posterior of the default rate is ``Beta(d + 1/2, n - d + 1/2)``. The p-value is the
    posterior mass below the predicted PD; a small value means the observed default rate
    is credibly above the PD.
    """
    return float(beta.cdf(pd, defaults + 0.5, n - defaults + 0.5))


def calibration_table(
    grades: pl.Series,
    pd: np.ndarray,
    y: np.ndarray,
    true_pd: np.ndarray | None = None,
    order: tuple[str, ...] | None = None,
    alpha: float = 0.05,
) -> pl.DataFrame:
    """Predicted against observed default rate by grade, with the Jeffreys test."""
    frame = pl.DataFrame(
        {"grade": grades, "pd": pd, "bad": np.asarray(y, dtype=np.int64)}
    ).with_columns(
        pl.Series("true_pd", true_pd if true_pd is not None else np.full(len(pd), np.nan))
    )
    out = (
        frame.group_by("grade")
        .agg(
            pl.len().alias("count"),
            pl.col("bad").sum().alias("bads"),
            pl.col("pd").mean().alias("mean_pd"),
            pl.col("bad").mean().alias("observed"),
            pl.col("true_pd").mean().alias("true_pd"),
        )
        .with_columns(
            pl.struct("bads", "count", "mean_pd")
            .map_elements(
                lambda r: jeffreys_pvalue(r["bads"], r["count"], r["mean_pd"]),
                return_dtype=pl.Float64,
            )
            .alias("jeffreys_p")
        )
        .with_columns((pl.col("jeffreys_p") >= alpha).alias("passes"))
    )
    if order:
        rank = {g: i for i, g in enumerate(order)}
        out = (
            out.with_columns(
                pl.col("grade").replace_strict(rank, return_dtype=pl.Int64).alias("_o")
            )
            .sort("_o")
            .drop("_o")
        )
    if true_pd is None:
        out = out.drop("true_pd")
    return out


@dataclass(frozen=True)
class SampleMetrics:
    sample: str
    count: int
    bad_rate: float
    mean_pd: float
    gini: Interval
    ks: float
    brier: float
    log_loss: float


def sample_metrics(
    name: str, y: np.ndarray, pd: np.ndarray, n_boot: int = 300, seed: int = 0
) -> SampleMetrics:
    return SampleMetrics(
        sample=name,
        count=len(y),
        bad_rate=float(np.mean(y)),
        mean_pd=float(np.mean(pd)),
        gini=bootstrap_gini(y, pd, n_boot=n_boot, seed=seed),
        ks=ks(y, pd),
        brier=brier(y, pd),
        log_loss=log_loss(y, pd),
    )


def gini_by_vintage(frame: pl.DataFrame, risk: np.ndarray, target: str = "bad_12m") -> pl.DataFrame:
    """Gini of each vintage, to see whether discrimination holds over time."""
    f = frame.select("vintage", target).with_columns(pl.Series("_risk", risk))
    rows = []
    for (v,), part in f.group_by("vintage", maintain_order=True):
        y = part[target].cast(pl.Int64).to_numpy()
        if 0 < y.sum() < len(y):
            rows.append(
                {
                    "vintage": v,
                    "count": len(y),
                    "bad_rate": y.mean(),
                    "gini": gini(y, part["_risk"].to_numpy()),
                }
            )
    return pl.DataFrame(rows).sort("vintage")
