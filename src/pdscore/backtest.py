"""Before and after: the portfolio as it was booked, and as it would have run with the model.

Backtest on booked loans, the only ones with an outcome:

* **Before:** every loan the legacy policy booked.
* **With the model:** the same loans, minus those the new policy declines (by default
  grades F and G, PD of 13% or more). Applicants the legacy policy declined have no
  outcome, so the backtest can only remove loans, never add them (no reject inference).
* **Bureau, same volume:** the legacy ranking tightened until it keeps as many loans as
  the model policy. The gap between this and the model is what the model is worth; the
  gap between "before" and either one is mostly what any tightening buys.

The development vintages are in-sample for the model, so their gain is optimistic; the
out-of-time vintages are the honest backtest.

**Expectation for new vintages.** A rate card by grade (FPD30, Ever30 at MOB 3, Ever90 at
MOB 12...) measured on the development vintages, weighted by the grade mix of what the
policy approves, gives the indicators the portfolio should show and a tolerance band.
Applied to the out-of-time vintages, it tells whether the early indicators would have
raised the alarm before the 12-month target could be read.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from pdscore.impact import ImpactParams, profit
from pdscore.model import PDModel
from pdscore.performance import ever_rate, over_rate
from pdscore.provisions import ProvisionParams, summarize

#: Indicator name -> (kind, days past due, month on book). ``fpd30`` is read from its flag.
INDICATORS: dict[str, tuple[str, int, int]] = {
    "fpd30": ("fpd", 30, 2),
    "ever30_m3": ("ever", 30, 3),
    "ever30_m6": ("ever", 30, 6),
    "ever90_m6": ("ever", 90, 6),
    "ever90_m12": ("ever", 90, 12),
    "over90_m12": ("over", 90, 12),
}
SCENARIOS: tuple[str, ...] = ("before", "with the model", "bureau, same volume")


def indicator(frame: pl.DataFrame, name: str) -> float:
    kind, days, mob = INDICATORS[name]
    if frame.height == 0:
        return float("nan")
    if kind == "fpd":
        return float(frame["fpd30"].cast(pl.Float64).mean())  # type: ignore[arg-type]
    return ever_rate(frame, days, mob) if kind == "ever" else over_rate(frame, days, mob)


@dataclass(frozen=True)
class Policy:
    """The new policy: approve grades up to ``last_approved`` (inclusive)."""

    last_approved: str = "E"

    def pd_cutoff(self, model: PDModel) -> float:
        labels = model.scale.labels
        return model.scale.upper[labels.index(self.last_approved)]


def scenario_masks(
    booked: pl.DataFrame, model: PDModel, policy: Policy, dev: pl.DataFrame
) -> dict[str, np.ndarray]:
    """Which booked loans each scenario keeps. The bureau cut-off is set on development."""
    cut = policy.pd_cutoff(model)
    keep_model = model.pd(booked) < cut
    dev_share = float(np.mean(model.pd(dev) < cut))
    bureau_cut = float(np.quantile(dev["bureau_score"].to_numpy(), 1 - dev_share))
    return {
        "before": np.ones(booked.height, dtype=bool),
        "with the model": keep_model,
        "bureau, same volume": booked["bureau_score"].to_numpy() >= bureau_cut,
    }


def before_after(
    booked: pl.DataFrame,
    masks: dict[str, np.ndarray],
    oot_start: object,
    snapshot: pl.DataFrame,
    params: ImpactParams | None = None,
) -> pl.DataFrame:
    """Indicators, provision and simulated result of each scenario, by window."""
    p = params or ImpactParams()
    windows = {
        "development (in-sample)": (booked["vintage"] < oot_start).to_numpy(),
        "out of time": (booked["vintage"] >= oot_start).to_numpy(),
    }
    y = booked["bad_12m"].cast(pl.Int64).to_numpy()
    amount = booked["requested_amount"].to_numpy()
    ids = booked["application_id"]
    rows = []
    for window, in_window in windows.items():
        base_profit = profit(y[in_window], amount[in_window], np.ones(in_window.sum(), bool), p)
        for name in SCENARIOS:
            keep = masks[name] & in_window
            part = booked.filter(pl.Series(keep))
            snap = snapshot.filter(
                pl.col("application_id").is_in(ids.filter(pl.Series(keep)).to_list())
            )
            s = summarize(snap, ProvisionParams(p.lgd)) if snap.height else None
            res = profit(y[keep], amount[keep], np.ones(keep.sum(), bool), p)
            rows.append(
                {
                    "window": window,
                    "scenario": name,
                    "loans": part.height,
                    "kept": part.height / max(int(in_window.sum()), 1),
                    **{k: indicator(part, k) for k in INDICATORS},
                    "provision_rate": s.provision_rate if s else float("nan"),
                    "result_vs_before": res / base_profit - 1 if base_profit else float("nan"),
                }
            )
    return pl.DataFrame(rows)


def by_vintage(booked: pl.DataFrame, masks: dict[str, np.ndarray], name: str) -> pl.DataFrame:
    """One indicator per vintage and scenario (long format), for the chart."""
    rows = []
    for scenario in SCENARIOS:
        part = booked.filter(pl.Series(masks[scenario]))
        for (vintage,), g in part.sort("vintage").group_by(["vintage"], maintain_order=True):
            rows.append({"vintage": vintage, "scenario": scenario, "value": indicator(g, name)})
    return pl.DataFrame(rows)


def rate_card(dev_booked: pl.DataFrame, grades: list[str], labels: tuple[str, ...]) -> pl.DataFrame:
    """Observed indicators by grade on the development vintages."""
    frame = dev_booked.with_columns(pl.Series("grade", grades))
    rows = []
    for g in labels:
        part = frame.filter(pl.col("grade") == g)
        rows.append(
            {"grade": g, "loans": part.height, **{k: indicator(part, k) for k in INDICATORS}}
        )
    return pl.DataFrame(rows)


def expected(card: pl.DataFrame, grades: list[str], factor: float = 1.0) -> dict[str, float]:
    """Indicators expected for a cohort with this grade mix; ``factor`` scales the level."""
    mix = pl.DataFrame({"grade": grades}).group_by("grade").len()
    joined = card.join(mix, on="grade", how="inner")
    n = float(joined["len"].sum())
    return {
        k: min(float((joined[k].fill_nan(0.0) * joined["len"]).sum()) / n * factor, 1.0)
        for k in INDICATORS
    }


def band(rate: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """Tolerance band for an observed rate on ``n`` loans (normal approximation)."""
    half = z * float(np.sqrt(max(rate * (1 - rate), 1e-12) / max(n, 1)))
    return max(rate - half, 0.0), rate + half


def early_warning(
    booked: pl.DataFrame,
    grades: list[str],
    card: pl.DataFrame,
    keep: np.ndarray,
    names: tuple[str, ...] = ("fpd30", "ever30_m3", "ever30_m6", "ever90_m12"),
) -> pl.DataFrame:
    """Expected against observed, per vintage, for the loans the policy approves.

    ``readable_at`` is the month on book at which each indicator can first be read, so a
    breach of an early indicator is a warning months before the target matures.
    """
    frame = booked.with_columns(pl.Series("grade", grades)).filter(pl.Series(keep))
    rows = []
    for (vintage,), part in frame.sort("vintage").group_by(["vintage"], maintain_order=True):
        exp = expected(card, part["grade"].to_list())
        for k in names:
            obs = indicator(part, k)
            high = band(exp[k], part.height)[1]
            rows.append(
                {
                    "vintage": vintage,
                    "indicator": k,
                    "readable_at": INDICATORS[k][2],
                    "loans": part.height,
                    "expected": exp[k],
                    "observed": obs,
                    "upper_band": high,
                    "breach": obs > high,
                }
            )
    return pl.DataFrame(rows)


def warning_summary(ew: pl.DataFrame, target: str = "ever90_m12") -> pl.DataFrame:
    """Per vintage: whether the target breached its band, and the first month on book at
    which an *earlier* indicator did (the target itself is not a warning)."""
    first = (
        ew.filter(pl.col("breach") & (pl.col("indicator") != target))
        .group_by("vintage")
        .agg(
            pl.col("readable_at").min().alias("first_alarm_mob"),
            pl.col("indicator").sort_by("readable_at").first().alias("first_alarm"),
        )
    )
    hit = ew.filter(pl.col("indicator") == target).select(
        "vintage", pl.col("breach").alias("target_breach")
    )
    return hit.join(first, on="vintage", how="left").sort("vintage")


def early_read_factor(
    card: pl.DataFrame, frame: pl.DataFrame, grades: list[str], name: str = "ever30_m3"
) -> float:
    """Observed over expected for an early indicator: how far the level has moved."""
    exp = expected(card, grades)[name]
    return indicator(frame, name) / exp if exp else 1.0


@dataclass(frozen=True)
class PDVersion:
    name: str
    model: PDModel
    #: What the level is anchored to, in words.
    anchor: str
    #: Target mean PD used to set the level (on the anchoring sample).
    target: float


def pd_versions(
    model: PDModel,
    dev: pl.DataFrame,
    recent: pl.DataFrame,
    card: pl.DataFrame,
    matured_months: int = 12,
) -> list[PDVersion]:
    """Three levels for the same scorecard (Baranwal, 2026, for the first two):

    * **calibrated:** the development calibration, anchored to the average of the
      development vintages (long run, through the cycle);
    * **re-calibrated, matured data:** only the intercept moves, to the default rate of
      the last ``matured_months`` development vintages, the newest ones whose 12-month
      target has matured;
    * **re-calibrated, early read:** the intercept moves so that the mean PD of the
      ``recent`` vintages rises in line with their Ever30 at MOB 3, observed over
      expected. It can be read three months after booking instead of twelve.

    Variables, points and slope never change: changing them is a redevelopment.
    """
    from pdscore.model import recalibrate

    vintages = sorted(dev["vintage"].unique().to_list())
    window = dev.filter(pl.col("vintage").is_in(vintages[-matured_months:]))
    matured = float(window["bad_12m"].cast(pl.Float64).mean())  # type: ignore[arg-type]
    grades = model.predict(recent)["grade"].to_list()
    factor = early_read_factor(card, recent, grades)
    early_target = min(float(np.mean(model.pd(recent))) * factor, 0.95)
    return [
        PDVersion("calibrated", model, "all development vintages", float("nan")),
        PDVersion(
            "re-calibrated, matured data",
            recalibrate(model, window, matured),
            f"last {matured_months} matured vintages",
            matured,
        ),
        PDVersion(
            "re-calibrated, early read",
            recalibrate(model, recent, early_target),
            f"Ever30 MOB 3 at {factor:.2f}x expected",
            early_target,
        ),
    ]


def version_check(
    versions: list[PDVersion],
    frame: pl.DataFrame,
    booked: pl.DataFrame,
    roll: np.ndarray,
    params: ImpactParams | None = None,
) -> pl.DataFrame:
    """Each PD level against what ``frame`` (the out-of-time vintages) went on to show:
    mean PD, observed rate, grades passing the Jeffreys test, provision and expected loss.
    """
    from pdscore.provisions import portfolio_snapshot
    from pdscore.validation import calibration_table

    p = params or ImpactParams()
    y = frame["bad_12m"].cast(pl.Int64).to_numpy()
    rows = []
    for v in versions:
        pd = v.model.pd(frame)
        cal = calibration_table(
            pl.Series(v.model.scale.grade(pd).tolist(), dtype=pl.String),
            pd,
            y,
            order=v.model.scale.labels,
        )
        snap = portfolio_snapshot(booked, v.model.pd(booked), roll, params=ProvisionParams(p.lgd))
        s = summarize(snap, ProvisionParams(p.lgd))
        rows.append(
            {
                "version": v.name,
                "anchor": v.anchor,
                "intercept_shift": v.model.calibration.intercept
                - versions[0].model.calibration.intercept,
                "mean_pd": float(np.mean(pd)),
                "observed": float(np.mean(y)),
                "grades_passing": int(cal["passes"].sum()),
                "grades": cal.height,
                "provision_rate": s.provision_rate,
                "expected_loss": float(np.mean(pd)) * p.lgd,
            }
        )
    return pl.DataFrame(rows)


def expectation_table(
    card: pl.DataFrame, grades: list[str], monthly_loans: int, factor: float = 1.0
) -> pl.DataFrame:
    """Indicators the next vintages should show with this grade mix, and the alert level
    (upper band for one month of volume). ``factor`` moves the level, as the early read."""
    base = expected(card, grades)
    moved = expected(card, grades, factor)
    rows = []
    for k in INDICATORS:
        rows.append(
            {
                "indicator": k,
                "readable_at_mob": INDICATORS[k][2],
                "expected": base[k],
                "alert_above": band(base[k], monthly_loans)[1],
                "expected_now": moved[k],
            }
        )
    return pl.DataFrame(rows)
