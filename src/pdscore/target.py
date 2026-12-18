"""Population and target: who enters the model and what counts as a bad.

The target is a decision, taken before any variable is binned, and it is the first thing a
validator asks about. This module puts the evidence for it in one place:

* **Population funnel:** applications, approved by the legacy policy, booked, and with the
  whole performance window observed. Only booked loans have an outcome; declined and
  not-taken-up applicants are excluded (no reject inference).
* **Point of no return:** of the loans that first reached 30, 60 or 90 days past due by
  month on book 6, how many went on to 90+ by month 12, and how many were current again at
  month 12. The bad threshold should sit where few loans come back.
* **Maturity:** the 90+ rate month by month and the monthly hazard of a first 90+. A short
  window misses bads that are still to come; a long one leaves the latest vintages out of
  development.
* **Alternative definitions:** the scorecard refitted on each candidate target, its bad
  rate, how many bads train holds, the out-of-time Gini on its own target and on the chosen
  one, and how far its bads overlap with the chosen target's.
* **Indeterminates:** loans that reached 30+ but never 90+. The classic choice is to leave
  them out of development; refitting without them shows what that does to the Gini and to
  the level of the PD.

On the synthetic data the timing of default, the roll rates and the cures are assumptions of
the generator, so these numbers illustrate the method. On a real portfolio they are what
decides the definition.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import polars as pl

from pdscore.data import DPD_COLUMNS, PERFORMANCE_MONTHS, Split
from pdscore.decisions import DecisionLog
from pdscore.model import build_model
from pdscore.performance import THRESHOLDS
from pdscore.validation import gini

#: The chosen target, as the ever-90 flag at month 12.
CHOSEN = "ever90_m12"

#: Candidate targets: name -> (kind, days past due, month on book).
TARGETS: dict[str, tuple[str, int, int]] = {
    "ever30_m12": ("ever", 30, 12),
    "ever60_m12": ("ever", 60, 12),
    "ever90_m6": ("ever", 90, 6),
    "ever90_m9": ("ever", 90, 9),
    CHOSEN: ("ever", 90, 12),
    "over90_m12": ("over", 90, 12),
}


def target_expr(kind: str, days: int, mob: int) -> pl.Expr:
    """Polars expression for an ever or over flag read from the monthly buckets."""
    b = THRESHOLDS[days]
    if kind == "ever":
        return pl.max_horizontal(DPD_COLUMNS[:mob]) >= b
    return pl.col(DPD_COLUMNS[mob - 1]) >= b


def add_targets(frame: pl.DataFrame) -> pl.DataFrame:
    """Booked loans with one boolean column per candidate target and the indeterminate flag."""
    out = frame.filter(pl.col("booked")) if "booked" in frame.columns else frame
    out = out.with_columns(*(target_expr(*spec).alias(name) for name, spec in TARGETS.items()))
    return out.with_columns(
        (target_expr("ever", 30, PERFORMANCE_MONTHS) & ~pl.col(CHOSEN)).alias("indeterminate")
    )


def population_funnel(data: pl.DataFrame, oot_start: date) -> pl.DataFrame:
    """From applications to the modeling population, with the reason each step drops rows."""
    n = data.height
    approved = data.filter(pl.col("approved_legacy"))
    booked = data.filter(pl.col("booked"))
    observed = booked.filter(pl.all_horizontal(pl.col(c).is_not_null() for c in DPD_COLUMNS))
    dev = observed.filter(pl.col("vintage") < pl.lit(oot_start))
    steps = [
        ("applications", n, "everyone who applied"),
        ("approved by the legacy policy", approved.height, "declined: no loan, no outcome"),
        ("booked", booked.height, "approved but not taken up: no outcome"),
        (
            f"{PERFORMANCE_MONTHS} months observed",
            observed.height,
            "a loan enters only with its whole window",
        ),
        ("development vintages", dev.height, "the rest is held out of time"),
    ]
    return pl.DataFrame(
        {
            "step": [s[0] for s in steps],
            "rows": [s[1] for s in steps],
            "share_of_applications": [s[1] / n for s in steps],
            "why_rows_leave": [s[2] for s in steps],
        }
    )


def point_of_no_return(booked: pl.DataFrame, by_mob: int = 6) -> pl.DataFrame:
    """Of the loans that first reached each threshold by ``by_mob``, the share that reached
    90+ by month 12 and the share current again at month 12."""
    p = booked.select(DPD_COLUMNS).to_numpy().astype(np.int64)
    ever90 = (p >= THRESHOLDS[90]).any(axis=1)
    current_end = p[:, -1] == 0
    rows = []
    for days, b in THRESHOLDS.items():
        reached = (p[:, :by_mob] >= b).any(axis=1)
        k = int(reached.sum())
        rows.append(
            {
                "threshold": f"{days}+ days",
                "loans_reaching_by_mob": k,
                "share_of_booked": k / len(p) if len(p) else float("nan"),
                "went_on_to_90": float(ever90[reached].mean()) if k else float("nan"),
                "current_at_mob12": float(current_end[reached].mean()) if k else float("nan"),
            }
        )
    return pl.DataFrame(rows)


def maturity(booked: pl.DataFrame) -> pl.DataFrame:
    """Ever 90 by month on book, the share of the 12-month bads already seen, and the
    monthly hazard of a first 90+ among loans not yet bad."""
    p = booked.select(DPD_COLUMNS).to_numpy().astype(np.int64)
    hit = p >= THRESHOLDS[90]
    ever = np.maximum.accumulate(hit, axis=1)
    total = ever[:, -1].sum()
    rows = []
    for k in range(PERFORMANCE_MONTHS):
        before = ever[:, k - 1] if k else np.zeros(len(p), dtype=bool)
        new = ever[:, k] & ~before
        at_risk = int((~before).sum())
        rows.append(
            {
                "mob": k + 1,
                "ever90": float(ever[:, k].mean()),
                "share_of_12m_bads": float(ever[:, k].sum() / total) if total else float("nan"),
                "monthly_hazard": float(new.sum() / at_risk) if at_risk else float("nan"),
            }
        )
    return pl.DataFrame(rows)


def _y(frame: pl.DataFrame, name: str) -> np.ndarray:
    return frame[name].cast(pl.Int64).to_numpy()


def _with_targets(split: Split) -> Split:
    return Split(add_targets(split.train), add_targets(split.test), add_targets(split.oot))


def compare_targets(split: Split) -> pl.DataFrame:
    """The scorecard refitted on every candidate target, measured out of time."""
    s = _with_targets(split)
    dev = pl.concat([s.train, s.test])
    chosen_bad = dev[CHOSEN].to_numpy()
    y_oot = _y(s.oot, CHOSEN)
    rows = []
    for name, (kind, days, mob) in TARGETS.items():
        model = build_model(s, DecisionLog(), target=name)
        pd_oot = model.pd(s.oot)
        flag = dev[name].to_numpy()
        rows.append(
            {
                "target": name,
                "definition": f"{kind} {days}+ by MOB {mob}",
                "bad_rate_dev": float(flag.mean()),
                "bads_in_train": int(s.train[name].sum()),
                "variables": len(model.scorecard.features),
                "gini_oot_own": gini(_y(s.oot, name), pd_oot),
                "gini_oot_chosen": gini(y_oot, pd_oot),
                "captures_chosen_bads": float((flag & chosen_bad).sum() / chosen_bad.sum()),
                "bads_also_chosen": float((flag & chosen_bad).sum() / max(flag.sum(), 1)),
            }
        )
    return pl.DataFrame(rows)


@dataclass(frozen=True)
class IndeterminateTest:
    """The scorecard with indeterminates kept as goods against one fitted without them."""

    share_dev: float
    current_at_mob12: float
    #: Out-of-time Gini on all booked loans: kept as goods, and excluded from development.
    gini_kept: float
    gini_excluded: float
    #: Out-of-time Gini of the model fitted without them, measured without them too.
    gini_excluded_flattered: float
    #: Mean PD over the observed bad rate on every development loan, for each model.
    level_kept: float
    level_excluded: float


def indeterminate_test(split: Split) -> IndeterminateTest:
    s = _with_targets(split)
    dev = pl.concat([s.train, s.test])
    ind = dev.filter(pl.col("indeterminate"))
    kept = build_model(s, DecisionLog(), target=CHOSEN)
    clean = Split(
        s.train.filter(~pl.col("indeterminate")),
        s.test.filter(~pl.col("indeterminate")),
        s.oot,
    )
    excluded = build_model(clean, DecisionLog(), target=CHOSEN)
    y = _y(s.oot, CHOSEN)
    pd_kept, pd_excl = kept.pd(s.oot), excluded.pd(s.oot)
    det = ~s.oot["indeterminate"].to_numpy()
    dev_rate = float(dev[CHOSEN].to_numpy().mean())
    return IndeterminateTest(
        share_dev=ind.height / dev.height,
        current_at_mob12=float((ind[DPD_COLUMNS[-1]] == 0).to_numpy().mean())
        if ind.height
        else 0.0,
        gini_kept=gini(y, pd_kept),
        gini_excluded=gini(y, pd_excl),
        gini_excluded_flattered=gini(y[det], pd_excl[det]),
        level_kept=float(kept.pd(dev).mean()) / dev_rate,
        level_excluded=float(excluded.pd(dev).mean()) / dev_rate,
    )


@dataclass(frozen=True)
class TargetStudy:
    funnel: pl.DataFrame
    no_return: pl.DataFrame
    maturity: pl.DataFrame
    comparison: pl.DataFrame
    indeterminates: IndeterminateTest


def target_study(data: pl.DataFrame, split: Split) -> TargetStudy:
    """Every piece of evidence for the target, on the development vintages."""
    oot_start = split.oot["vintage"].min()
    assert isinstance(oot_start, date)
    dev = pl.concat([split.train, split.test])
    return TargetStudy(
        funnel=population_funnel(data, oot_start),
        no_return=point_of_no_return(dev),
        maturity=maturity(dev),
        comparison=compare_targets(split),
        indeterminates=indeterminate_test(split),
    )
