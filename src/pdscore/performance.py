"""Portfolio performance metrics a credit team reads every month.

Definitions, all on booked loans and by month on book (MOB):

* **Ever X at MOB k:** share of loans that were more than X days past due at any month end
  up to MOB k. Ever 90 at MOB 12 is the model's target.
* **Over X at MOB k:** share of loans that are more than X days past due at the end of MOB k.
  It is a photograph: loans that cured leave it, so over is at most ever.
* **FPD 30:** first payment default, the first installment still unpaid at 31+ days.
* **Roll rate:** share of loans in one delinquency bucket that move to each bucket the next
  month. Read as a Markov chain, the matrix projects the portfolio forward.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from pdscore.data import BUCKETS, DPD_COLUMNS, PERFORMANCE_MONTHS

#: Bucket index from which a loan counts as more than 30, 60 and 90 days past due.
THRESHOLDS: dict[int, int] = {30: 2, 60: 3, 90: 4}


def _paths(frame: pl.DataFrame) -> np.ndarray:
    booked = frame.filter(pl.col("booked")) if "booked" in frame.columns else frame
    return booked.select(DPD_COLUMNS).to_numpy().astype(np.int64)


def _check(days: int, mob: int) -> int:
    if days not in THRESHOLDS:
        raise ValueError(f"days must be one of {sorted(THRESHOLDS)}")
    if not 1 <= mob <= PERFORMANCE_MONTHS:
        raise ValueError(f"mob must be between 1 and {PERFORMANCE_MONTHS}")
    return THRESHOLDS[days]


def ever_rate(frame: pl.DataFrame, days: int, mob: int) -> float:
    """Share of booked loans more than ``days`` past due at any month end up to ``mob``."""
    b = _check(days, mob)
    p = _paths(frame)
    return float((p[:, :mob] >= b).any(axis=1).mean()) if len(p) else float("nan")


def over_rate(frame: pl.DataFrame, days: int, mob: int) -> float:
    """Share of booked loans more than ``days`` past due at the end of ``mob``."""
    b = _check(days, mob)
    p = _paths(frame)
    return float((p[:, mob - 1] >= b).mean()) if len(p) else float("nan")


def vintage_table(frame: pl.DataFrame) -> pl.DataFrame:
    """The monthly vintage report: early and mature delinquency, one row per vintage."""
    booked = frame.filter(pl.col("booked"))
    rows = []
    for (vintage,), part in booked.sort("vintage").group_by(["vintage"], maintain_order=True):
        rows.append(
            {
                "vintage": vintage,
                "loans": part.height,
                "fpd30": float(part["fpd30"].cast(pl.Float64).mean()),  # type: ignore[arg-type]
                "ever30_m3": ever_rate(part, 30, 3),
                "ever30_m6": ever_rate(part, 30, 6),
                "ever90_m6": ever_rate(part, 90, 6),
                "ever90_m12": ever_rate(part, 90, 12),
                "over90_m12": over_rate(part, 90, 12),
            }
        )
    return pl.DataFrame(rows)


def performance_curves(frame: pl.DataFrame) -> pl.DataFrame:
    """Ever 30, ever 90 and over 90 by vintage and month on book (long format)."""
    booked = frame.filter(pl.col("booked"))
    rows = []
    for (vintage,), part in booked.sort("vintage").group_by(["vintage"], maintain_order=True):
        p = _paths(part)
        for mob in range(1, PERFORMANCE_MONTHS + 1):
            rows.append(
                {
                    "vintage": vintage,
                    "mob": mob,
                    "ever30": float((p[:, :mob] >= 2).any(axis=1).mean()),
                    "ever90": float((p[:, :mob] >= 4).any(axis=1).mean()),
                    "over90": float((p[:, mob - 1] >= 4).mean()),
                }
            )
    return pl.DataFrame(rows)


def transition_counts(frame: pl.DataFrame) -> np.ndarray:
    """Counts of month-to-month moves between buckets (5 x 5), starting current at MOB 0."""
    p = _paths(frame)
    k = len(BUCKETS)
    full = np.concatenate([np.zeros((len(p), 1), dtype=np.int64), p], axis=1)
    counts = np.zeros((k, k), dtype=np.int64)
    np.add.at(counts, (full[:, :-1].ravel(), full[:, 1:].ravel()), 1)
    return counts


def roll_rate_matrix(frame: pl.DataFrame) -> np.ndarray:
    """Row-normalised transition matrix: ``m[i, j]`` = share of bucket ``i`` moving to ``j``."""
    counts = transition_counts(frame).astype(np.float64)
    totals = counts.sum(axis=1, keepdims=True)
    return np.divide(counts, totals, out=np.zeros_like(counts), where=totals > 0)


def roll_rate_table(matrix: np.ndarray) -> pl.DataFrame:
    """The matrix as a table, one row per starting bucket."""
    return pl.DataFrame({"from": list(BUCKETS)}).with_columns(
        pl.Series(to, matrix[:, j]) for j, to in enumerate(BUCKETS)
    )


def project(matrix: np.ndarray, start: np.ndarray, months: int) -> np.ndarray:
    """Bucket distribution after ``months`` steps of the Markov chain."""
    return np.asarray(start @ np.linalg.matrix_power(matrix, months), dtype=np.float64)


def default_probability(matrix: np.ndarray, bucket: int, months: int) -> float:
    """Chance of reaching 90+ within ``months`` from ``bucket``, with 90+ made absorbing."""
    m = matrix.copy()
    m[-1] = 0.0
    m[-1, -1] = 1.0
    start = np.zeros(len(m))
    start[bucket] = 1.0
    return float(project(m, start, max(months, 0))[-1])


@dataclass(frozen=True)
class RollBacktest:
    sample: str
    start_mob: int
    projected_over90: float
    observed_over90: float


def roll_backtest(
    dev: pl.DataFrame, samples: dict[str, pl.DataFrame], start_mob: int = 3
) -> list[RollBacktest]:
    """Project over 90 at MOB 12 from the bucket mix at ``start_mob`` with the development
    matrix, and compare with what each sample actually showed."""
    m = roll_rate_matrix(dev)
    out = []
    for name, frame in samples.items():
        p = _paths(frame)
        start = np.bincount(p[:, start_mob - 1], minlength=len(BUCKETS)) / len(p)
        proj = project(m, start, PERFORMANCE_MONTHS - start_mob)
        out.append(RollBacktest(name, start_mob, float(proj[-1]), float((p[:, -1] == 4).mean())))
    return out
