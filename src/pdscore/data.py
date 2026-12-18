"""Synthetic personal-loan applications, month by month.

Nothing here comes from a real lender. Each applicant gets a latent credit quality; bureau,
registry and income signals are drawn from it with noise, and a 12-month default flag is
drawn from a known probability (``true_pd``). Three things make the data behave like a real
portfolio instead of a textbook example:

* **Vintages and drift.** Applications arrive over 24 monthly vintages. The digital channel
  grows, the applicant mix gets slightly riskier and a macro factor moves the default level,
  with a downturn in the last months. A model fitted on the early vintages has to face that
  in the out-of-time window.
* **Selection.** Outcomes exist only for loans the legacy policy approved and that were
  booked, so the model is fitted on a selected population, as in real life.
* **A known truth.** Because the data are synthetic, ``true_pd`` is known for every
  applicant. It is never used to fit anything; it is kept only to measure how far the
  estimated PD lands from the real level, which no real dataset allows.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import polars as pl

EMPLOYMENT: tuple[str, ...] = ("salaried", "public_servant", "self_employed", "retired")
_EMPLOYMENT_SHARE = (0.52, 0.10, 0.26, 0.12)
_EMPLOYMENT_RISK = (0.00, -0.45, 0.30, -0.20)
_EMPLOYMENT_INCOME = (3_400.0, 6_200.0, 3_900.0, 2_900.0)  # median monthly income (BRL)

CHANNELS: tuple[str, ...] = ("branch", "partner", "digital")
_CHANNEL_RISK = (-0.10, 0.05, 0.20)

HOUSING: tuple[str, ...] = ("owner", "renter", "family")
_HOUSING_SHARE = (0.40, 0.35, 0.25)
_HOUSING_RISK = (-0.15, 0.10, 0.05)

TERMS: tuple[int, ...] = (12, 24, 36, 48)

#: Columns a model may use. Everything else is an identifier, a decision or an outcome.
FEATURES: tuple[str, ...] = (
    "employment",
    "channel",
    "housing",
    "monthly_income",
    "months_at_job",
    "credit_history_months",
    "bureau_score",
    "revolving_utilization",
    "inquiries_90d",
    "active_loans",
    "registry_past_due_ratio",
    "negative_records",
    "debt_to_income",
    "requested_amount",
    "term_months",
)

#: Columns that only a synthetic dataset has. Never use them as features.
ORACLE: tuple[str, ...] = ("true_pd",)

#: Delinquency buckets at each month end, by days past due. ``dpd_m1`` to ``dpd_m12`` hold
#: the bucket index (0 to 4) of each booked loan in its first 12 months on book.
BUCKETS: tuple[str, ...] = ("current", "1-30", "31-60", "61-90", "90+")
PERFORMANCE_MONTHS = 12
DPD_COLUMNS: tuple[str, ...] = tuple(f"dpd_m{k}" for k in range(1, PERFORMANCE_MONTHS + 1))

# Monthly moves of a delinquent loan that does not reach 90+ (rows: from 1-30, 31-60, 61-90;
# columns: to current, 1-30, 31-60, 61-90). Loans that do default follow a forced path.
_DELINQUENT_MOVES = np.array(
    [
        [0.50, 0.20, 0.30, 0.00],
        [0.35, 0.15, 0.15, 0.35],
        [0.50, 0.20, 0.15, 0.15],
    ]
)
_CURE_FROM_90 = 0.04  # monthly chance a 90+ loan is brought current (payment or renegotiation)


@dataclass(frozen=True)
class LegacyPolicy:
    """The policy that decided the applications: a bureau cut-off and two knock-outs."""

    min_bureau_score: int = 380
    max_negative_records: int = 0
    max_debt_to_income: float = 0.50


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return np.asarray(1.0 / (1.0 + np.exp(-x)), dtype=np.float64)


def _add_months(start: date, k: int) -> date:
    y, m = divmod(start.month - 1 + k, 12)
    return date(start.year + y, m + 1, 1)


def delinquency_paths(
    bad: np.ndarray, mob_bad: np.ndarray, true_pd: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Bucket of every loan at the end of months on book 1 to 12.

    A current loan misses an installment with a monthly chance that grows with its PD; a late
    loan then cures, stays or rolls one bucket. Loans flagged ``bad`` walk 1-30, 31-60, 61-90
    and reach 90+ exactly at ``mob_bad``; a few 90+ loans are later brought current, so the
    over-90 rate at month 12 sits below the ever-90 rate.
    """
    n = len(bad)
    enter = np.clip(true_pd / 8.0, 0.002, 0.08)
    cum = np.cumsum(_DELINQUENT_MOVES, axis=1)
    state = np.zeros(n, dtype=np.int8)
    paths = np.zeros((n, PERFORMANCE_MONTHS), dtype=np.int8)
    start = mob_bad - 3  # month on book of the first missed installment, for bad loans
    for t in range(PERFORMANCE_MONTHS):
        mob = t + 1
        u = rng.random(n)
        new = state.copy()
        new[(state == 0) & (u < enter)] = 1
        for s in (1, 2, 3):
            idx = state == s
            new[idx] = np.minimum(np.searchsorted(cum[s - 1], u[idx], side="right"), 3).astype(
                np.int8
            )
        in90 = state == 4
        new[in90] = np.where(u[in90] < _CURE_FROM_90, 0, 4)
        new[bad & (mob == start - 1)] = 0
        on_path = bad & (mob >= start) & (mob <= mob_bad)
        new[on_path] = (mob - start[on_path] + 1).astype(np.int8)
        state = new
        paths[:, t] = state
    return paths


def macro_factor(month_index: np.ndarray, months: int) -> np.ndarray:
    """Shift in log-odds of default by vintage: a mild cycle plus a downturn at the end."""
    t = month_index.astype(np.float64)
    cycle = 0.15 * np.sin(2 * np.pi * t / 24.0)
    downturn_start = months - 6
    downturn = 0.45 * np.clip((t - downturn_start + 1) / 6.0, 0.0, 1.0)
    return np.asarray(cycle + downturn, dtype=np.float64)


@dataclass(frozen=True)
class Latent:
    """What the generator knows and the applications table does not show.

    Kept so the raw bureau history (:mod:`pdscore.history`) can be drawn from the same
    applicants: ``z`` is the latent quality and ``shock`` the part of the default log-odds
    that the application snapshot does not explain.
    """

    z: np.ndarray
    shock: np.ndarray
    month: np.ndarray
    channel: np.ndarray
    thin: np.ndarray
    utilization: np.ndarray
    inquiries_90d: np.ndarray
    bad: np.ndarray
    booked: np.ndarray
    start: date
    months: int


def _draw(
    n: int,
    seed: int,
    start: date,
    months: int,
    policy: LegacyPolicy | None,
) -> tuple[pl.DataFrame, Latent]:
    """Draw ``n`` applications spread over ``months`` monthly vintages.

    Outcomes are filled only where ``booked`` is true. ``bad_12m`` means the loan reached 90+
    days past due within its first 12 months on book (ever 90 at month 12), ``mob_bad`` is the
    month on book when that happened, ``fpd30`` flags a first payment default, and
    ``dpd_m1`` to ``dpd_m12`` hold the delinquency bucket at each month end (see ``BUCKETS``).
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if months < 12:
        raise ValueError("months must be at least 12")
    rng = np.random.default_rng(seed)
    pol = policy or LegacyPolicy()

    month = np.sort(rng.integers(0, months, n))
    progress = month / (months - 1)

    # Mix drift: the digital channel grows from 20% to 50% of applications.
    digital_share = 0.20 + 0.30 * progress
    u = rng.random(n)
    chan = np.where(u < digital_share, 2, np.where(u < digital_share + 0.45, 1, 0))
    z = rng.normal(-0.12 * progress - 0.10 * (chan == 2), 1.0)  # latent quality, higher is better

    emp = rng.choice(len(EMPLOYMENT), size=n, p=_EMPLOYMENT_SHARE)
    housing = rng.choice(len(HOUSING), size=n, p=_HOUSING_SHARE)

    income = np.round(np.take(_EMPLOYMENT_INCOME, emp) * rng.lognormal(0.12 * z, 0.55), -1).clip(
        1_200.0, 60_000.0
    )
    months_at_job = np.where(
        emp == 3,
        np.nan,
        np.clip(np.round(rng.lognormal(np.log(30) + 0.20 * z, 0.9)), 0, 480),
    )

    thin = rng.random(n) < _sigmoid(-1.6 - 0.5 * z + 0.4 * (chan == 2))
    history = np.where(
        thin, np.nan, np.clip(np.round(rng.lognormal(np.log(70) + 0.15 * z, 0.7)), 3, 480)
    )
    bureau = np.clip(
        np.round(540 + 120 * z + rng.normal(0, np.where(thin, 110, 80))), 0, 1000
    ).astype(np.int64)

    has_card = ~thin & (rng.random(n) < 0.80)
    utilization = np.where(
        has_card, np.clip(rng.beta(1.6, 2.4, n) * np.exp(-0.35 * z), 0.0, 1.5), np.nan
    )
    inquiries = rng.poisson(np.exp(0.6 - 0.30 * z + 0.25 * (chan == 2)))
    active_loans = rng.poisson(np.exp(0.3 - 0.15 * z)) * (~thin)
    past_due = np.where(
        thin, np.nan, np.where(rng.random(n) < _sigmoid(-2.2 - 1.0 * z), rng.beta(1.3, 5.0, n), 0.0)
    )
    negatives = rng.poisson(np.exp(-2.4 - 1.0 * z))

    term = np.take(TERMS, rng.choice(len(TERMS), size=n, p=(0.20, 0.35, 0.30, 0.15)))
    requested = np.round(
        income * rng.lognormal(np.log(2.6), 0.55, n) * (term / 24.0) ** 0.5, -2
    ).clip(1_000.0, 150_000.0)
    monthly_rate = 0.035
    installment = requested * monthly_rate / (1 - (1 + monthly_rate) ** (-term))
    existing = income * np.clip(rng.gamma(1.8, 0.07, n) * np.exp(-0.20 * z), 0.0, 0.8)
    dti = np.round((existing + installment) / income, 4)

    # Ground truth. Mostly additive in the features (as a scorecard assumes), plus a
    # U-shaped utilization effect, one interaction and an unexplained shock.
    util_filled = np.nan_to_num(utilization, nan=0.35)
    logit = (
        -3.05
        - 0.80 * z
        + np.take(_EMPLOYMENT_RISK, emp)
        + np.take(_CHANNEL_RISK, chan)
        + np.take(_HOUSING_RISK, housing)
        + 0.35 * thin
        + 0.90 * (util_filled - 0.45) ** 2
        + 0.08 * np.minimum(inquiries, 8)
        + 0.40 * np.minimum(negatives, 3)
        + 1.60 * np.clip(dti - 0.30, 0.0, None)
        + 0.60 * np.clip(dti - 0.30, 0.0, None) * (emp == 2)
        + 0.25 * (np.nan_to_num(months_at_job, nan=60.0) < 6)
        + 0.10 * (term >= 36)
        + macro_factor(month, months)
    )
    shock = rng.normal(0.0, 0.55, n)  # risk the application snapshot does not explain
    true_pd = _sigmoid(logit + shock)
    bad = rng.random(n) < true_pd
    # Month on book when the loan first reached 90 days past due (earliest is month 4).
    mob_weights = 0.85 ** np.arange(9)
    mob_bad = np.where(bad, 4 + rng.choice(9, size=n, p=mob_weights / mob_weights.sum()), 0)
    paths = delinquency_paths(bad, mob_bad, true_pd, np.random.default_rng([seed, 1]))
    # First payment default: the first installment is still unpaid at 31+ days past due.
    fpd30 = (paths[:, 0] >= 1) & (paths[:, 1] >= 2)

    approved = (
        (bureau >= pol.min_bureau_score)
        & (negatives <= pol.max_negative_records)
        & (dti <= pol.max_debt_to_income)
    )
    booked = approved & (rng.random(n) < _sigmoid(1.0 - 0.25 * z + 0.3 * (chan == 1)))

    vintages = [_add_months(start, int(k)) for k in range(months)]
    frame = pl.DataFrame(
        {
            "application_id": [f"APP-{i:06d}" for i in range(1, n + 1)],
            "vintage": [vintages[int(k)] for k in month],
            "employment": np.take(EMPLOYMENT, emp),
            "channel": np.take(CHANNELS, chan),
            "housing": np.take(HOUSING, housing),
            "monthly_income": income,
            "months_at_job": months_at_job,
            "credit_history_months": history,
            "bureau_score": bureau,
            "revolving_utilization": np.round(utilization, 4),
            "inquiries_90d": inquiries,
            "active_loans": active_loans.astype(np.int64),
            "registry_past_due_ratio": np.round(past_due, 4),
            "negative_records": negatives,
            "debt_to_income": dti,
            "requested_amount": requested,
            "term_months": term,
            "approved_legacy": approved,
            "booked": booked,
            "true_pd": np.round(true_pd, 6),
        },
        nan_to_null=True,
    )
    outcome = pl.col("booked")
    out = frame.with_columns(
        *(
            pl.when(outcome).then(pl.Series(paths[:, k])).otherwise(None).cast(pl.Int8).alias(c)
            for k, c in enumerate(DPD_COLUMNS)
        ),
        pl.when(outcome).then(pl.Series(bad)).otherwise(None).alias("bad_12m"),
        pl.when(outcome).then(pl.Series(fpd30)).otherwise(None).alias("fpd30"),
        pl.when(outcome & pl.Series(bad))
        .then(pl.Series(mob_bad))
        .otherwise(None)
        .cast(pl.Int64)
        .alias("mob_bad"),
    )
    latent = Latent(
        z=z,
        shock=shock,
        month=month,
        channel=chan,
        thin=thin,
        utilization=utilization,
        inquiries_90d=inquiries,
        bad=bad,
        booked=booked,
        start=start,
        months=months,
    )
    return out, latent


def generate_applications(
    n: int = 72_000,
    seed: int = 42,
    start: date = date(2023, 1, 1),
    months: int = 24,
    policy: LegacyPolicy | None = None,
) -> pl.DataFrame:
    """Draw ``n`` applications spread over ``months`` monthly vintages.

    Outcomes are filled only where ``booked`` is true. ``bad_12m`` means the loan reached 90+
    days past due within its first 12 months on book (ever 90 at month 12), ``mob_bad`` is the
    month on book when that happened, ``fpd30`` flags a first payment default, and
    ``dpd_m1`` to ``dpd_m12`` hold the delinquency bucket at each month end (see ``BUCKETS``).
    The raw bureau history behind some of these variables comes from
    :func:`pdscore.history.generate_history` with the same ``n`` and ``seed``.
    """
    return _draw(n, seed, start, months, policy)[0]


@dataclass(frozen=True)
class Split:
    """Development and out-of-time samples of booked loans."""

    train: pl.DataFrame
    test: pl.DataFrame
    oot: pl.DataFrame


def split_samples(
    frame: pl.DataFrame, oot_months: int = 6, test_share: float = 0.30, seed: int = 7
) -> Split:
    """Last ``oot_months`` vintages are out-of-time; the rest is split at random.

    Only booked loans (with an observed outcome) enter the samples.
    """
    booked = frame.filter(pl.col("booked"))
    vintages = sorted(booked["vintage"].unique().to_list())
    if len(vintages) <= oot_months:
        raise ValueError("not enough vintages for the out-of-time window")
    cut = vintages[-oot_months]
    dev = booked.filter(pl.col("vintage") < cut)
    oot = booked.filter(pl.col("vintage") >= cut)
    rng = np.random.default_rng(seed)
    is_test = rng.random(dev.height) < test_share
    return Split(
        train=dev.filter(pl.Series(~is_test)),
        test=dev.filter(pl.Series(is_test)),
        oot=oot,
    )
