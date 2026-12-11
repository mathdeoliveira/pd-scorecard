"""Expected-loss provisions (PDD) by stage, in the spirit of IFRS 9 and CMN Resolution 4,966.

A deliberately simple version, to show how the PD feeds the provision:

* **Stage 1** (up to 30 days past due): 12-month expected loss, with the model's PD.
* **Stage 2** (31 to 90 days past due, the regulation's presumption of a significant
  increase in credit risk): lifetime expected loss. The PD is the chance of reaching 90+
  before the loan ends, from the roll-rate matrix.
* **Stage 3** (more than 90 days past due): credit-impaired, PD = 1.

Expected loss = PD x LGD x exposure, with the exposure equal to the outstanding principal
of a fixed-installment (Price) loan, counting unpaid installments as still owed. Not
modelled: discounting, forward-looking scenarios, the regulatory minimum provisions for
stage 3, write-offs and renegotiated loans. Synthetic data, illustrative parameters.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import polars as pl

from pdscore.data import DPD_COLUMNS, PERFORMANCE_MONTHS
from pdscore.performance import default_probability

STAGE_OF_BUCKET = np.array([1, 1, 2, 2, 3])


@dataclass(frozen=True)
class ProvisionParams:
    lgd: float = 0.60
    monthly_rate: float = 0.035  # illustrative, made up; the same rate the generator uses


def outstanding_balance(
    amount: np.ndarray, term: np.ndarray, rate: float, paid: np.ndarray
) -> np.ndarray:
    """Principal still owed on a Price loan after ``paid`` installments."""
    g = 1.0 + rate
    paid = np.clip(paid, 0, term)
    return np.asarray(amount * (g**term - g**paid) / (g**term - 1.0), dtype=np.float64)


def _months_between(a: date, b: date) -> int:
    return (b.year - a.year) * 12 + b.month - a.month


def portfolio_snapshot(
    frame: pl.DataFrame,
    pd_12m: np.ndarray,
    matrix: np.ndarray,
    reporting: date | None = None,
    params: ProvisionParams | None = None,
) -> pl.DataFrame:
    """Every booked loan still on the books at the end of the ``reporting`` month.

    ``frame`` holds booked loans and ``pd_12m`` their 12-month PD from the model. Only loans
    between 1 and 12 months on book are kept: their delinquency is observed.
    """
    p = params or ProvisionParams()
    last = reporting or frame["vintage"].max()
    assert isinstance(last, date)
    mob = np.array([_months_between(v, last) + 1 for v in frame["vintage"].to_list()])
    keep = (mob >= 1) & (mob <= PERFORMANCE_MONTHS)
    paths = frame.select(DPD_COLUMNS).to_numpy().astype(np.int64)
    bucket = paths[np.arange(len(mob)), np.clip(mob, 1, PERFORMANCE_MONTHS) - 1]
    term = frame["term_months"].to_numpy()
    paid = np.maximum(mob - bucket, 0)
    balance = outstanding_balance(frame["requested_amount"].to_numpy(), term, p.monthly_rate, paid)
    stage = STAGE_OF_BUCKET[bucket]
    remaining = np.maximum(term - mob, 1)
    pairs = {(int(b), int(r)) for b, r in zip(bucket, remaining, strict=True)}
    lookup = {k: default_probability(matrix, *k) for k in pairs}
    lifetime = np.array([lookup[(int(b), int(r))] for b, r in zip(bucket, remaining, strict=True)])
    pd_stage = np.where(stage == 1, pd_12m, np.where(stage == 2, lifetime, 1.0))
    snap = pl.DataFrame(
        {
            "application_id": frame["application_id"],
            "vintage": frame["vintage"],
            "mob": mob,
            "bucket": bucket,
            "stage": stage,
            "balance": balance,
            "pd": pd_stage,
            "true_pd": frame["true_pd"] if "true_pd" in frame.columns else pd_12m,
            "pd_12m_model": pd_12m,
        }
    ).filter(pl.Series(keep) & (pl.col("balance") > 0.5))
    return snap.with_columns((pl.col("pd") * p.lgd * pl.col("balance")).alias("ecl"))


def provision_table(snapshot: pl.DataFrame) -> pl.DataFrame:
    """Loans, exposure, PD and provision by stage."""
    total = float(snapshot["balance"].sum())
    return (
        snapshot.group_by("stage")
        .agg(
            pl.len().alias("loans"),
            pl.col("balance").sum().alias("balance"),
            ((pl.col("pd") * pl.col("balance")).sum() / pl.col("balance").sum()).alias("pd"),
            pl.col("ecl").sum().alias("provision"),
        )
        .sort("stage")
        .with_columns(
            (pl.col("balance") / total).alias("share_of_balance"),
            (pl.col("provision") / pl.col("balance")).alias("provision_rate"),
        )
    )


@dataclass(frozen=True)
class ProvisionSummary:
    balance: float
    over90_balance_share: float
    provision: float
    provision_rate: float
    coverage_90: float
    #: Stage-1 provision with the true 12-month PD minus the one booked with the model's PD.
    stage1_gap: float


def summarize(snapshot: pl.DataFrame, params: ProvisionParams | None = None) -> ProvisionSummary:
    p = params or ProvisionParams()
    balance = float(snapshot["balance"].sum())
    b90 = float(snapshot.filter(pl.col("stage") == 3)["balance"].sum())
    provision = float(snapshot["ecl"].sum())
    s1 = snapshot.filter(pl.col("stage") == 1)
    gap = float(((s1["true_pd"] - s1["pd_12m_model"]) * p.lgd * s1["balance"]).sum())
    return ProvisionSummary(
        balance=balance,
        over90_balance_share=b90 / balance if balance else 0.0,
        provision=provision,
        provision_rate=provision / balance if balance else 0.0,
        coverage_90=provision / b90 if b90 else float("inf"),
        stage1_gap=gap,
    )
