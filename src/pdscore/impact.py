"""What a better PD model is worth to the business.

Every money figure here is a simulation: synthetic loans and illustrative parameters
(``ImpactParams``), not any lender's economics. The comparison runs on booked loans, the
only ones with an observed outcome, so it answers "among the loans the current policy
already grants, which ones would each model keep?".

* **Strategy curve:** approval rate against bad rate and profit, for the new model and for
  the incumbent ranking (the bureau score).
* **Swap set:** at a fixed approval rate, who enters and who leaves when the model changes.
* **Cut-off:** maximum KS against maximum simulated result.
* **Pricing and provisioning:** break-even rate and 12-month expected loss by grade, using
  the predicted PD, the observed default rate and (synthetic data only) the true PD. A PD
  that ranks well but sits at the wrong level prices every grade wrong.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl


@dataclass(frozen=True)
class ImpactParams:
    """Illustrative unit economics of a 12-month horizon (shares of the loan amount)."""

    lgd: float = 0.60
    #: Net revenue earned on a loan that does not default (interest minus funding and costs).
    margin: float = 0.20
    funding_rate: float = 0.12
    cost_rate: float = 0.05


def _approve_top(risk: np.ndarray, approval: float) -> np.ndarray:
    """Approve the ``approval`` share with the lowest risk (ties broken by position)."""
    n = len(risk)
    k = round(approval * n)
    keep = np.zeros(n, dtype=bool)
    keep[np.argsort(risk, kind="mergesort")[:k]] = True
    return keep


def profit(y: np.ndarray, amount: np.ndarray, approved: np.ndarray, p: ImpactParams) -> float:
    yy = np.asarray(y, dtype=bool)
    gain = amount * np.where(yy, -p.lgd, p.margin)
    return float(gain[approved].sum())


def strategy_curve(
    y: np.ndarray,
    amount: np.ndarray,
    risk_new: np.ndarray,
    risk_old: np.ndarray,
    params: ImpactParams | None = None,
    approvals: np.ndarray | None = None,
) -> pl.DataFrame:
    """Bad rate and profit at each approval rate, for both rankings."""
    p = params or ImpactParams()
    grid = approvals if approvals is not None else np.round(np.linspace(0.40, 1.00, 61), 2)
    rows = []
    for a in grid:
        new, old = _approve_top(risk_new, float(a)), _approve_top(risk_old, float(a))
        rows.append(
            {
                "approval": float(a),
                "bad_rate_new": float(np.mean(y[new])) if new.any() else 0.0,
                "bad_rate_old": float(np.mean(y[old])) if old.any() else 0.0,
                "profit_new": profit(y, amount, new, p),
                "profit_old": profit(y, amount, old, p),
            }
        )
    return pl.DataFrame(rows)


@dataclass(frozen=True)
class SwapSet:
    approval: float
    kept: int
    kept_bad_rate: float
    swap_in: int
    swap_in_bad_rate: float
    swap_out: int
    swap_out_bad_rate: float
    bad_rate_old: float
    bad_rate_new: float
    profit_old: float
    profit_new: float

    @property
    def bads_avoided(self) -> float:
        return (self.swap_out * self.swap_out_bad_rate) - (self.swap_in * self.swap_in_bad_rate)


def swap_set(
    y: np.ndarray,
    amount: np.ndarray,
    risk_new: np.ndarray,
    risk_old: np.ndarray,
    approval: float = 0.80,
    params: ImpactParams | None = None,
) -> SwapSet:
    p = params or ImpactParams()
    new, old = _approve_top(risk_new, approval), _approve_top(risk_old, approval)
    yy = np.asarray(y, dtype=np.float64)

    def rate(mask: np.ndarray) -> float:
        return float(yy[mask].mean()) if mask.any() else 0.0

    return SwapSet(
        approval=approval,
        kept=int((new & old).sum()),
        kept_bad_rate=rate(new & old),
        swap_in=int((new & ~old).sum()),
        swap_in_bad_rate=rate(new & ~old),
        swap_out=int((~new & old).sum()),
        swap_out_bad_rate=rate(~new & old),
        bad_rate_old=rate(old),
        bad_rate_new=rate(new),
        profit_old=profit(y, amount, old, p),
        profit_new=profit(y, amount, new, p),
    )


def approval_at_same_risk(curve: pl.DataFrame, approval: float = 0.80) -> float:
    """Highest approval the new model reaches with the old model's bad rate at ``approval``."""
    target = float(curve.filter(pl.col("approval") == approval)["bad_rate_old"][0])
    ok = curve.filter(pl.col("bad_rate_new") <= target)
    return float(ok["approval"].max()) if ok.height else 0.0  # type: ignore[arg-type]


def break_even_rate(pd: np.ndarray | float, p: ImpactParams) -> np.ndarray:
    """Annual rate that makes the expected 12-month result zero.

    ``(1 - PD) * r - PD * LGD - funding - costs = 0``. A one-period simplification, good
    enough to show how the PD level moves the price.
    """
    q = np.asarray(pd, dtype=np.float64)
    return np.asarray((q * p.lgd + p.funding_rate + p.cost_rate) / (1 - q), dtype=np.float64)


def pricing_table(
    grades: pl.Series,
    pd: np.ndarray,
    y: np.ndarray,
    amount: np.ndarray,
    true_pd: np.ndarray | None = None,
    order: tuple[str, ...] | None = None,
    params: ImpactParams | None = None,
) -> pl.DataFrame:
    """Break-even rate and 12-month expected loss by grade.

    ``rate_gap_bps`` is the predicted-PD price minus the price the observed default rate
    calls for: negative means the grade is priced below its risk.
    """
    p = params or ImpactParams()
    frame = pl.DataFrame(
        {
            "grade": grades,
            "pd": pd,
            "bad": np.asarray(y, dtype=np.float64),
            "amount": amount,
            "true_pd": true_pd if true_pd is not None else np.full(len(pd), np.nan),
        }
    )
    out = frame.group_by("grade").agg(
        pl.len().alias("count"),
        pl.col("pd").mean().alias("mean_pd"),
        pl.col("bad").mean().alias("observed"),
        pl.col("true_pd").mean().alias("true_pd"),
        (pl.col("pd") * p.lgd * pl.col("amount")).sum().alias("expected_loss"),
        (pl.col("bad") * p.lgd * pl.col("amount")).sum().alias("realized_loss"),
    )
    out = out.with_columns(
        pl.Series("rate_predicted", break_even_rate(out["mean_pd"].to_numpy(), p)),
        pl.Series("rate_observed", break_even_rate(out["observed"].to_numpy(), p)),
    ).with_columns(
        ((pl.col("rate_predicted") - pl.col("rate_observed")) * 10_000).alias("rate_gap_bps")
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
class CutoffChoice:
    rule: str
    approval: float
    pd_cutoff: float
    bad_rate: float
    profit: float


def cutoff_comparison(
    y: np.ndarray, amount: np.ndarray, pd: np.ndarray, params: ImpactParams | None = None
) -> list[CutoffChoice]:
    """Where the cut-off lands if it maximises KS, and if it maximises the simulated result.

    KS is a diagnostic of separation; it knows nothing about margin or loss. The second rule
    gives each error its cost: a good loan declined loses its margin, a bad loan approved
    loses LGD.
    """
    p = params or ImpactParams()
    order = np.argsort(pd, kind="mergesort")
    yy = np.asarray(y, dtype=bool)[order]
    gain = np.cumsum(np.asarray(amount)[order] * np.where(yy, -p.lgd, p.margin))
    goods = np.cumsum(~yy) / max(int((~yy).sum()), 1)
    bads = np.cumsum(yy) / max(int(yy.sum()), 1)
    n = len(yy)
    sorted_pd = np.asarray(pd)[order]

    def choice(rule: str, k: int) -> CutoffChoice:
        return CutoffChoice(
            rule, k / n, float(sorted_pd[k - 1]), float(yy[:k].mean()), float(gain[k - 1])
        )

    return [
        choice("maximum KS", int(np.argmax(goods - bads)) + 1),
        choice("maximum simulated result", int(np.argmax(gain)) + 1),
    ]


def business_case(
    y: np.ndarray,
    amount: np.ndarray,
    risk_new: np.ndarray,
    risk_old: np.ndarray,
    approval: float = 0.80,
    same_risk_approval: float | None = None,
    params: ImpactParams | None = None,
) -> pl.DataFrame:
    """The decision in money, every amount per 100 lent by the current policy.

    Current policy: rank by the bureau score and approve ``approval``. The scorecard is shown
    at the same approval (same volume) and at the approval that keeps the current default
    rate (same risk).
    """
    p = params or ImpactParams()
    yy = np.asarray(y, dtype=bool)
    old = _approve_top(risk_old, approval)
    base = float(amount[old].sum())
    scenarios = [("current policy (bureau ranking)", old)]
    scenarios.append(("scorecard, same volume", _approve_top(risk_new, approval)))
    if same_risk_approval is not None:
        scenarios.append(("scorecard, same risk", _approve_top(risk_new, same_risk_approval)))

    rows = []
    for name, mask in scenarios:
        lent = float(amount[mask].sum())
        revenue = float(amount[mask & ~yy].sum()) * p.margin
        loss = float(amount[mask & yy].sum()) * p.lgd
        rows.append(
            {
                "scenario": name,
                "approval": float(mask.mean()),
                "lent": 100 * lent / base,
                "default_rate": float(yy[mask].mean()),
                "revenue": 100 * revenue / base,
                "loss": 100 * loss / base,
                "result": 100 * (revenue - loss) / base,
                "loss_rate": loss / lent,
            }
        )
    out = pl.DataFrame(rows)
    first = float(out["result"][0])
    return out.with_columns((pl.col("result") / first - 1).alias("result_vs_current"))
