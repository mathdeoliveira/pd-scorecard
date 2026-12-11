"""The whole study in one call: data, model, validation, challengers and impact."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from pdscore.challengers import ChallengerResult, run_challengers
from pdscore.data import Split, generate_applications, split_samples
from pdscore.decisions import DecisionLog
from pdscore.impact import (
    CutoffChoice,
    ImpactParams,
    SwapSet,
    approval_at_same_risk,
    cutoff_comparison,
    pricing_table,
    strategy_curve,
    swap_set,
)
from pdscore.model import PDModel, build_model
from pdscore.performance import (
    RollBacktest,
    performance_curves,
    roll_backtest,
    roll_rate_matrix,
    vintage_table,
)
from pdscore.provisions import (
    ProvisionParams,
    ProvisionSummary,
    portfolio_snapshot,
    provision_table,
    summarize,
)
from pdscore.validation import (
    Interval,
    SampleMetrics,
    bootstrap_gini_gain,
    calibration_table,
    gini,
    gini_by_vintage,
    psi_by_label,
    sample_metrics,
)

TARGET = "bad_12m"


@dataclass(frozen=True)
class Study:
    data: pl.DataFrame
    split: Split
    model: PDModel
    log: DecisionLog
    metrics: tuple[SampleMetrics, ...]
    #: Gini of the model minus Gini of the bureau score alone, out of time.
    gain_over_bureau: Interval
    bureau_gini_oot: float
    calibration_oot: pl.DataFrame
    psi_grade: float
    gini_vintage: pl.DataFrame
    challengers: tuple[ChallengerResult, ...]
    curve: pl.DataFrame
    swap: SwapSet
    same_risk_approval: float
    pricing_oot: pl.DataFrame
    #: Ever 30, ever 90 and over 90 by vintage and month on book.
    vintages: pl.DataFrame
    #: FPD, ever and over rates per vintage: the monthly vintage report.
    vintage_report: pl.DataFrame
    #: Month-to-month roll rates between delinquency buckets, development vintages.
    roll_rates: np.ndarray
    roll_backtest: tuple[RollBacktest, ...]
    cutoffs: tuple[CutoffChoice, ...]
    #: Provision (PDD) by stage on the loans still open at the last vintage's month end.
    provisions: pl.DataFrame
    provision_summary: ProvisionSummary
    params: ImpactParams


def _y(frame: pl.DataFrame) -> np.ndarray:
    return frame[TARGET].cast(pl.Int64).to_numpy()


def run_study(
    n: int = 72_000,
    seed: int = 42,
    with_challengers: bool = True,
    params: ImpactParams | None = None,
    reference_approval: float = 0.80,
) -> Study:
    p = params or ImpactParams()
    data = generate_applications(n=n, seed=seed)
    split = split_samples(data)
    log = DecisionLog()
    log.add(
        "data",
        "Target: 90+ days past due within 12 months on book",
        "Booked loans only (the only ones with an outcome); last 6 vintages held out of time.",
        f"train={split.train.height}, test={split.test.height}, oot={split.oot.height}",
    )
    model = build_model(split, log)

    metrics = tuple(
        sample_metrics(name, _y(f), model.pd(f))
        for name, f in (("train", split.train), ("test", split.test), ("oot", split.oot))
    )
    oot = split.oot
    y_oot = _y(oot)
    pd_oot = model.pd(oot)
    bureau_risk = -oot["bureau_score"].cast(pl.Float64).to_numpy()
    gain = bootstrap_gini_gain(y_oot, pd_oot, bureau_risk)
    bureau_gini = gini(y_oot, bureau_risk)

    pred_oot = model.predict(oot)
    true_oot = oot["true_pd"].to_numpy()
    calib = calibration_table(pred_oot["grade"], pd_oot, y_oot, true_oot, model.scale.labels)
    dev = pl.concat([split.train, split.test])
    psi_grade = psi_by_label(model.predict(dev)["grade"], pred_oot["grade"])
    booked = pl.concat([dev, oot]).sort("vintage")
    gv = gini_by_vintage(booked, model.pd(booked), TARGET)

    challengers = tuple(run_challengers(split, model, log)) if with_challengers else ()

    amount = oot["requested_amount"].to_numpy()
    curve = strategy_curve(y_oot, amount, pd_oot, bureau_risk, p)
    swap = swap_set(y_oot, amount, pd_oot, bureau_risk, reference_approval, p)
    same_risk = approval_at_same_risk(curve, reference_approval)
    pricing = pricing_table(
        pred_oot["grade"], pd_oot, y_oot, amount, true_oot, model.scale.labels, p
    )
    cutoffs = tuple(cutoff_comparison(y_oot, amount, pd_oot, p))
    roll = roll_rate_matrix(dev)
    backtest = tuple(roll_backtest(dev, {"development": dev, "out of time": oot}))
    snapshot = portfolio_snapshot(booked, model.pd(booked), roll, params=ProvisionParams(p.lgd))
    return Study(
        data=data,
        split=split,
        model=model,
        log=log,
        metrics=metrics,
        gain_over_bureau=gain,
        bureau_gini_oot=bureau_gini,
        calibration_oot=calib,
        psi_grade=psi_grade,
        gini_vintage=gv,
        challengers=challengers,
        curve=curve,
        swap=swap,
        same_risk_approval=same_risk,
        pricing_oot=pricing,
        vintages=performance_curves(data),
        vintage_report=vintage_table(data),
        roll_rates=roll,
        roll_backtest=backtest,
        cutoffs=cutoffs,
        provisions=provision_table(snapshot),
        provision_summary=summarize(snapshot, ProvisionParams(p.lgd)),
        params=p,
    )


def stability(seeds: tuple[int, ...] = (42, *range(1, 20)), n: int = 72_000) -> pl.DataFrame:
    """Re-run the whole study on fresh synthetic data for each seed.

    One run is one draw. The headline numbers only mean something if they hold across
    draws, so this table reports each seed's results side by side.
    """
    rows = []
    for seed in seeds:
        st = run_study(n=n, seed=seed)
        oot = next(m for m in st.metrics if m.sample == "oot")
        row: dict[str, object] = {
            "seed": seed,
            "variables": len(st.model.scorecard.features),
            "gini_oot": oot.gini.estimate,
            "gini_bureau_oot": st.bureau_gini_oot,
            "gain": st.gain_over_bureau.estimate,
            "gain_low": st.gain_over_bureau.low,
            "bad_rate_old": st.swap.bad_rate_old,
            "bad_rate_new": st.swap.bad_rate_new,
            "profit_change": st.swap.profit_new / st.swap.profit_old - 1,
            "same_risk_approval": st.same_risk_approval,
            "grades_failing": int((~st.calibration_oot["passes"]).sum()),
            "provision_rate": st.provision_summary.provision_rate,
            "coverage_90": st.provision_summary.coverage_90,
            "roll_30_60": float(st.roll_rates[2, 3]),
            "ks_cutoff_approval": st.cutoffs[0].approval,
            "ks_cutoff_loss": 1 - st.cutoffs[0].profit / st.cutoffs[1].profit,
        }
        for c in st.challengers:
            row[f"{c.name}_accepted"] = c.accepted
            row[f"{c.name}_gain"] = c.gini_gain.estimate
        rows.append(row)
    return pl.DataFrame(rows)
