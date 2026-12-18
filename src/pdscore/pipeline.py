"""The whole study in one call: data, model, validation, challengers, explanations and impact."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from pdscore.backtest import (
    PDVersion,
    Policy,
    before_after,
    early_read_factor,
    early_warning,
    expectation_table,
    pd_versions,
    rate_card,
    scenario_masks,
    version_check,
    warning_summary,
)
from pdscore.challengers import ChallengerResult, LightGBMChallenger, run_challengers
from pdscore.data import Split, generate_applications, split_samples
from pdscore.decisions import DecisionLog
from pdscore.explainability import ExplanationComparison, compare_explanations
from pdscore.features import FeatureStudy, feature_study
from pdscore.glm import GLMReport, HosmerLemeshow, glm_report, hosmer_lemeshow
from pdscore.history import generate_history
from pdscore.impact import (
    CutoffChoice,
    ImpactParams,
    SwapSet,
    approval_at_same_risk,
    business_case,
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
from pdscore.policy import PolicyTree, fit_policy_tree, segment_monitoring
from pdscore.provisions import (
    ProvisionParams,
    ProvisionSummary,
    portfolio_snapshot,
    provision_table,
    summarize,
)
from pdscore.target import TargetStudy, target_study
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
    #: Revenue, loss and result per 100 lent by the current policy, out of time.
    business: pl.DataFrame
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
    #: Booked loans of all vintages, sorted, and which of them each scenario keeps.
    booked: pl.DataFrame
    masks: dict[str, np.ndarray]
    policy: Policy
    #: Indicators before and after the model, development and out of time.
    before_after: pl.DataFrame
    #: Observed indicators by grade on the development vintages.
    rate_card: pl.DataFrame
    #: Expected against observed per out-of-time vintage, for the loans the policy keeps.
    early_warning: pl.DataFrame
    warnings: pl.DataFrame
    #: Calibrated and re-calibrated PD, checked on the latest vintages.
    pd_versions: tuple[PDVersion, ...]
    versions: pl.DataFrame
    #: Indicators expected for the next vintages and the alert level.
    expectation: pl.DataFrame
    early_factor: float
    policy_tree: PolicyTree
    segments_oot: pl.DataFrame
    params: ImpactParams
    #: The scorecard refitted as an unpenalized GLM: Wald, likelihood-ratio and VIF.
    glm: GLMReport
    #: Hosmer-Lemeshow test by PD decile, on the test sample and out of time.
    hosmer_lemeshow: dict[str, HosmerLemeshow]
    #: Reason codes of the scorecard against TreeSHAP of the LightGBM challenger.
    explanations: ExplanationComparison | None
    #: Population funnel, point of no return, maturity, alternative targets, indeterminates.
    target: TargetStudy
    #: Variables built from the raw bureau history, scorecard v2 and the leakage check.
    features: FeatureStudy
    seed: int
    n: int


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
    ts = target_study(data, split)
    nr = {r["threshold"]: r for r in ts.no_return.iter_rows(named=True)}
    cmp_ = {r["target"]: r for r in ts.comparison.iter_rows(named=True)}
    g_low, g_high = (
        float(f(ts.comparison["gini_oot_chosen"].to_numpy())) for f in (np.min, np.max)
    )
    log.add(
        "data",
        "Why 90+ days and 12 months (five alternatives compared)",
        "90 days is where few loans come back and it matches the default definition of the "
        "provision and capital rules; 12 months matches the 12-month PD of stage 1. Shorter "
        "windows miss bads still to come; looser thresholds add loans that cure.",
        f"of loans 30+ by MOB 6, {nr['30+ days']['went_on_to_90']:.0%} reached 90+ "
        f"(60+: {nr['60+ days']['went_on_to_90']:.0%}); a 6-month window catches "
        f"{cmp_['ever90_m6']['captures_chosen_bads']:.0%} of the 12-month bads, 9 months "
        f"{cmp_['ever90_m9']['captures_chosen_bads']:.0%}; out-of-time Gini on the chosen "
        f"target ranges {g_low:.3f} to {g_high:.3f} across the six definitions",
    )
    ind = ts.indeterminates
    log.add(
        "data",
        "Indeterminates (30-89 days, never 90+) kept as goods",
        "The model scores every applicant in production, so it is developed on all of them. "
        "Dropping the grey zone flatters the Gini on a sample without it and pushes the PD "
        "above the observed rate.",
        f"{ind.share_dev:.1%} of development, {ind.current_at_mob12:.0%} current at MOB 12; "
        f"out-of-time Gini kept {ind.gini_kept:.3f}, dropped {ind.gini_excluded:.3f} "
        f"({ind.gini_excluded_flattered:.3f} measured without them); PD over observed rate "
        f"{ind.level_kept:.2f} kept, {ind.level_excluded:.2f} dropped",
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

    glm = glm_report(model.scorecard, split.train, TARGET)
    worst_p = float(glm.coefficients["p_value"].max())  # type: ignore[arg-type]
    max_vif = float(glm.coefficients["vif"].max())  # type: ignore[arg-type]
    log.add(
        "fit",
        "Statistical reading of the scorecard (unpenalized GLM)",
        "Same WoE columns, no L2 penalty: Wald and likelihood-ratio tests for every variable "
        "and the VIF, so a validator can check significance and redundancy.",
        f"largest p-value {worst_p:.1e}; largest VIF {max_vif:.2f}; "
        f"largest shift from the L2 coefficients {glm.max_penalty_shift:.3f}",
    )
    hl = {
        name: hosmer_lemeshow(_y(f), model.pd(f))
        for name, f in (("test", split.test), ("oot", split.oot))
    }
    explanations = None
    if with_challengers:
        lgbm = LightGBMChallenger(split.train, _y(split.train))
        explanations = compare_explanations(model, lgbm, split.oot, Policy().pd_cutoff(model))
        log.add(
            "explainability",
            "Reason codes against TreeSHAP of the LightGBM challenger",
            "On the out-of-time applicants the policy declines: does the challenger give the "
            "same main reasons the scorecard gives the customer?",
            f"main reason in the challenger's top 3: {explanations.main_reason_in_top3:.0%}; "
            f"top-3 overlap {explanations.top3_overlap:.0%}; "
            f"SHAP additivity error {explanations.additivity_error:.1e}",
        )

    fs = feature_study(data, split, generate_history(n=n, seed=seed), model, log)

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

    policy = Policy()
    masks = scenario_masks(booked, model, policy, dev)
    oot_start = oot["vintage"].min()
    ba = before_after(booked, masks, oot_start, snapshot, p)
    card = rate_card(dev, model.predict(dev)["grade"].to_list(), model.scale.labels)
    booked_grades = model.predict(booked)["grade"].to_list()
    in_oot = (booked["vintage"] >= oot_start).to_numpy()
    ew = early_warning(booked, booked_grades, card, masks["with the model"] & in_oot)
    oot_vintages = sorted(oot["vintage"].unique().to_list())
    recent = oot.filter(pl.col("vintage").is_in(oot_vintages[-3:]))
    versions = pd_versions(model, dev, recent, card)
    factor = early_read_factor(card, recent, model.predict(recent)["grade"].to_list())
    kept_recent = recent.filter(pl.Series(model.pd(recent) < policy.pd_cutoff(model)))
    expectation = expectation_table(
        card, model.predict(kept_recent)["grade"].to_list(), kept_recent.height // 3, factor
    )
    log.add(
        "monitoring",
        "Re-calibrate the level from the early read, not only from matured data",
        "The matured window lags the cycle by 12 months; Ever30 at MOB 3 shows the move "
        "three months after booking. Only the intercept moves (Baranwal, 2026).",
        f"Ever30 MOB 3 at {factor:.2f}x the expected on the last 3 vintages",
    )

    def policy_vars(frame: pl.DataFrame) -> dict[str, np.ndarray]:
        return {
            "pd": model.pd(frame),
            "loan_to_income": (frame["requested_amount"] / frame["monthly_income"]).to_numpy(),
            "term_months": frame["term_months"].cast(pl.Float64).to_numpy(),
            "months_at_job": frame["months_at_job"].cast(pl.Float64).to_numpy(),
        }

    directions = {"pd": 1, "loan_to_income": 1, "term_months": 1, "months_at_job": -1}
    tree = fit_policy_tree(policy_vars(dev), _y(dev), directions)
    used = sorted({v for _, conds in tree.paths for v, _, _ in conds})
    log.add(
        "policy",
        "Policy segments from a constrained tree",
        "Each split needs 5% of the loans, 30 bads and 30 goods per side, a WOE gap of "
        "0.25 and risk moving the declared way (constraints in the spirit of Gebara, 2026; "
        "illustrative minimums).",
        f"{tree.segments.height} segments; variables tried: {', '.join(directions)}; "
        f"used: {', '.join(used)}",
    )
    segments_oot = segment_monitoring(tree, policy_vars(oot), y_oot, oot["vintage"])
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
        business=business_case(
            y_oot, amount, pd_oot, bureau_risk, reference_approval, same_risk, p
        ),
        vintages=performance_curves(data),
        vintage_report=vintage_table(data),
        roll_rates=roll,
        roll_backtest=backtest,
        cutoffs=cutoffs,
        provisions=provision_table(snapshot),
        provision_summary=summarize(snapshot, ProvisionParams(p.lgd)),
        booked=booked,
        masks=masks,
        policy=policy,
        before_after=ba,
        rate_card=card,
        early_warning=ew,
        warnings=warning_summary(ew),
        pd_versions=tuple(versions),
        versions=version_check(versions, recent, booked, roll, p),
        expectation=expectation,
        early_factor=factor,
        policy_tree=tree,
        segments_oot=segments_oot,
        params=p,
        glm=glm,
        hosmer_lemeshow=hl,
        explanations=explanations,
        target=ts,
        features=fs,
        seed=seed,
        n=n,
    )


def stability(seeds: tuple[int, ...] = (42, *range(1, 20)), n: int = 72_000) -> pl.DataFrame:
    """Re-run the whole study on fresh synthetic data for each seed.

    One run is one draw. The headline numbers only mean something if they hold across
    draws, so this table reports each seed's results side by side.
    """
    from pdscore.monitoring import monitoring_history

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
        bc = {r["scenario"]: r for r in st.business.iter_rows(named=True)}
        cur, vol, risk = (
            bc["current policy (bureau ranking)"],
            bc["scorecard, same volume"],
            bc["scorecard, same risk"],
        )
        row["loss_same_volume"] = vol["loss"] / cur["loss"] - 1
        row["result_same_volume"] = vol["result_vs_current"]
        row["lent_same_risk"] = risk["lent"] / 100 - 1
        row["revenue_same_risk"] = risk["revenue"] / cur["revenue"] - 1
        row["result_same_risk"] = risk["result_vs_current"]
        ba = st.before_after.filter(pl.col("window") == "out of time")
        for scen, key in (
            ("before", "before"),
            ("with the model", "model"),
            ("bureau, same volume", "bureau"),
        ):
            r = ba.filter(pl.col("scenario") == scen).row(0, named=True)
            row[f"ever90_m12_{key}"] = r["ever90_m12"]
            row[f"provision_{key}"] = r["provision_rate"]
        w = st.warnings
        row["target_breaches"] = int(w["target_breach"].sum())
        row["caught_early"] = int((w["target_breach"] & w["first_alarm_mob"].is_not_null()).sum())
        row["false_alarms"] = int((~w["target_breach"] & w["first_alarm_mob"].is_not_null()).sum())
        row["early_factor"] = st.early_factor
        for v in st.versions.iter_rows(named=True):
            key = {"calibrated": "cal", "re-calibrated, matured data": "matured"}.get(
                v["version"], "early"
            )
            row[f"passing_{key}"] = v["grades_passing"]
        row["policy_segments"] = st.policy_tree.segments.height
        for c in st.challengers:
            row[f"{c.name}_accepted"] = c.accepted
            row[f"{c.name}_gain"] = c.gini_gain.estimate
            row[f"{c.name}_gini_oot"] = c.gini_oot
        row["glm_max_p"] = st.glm.coefficients["p_value"].max()
        row["glm_max_vif"] = st.glm.coefficients["vif"].max()
        row["hl_p_test"] = st.hosmer_lemeshow["test"].p_value
        row["hl_p_oot"] = st.hosmer_lemeshow["oot"].p_value
        if st.explanations is not None:
            row["shap_main_in_top3"] = st.explanations.main_reason_in_top3
            row["shap_top3_overlap"] = st.explanations.top3_overlap
            row["shap_main_outside"] = st.explanations.main_driver_outside
        ts = st.target
        for r in ts.no_return.iter_rows(named=True):
            row[f"roll_to_90_from_{r['threshold'].split('+')[0]}"] = r["went_on_to_90"]
        for r in ts.comparison.iter_rows(named=True):
            row[f"target_{r['target']}_gini"] = r["gini_oot_chosen"]
            row[f"target_{r['target']}_captures"] = r["captures_chosen_bads"]
        row["mob6_share_of_bads"] = ts.maturity.filter(pl.col("mob") == 6)["share_of_12m_bads"][0]
        ind = ts.indeterminates
        row["indeterminate_share"] = ind.share_dev
        row["indeterminate_gini_gap"] = ind.gini_excluded - ind.gini_kept
        row["indeterminate_flattery"] = ind.gini_excluded_flattered - ind.gini_excluded
        row["indeterminate_level_kept"] = ind.level_kept
        row["indeterminate_level_dropped"] = ind.level_excluded
        f = st.features
        row["v2_gini_oot"] = f.gini_oot_v2
        row["v2_gain"] = f.gain.estimate
        row["v2_gain_low"] = f.gain.low
        row["v2_passes_rule"] = f.accepted
        row["v2_engineered_used"] = int(f.catalog["in_v2"].sum())
        row["v2_bad_rate_80"] = f.bad_rate_80_v2
        row["v1_bad_rate_80"] = f.bad_rate_80_v1
        row["leaky_gini_test"] = f.gini_test_leaky
        row["v2_gini_test"] = f.gini_test_v2
        row["leaky_gini_production"] = f.gini_oot_leaky_in_production
        row["leaky_level_production"] = f.level_leaky_in_production
        row["leaky_flagged"] = len(f.leaky_flagged)
        row["snapshot_consistent"] = f.snapshot_consistent
        hist = monitoring_history(st)
        k = {c: hist[c].to_list() for c in hist.columns}

        def first(flags: list[bool]) -> int | None:
            return next((i for i, f in enumerate(flags) if f), None)

        row["monitor_first_act"] = first([s == "act" for s in k["overall"]])
        row["monitor_first_early_act"] = first([s == "act" for s in k["early_breaches"]])
        row["monitor_first_matured_flag"] = first(
            [
                a in ("review", "act") or b in ("review", "act")
                for a, b in zip(k["jeffreys_failing"], k["hl_p_value"], strict=True)
            ]
        )
        row["monitor_first_early_flag"] = first(
            [s != "ok" and s != "n/a" for s in k["early_breaches"]]
        )
        row["monitor_grade_psi_flags"] = sum(s != "ok" for s in k["psi_grade"])
        row["monitor_csi_flags"] = sum(s != "ok" for s in k["csi_max"])
        row["channel_in_scorecard"] = "channel" in st.model.scorecard.features
        rows.append(row)
    return pl.DataFrame(rows)
