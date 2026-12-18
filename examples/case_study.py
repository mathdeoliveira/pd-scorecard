"""Run the full study and write ``docs/results.md``, ``docs/decisions.md`` and the charts.

    uv run python examples/case_study.py

Everything is synthetic. If recorded Claude answers exist in ``docs/ai/recorded``, the AI
section also reports on them (replayed, no API call).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from pdscore import report
from pdscore.ai_eval import EvalReport, checker_sensitivity, evaluate, sample_cases
from pdscore.llm import ReplayWriter, TemplateWriter
from pdscore.model_card import model_card
from pdscore.pipeline import Study, run_study, stability
from pdscore.validation import Interval

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
IMG = DOCS / "img"
RECORDS = DOCS / "ai" / "recorded"


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%"


def ci(i: Interval, fmt: str) -> str:
    return f"{fmt.format(i.estimate)} [{fmt.format(i.low)}, {fmt.format(i.high)}]"


def md_table(frame: pl.DataFrame) -> str:
    head = "| " + " | ".join(frame.columns) + " |"
    sep = "|" + "---|" * len(frame.columns)
    rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in frame.iter_rows()]
    return "\n".join([head, sep, *rows])


def bottom_line_section(study: Study, table: pl.DataFrame) -> list[str]:
    def med(col: str) -> float:
        return float(np.median(table[col].to_numpy()))

    def rng(col: str) -> str:
        s = table[col].to_numpy()
        return f"{s.min():+.1%} to {s.max():+.1%}"

    bc = study.business.select(
        "scenario",
        pl.col("approval").map_elements(lambda x: pct(x, 0), return_dtype=pl.String),
        pl.col("lent").map_elements(lambda x: f"{x:.1f}", return_dtype=pl.String),
        pl.col("default_rate").map_elements(pct, return_dtype=pl.String).alias("default rate"),
        pl.col("revenue").map_elements(lambda x: f"{x:.2f}", return_dtype=pl.String),
        pl.col("loss").map_elements(lambda x: f"{x:.2f}", return_dtype=pl.String),
        pl.col("result").map_elements(lambda x: f"{x:.2f}", return_dtype=pl.String),
        pl.col("result_vs_current")
        .map_elements(lambda x: f"{x:+.1%}", return_dtype=pl.String)
        .alias("result vs current"),
    )
    w = table.select(pl.col("caught_early").sum(), pl.col("target_breaches").sum()).row(0)
    return [
        "## Bottom line (simulation)",
        "",
        "Medians across the 20 synthetic datasets, out-of-time window, illustrative economics "
        "(LGD 60%, net margin 20%). The baseline policy ranks by the bureau score and approves "
        "80% of the booked loans.",
        "",
        "* **Same risk, more business:** holding the baseline default rate, the scorecard "
        f"approves {pct(med('same_risk_approval'), 0)} instead of 80%, lends "
        f"{med('lent_same_risk'):+.1%} and earns {med('result_same_risk'):+.1%} of simulated "
        f"result ({rng('result_same_risk')}).",
        f"* **Same volume, less loss:** at 80% approval, the credit loss changes by "
        f"{med('loss_same_volume'):+.1%} and the result by {med('result_same_volume'):+.1%}.",
        "* **The problem it found:** the PD level does not follow the cycle. In the downturn "
        "the riskiest grades are priced below their risk and the provision runs short. The "
        f"early indicators flagged {w[0]} of the {w[1]} vintages that breached, by month on "
        "book 6 at the latest, instead of month 12.",
        "* **Explainable:** every decline carries the model's own reasons, and every "
        "AI-written explanation passes a check that catches all planted errors.",
        "",
        "Seed-42 run, per 100 lent by the current policy:",
        "",
        md_table(bc),
        "",
    ]


def metrics_section(study: Study) -> list[str]:
    rows = [
        {
            "sample": m.sample,
            "loans": f"{m.count:,}",
            "default rate": pct(m.bad_rate),
            "mean PD": pct(m.mean_pd),
            "Gini [95% CI]": f"{m.gini.estimate:.3f} [{m.gini.low:.3f}, {m.gini.high:.3f}]",
            "KS": f"{m.ks:.2f}",
            "Brier": f"{m.brier:.4f}",
        }
        for m in study.metrics
    ]
    g = study.gain_over_bureau
    return [
        "## Discrimination",
        "",
        md_table(pl.DataFrame(rows)),
        "",
        f"Out of time, the bureau score alone reaches a Gini of {study.bureau_gini_oot:.3f}. "
        f"The scorecard adds **{g.estimate:+.3f}** (paired bootstrap 95% CI "
        f"[{g.low:+.3f}, {g.high:+.3f}]).",
        "",
        "![Gini by vintage](img/gini_by_vintage.png)",
        "",
    ]


def calibration_section(study: Study) -> list[str]:
    failing = study.calibration_oot.filter(~pl.col("passes"))["grade"].to_list()
    t = study.calibration_oot.select(
        "grade",
        pl.col("count").alias("loans"),
        pl.col("mean_pd").map_elements(pct, return_dtype=pl.String).alias("predicted PD"),
        pl.col("observed").map_elements(pct, return_dtype=pl.String).alias("observed"),
        pl.col("true_pd").map_elements(pct, return_dtype=pl.String).alias("true PD"),
        pl.col("jeffreys_p")
        .map_elements(lambda p: f"{p:.3f}", return_dtype=pl.String)
        .alias("Jeffreys p"),
        pl.when(pl.col("passes")).then(pl.lit("pass")).otherwise(pl.lit("**fail**")).alias("test"),
    )
    return [
        "## Calibration out of time",
        "",
        md_table(t),
        "",
        f"PSI of the grade distribution, development against out-of-time: {study.psi_grade:.3f}. "
        "The population barely moved; the default level did. The out-of-time vintages run "
        "into a synthetic downturn, so a PD anchored to the development central tendency "
        f"sits below the observed rate; grades {', '.join(failing) or 'none'} fail the test. "
        "Discrimination holds, the level does not: the case for monitoring calibration by "
        "grade and not only the Gini.",
        "",
        "![Calibration by grade](img/calibration_oot.png)",
        "",
        "![Vintage curves](img/vintage_curves.png)",
        "",
    ]


def portfolio_section(study: Study) -> list[str]:
    from pdscore.performance import roll_rate_table

    v = study.vintage_report
    oot_start = study.split.oot["vintage"].min()
    groups = v.with_columns(
        pl.when(pl.col("vintage") >= oot_start)
        .then(pl.lit("out of time (last 6)"))
        .otherwise(pl.lit("development (first 18)"))
        .alias("vintages")
    )
    cols = ["fpd30", "ever30_m3", "ever30_m6", "ever90_m6", "ever90_m12", "over90_m12"]
    summary = (
        groups.group_by("vintages")
        .agg(pl.col("loans").sum(), *[(pl.col(c) * pl.col("loans")).sum() for c in cols])
        .with_columns(pl.col(c) / pl.col("loans") for c in cols)
        .sort("vintages")
        .select(
            "vintages",
            pl.col("loans").map_elements(lambda x: f"{x:,}", return_dtype=pl.String),
            *[pl.col(c).map_elements(pct, return_dtype=pl.String) for c in cols],
        )
        .rename(
            {
                "fpd30": "FPD30",
                "ever30_m3": "Ever30 MOB3",
                "ever30_m6": "Ever30 MOB6",
                "ever90_m6": "Ever90 MOB6",
                "ever90_m12": "Ever90 MOB12 (target)",
                "over90_m12": "Over90 MOB12",
            }
        )
    )
    rolls = roll_rate_table(study.roll_rates).with_columns(
        pl.exclude("from").map_elements(lambda x: pct(x, 0), return_dtype=pl.String)
    )
    bt = study.roll_backtest
    prov = study.provisions.select(
        pl.col("stage").cast(pl.String),
        pl.col("loans").map_elements(lambda x: f"{x:,}", return_dtype=pl.String),
        pl.col("share_of_balance").map_elements(pct, return_dtype=pl.String).alias("% of balance"),
        pl.col("pd").map_elements(pct, return_dtype=pl.String).alias("PD used"),
        pl.col("provision_rate")
        .map_elements(pct, return_dtype=pl.String)
        .alias("provision / balance"),
    )
    s = study.provision_summary
    return [
        "## Portfolio performance and provisions",
        "",
        "Every booked loan has its delinquency bucket at each of its first 12 month ends "
        "(current, 1-30, 31-60, 61-90, 90+ days past due). *Ever* counts a loan once it "
        "touched the bucket; *over* is the month-end photograph, so loans that cured leave it.",
        "",
        md_table(summary),
        "",
        "Early indicators (FPD30, Ever30 at MOB 3) move with the 12-month target, months "
        "before it can be read: the out-of-time vintages show the downturn in their first "
        "quarter on book.",
        "",
        "Roll rates of the development vintages (share of each bucket that moves to each "
        "bucket the next month):",
        "",
        md_table(rolls),
        "",
        "![Roll rates](img/roll_rates.png)",
        "",
        "Read as a Markov chain, the matrix projects Over90 at MOB 12 from the bucket mix at "
        "MOB 3: "
        + "; ".join(
            f"{b.sample}: projected {pct(b.projected_over90)}, observed {pct(b.observed_over90)}"
            for b in bt
        )
        + ". Development roll rates under-project the downturn: they assume the roll stays "
        "stable, which is exactly what a downturn breaks.",
        "",
        "Provision (PDD) on the loans open at the last month end, in stages as in IFRS 9 and "
        "CMN Resolution 4,966 (simplified: stage 2 from 31 days past due, stage 3 above 90; "
        f"no discounting or scenarios; LGD {pct(study.params.lgd, 0)}):",
        "",
        md_table(prov),
        "",
        f"* Provision / balance: **{pct(s.provision_rate)}**; balance over 90 days: "
        f"{pct(s.over90_balance_share)}; coverage of the 90+ balance: "
        f"**{s.coverage_90:.1f}x**.",
        f"* Stage 1 uses the model's 12-month PD. With the true PD, which only synthetic data "
        f"reveal, the stage-1 provision would be {s.stage1_gap / s.provision:+.1%} of the "
        "total provision higher: the calibration gap of the downturn vintages shows up as "
        "under-provisioning.",
        "",
    ]


def challengers_section(study: Study) -> list[str]:
    rows = [
        {
            "challenger": c.name,
            "Gini test": f"{c.gini_test:.3f}",
            "Gini OOT": f"{c.gini_oot:.3f}",
            "Gini gain OOT [95% CI]": ci(c.gini_gain, "{:+.3f}"),
            "log-loss gain OOT [95% CI]": ci(c.logloss_gain, "{:+.4f}"),
            "result": "passes: goes to independent validation" if c.accepted else "rejected",
        }
        for c in study.challengers
    ]
    rule = next(d for d in study.log.entries if d.title.startswith("Acceptance rule"))
    return [
        "## Machine-learning challengers",
        "",
        f"Rule, logged as {rule.id} before any challenger was scored: {rule.rationale}",
        "",
        md_table(pl.DataFrame(rows)),
        "",
    ]


def statistics_section(study: Study) -> list[str]:
    glm = study.glm
    rows = [
        {
            "variable": r["variable"],
            "L2 coefficient": f"{r['production_coefficient']:+.3f}",
            "GLM coefficient [95% CI]": f"{r['coefficient']:+.3f} [{r['ci_low']:+.3f}, "
            f"{r['ci_high']:+.3f}]",
            "Wald p": f"{r['p_value']:.1e}",
            "LR test p (drop the variable)": f"{r['lr_p_value']:.1e}",
            "VIF": f"{r['vif']:.2f}",
        }
        for r in glm.coefficients.iter_rows(named=True)
    ]
    hl = study.hosmer_lemeshow
    return [
        "## The scorecard as a statistical model",
        "",
        "The same WoE columns refitted as an unpenalized binomial GLM (statsmodels): Wald "
        "and likelihood-ratio tests, 95% confidence intervals and the variance inflation "
        f"factor. McFadden pseudo R2 {glm.pseudo_r2:.3f}, AIC {glm.aic:,.0f}, "
        f"{glm.n:,} train loans.",
        "",
        md_table(pl.DataFrame(rows)),
        "",
        f"Hosmer-Lemeshow by PD decile: test sample statistic {hl['test'].statistic:.1f} "
        f"(p = {hl['test'].p_value:.3f}); out of time {hl['oot'].statistic:.1f} "
        f"(p = {hl['oot'].p_value:.1e}). The fit holds where the model was developed and "
        "breaks in the downturn, as the Jeffreys test by grade shows.",
        "",
    ]


def explainability_section(study: Study) -> list[str]:
    ex = study.explanations
    if ex is None:
        return []
    imp = ex.importance.select(
        "variable",
        pl.col("scorecard").round(3).cast(pl.String).fill_null("not used").alias("scorecard"),
        pl.col("shap").round(3).alias("LightGBM SHAP"),
        pl.col("rank_scorecard").cast(pl.String).fill_null("-").alias("rank, scorecard"),
        pl.col("rank_shap").alias("rank, SHAP"),
    )
    return [
        "## Reason codes against SHAP",
        "",
        "Mean absolute effect on the log-odds of default, out of time: the scorecard's points "
        "(converted to log-odds) against TreeSHAP of the monotonic LightGBM challenger. "
        f"On the {ex.declined:,} out-of-time applicants the policy declines, the scorecard's "
        f"main reason is among the challenger's top 3 drivers in {ex.main_reason_in_top3:.0%} "
        f"of cases and the top-3 reasons overlap by {ex.top3_overlap:.0%}. The challenger's "
        f"main driver is a variable the scorecard does not use in "
        f"{ex.main_driver_outside:.1%} of them. SHAP values add up to the model's log-odds "
        f"(largest error {ex.additivity_error:.0e}).",
        "",
        "![SHAP against points](img/explanations.png)",
        "",
        md_table(imp),
        "",
    ]


def sql_section(study: Study) -> list[str]:
    from pdscore import sql

    oot_start = min(study.split.oot["vintage"].to_list())
    table = sql.modeling_table(study.data, oot_start)
    py = study.data.filter(pl.col("booked")).sort("application_id")
    mismatches = int((table["bad_12m"] != py["bad_12m"]).sum()) + int(
        (table["fpd30"] != py["fpd30"]).sum()
    )
    curves = sql.vintage_curves(study.data).join(
        study.vintages, on=["vintage", "mob"], suffix="_py"
    )
    gap = max(float((curves[c] - curves[f"{c}_py"]).abs().max()) for c in ("ever90", "ever30"))  # type: ignore[arg-type]
    return [
        "## The target in SQL",
        "",
        "The modeling table and the vintage curves rebuilt from two raw tables "
        "(`applications` and the monthly `performance` history) with the queries in "
        "`src/pdscore/sql/`, run on DuckDB: "
        f"{table.height:,} booked loans, {mismatches} differences in `bad_12m` and `fpd30` "
        f"against the Python pipeline, largest gap in the Ever curves {gap:.0e}.",
        "",
    ]


def impact_section(study: Study) -> list[str]:
    s = study.swap
    p = study.params
    pricing = study.pricing_oot.select(
        "grade",
        pl.col("count").alias("loans"),
        pl.col("mean_pd").map_elements(pct, return_dtype=pl.String).alias("predicted PD"),
        pl.col("observed").map_elements(pct, return_dtype=pl.String).alias("observed"),
        pl.col("rate_predicted")
        .map_elements(pct, return_dtype=pl.String)
        .alias("break-even rate (predicted PD)"),
        pl.col("rate_observed")
        .map_elements(pct, return_dtype=pl.String)
        .alias("break-even rate (observed)"),
        pl.col("rate_gap_bps")
        .map_elements(lambda x: f"{x:+.0f}", return_dtype=pl.String)
        .alias("gap (bps)"),
    )
    return [
        "## Business impact (simulation)",
        "",
        "Booked loans of the out-of-time window, ranked by each model. Illustrative economics: "
        f"LGD {pct(p.lgd, 0)}, net margin on good loans {pct(p.margin, 0)}, funding "
        f"{pct(p.funding_rate, 0)}, costs {pct(p.cost_rate, 0)}.",
        "",
        f"* At {pct(s.approval, 0)} approval, the default rate of the approved falls from "
        f"{pct(s.bad_rate_old, 2)} (bureau ranking) to {pct(s.bad_rate_new, 2)} (scorecard).",
        f"* Swap set: {s.swap_in:,} loans enter and {s.swap_out:,} leave. Those that leave "
        f"default at {pct(s.swap_out_bad_rate, 0)}; "
        f"those that enter at {pct(s.swap_in_bad_rate, 0)}.",
        f"* Simulated 12-month result of the approved: {s.profit_new / s.profit_old - 1:+.1%} "
        "against the bureau ranking.",
        f"* Holding the bureau ranking's default rate, the scorecard approves up to "
        f"**{pct(study.same_risk_approval, 0)}** instead of {pct(s.approval, 0)}.",
        *[
            f"* Cut-off at {c.rule}: approves {pct(c.approval, 0)} (PD up to "
            f"{pct(c.pd_cutoff)}), default rate {pct(c.bad_rate, 2)}."
            for c in study.cutoffs
        ],
        f"* The KS cut-off leaves {1 - study.cutoffs[0].profit / study.cutoffs[1].profit:.0%} "
        "of the simulated result on the table. KS measures separation; the cut-off comes "
        "from the cost of each error.",
        "",
        "![Strategy curve](img/strategy_curve.png)",
        "",
        "Pricing by grade (one-period break-even rate). A negative gap means the grade is "
        "priced below the risk it showed:",
        "",
        md_table(pricing),
        "",
    ]


def backtest_section(study: Study) -> list[str]:
    from pdscore.backtest import INDICATORS

    names = {
        "fpd30": "FPD30",
        "ever30_m3": "Ever30 MOB3",
        "ever30_m6": "Ever30 MOB6",
        "ever90_m6": "Ever90 MOB6",
        "ever90_m12": "Ever90 MOB12",
        "over90_m12": "Over90 MOB12",
    }
    ba = study.before_after.with_columns(
        pl.col(c).map_elements(pct, return_dtype=pl.String)
        for c in ["kept", *INDICATORS, "provision_rate"]
    ).with_columns(
        pl.col("result_vs_before").map_elements(lambda x: f"{x:+.1%}", return_dtype=pl.String)
    )
    ba = ba.rename({**names, "provision_rate": "PDD", "result_vs_before": "result vs booked"})
    w = study.warnings
    caught = w.filter(pl.col("target_breach") & pl.col("first_alarm_mob").is_not_null())
    false = w.filter(~pl.col("target_breach") & pl.col("first_alarm_mob").is_not_null())
    versions = study.versions.select(
        "version",
        "anchor",
        pl.col("intercept_shift").map_elements(lambda x: f"{x:+.2f}", return_dtype=pl.String),
        pl.col("mean_pd").map_elements(pct, return_dtype=pl.String).alias("mean PD"),
        pl.col("observed").map_elements(pct, return_dtype=pl.String).alias("observed"),
        (
            pl.col("grades_passing").cast(pl.String) + " of " + pl.col("grades").cast(pl.String)
        ).alias("grades passing Jeffreys"),
        pl.col("provision_rate").map_elements(pct, return_dtype=pl.String).alias("PDD"),
    )
    exp = study.expectation.select(
        pl.col("indicator").replace_strict(names),
        pl.col("readable_at_mob").alias("readable at MOB"),
        pl.col("expected").map_elements(pct, return_dtype=pl.String).alias("expected"),
        pl.col("alert_above").map_elements(pct, return_dtype=pl.String).alias("alert above"),
        pl.col("expected_now")
        .map_elements(pct, return_dtype=pl.String)
        .alias(f"expected now (x{study.early_factor:.2f})"),
    )
    seg = study.policy_tree.segments.with_columns(
        pl.col("share").map_elements(lambda x: pct(x, 0), return_dtype=pl.String),
        pl.col("bad_rate").map_elements(pct, return_dtype=pl.String),
    ).rename({"bad_rate": "bad rate"})
    psi = float(study.segments_oot["psi"].to_numpy().max())
    return [
        "## Backtest: before and after the model",
        "",
        f"The booked vintages replayed as if the model had been in production with a policy "
        f"that approves grades up to {study.policy.last_approved} (PD below "
        f"{pct(study.policy.pd_cutoff(study.model), 0)}). Only booked loans have an outcome, "
        "so the backtest removes loans and never adds the ones the old policy declined. "
        "The bureau tightened to the same volume is the fair comparison. Development "
        "vintages are in-sample for the model; out of time is the honest test.",
        "",
        md_table(ba),
        "",
        "![Before and after](img/before_after.png)",
        "",
        "### Early warning",
        "",
        "Expected rate for each out-of-time vintage: the development rate card by grade, "
        "weighted by the vintage's grade mix, with a 95% band for its volume. "
        f"Of the {int(w['target_breach'].sum())} vintages whose Ever90 at MOB 12 ended above "
        f"the band, {caught.height} had raised an alarm earlier (first alarm at MOB "
        f"{', '.join(str(x) for x in caught['first_alarm_mob'].to_list()) or '-'}). "
        f"False alarms: {false.height}.",
        "",
        "![Early warning](img/early_warning.png)",
        "",
        "### Calibrated or re-calibrated PD",
        "",
        "Same scorecard; only the intercept moves (Baranwal, 2026). Checked on the last "
        "three out-of-time vintages:",
        "",
        md_table(versions),
        "",
        "### What to expect from the next vintages",
        "",
        "Grade mix the policy approved in the last three vintages, one month of volume:",
        "",
        md_table(exp),
        "",
        "### Policy segments",
        "",
        "Constrained tree over the PD and three policy variables outside the model, "
        "in the spirit of Gebara (2026), with illustrative minimums. "
        "Decisions use an illustrative appetite: approve below 10%, decline "
        f"from 16%. Highest monthly PSI of the segment mix out of time: {psi:.3f}.",
        "",
        md_table(seg),
        "",
    ]


def stability_section(table: pl.DataFrame) -> list[str]:
    def span(col: str, fmt: str = "{:.3f}") -> str:
        s = table[col]
        return f"{fmt.format(s.median())} ({fmt.format(s.min())} to {fmt.format(s.max())})"

    def p(col: str) -> str:
        return span(col, "{:.1%}")

    n = table.height
    challengers = [c.removesuffix("_accepted") for c in table.columns if c.endswith("_accepted")]
    rows = [
        {"result": "OOT Gini of the scorecard", "median (min to max)": span("gini_oot", "{:.2f}")},
        {
            "result": "OOT Gini of the bureau score alone",
            "median (min to max)": span("gini_bureau_oot", "{:.2f}"),
        },
        {
            "result": "Gini gain over the bureau score",
            "median (min to max)": span("gain", "{:+.2f}"),
        },
        {
            "result": "Seeds where that gain's 95% CI is above zero",
            "median (min to max)": f"{int((table['gain_low'] > 0).sum())} of {n}",
        },
        {
            "result": "Default rate at 80% approval, bureau ranking",
            "median (min to max)": p("bad_rate_old"),
        },
        {
            "result": "Default rate at 80% approval, scorecard",
            "median (min to max)": p("bad_rate_new"),
        },
        {
            "result": "Simulated result vs bureau ranking",
            "median (min to max)": span("profit_change", "{:+.1%}"),
        },
        {
            "result": "Approval at the bureau ranking's risk",
            "median (min to max)": span("same_risk_approval", "{:.0%}"),
        },
        {
            "result": "Grades failing the Jeffreys test out of time",
            "median (min to max)": span("grades_failing", "{:.0f}"),
        },
        {
            "result": "Roll rate 31-60 to 61-90 days past due",
            "median (min to max)": span("roll_30_60", "{:.0%}"),
        },
        {
            "result": "Approval at the maximum-KS cut-off",
            "median (min to max)": span("ks_cutoff_approval", "{:.0%}"),
        },
        {
            "result": "Simulated result lost by cutting at maximum KS",
            "median (min to max)": span("ks_cutoff_loss", "{:.0%}"),
        },
        {"result": "Provision / balance", "median (min to max)": p("provision_rate")},
        {
            "result": "Coverage of the 90+ balance",
            "median (min to max)": span("coverage_90", "{:.1f}x"),
        },
        {
            "result": "Ever90 MOB12 out of time: booked",
            "median (min to max)": p("ever90_m12_before"),
        },
        {
            "result": "Ever90 MOB12 out of time: with the model",
            "median (min to max)": p("ever90_m12_model"),
        },
        {
            "result": "Ever90 MOB12 out of time: bureau, same volume",
            "median (min to max)": p("ever90_m12_bureau"),
        },
        {
            "result": "PDD out of time: booked / with the model",
            "median (min to max)": f"{p('provision_before')} / {p('provision_model')}",
        },
        {
            "result": "Vintages with the target above its band, caught early",
            "median (min to max)": f"{int(table['caught_early'].sum())} of "
            f"{int(table['target_breaches'].sum())} (false alarms: "
            f"{int(table['false_alarms'].sum())})",
        },
        {
            "result": "Early read (Ever30 MOB3, observed / expected)",
            "median (min to max)": span("early_factor", "{:.2f}x"),
        },
        {
            "result": "Grades passing Jeffreys, last 3 vintages: calibrated / matured / early",
            "median (min to max)": f"{float(np.median(table['passing_cal'].to_numpy())):.0f} / "
            f"{float(np.median(table['passing_matured'].to_numpy())):.0f} / "
            f"{float(np.median(table['passing_early'].to_numpy())):.0f}",
        },
    ] + [
        {
            "result": f"Challenger {c} passes the rule",
            "median (min to max)": f"{int(table[f'{c}_accepted'].sum())} of {n} seeds "
            f"(Gini gain {span(f'{c}_gain', '{:+.3f}')})",
        }
        for c in challengers
    ]
    shap_rows = []
    if "shap_main_in_top3" in table.columns:
        shap_rows = [
            {
                "result": "Declines whose main reason is in the LightGBM SHAP top 3",
                "median (min to max)": span("shap_main_in_top3", "{:.0%}"),
            },
            {
                "result": "Overlap of the top-3 reasons, scorecard and SHAP",
                "median (min to max)": span("shap_top3_overlap", "{:.0%}"),
            },
        ]
    stat_rows = [
        {
            "result": "Largest GLM p-value among the scorecard variables",
            "median (min to max)": span("glm_max_p", "{:.1e}"),
        },
        {
            "result": "Largest VIF among the scorecard variables",
            "median (min to max)": span("glm_max_vif", "{:.2f}"),
        },
        {
            "result": "Hosmer-Lemeshow passes (p >= 0.05): test / out of time",
            "median (min to max)": f"{int((table['hl_p_test'] >= 0.05).sum())} / "
            f"{int((table['hl_p_oot'] >= 0.05).sum())} of {n} seeds",
        },
    ]
    rows = rows + stat_rows + shap_rows
    return [
        "## Stability across synthetic datasets",
        "",
        f"One run is one draw. The whole study was repeated on {n} independent synthetic "
        "datasets (seeds in `docs/stability.csv`); the table shows the median and the range.",
        "",
        md_table(pl.DataFrame(rows)),
        "",
    ]


def ai_section(study: Study) -> list[str]:
    lines = ["## AI-written explanations", ""]
    reports: list[tuple[str, EvalReport]] = []
    for lang in ("en", "pt-BR"):
        cases = sample_cases(study.model, study.split.oot, language=lang)
        reports.append((f"template, {lang}", evaluate(TemplateWriter(), cases)))
        if RECORDS.exists() and any(RECORDS.glob(f"*_{lang}.json")):
            reports.append((f"Claude (replayed), {lang}", evaluate(ReplayWriter(RECORDS), cases)))
    rows = [
        {
            "writer": name,
            "cases": len(r.cases),
            "faithful": pct(r.pass_rate, 0),
            "issues": ", ".join(f"{k}: {v}" for k, v in sorted(r.issue_counts().items())) or "none",
        }
        for name, r in reports
    ]
    lines += [md_table(pl.DataFrame(rows)), ""]
    sens = pl.concat(
        checker_sensitivity(list(r.cases)).with_columns(
            pl.lit(name.split(", ")[1]).alias("language")
        )
        for name, r in reports
        if name.startswith("template")
    ).select(
        "language",
        "mutation",
        "expected_issue",
        "planted",
        "caught",
        pl.col("detection_rate")
        .map_elements(lambda x: pct(x, 0), return_dtype=pl.String)
        .alias("caught (%)"),
    )
    lines += [
        "Errors planted on purpose in faithful explanations, and how many the check caught:",
        "",
        md_table(sens),
        "",
    ]
    return lines


def main() -> None:
    IMG.mkdir(parents=True, exist_ok=True)
    study = run_study()
    report.plot_gini_by_vintage(study, IMG / "gini_by_vintage.png")
    report.plot_calibration(study, IMG / "calibration_oot.png")
    report.plot_strategy_curve(study, IMG / "strategy_curve.png")
    report.plot_vintages(study, IMG / "vintage_curves.png")
    report.plot_roll_rates(study, IMG / "roll_rates.png")
    report.plot_before_after(study, IMG / "before_after.png")
    report.plot_early_warning(study, IMG / "early_warning.png")
    report.plot_explanations(study, IMG / "explanations.png")
    study.log.write(DOCS / "decisions.md")
    (DOCS / "model_card.md").write_text(model_card(study), encoding="utf-8")
    table = stability()
    table.write_csv(DOCS / "stability.csv")

    sc = study.model.scorecard
    lines = [
        "# Results",
        "",
        "Generated by `examples/case_study.py`. **All data are synthetic** and every money "
        "figure is a simulation with illustrative parameters.",
        "",
        f"Scorecard: {len(sc.features)} variables ({', '.join(sc.features)}). "
        "Full selection trail in [decisions.md](decisions.md).",
        "",
        *bottom_line_section(study, table),
        *metrics_section(study),
        *calibration_section(study),
        *portfolio_section(study),
        *statistics_section(study),
        *challengers_section(study),
        *explainability_section(study),
        *sql_section(study),
        *impact_section(study),
        *backtest_section(study),
        *stability_section(table),
        *ai_section(study),
    ]
    (DOCS / "results.md").write_text("\n".join(lines), encoding="utf-8")
    print("wrote docs/results.md, docs/decisions.md, docs/model_card.md and docs/img/*.png")


if __name__ == "__main__":
    main()
