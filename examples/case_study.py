"""Run the full study and write ``docs/results.md``, ``docs/decisions.md`` and the charts.

    uv run python examples/case_study.py

Everything is synthetic. If recorded Claude answers exist in ``docs/ai/recorded``, the AI
section also reports on them (replayed, no API call).
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from pdscore import report
from pdscore.ai_eval import EvalReport, checker_sensitivity, evaluate, sample_cases
from pdscore.llm import ReplayWriter, TemplateWriter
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
        "",
        "![Strategy curve](img/strategy_curve.png)",
        "",
        "Pricing by grade (one-period break-even rate). A negative gap means the grade is "
        "priced below the risk it showed:",
        "",
        md_table(pricing),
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
    ] + [
        {
            "result": f"Challenger {c} passes the rule",
            "median (min to max)": f"{int(table[f'{c}_accepted'].sum())} of {n} seeds "
            f"(Gini gain {span(f'{c}_gain', '{:+.3f}')})",
        }
        for c in challengers
    ]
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
    study.log.write(DOCS / "decisions.md")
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
        *metrics_section(study),
        *calibration_section(study),
        *challengers_section(study),
        *impact_section(study),
        *stability_section(table),
        *ai_section(study),
    ]
    (DOCS / "results.md").write_text("\n".join(lines), encoding="utf-8")
    print("wrote docs/results.md, docs/decisions.md and docs/img/*.png")


if __name__ == "__main__":
    main()
