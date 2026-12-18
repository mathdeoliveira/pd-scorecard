"""The model card: one document per model version, generated from the study itself.

A model that goes to production needs a document that Risk, Policy and audit can read
without running code: what the model is for and not for, the data and the target, how it
was selected, how it performs out of time, where it fails, how it will be watched and who
signs off. Following Mitchell et al. (2019) and the documentation expectations of model
risk guidance (Federal Reserve, SR 26-2), the card is written from the study's own numbers,
so it cannot drift from the code that produced them. Every release regenerates it.
"""

from __future__ import annotations

from datetime import date
from importlib.metadata import PackageNotFoundError, version

import polars as pl

from pdscore.data import FEATURES
from pdscore.features import ENGINEERED
from pdscore.pipeline import Study

#: Monitoring triggers used in this project (illustrative, to be set by each lender).
TRIGGERS: tuple[tuple[str, str, str], ...] = (
    ("PSI of the grade mix, development vs month", "above 0.10", "above 0.25"),
    ("PSI of each scorecard variable (CSI)", "above 0.10", "above 0.25"),
    (
        "Gini, 3 latest readable vintages with 100+ events",
        "5 points below development",
        "10 points below",
    ),
    ("Grades failing the Jeffreys test", "2 grades", "3 grades or more"),
    ("Early indicators (FPD30, Ever30 at MOB 3) vs expected band", "1 vintage above", "2 in a row"),
    ("Hosmer-Lemeshow p-value on the latest matured vintages", "below 0.05", "below 0.01"),
)


def _version() -> str:
    try:
        return version("pd-scorecard")
    except PackageNotFoundError:  # pragma: no cover - running from a source tree
        return "unknown"


def _pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return out


def model_card(study: Study, generated: date | None = None) -> str:
    """Markdown model card for the model in ``study``."""
    sc = study.model.scorecard
    split = study.split
    ts = study.target
    fs = study.features
    v2_verdict = (
        "passes the rule: next step is independent validation"
        if fs.accepted
        else "below the rule: this version stays"
    )
    nr = {r["threshold"]: r["went_on_to_90"] for r in ts.no_return.iter_rows(named=True)}
    nr30, nr60 = nr["30+ days"], nr["60+ days"]
    cap = {r["target"]: r["captures_chosen_bads"] for r in ts.comparison.iter_rows(named=True)}
    cap6, cap9 = cap["ever90_m6"], cap["ever90_m9"]
    cal = study.calibration_oot
    failing = cal.filter(~pl.col("passes"))["grade"].to_list()
    glm = study.glm.coefficients
    hl = study.hosmer_lemeshow
    iv = {f: sc.binnings[f].iv for f in sc.features}

    lines = [
        f"# Model card: application PD scorecard, version {_version()}",
        "",
        f"Generated from the study on {(generated or date.today()).isoformat()}, synthetic "
        f"dataset seed {study.seed} ({study.n:,} applications). Every number below comes from "
        "synthetic data and illustrates the method; none describes a real lender.",
        "",
        "## 1. Model details",
        "",
        *_table(
            ["Item", "Value"],
            [
                ["Type", "Logistic regression on WoE (scorecard with points), L2 alpha 1.0"],
                ["Output", "Score (points), 12-month PD and grade A to G on the master scale"],
                [
                    "Calibration",
                    "Platt on the test sample, anchored to the development "
                    "central tendency (vintages weighted equally)",
                ],
                [
                    "Variables",
                    f"{len(sc.features)} of {len(FEATURES)} candidates: " + ", ".join(sc.features),
                ],
                [
                    "Points scale",
                    f"{sc.scaling.base_score:.0f} points at odds "
                    f"{sc.scaling.base_odds:.0f}:1, {sc.scaling.pdo:.0f} points to double the odds",
                ],
                ["Code", "`pdscore.build_model`; decisions in `docs/decisions.md`"],
            ],
        ),
        "",
        "## 2. Intended use",
        "",
        "- **For:** ranking and pricing personal-loan applications at origination, setting "
        "the approval cut-off by grade, stage-1 provision input and reason codes for declines.",
        "- **Not for:** behaviour scoring of loans already on book, collections, limit "
        "management, other products or populations outside the development window. The PD is "
        "a long-run level: for provisions in a downturn, use the re-calibrated level "
        "(`recalibrate`).",
        "",
        "## 3. Data and target",
        "",
        *_table(
            ["Sample", "Loans", "Vintages", "Bad rate"],
            [
                [
                    name,
                    f"{f.height:,}",
                    f"{min(f['vintage'].to_list())} to {max(f['vintage'].to_list())}",
                    _pct(f["bad_12m"].cast(pl.Float64).mean()),  # type: ignore[arg-type]
                ]
                for name, f in (
                    ("train", split.train),
                    ("test", split.test),
                    ("out of time", split.oot),
                )
            ],
        ),
        "",
        "- **Target:** 90+ days past due at any month end up to month 12 on book (ever 90 at "
        "MOB 12). The same definition is written in SQL in `pdscore/sql/modeling_table.sql`; "
        "the alternatives below in `pdscore/sql/target_definitions.sql`.",
        f"- **Why 90 days:** of the loans 30+ days late by MOB 6, {nr30:.0%} reached 90+ "
        f"within 12 months (60+: {nr60:.0%}); 90 days is also the default definition of the "
        "provision and capital rules.",
        f"- **Why 12 months:** a 6-month window catches {cap6:.0%} of the 12-month bads and a "
        f"9-month one {cap9:.0%}; 12 months matches the 12-month PD of stage 1.",
        f"- **Indeterminates** (30-89 days, never 90+, {ts.indeterminates.share_dev:.1%} of "
        "development) are kept as goods: the model scores every applicant.",
        "- **Population:** booked loans only, the only ones with an outcome. Applications the "
        "legacy policy declined have no performance (no reject inference in this version).",
        "- **Split:** the last 6 vintages are out of time; the rest is split at random, 70% "
        "train and 30% test.",
        "",
        "Alternative targets, each with the scorecard refitted on it (out of time):",
        "",
        *_table(
            ["Target", "Bad rate (dev)", "Bads in train", "Gini on itself", "Gini on chosen"],
            [
                [
                    r["definition"],
                    _pct(r["bad_rate_dev"]),
                    f"{r['bads_in_train']:,}",
                    f"{r['gini_oot_own']:.3f}",
                    f"{r['gini_oot_chosen']:.3f}",
                ]
                for r in ts.comparison.iter_rows(named=True)
            ],
        ),
        "",
        "## 4. Variables and statistical tests",
        "",
        "Production coefficients are L2-penalized; the GLM columns refit the same WoE without "
        "penalty (statsmodels) to read significance and redundancy.",
        "",
        *_table(
            ["Variable", "IV", "Coefficient", "GLM coef. [95% CI]", "Wald p", "LR p", "VIF"],
            [
                [
                    r["variable"],
                    f"{iv[r['variable']]:.3f}",
                    f"{r['production_coefficient']:+.3f}",
                    f"{r['coefficient']:+.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]",
                    f"{r['p_value']:.1e}",
                    f"{r['lr_p_value']:.1e}",
                    f"{r['vif']:.2f}",
                ]
                for r in glm.iter_rows(named=True)
            ],
        ),
        "",
        f"McFadden pseudo R2 {study.glm.pseudo_r2:.3f}; AIC {study.glm.aic:,.0f} on "
        f"{study.glm.n:,} loans. Largest gap between the penalized and the GLM coefficients: "
        f"{study.glm.max_penalty_shift:.3f}.",
        "",
        f"**Redevelopment candidate.** {len(ENGINEERED)} variables built from the raw bureau "
        "history as of the application date (inquiry windows, utilization averages and "
        "trends, recent delinquency; catalog in `docs/feature_catalog.md`). The scorecard "
        f"refitted with them (v2) keeps {int(fs.catalog['in_v2'].sum())} and reaches an "
        f"out-of-time Gini of {fs.gini_oot_v2:.3f} against {fs.gini_oot_v1:.3f}: gain "
        f"{fs.gain.estimate:+.3f} [{fs.gain.low:+.3f}, {fs.gain.high:+.3f}], "
        f"{v2_verdict}.",
        "",
        "## 5. Performance",
        "",
        *_table(
            ["Sample", "Gini [95% CI]", "KS", "Brier", "Bad rate", "Mean PD"],
            [
                [
                    m.sample,
                    f"{m.gini.estimate:.3f} [{m.gini.low:.3f}, {m.gini.high:.3f}]",
                    f"{m.ks:.3f}",
                    f"{m.brier:.4f}",
                    _pct(m.bad_rate, 2),
                    _pct(m.mean_pd, 2),
                ]
                for m in study.metrics
            ],
        ),
        "",
        f"- Out-of-time Gini gain over the bureau score alone: "
        f"{study.gain_over_bureau.estimate:+.3f} [{study.gain_over_bureau.low:+.3f}, "
        f"{study.gain_over_bureau.high:+.3f}] (paired bootstrap).",
        f"- PSI of the grade mix, development vs out of time: {study.psi_grade:.3f}.",
        f"- Hosmer-Lemeshow by PD decile: test p = {hl['test'].p_value:.3f}; out of time "
        f"p = {hl['oot'].p_value:.1e}.",
        f"- Jeffreys test by grade, out of time: {len(failing)} of {cal.height} grades fail"
        + (f" ({', '.join(failing)})." if failing else "."),
        "",
        "## 6. Challengers",
        "",
        "Acceptance rule fixed before scoring: OOT Gini gain and OOT log-loss gain, both with "
        "the 95% paired-bootstrap interval above zero.",
        "",
        *_table(
            ["Challenger", "OOT Gini", "Gain [95% CI]", "Result"],
            [
                [
                    c.name,
                    f"{c.gini_oot:.3f}",
                    f"{c.gini_gain.estimate:+.3f} [{c.gini_gain.low:+.3f}, "
                    f"{c.gini_gain.high:+.3f}]",
                    "passes: to independent validation" if c.accepted else "rejected",
                ]
                for c in study.challengers
            ],
        ),
        "",
    ]
    ex = study.explanations
    if ex is not None:
        lines += [
            "## 7. Explainability",
            "",
            "- **Customer reasons:** the scorecard's reason codes (gap to the best bin of each "
            "variable), turned into text by a template or by AI under a faithfulness check.",
            f"- **Challenger reasons (TreeSHAP, LightGBM):** on {ex.declined:,} out-of-time "
            f"declines, the scorecard's main reason is among the challenger's top 3 drivers in "
            f"{_pct(ex.main_reason_in_top3, 0)} of cases; the top 3 overlap by "
            f"{_pct(ex.top3_overlap, 0)}; the challenger's main driver is a variable the "
            f"scorecard does not use in {_pct(ex.main_driver_outside, 1)}.",
            "",
        ]
    lines += [
        "## 8. Limitations",
        "",
        "- Synthetic data: the relationships were written by hand and the true PD is known.",
        "- Fitted on booked loans only; the effect of approving the declined is not observed.",
        "- The PD level follows the development window and lags a downturn by about a year "
        "(see the Jeffreys and Hosmer-Lemeshow results out of time).",
        "- Economics in the impact study are illustrative (LGD 60%, net margin 20%).",
        "",
        "## 9. Monitoring plan",
        "",
        "Run monthly with `pdscore monitor --as-of YYYY-MM`: stability, early indicators of the "
        "live vintages, Gini on the latest readable vintages and calibration on the matured "
        "ones, each against these levels.",
        "",
        *_table(
            ["Indicator", "Review", "Act (re-calibrate or redevelop)"], [list(t) for t in TRIGGERS]
        ),
        "",
        "## 10. Sign-off",
        "",
        *_table(
            ["Role", "Name", "Date"],
            [
                ["Model owner", "", ""],
                ["Independent validation", "", ""],
                ["Risk committee", "", ""],
            ],
        ),
        "",
        "Portfolio project: no real sign-off. The table shows where each approval would go.",
        "",
    ]
    return "\n".join(lines)
