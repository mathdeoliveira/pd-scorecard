"""Feature engineering from the raw bureau history, as of the application date.

Every variable here is built from :mod:`pdscore.history` with one rule: only what existed
before the decision. Inquiries count if they happened strictly before the application date
(the lender's own inquiry, on that date, does not count). Bureau snapshots count if their
reference month ended before the application month. Windows are measured back from the
application date, never from today.

The same variables are written in SQL in ``pdscore/sql/features.sql`` and tested against
this module. :func:`build_features` with ``point_in_time=False`` builds them the wrong way,
from the whole table as it stands today, to measure what that leak does.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from pdscore.binning import fit_binning
from pdscore.challengers import AcceptanceRule
from pdscore.data import FEATURES, Split
from pdscore.decisions import DecisionLog
from pdscore.history import HISTORY_MONTHS, History
from pdscore.model import PDModel, build_model
from pdscore.validation import Interval, bootstrap_gini_gain, bootstrap_logloss_gain, gini


@dataclass(frozen=True)
class FeatureSpec:
    source: str
    window: str
    definition: str


#: Candidate variables built from the raw history, with how each one is defined.
SPECS: dict[str, FeatureSpec] = {
    "inq_30d": FeatureSpec("inquiries", "30 days", "inquiries in the 30 days before"),
    "inq_180d": FeatureSpec("inquiries", "180 days", "inquiries in the 180 days before"),
    "inq_365d": FeatureSpec("inquiries", "365 days", "inquiries in the 365 days before"),
    "inq_recent_share": FeatureSpec(
        "inquiries", "90 / 365 days", "share of the year's inquiries made in the last 90 days"
    ),
    "util_avg_3m": FeatureSpec(
        "bureau_monthly", "3 months", "mean revolving balance over limit, last 3 months"
    ),
    "util_avg_12m": FeatureSpec(
        "bureau_monthly", "12 months", "mean revolving balance over limit, last 12 months"
    ),
    "util_max_12m": FeatureSpec(
        "bureau_monthly", "12 months", "highest revolving balance over limit, last 12 months"
    ),
    "util_trend_6m": FeatureSpec(
        "bureau_monthly", "6 months", "mean utilization of months 1-3 minus months 4-6"
    ),
    "balance_growth_6m": FeatureSpec(
        "bureau_monthly", "6 months", "revolving balance last month over 6 months ago, minus 1"
    ),
    "worst_dpd_3m": FeatureSpec(
        "bureau_monthly", "3 months", "worst delinquency bucket on any tradeline, last 3 months"
    ),
    "worst_dpd_12m": FeatureSpec(
        "bureau_monthly", "12 months", "worst delinquency bucket on any tradeline, last 12 months"
    ),
    "months_since_delinquent": FeatureSpec(
        "bureau_monthly", "12 months", "months since the last month late on any tradeline"
    ),
    "delinquent_months_12m": FeatureSpec(
        "bureau_monthly", "12 months", "months late on any tradeline, last 12 months"
    ),
}
ENGINEERED: tuple[str, ...] = tuple(SPECS)
#: Rebuilt snapshot variables, used to check the raw tables against the application table.
REBUILT: tuple[str, ...] = ("inquiries_90d_rebuilt", "revolving_utilization_rebuilt")


def _inquiry_features(history: History, point_in_time: bool) -> pl.DataFrame:
    days = (pl.col("application_date") - pl.col("inquiry_date")).dt.total_days()
    inq = history.inquiries.join(
        history.applications.select("application_id", "application_date"), on="application_id"
    ).with_columns(days.alias("days"))
    low = 1 if point_in_time else -(10**6)

    def window(w: int) -> pl.Expr:
        return ((pl.col("days") >= low) & (pl.col("days") <= w)).sum().cast(pl.Int64)

    return inq.group_by("application_id").agg(
        window(30).alias("inq_30d"),
        window(90).alias("inquiries_90d_rebuilt"),
        window(180).alias("inq_180d"),
        window(365).alias("inq_365d"),
    )


def _bureau_features(history: History, point_in_time: bool) -> pl.DataFrame:
    b = history.bureau_monthly.join(
        history.applications.select("application_id", "application_date"), on="application_id"
    )
    if point_in_time:
        months = (
            pl.col("application_date").dt.year() * 12 + pl.col("application_date").dt.month()
        ) - (pl.col("reference_month").dt.year() * 12 + pl.col("reference_month").dt.month())
        b = b.with_columns(months.alias("k"))
    else:  # the latest snapshots in the table, whatever their date
        b = b.with_columns(
            pl.col("reference_month")
            .rank("ordinal", descending=True)
            .over("application_id")
            .cast(pl.Int64)
            .alias("k")
        )
    b = b.filter(pl.col("k").is_between(1, HISTORY_MONTHS)).with_columns(
        (pl.col("revolving_balance") / pl.col("revolving_limit")).alias("util"),
        (pl.col("worst_dpd_bucket") >= 1).alias("late"),
    )
    util, k = pl.col("util"), pl.col("k")
    balance = pl.col("revolving_balance")
    out = b.group_by("application_id").agg(
        util.filter(k == 1).first().alias("revolving_utilization_rebuilt"),
        util.filter(k <= 3).mean().alias("util_avg_3m"),
        util.mean().alias("util_avg_12m"),
        util.max().alias("util_max_12m"),
        (util.filter(k <= 3).mean() - util.filter(k.is_between(4, 6)).mean()).alias(
            "util_trend_6m"
        ),
        balance.filter(k == 1).first().alias("_b1"),
        balance.filter(k == 6).first().alias("_b6"),
        pl.col("worst_dpd_bucket").filter(k <= 3).max().alias("worst_dpd_3m"),
        pl.col("worst_dpd_bucket").max().alias("worst_dpd_12m"),
        k.filter(pl.col("late")).min().alias("months_since_delinquent"),
        pl.col("late").sum().cast(pl.Int64).alias("delinquent_months_12m"),
    )
    growth = (
        pl.when(pl.col("_b6") > 0)
        .then((pl.col("_b1") / pl.col("_b6") - 1).clip(-1.0, 5.0))
        .otherwise(None)
    )
    return out.with_columns(growth.alias("balance_growth_6m")).drop("_b1", "_b6")


def build_features(history: History, point_in_time: bool = True) -> pl.DataFrame:
    """One row per application with every engineered variable and the rebuilt snapshot.

    Thin-file applicants have no bureau rows: their bureau variables are missing and get a
    bin of their own. Applicants with no inquiry in a window get zero.
    """
    inq = _inquiry_features(history, point_in_time)
    bur = _bureau_features(history, point_in_time)
    counts = ("inq_30d", "inquiries_90d_rebuilt", "inq_180d", "inq_365d")
    out = (
        history.applications.select("application_id")
        .join(inq, on="application_id", how="left")
        .join(bur, on="application_id", how="left")
        .with_columns(pl.col(c).fill_null(0) for c in counts)
        .with_columns(
            pl.when(pl.col("inq_365d") > 0)
            .then(pl.col("inquiries_90d_rebuilt") / pl.col("inq_365d"))
            .otherwise(None)
            .alias("inq_recent_share")
        )
    )
    return out.select("application_id", *ENGINEERED, *REBUILT)


def with_features(frame: pl.DataFrame, features: pl.DataFrame) -> pl.DataFrame:
    """The application frame with the engineered variables joined on ``application_id``."""
    return frame.join(features.select("application_id", *ENGINEERED), on="application_id")


@dataclass(frozen=True)
class FeatureStudy:
    """The engineered variables put to work: a scorecard v2 and the leakage check."""

    #: One row per engineered variable: source, window, definition, IV and whether v2 uses it.
    catalog: pl.DataFrame
    #: The rebuilt ``inquiries_90d`` and ``revolving_utilization`` match the application table.
    snapshot_consistent: bool
    v2: PDModel
    gini_oot_v1: float
    gini_oot_v2: float
    gain: Interval
    logloss_gain: Interval
    accepted: bool
    #: Default rate at 80% approval out of time, ranking by v1 and by v2.
    bad_rate_80_v1: float
    bad_rate_80_v2: float
    #: The same pipeline on leaky variables: Gini on the test sample, and out of time when
    #: scored on what production sees (point-in-time variables).
    gini_test_leaky: float
    gini_test_v2: float
    gini_oot_leaky_in_production: float
    #: Mean PD over the observed default rate in development, scored on point-in-time data.
    level_v2: float
    level_leaky_in_production: float
    #: Variables the selection flagged for review (IV above 0.5) in the leaky build.
    leaky_flagged: tuple[str, ...]


def catalog_markdown(study: FeatureStudy) -> str:
    """The feature catalog as markdown: what each variable is and when it can be read."""
    rows = [
        "| Variable | Source | Window | Definition | Missing | IV | IV if leaky | In v2 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in study.catalog.iter_rows(named=True):
        rows.append(
            f"| `{r['feature']}` | {r['source']} | {r['window']} | {r['definition']} | "
            f"{r['missing']:.0%} | {r['iv']:.3f} | {r['iv_if_leaky']:.3f} | "
            f"{'yes' if r['in_v2'] else ''} |"
        )
    return "\n".join(
        [
            "# Feature catalog",
            "",
            "Variables built from the raw bureau history (`pdscore/features.py`, and the same "
            "in `pdscore/sql/features.sql`). Synthetic data.",
            "",
            "**Available at the decision:** inquiries strictly before the application date "
            "(the lender's own inquiry, on that date, is out); bureau months whose reference "
            "month ended before the application month. Windows run back from the application "
            "date. Thin-file applicants have no bureau rows, so their bureau variables are "
            "missing and get a bin of their own.",
            "",
            "IV on the train sample. *IV if leaky* is the same variable built from the whole "
            "table, including what happened after the decision: the gap is the leak.",
            "",
            *rows,
            "",
        ]
    )


def _bad_rate_at(y: np.ndarray, pd: np.ndarray, approval: float) -> float:
    order = np.argsort(pd, kind="stable")
    take = order[: round(approval * len(pd))]
    return float(y[take].mean())


def feature_study(
    data: pl.DataFrame,
    split: Split,
    history: History,
    champion: PDModel,
    log: DecisionLog,
    rule: AcceptanceRule | None = None,
    target: str = "bad_12m",
) -> FeatureStudy:
    """Build the variables, refit the scorecard with them and judge it by ``rule``."""
    r = rule or AcceptanceRule()
    pit = build_features(history)
    leaky = build_features(history, point_in_time=False)
    check = data.select("application_id", "inquiries_90d", "revolving_utilization").join(
        pit.select("application_id", *REBUILT), on="application_id"
    )
    util_gap = (check["revolving_utilization"] - check["revolving_utilization_rebuilt"]).abs()
    consistent = bool(
        (check["inquiries_90d"] == check["inquiries_90d_rebuilt"]).all()
        and (check["revolving_utilization"].is_null() == check[REBUILT[1]].is_null()).all()
        and float(util_gap.fill_null(0.0).max()) < 1e-3  # type: ignore[arg-type]
    )

    def extend(feats: pl.DataFrame) -> Split:
        return Split(
            with_features(split.train, feats),
            with_features(split.test, feats),
            with_features(split.oot, feats),
        )

    s2, sl = extend(pit), extend(leaky)
    candidates = (*FEATURES, *ENGINEERED)
    v2 = build_model(s2, DecisionLog(), features=candidates, target=target)
    leak_log = DecisionLog()
    v_leak = build_model(sl, leak_log, features=candidates, target=target)

    y_oot = s2.oot[target].cast(pl.Int64).to_numpy()
    y_test = s2.test[target].cast(pl.Int64).to_numpy()
    pd_v1, pd_v2 = champion.pd(split.oot), v2.pd(s2.oot)
    gain = bootstrap_gini_gain(y_oot, pd_v2, pd_v1, n_boot=r.n_boot, level=r.level)
    ll_gain = bootstrap_logloss_gain(y_oot, pd_v2, pd_v1, n_boot=r.n_boot, level=r.level)
    accepted = r.accepts(gain, ll_gain)

    dev2 = pl.concat([s2.train, s2.test])
    rate_dev = float(dev2[target].cast(pl.Float64).to_numpy().mean())
    flagged = tuple(
        f
        for d in leak_log.entries
        if d.title.startswith("Keep, but review")
        for f in d.title.split(": ", 1)[1].split(", ")
    )

    train_bins = fit_binning(s2.train, ENGINEERED, target)
    leak_bins = fit_binning(sl.train, ENGINEERED, target)
    catalog = pl.DataFrame(
        [
            {
                "feature": name,
                "source": spec.source,
                "window": spec.window,
                "definition": spec.definition,
                "missing": float(pit[name].null_count() / pit.height),
                "iv": train_bins[name].iv,
                "iv_if_leaky": leak_bins[name].iv,
                "in_v2": name in v2.scorecard.features,
            }
            for name, spec in SPECS.items()
        ]
    )
    used = [f for f in v2.scorecard.features if f in ENGINEERED]
    log.add(
        "features",
        "Variables built from the raw bureau history, as of the application date",
        "Inquiries strictly before the application date (the lender's own inquiry excluded) "
        "and bureau months ended before the application month; windows of 30 to 365 days, "
        "averages, maximums, trends and recency. Same definitions in SQL, tested row by row.",
        f"{len(ENGINEERED)} candidates; rebuilt inquiries_90d and revolving_utilization match "
        f"the application table: {'yes' if consistent else 'no'}; v2 keeps "
        f"{len(v2.scorecard.features)} variables, {len(used)} engineered: {', '.join(used)}",
    )
    log.add(
        "features",
        f"Scorecard v2 with the engineered variables: {'passes' if accepted else 'rejected'}",
        "Judged against the production scorecard by the same rule as the challengers. "
        + (
            "Next step: independent validation and a redevelopment decision."
            if accepted
            else "The production scorecard stays."
        ),
        f"OOT Gini {gini(y_oot, pd_v1):.3f} -> {gini(y_oot, pd_v2):.3f}; gain "
        f"{gain.estimate:+.3f} [{gain.low:+.3f}, {gain.high:+.3f}]; log-loss gain "
        f"{ll_gain.estimate:+.4f} [{ll_gain.low:+.4f}, {ll_gain.high:+.4f}]",
    )
    g_leak_test = gini(sl.test[target].cast(pl.Int64).to_numpy(), v_leak.pd(sl.test))
    g_leak_prod = gini(y_oot, v_leak.pd(s2.oot))
    log.add(
        "features",
        "Leakage check: the same variables read from the whole table",
        "Built without the date filter, the variables include the lender's own inquiry and "
        "what the applicant did after the decision. They look strong in development and do "
        "not exist when the decision is made.",
        f"test Gini {g_leak_test:.3f} leaky against {gini(y_test, v2.pd(s2.test)):.3f}; scored "
        f"on what production sees, out-of-time Gini {g_leak_prod:.3f}; flagged by the IV "
        f"review: {', '.join(flagged) or 'none'}",
    )
    return FeatureStudy(
        catalog=catalog,
        snapshot_consistent=consistent,
        v2=v2,
        gini_oot_v1=gini(y_oot, pd_v1),
        gini_oot_v2=gini(y_oot, pd_v2),
        gain=gain,
        logloss_gain=ll_gain,
        accepted=accepted,
        bad_rate_80_v1=_bad_rate_at(y_oot, pd_v1, 0.80),
        bad_rate_80_v2=_bad_rate_at(y_oot, pd_v2, 0.80),
        gini_test_leaky=g_leak_test,
        gini_test_v2=gini(y_test, v2.pd(s2.test)),
        gini_oot_leaky_in_production=g_leak_prod,
        level_v2=float(v2.pd(dev2).mean()) / rate_dev,
        level_leaky_in_production=float(v_leak.pd(dev2).mean()) / rate_dev,
        leaky_flagged=flagged,
    )
