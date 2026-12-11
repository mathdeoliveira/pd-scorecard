"""Before and after: the portfolio with and without the model, and what to expect next."""

import dataclasses

import polars as pl
import streamlit as st
from common import pct, pct_cols, sidebar

from pdscore import report
from pdscore.backtest import (
    INDICATORS,
    Policy,
    band,
    before_after,
    early_warning,
    scenario_masks,
    warning_summary,
)
from pdscore.provisions import ProvisionParams, portfolio_snapshot

study = sidebar()
model = study.model
labels = model.scale.labels

LABELS = {
    "fpd30": "FPD30",
    "ever30_m3": "Ever30 MOB3",
    "ever30_m6": "Ever30 MOB6",
    "ever90_m6": "Ever90 MOB6",
    "ever90_m12": "Ever90 MOB12",
    "over90_m12": "Over90 MOB12",
}

st.title("Backtest and outlook")
st.caption(
    "The booked vintages replayed as if the model had been in production, and the indicators "
    "the next vintages should show. Only booked loans have an outcome, so the backtest can "
    "remove loans but never add the ones the old policy declined."
)

last = st.select_slider(
    "Approve grades up to",
    options=list(labels),
    value=study.policy.last_approved,
    help="The new policy declines the grades above this one.",
)
policy = Policy(last)
if policy == study.policy:
    view = study
else:
    dev = pl.concat([study.split.train, study.split.test])
    masks = scenario_masks(study.booked, model, policy, dev)
    snap = portfolio_snapshot(
        study.booked,
        model.pd(study.booked),
        study.roll_rates,
        params=ProvisionParams(study.params.lgd),
    )
    oot_start = study.split.oot["vintage"].min()
    ba = before_after(study.booked, masks, oot_start, snap, study.params)
    in_oot = (study.booked["vintage"] >= oot_start).to_numpy()
    grades = model.predict(study.booked)["grade"].to_list()
    ew = early_warning(study.booked, grades, study.rate_card, masks["with the model"] & in_oot)
    view = dataclasses.replace(study, masks=masks, policy=policy, before_after=ba, early_warning=ew)
    view = dataclasses.replace(view, warnings=warning_summary(ew))

ba = view.before_after
oot_rows = {
    r["scenario"]: r for r in ba.filter(pl.col("window") == "out of time").iter_rows(named=True)
}
before, after, bureau = (
    oot_rows["before"],
    oot_rows["with the model"],
    oot_rows["bureau, same volume"],
)

st.subheader("Out of time: before and after")
cols = st.columns(5)
for col, key in zip(cols, ("fpd30", "ever30_m3", "ever90_m12", "over90_m12"), strict=False):
    col.metric(
        LABELS[key],
        pct(after[key]),
        f"{100 * (after[key] - before[key]):+.1f} p.p.",
        delta_color="inverse",
        help=f"Booked: {pct(before[key])}. Bureau at the same volume: {pct(bureau[key])}.",
        border=True,
    )
cols[4].metric(
    "Provision (PDD)",
    pct(after["provision_rate"]),
    f"{100 * (after['provision_rate'] - before['provision_rate']):+.1f} p.p.",
    delta_color="inverse",
    help="Provision over balance of the loans still open, booked against kept.",
    border=True,
)
st.caption(
    f"The policy keeps {after['kept']:.0%} of the booked loans. The bureau, tightened to the "
    "same volume, is the fair comparison: the gap between it and the model is what the model "
    "adds; the gap to the booked portfolio is mostly what any tightening buys."
)

metric = st.segmented_control(
    "Indicator",
    list(INDICATORS),
    default="ever90_m12",
    format_func=lambda k: LABELS[k],
)
left, right = st.columns([2, 1])
left.pyplot(report.plot_before_after(view, title=None, metric=metric or "ever90_m12"))
right.markdown(
    "**How to read it**\n\n"
    "Gray is the portfolio the old policy booked. Blue is the same vintages without the "
    "loans the model declines; orange is the bureau tightened to the same number of loans. "
    "Development vintages are in-sample for the model; the shaded ones are the honest test."
)
shown_cols = ["fpd30", "ever30_m3", "ever90_m12", "over90_m12"]
table = ba.select(
    "window", "scenario", "kept", *shown_cols, "provision_rate", "result_vs_before"
).rename({k: LABELS[k] for k in shown_cols})
st.dataframe(
    pct_cols(
        table,
        ["kept", *(LABELS[k] for k in shown_cols), "provision_rate", "result_vs_before"],
    ).rename({"provision_rate": "PDD", "result_vs_before": "result vs booked"}),
    hide_index=True,
    use_container_width=True,
)
st.caption(
    "Result vs booked: simulated 12-month result at the illustrative economics. Loans up to "
    "about 25% PD still pay there, so cutting at grade E is a risk-appetite choice."
)

st.subheader("Early warning on the out-of-time vintages")
ind = st.segmented_control(
    "Early indicator",
    ["fpd30", "ever30_m3", "ever30_m6"],
    default="ever30_m3",
    format_func=lambda k: LABELS[k],
    key="ew",
)
left, right = st.columns([2, 1])
left.pyplot(report.plot_early_warning(view, title=None, indicator=ind or "ever30_m3"))
w = view.warnings
caught = int((w["target_breach"] & w["first_alarm_mob"].is_not_null()).sum())
false = int((~w["target_breach"] & w["first_alarm_mob"].is_not_null()).sum())
right.markdown(
    "**Expected** is the development rate card by grade, weighted by each vintage's grade "
    "mix. The **alert level** is the 95% upper band for that volume.\n\n"
    f"Of the {int(w['target_breach'].sum())} vintages whose Ever90 at MOB 12 ended above "
    f"its band, {caught} had already raised an alarm at month on book "
    f"{', '.join(str(x) for x in w['first_alarm_mob'].drop_nulls().to_list()) or '-'}. "
    f"False alarms: {false}."
)

st.subheader("Calibrated or re-calibrated PD")
st.caption(
    "Same variables, points and slope; only the level moves. Checked on the last three "
    "vintages, where the cycle turned (Baranwal, 2026)."
)
vt = study.versions.with_columns(
    (pl.col("grades_passing").cast(pl.String) + " of " + pl.col("grades").cast(pl.String)).alias(
        "grades passing Jeffreys"
    ),
    pl.col("intercept_shift").round(2),
).select(
    "version",
    "anchor",
    pl.col("intercept_shift").alias("intercept shift"),
    "mean_pd",
    "observed",
    "grades passing Jeffreys",
    "provision_rate",
)
st.dataframe(
    pct_cols(vt, ["mean_pd", "observed", "provision_rate"]).rename(
        {"mean_pd": "mean PD", "observed": "observed rate", "provision_rate": "PDD"}
    ),
    hide_index=True,
    use_container_width=True,
)
st.caption(
    "The matured window lags the cycle by a year, so it barely moves the level. The early "
    "read sees the turn three months after booking. Use it for provisions and monitoring; "
    "keep the long-run level for price and capital, and say which one each number uses."
)

st.subheader("What to expect from the next vintages")
exp = study.expectation
monthly = st.number_input(
    "Loans approved per month",
    min_value=100,
    value=max(100, round(after["loans"] / 6 / 100) * 100),
    step=100,
    help="The alert level narrows as volume grows.",
)
shown = exp.with_columns(
    pl.Series("alert_above", [band(r, int(monthly))[1] for r in exp["expected"]]),
    pl.col("indicator").replace_strict(LABELS),
)
st.dataframe(
    pct_cols(shown, ["expected", "alert_above", "expected_now"]).rename(
        {
            "readable_at_mob": "readable at MOB",
            "expected": "expected (long run)",
            "alert_above": "alert above",
            "expected_now": f"expected now (x{study.early_factor:.2f})",
        }
    ),
    hide_index=True,
    use_container_width=True,
)
st.caption(
    "Expected values use the grade mix the policy approved in the last three vintages. "
    "'Expected now' moves the level by the early read; if it holds, the next vintages "
    "will cross the long-run alert level."
)
