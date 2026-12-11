"""Portfolio monitoring: early indicators, roll rates and provisions (PDD) by stage."""

import polars as pl
import streamlit as st
from common import pct, pct_cols, sidebar

from pdscore import report
from pdscore.data import BUCKETS
from pdscore.performance import default_probability, roll_rate_table
from pdscore.provisions import ProvisionParams, portfolio_snapshot, provision_table, summarize

study = sidebar()
v = study.vintage_report
oot_start = study.split.oot["vintage"].min()


def weighted(frame: pl.DataFrame, col: str) -> float:
    return float((frame[col] * frame["loans"]).sum() / frame["loans"].sum())


dev, oot = v.filter(pl.col("vintage") < oot_start), v.filter(pl.col("vintage") >= oot_start)

st.title("Portfolio and provisions")
st.caption(
    "What a credit team reads every month. Ever counts a loan once it touched the bucket; "
    "over is the month-end photograph, so loans that cured leave it."
)

c1, c2, c3, c4 = st.columns(4)
for col, name, key, help_ in (
    (c1, "FPD30", "fpd30", "First installment still unpaid at 31+ days. Readable at MOB 2."),
    (c2, "Ever30 MOB3", "ever30_m3", "Readable three months after booking."),
    (c3, "Ever90 MOB12", "ever90_m12", "The model's target. Readable only after a year."),
    (c4, "Over90 MOB12", "over90_m12", "Below Ever90: some 90+ loans are brought current."),
):
    col.metric(
        name,
        pct(weighted(oot, key)),
        f"{100 * (weighted(oot, key) - weighted(dev, key)):+.1f} p.p.",
        delta_color="inverse",
        help=help_ + " Out-of-time vintages; the change is against the development vintages.",
        border=True,
    )

st.subheader("Vintage curves")
metric = st.segmented_control(
    "Rate",
    ["ever30", "ever90", "over90"],
    default="ever90",
    format_func=lambda m: {"ever30": "Ever 30", "ever90": "Ever 90", "over90": "Over 90"}[m],
)
left, right = st.columns([2, 1])
left.pyplot(report.plot_vintages(study, title=None, metric=metric or "ever90"))
right.markdown(
    "**How to read it**\n\n"
    "Each line is one month of bookings. The early indicators move months before the "
    "12-month target can be read: the out-of-time vintages (blue) show the downturn in "
    "their first quarter on book."
)
st.dataframe(
    pct_cols(v, [c for c in v.columns if c not in ("vintage", "loans")]).with_columns(
        pl.col("vintage").cast(pl.Date).dt.strftime("%Y-%m")
    ),
    hide_index=True,
    use_container_width=True,
    height=240,
)

st.subheader("Roll rates")
left, right = st.columns([3, 2])
left.pyplot(report.plot_roll_rates(study, title=None))
with right:
    st.markdown(
        "Share of each bucket that moves to each bucket the next month (development "
        "vintages). Multiplying the matrix by itself *n* times gives the bucket mix "
        "*n* months ahead."
    )
    start = st.selectbox("From bucket", BUCKETS[:4], index=1)
    months = st.slider("Months ahead", 1, 12, 6)
    prob = default_probability(study.roll_rates, BUCKETS.index(start), months)
    st.metric(f"Chance of reaching 90+ within {months} months", pct(prob), border=True)
    for b in study.roll_backtest:
        st.caption(
            f"Backtest, {b.sample}: Over90 at MOB 12 projected from MOB 3 at "
            f"{pct(b.projected_over90)}, observed {pct(b.observed_over90)}."
        )
with st.expander("Roll-rate table"):
    st.dataframe(
        pct_cols(roll_rate_table(study.roll_rates), list(BUCKETS)),
        hide_index=True,
        use_container_width=True,
    )

st.subheader("Provisions (PDD) by stage")
st.caption(
    "Simplified IFRS 9 / CMN Resolution 4,966 staging: stage 1 up to 30 days past due "
    "(12-month PD from the model), stage 2 from 31 to 90 (lifetime PD from the roll rates), "
    "stage 3 above 90 (PD 100%). Expected loss = PD x LGD x balance; no discounting, no "
    "scenarios, no regulatory floors."
)
lgd = st.slider("LGD", 0.30, 0.90, study.params.lgd, 0.05, format="%.2f")
booked = pl.concat([study.split.train, study.split.test, study.split.oot])
params = ProvisionParams(lgd=lgd)
snapshot = portfolio_snapshot(booked, study.model.pd(booked), study.roll_rates, params=params)
s = summarize(snapshot, params)
c1, c2, c3 = st.columns(3)
c1.metric("Provision / balance", pct(s.provision_rate), border=True)
c2.metric("Balance over 90 days", pct(s.over90_balance_share), border=True)
c3.metric(
    "Coverage of the 90+ balance",
    f"{s.coverage_90:.1f}x",
    help="Total provision divided by the balance of stage-3 loans.",
    border=True,
)
st.dataframe(
    pct_cols(provision_table(snapshot), ["pd", "share_of_balance", "provision_rate"]).with_columns(
        pl.col("balance", "provision").round(0).cast(pl.Int64)
    ),
    hide_index=True,
    use_container_width=True,
)
st.caption(
    "With the true PD (known only because the data are synthetic), the stage-1 provision "
    f"would be {s.stage1_gap / s.provision:+.1%} of the total provision higher: the "
    "calibration gap of the downturn vintages becomes under-provisioning."
)
