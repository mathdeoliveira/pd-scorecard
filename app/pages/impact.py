"""What the scorecard is worth against ranking by the bureau score alone."""

import dataclasses

import polars as pl
import streamlit as st
from common import pct, sidebar

from pdscore import report
from pdscore.impact import ImpactParams, approval_at_same_risk, strategy_curve, swap_set

study = sidebar()

st.title("Business impact")
st.caption(
    "Booked loans of the out-of-time window, ranked by the scorecard and by the bureau score "
    "alone. Simulation: the economics below are illustrative."
)

c1, c2, c3 = st.columns(3)
approval = c1.slider("Approval rate", 0.50, 0.95, 0.80, 0.01, format="%.2f")
lgd = c2.slider("Loss given default", 0.30, 0.90, 0.60, 0.05, format="%.2f")
margin = c3.slider("Net margin on good loans", 0.05, 0.40, 0.20, 0.01, format="%.2f")
approval = round(approval, 2)

oot = study.split.oot
y = oot["bad_12m"].cast(pl.Int64).to_numpy()
amount = oot["requested_amount"].to_numpy()
pd_new = study.model.pd(oot)
bureau = -oot["bureau_score"].cast(pl.Float64).to_numpy()
params = ImpactParams(lgd=lgd, margin=margin)
curve = strategy_curve(y, amount, pd_new, bureau, params)
s = swap_set(y, amount, pd_new, bureau, approval, params)
same_risk = approval_at_same_risk(curve, approval)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Default rate, bureau ranking", pct(s.bad_rate_old, 2), border=True)
m2.metric(
    "Default rate, scorecard",
    pct(s.bad_rate_new, 2),
    delta=f"{100 * (s.bad_rate_new - s.bad_rate_old):+.2f} p.p.",
    delta_color="inverse",
    border=True,
)
m3.metric(
    "Simulated result",
    f"{s.profit_new / s.profit_old - 1:+.1%}" if s.profit_old > 0 else "n/a",
    help="12-month result of the approved loans, scorecard against bureau ranking.",
    border=True,
)
m4.metric("Approval at the same risk", f"{same_risk:.0%}", border=True)

view = dataclasses.replace(study, curve=curve, swap=s, same_risk_approval=same_risk, params=params)
chart, swap = st.columns([3, 2])
chart.pyplot(report.plot_strategy_curve(view, title=None), use_container_width=True)

with swap:
    st.subheader("Swap set")
    st.caption(
        "Where the two rankings disagree. Every loan here was booked, so all outcomes are observed."
    )
    st.dataframe(
        pl.DataFrame(
            [
                {
                    "group": "approved by both",
                    "loans": s.kept,
                    "default rate": pct(s.kept_bad_rate, 0),
                },
                {
                    "group": "swap-in (scorecard only)",
                    "loans": s.swap_in,
                    "default rate": pct(s.swap_in_bad_rate, 0),
                },
                {
                    "group": "swap-out (bureau only)",
                    "loans": s.swap_out,
                    "default rate": pct(s.swap_out_bad_rate, 0),
                },
            ]
        ),
        hide_index=True,
        use_container_width=True,
    )
    better = s.swap_out_bad_rate > s.swap_in_bad_rate
    st.caption(
        f"Same approval, {s.swap_out:,} loans swapped. The loans the scorecard drops default "
        + ("more" if better else "no more")
        + " than the ones it brings in."
    )
