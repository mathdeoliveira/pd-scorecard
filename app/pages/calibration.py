"""Calibration by grade, vintage curves and the price each grade calls for."""

import polars as pl
import streamlit as st
from common import pct_cols, sidebar

from pdscore import report

study = sidebar()
cal = study.calibration_oot
failing = cal.filter(~pl.col("passes"))["grade"].to_list()

st.title("Calibration and price")
st.caption(
    "Ordering risk well is not the same as having the right level. Out of time, each grade's "
    "predicted PD is tested against its observed default rate (Jeffreys test, 5%)."
)

c1, c2, c3 = st.columns(3)
c1.metric("Grades failing the test", f"{len(failing)} of {cal.height}", border=True)
c2.metric(
    "PSI of the grades",
    f"{study.psi_grade:.3f}",
    help="Development against out of time; below 0.10 is usually read as stable.",
    border=True,
)
oot = next(m for m in study.metrics if m.sample == "oot")
c3.metric(
    "Mean PD vs observed, out of time",
    f"{100 * oot.mean_pd:.1f}% vs {100 * oot.bad_rate:.1f}%",
    border=True,
)

left, right = st.columns(2)
left.pyplot(report.plot_calibration(study, title=None), use_container_width=True)
right.pyplot(report.plot_vintages(study, title=None), use_container_width=True)
st.caption(
    "The population barely moves (low PSI); the last six vintages run into a synthetic "
    "downturn. The true PD exists only because the data are synthetic."
)

st.subheader("Calibration by grade")
st.dataframe(
    pct_cols(cal, ["mean_pd", "observed", "true_pd"]).with_columns(pl.col("jeffreys_p").round(3)),
    hide_index=True,
    use_container_width=True,
)

st.subheader("Price by grade")
p = study.params
st.caption(
    f"One-period break-even rate, (PD x LGD + funding + costs) / (1 - PD), with illustrative "
    f"LGD {p.lgd:.0%}, funding {p.funding_rate:.0%} and costs {p.cost_rate:.0%}. A negative gap "
    "means the grade is priced below the risk it showed."
)
st.dataframe(
    pct_cols(
        study.pricing_oot.drop("expected_loss", "realized_loss", "true_pd", strict=False),
        ["mean_pd", "observed", "rate_predicted", "rate_observed"],
    ).with_columns(pl.col("rate_gap_bps").round(0).cast(pl.Int64)),
    hide_index=True,
    use_container_width=True,
)
