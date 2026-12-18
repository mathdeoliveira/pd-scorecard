"""Discrimination, selection trail and machine-learning challengers."""

import numpy as np
import polars as pl
import streamlit as st
from common import load_stability, pct, sidebar

from pdscore import report

study = sidebar()
oot = next(m for m in study.metrics if m.sample == "oot")
g = study.gain_over_bureau

st.title("Model")
st.caption("Application PD scorecard, validated on the last six vintages (out of time).")

bc = {r["scenario"]: r for r in study.business.iter_rows(named=True)}
cur, vol, risk = (
    bc["current policy (bureau ranking)"],
    bc["scorecard, same volume"],
    bc["scorecard, same risk"],
)
w = study.warnings
caught = int((w["target_breach"] & w["first_alarm_mob"].is_not_null()).sum())
seed_values = {
    "approval": risk["approval"],
    "result": risk["result_vs_current"],
    "loss": vol["loss"] / cur["loss"] - 1,
    "flagged": f"{caught} of {int(w['target_breach'].sum())}",
}
table = load_stability()
if table is not None:

    def med(col: str) -> float:
        return float(np.median(table[col].to_numpy()))

    shown = {
        "approval": med("same_risk_approval"),
        "result": med("result_same_risk"),
        "loss": med("loss_same_volume"),
        "flagged": f"{int(table['caught_early'].sum())} of {int(table['target_breaches'].sum())}",
    }
    source = f"median of {table.height} synthetic datasets"
else:
    shown, source = seed_values, "this dataset"

with st.container(border=True):
    st.markdown("#### Bottom line (simulation)")
    st.markdown(
        f"**Same risk, more credit.** Holding the baseline policy's default rate, the scorecard "
        f"approves **{shown['approval']:.0%}** instead of 80% and earns "
        f"**{shown['result']:+.1%}** of simulated result. When the cycle turns, it shows "
        "the PD running low and the early "
        "indicators raise the alarm months before the 12-month target can be read."
    )
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Approval at the same risk", f"{shown['approval']:.0%}", "vs 80% today")
    b2.metric("Result at the same risk", f"{shown['result']:+.1%}")
    b3.metric(
        "Credit loss at the same volume",
        f"{shown['loss']:+.1%}",
        help="Loss of the approved, against the current policy at 80% approval.",
    )
    b4.metric(
        "Downturn vintages flagged early",
        shown["flagged"],
        help="Out-of-time vintages whose Ever90 at MOB 12 ended above its band and that "
        "FPD30 or Ever30 had already flagged.",
    )
    st.caption(
        f"Figures: {source}. This dataset (seed {st.session_state.get('seed', 42)}): "
        f"approval {seed_values['approval']:.0%}, result {seed_values['result']:+.1%}, "
        f"loss {seed_values['loss']:+.1%}, flagged {seed_values['flagged']}. "
        "Synthetic data, illustrative economics (LGD 60%, net margin 20%)."
    )
c1, c2, c3, c4 = st.columns(4)
c1.metric("Gini out of time", f"{oot.gini.estimate:.3f}", border=True)
c2.metric("Bureau score alone", f"{study.bureau_gini_oot:.3f}", border=True)
c3.metric(
    "Gain over the bureau",
    f"{g.estimate:+.3f}",
    help=f"Paired bootstrap 95% interval: [{g.low:+.3f}, {g.high:+.3f}]",
    border=True,
)
c4.metric("Variables", len(study.model.scorecard.features), border=True)

chart, note = st.columns([2, 1])
chart.pyplot(report.plot_gini_by_vintage(study, title=None), use_container_width=True)
with note:
    st.markdown("**How to read it**")
    st.markdown(
        "Each point is the Gini of one monthly vintage. The shaded months were never seen "
        "during development: if the blue line holds there, the model still orders risk in "
        "new data. The orange line is what the bureau score alone would deliver."
    )
    st.caption(
        f"Out-of-time gain over the bureau score: {g.estimate:+.3f}, 95% interval "
        f"[{g.low:+.3f}, {g.high:+.3f}] (paired bootstrap)."
    )

st.subheader("By sample")
st.dataframe(
    pl.DataFrame(
        [
            {
                "sample": m.sample,
                "loans": m.count,
                "default rate": pct(m.bad_rate),
                "mean PD": pct(m.mean_pd),
                "Gini": f"{m.gini.estimate:.3f}",
                "95% interval": f"[{m.gini.low:.3f}, {m.gini.high:.3f}]",
                "KS": f"{m.ks:.2f}",
            }
            for m in study.metrics
        ]
    ),
    hide_index=True,
    use_container_width=True,
)

st.subheader("Machine-learning challengers")
rule = next(d for d in study.log.entries if d.title.startswith("Acceptance rule"))
st.caption(f"Rule fixed before scoring ({rule.id}): {rule.rationale}")
st.dataframe(
    pl.DataFrame(
        [
            {
                "challenger": c.name,
                "Gini OOT": f"{c.gini_oot:.3f}",
                "Gini gain": f"{c.gini_gain.estimate:+.3f}",
                "gain 95% interval": f"[{c.gini_gain.low:+.3f}, {c.gini_gain.high:+.3f}]",
                "log-loss gain interval": f"[{c.logloss_gain.low:+.4f}, "
                f"{c.logloss_gain.high:+.4f}]",
                "result": "passes: to independent validation" if c.accepted else "rejected",
            }
            for c in study.challengers
        ]
    ),
    hide_index=True,
    use_container_width=True,
)

ex = study.explanations
if ex is not None:
    st.subheader("Reason codes against SHAP")
    st.caption(
        "Mean absolute effect on the log-odds, out of time: the scorecard's points against "
        "TreeSHAP of the monotonic LightGBM challenger. On the declines, does the challenger "
        "give the customer the same main reasons?"
    )
    m1, m2, m3 = st.columns(3)
    m1.metric("Main reason in SHAP top 3", f"{ex.main_reason_in_top3:.0%}")
    m2.metric("Top-3 overlap", f"{ex.top3_overlap:.0%}")
    m3.metric("Declines compared", f"{ex.declined:,}")
    st.pyplot(report.plot_explanations(study, title=None), use_container_width=True)

st.subheader("The scorecard as a statistical model")
hl = study.hosmer_lemeshow
st.caption(
    "Same WoE columns as an unpenalized GLM (statsmodels): Wald and likelihood-ratio tests "
    f"and VIF. Hosmer-Lemeshow p-value: test {hl['test'].p_value:.3f}, out of time "
    f"{hl['oot'].p_value:.1e}."
)
st.dataframe(
    study.glm.coefficients.select(
        "variable",
        pl.col("production_coefficient")
        .map_elements(lambda v: f"{v:.3f}", return_dtype=pl.String)
        .alias("L2 coefficient"),
        pl.col("coefficient")
        .map_elements(lambda v: f"{v:.3f}", return_dtype=pl.String)
        .alias("GLM coefficient"),
        pl.col("std_error")
        .map_elements(lambda v: f"{v:.3f}", return_dtype=pl.String)
        .alias("std. error"),
        pl.col("p_value")
        .map_elements(lambda v: f"{v:.1e}", return_dtype=pl.String)
        .alias("Wald p"),
        pl.col("lr_p_value")
        .map_elements(lambda v: f"{v:.1e}", return_dtype=pl.String)
        .alias("LR test p"),
        pl.col("vif").round(2).alias("VIF"),
    ),
    hide_index=True,
    use_container_width=True,
)

st.subheader("Scorecard")
sc = study.model.scorecard
feature = st.selectbox("Variable", sc.features)
st.dataframe(
    sc.table().filter(pl.col("feature") == feature).drop("feature"),
    hide_index=True,
    use_container_width=True,
)

with st.expander("Decision log"):
    st.dataframe(
        pl.DataFrame(
            [
                {
                    "id": d.id,
                    "stage": d.stage,
                    "decision": d.title,
                    "why": d.rationale,
                    "evidence": d.evidence,
                }
                for d in study.log.entries
            ]
        ),
        hide_index=True,
        use_container_width=True,
    )
