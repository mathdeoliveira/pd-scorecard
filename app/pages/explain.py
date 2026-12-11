"""One decision: the reasons, the written explanation and the check in front of it."""

import polars as pl
import streamlit as st
from common import sidebar

from pdscore.ai_eval import MUTATIONS
from pdscore.explain import DecisionFacts, WrittenExplanation, decision_facts, template_explanation
from pdscore.faithfulness import check

study = sidebar()
model = study.model
oot = study.split.oot

st.title("Explain a decision")
st.caption(
    "The scorecard decides and produces the reasons. A writer turns them into text, and a "
    "mechanical check compares every claim with the facts before the text can be used."
)

c1, c2, c3, c4 = st.columns([1, 2, 1, 1])
grades = oot.with_columns(model.predict(oot)["grade"])
grade = c1.selectbox("Grade", model.scale.labels, index=len(model.scale.labels) - 2)
ids = grades.filter(pl.col("grade") == grade)["application_id"].head(25).to_list()
app_id = c2.selectbox("Application", ids)
language = c3.radio("Language", ["en", "pt-BR"], horizontal=True)
cutoff = c4.slider("PD cut-off", 0.05, 0.25, 0.13, 0.01, format="%.2f")

row = oot.filter(pl.col("application_id") == app_id)
facts = decision_facts(model, row, cutoff_pd=cutoff, language=language)  # type: ignore[arg-type]

if facts.decision == "approve":
    st.success(
        f"**{app_id}: approve.** Score {facts.score}, PD {facts.pd_display}, grade {facts.grade} "
        f"(cut-off {facts.cutoff_display}).",
        icon=":material/check_circle:",
    )
else:
    st.error(
        f"**{app_id}: decline.** Score {facts.score}, PD {facts.pd_display}, grade {facts.grade} "
        f"(cut-off {facts.cutoff_display}).",
        icon=":material/block:",
    )


def factor_rows(f: DecisionFacts) -> pl.DataFrame:
    return pl.DataFrame(
        [
            {
                "role": role,
                "factor": x.label,
                "value": x.value,
                "points": x.points,
                "best possible": x.max_points,
                "points lost": x.points_below_best,
            }
            for role, group in (("reason", f.reasons), ("strength", f.strengths))
            for x in group
        ]
    )


def show(text: WrittenExplanation) -> None:
    st.caption(f"decision field: {text.decision}")
    st.markdown(f"**{text.summary}**")
    for r in text.reasons:
        st.markdown(f"- {r.sentence}")
    for s in text.strengths:
        st.markdown(f"- {s.sentence}")
    st.markdown(text.next_steps)


st.subheader("1. Facts from the scorecard")
st.caption("Reasons are the factors with the most points lost against the best bin, in order.")
st.dataframe(factor_rows(facts), hide_index=True, use_container_width=True)

text = template_explanation(facts)
st.subheader("2. Written explanation")
left, right = st.columns([3, 2])
with left, st.container(border=True):
    show(text)
with right:
    report = check(facts, text)
    if report.passed:
        st.success("Faithfulness check: passed.", icon=":material/verified:")
    else:
        st.error(f"Faithfulness check: {', '.join(sorted(report.kinds()))}")
    st.caption(
        "Template writer (offline). The Claude writer receives these same facts and nothing "
        "else, and its text goes through the same check: decision, factors, direction, order, "
        "every number, and no personal characteristics."
    )
st.subheader("3. Break it on purpose")
st.caption(
    "The check is itself tested: errors are planted in a faithful explanation and it must "
    "flag each one."
)
names = list(MUTATIONS)
name = st.selectbox(
    "Planted error",
    names,
    index=names.index("inject_number"),
    format_func=lambda n: n.replace("_", " "),
)
expected, mutate = MUTATIONS[name]
broken = mutate(facts, text)
if broken is None:
    st.info("This error does not apply to this application (for example, too few reasons).")
else:
    b1, b2 = st.columns(2)
    with b1, st.container(border=True):
        show(broken)
    result = check(facts, broken)
    with b2:
        if expected in result.kinds():
            st.success(f"Caught: {expected}", icon=":material/gpp_good:")
        else:
            st.error(f"Missed: expected {expected}", icon=":material/gpp_bad:")
        st.dataframe(
            pl.DataFrame([{"issue": i.kind, "detail": i.detail} for i in result.issues]),
            hide_index=True,
            use_container_width=True,
        )
