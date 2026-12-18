"""Statistical tests, boosting challengers, SHAP, SQL target, model card and MLflow."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from pdscore import DecisionLog, PDModel, Split, Study
from pdscore.backtest import Policy
from pdscore.challengers import CHALLENGERS, AcceptanceRule, LightGBMChallenger, run_challengers
from pdscore.data import FEATURES
from pdscore.explainability import compare_explanations
from pdscore.glm import glm_report, hosmer_lemeshow
from pdscore.model_card import model_card
from pdscore.performance import performance_curves


def _y(frame: pl.DataFrame) -> np.ndarray:
    return frame["bad_12m"].cast(pl.Int64).to_numpy()


@pytest.mark.parametrize("name", ["lightgbm_monotone", "xgboost_monotone", "catboost_monotone"])
def test_boosting_libraries_run_as_challengers(name: str, split: Split, model: PDModel) -> None:
    (r,) = run_challengers(split, model, DecisionLog(), AcceptanceRule(n_boot=30), names=(name,))
    assert r.name == name
    assert 0.1 < r.gini_oot < 0.6
    assert r.gini_gain.low <= r.gini_gain.estimate <= r.gini_gain.high


def test_monotone_lightgbm_never_rewards_a_riskier_bureau_score(split: Split) -> None:
    ch = LightGBMChallenger(split.train, _y(split.train))
    row = split.oot.head(1)
    scores = np.arange(200, 900, 25)
    probe = pl.concat([row.with_columns(pl.lit(int(s)).alias("bureau_score")) for s in scores])
    pd = ch.predict(probe)
    assert np.all(np.diff(pd) <= 1e-12)  # higher bureau score, never higher PD


def test_shap_contributions_add_up_to_the_log_odds(split: Split) -> None:
    ch = LightGBMChallenger(split.train, _y(split.train))
    frame = split.oot.head(200)
    contrib = ch.contributions(frame)
    p = ch.predict(frame)
    total = contrib.select(FEATURES).to_numpy().sum(axis=1) + contrib["base_value"].to_numpy()
    np.testing.assert_allclose(total, np.log(p / (1 - p)), atol=1e-8)


def test_reason_codes_and_shap_mostly_agree(split: Split, model: PDModel) -> None:
    ch = LightGBMChallenger(split.train, _y(split.train))
    ex = compare_explanations(model, ch, split.oot, Policy().pd_cutoff(model))
    assert ex.declined > 0
    assert ex.main_reason_in_top3 > 0.7
    assert 0 <= ex.top3_overlap <= 1
    assert ex.additivity_error < 1e-8
    imp = ex.importance
    assert imp.height == len(FEATURES)
    assert (
        imp.filter(~pl.col("in_scorecard"))["rank_scorecard"].null_count()
        == imp.filter(~pl.col("in_scorecard")).height
    )


def test_glm_matches_the_penalized_fit_and_tests_each_variable(
    split: Split, model: PDModel
) -> None:
    r = glm_report(model.scorecard, split.train)
    t = r.coefficients
    assert t["variable"].to_list() == list(model.scorecard.features)
    assert (t["coefficient"] < 0).all()
    # The small L2 penalty only shrinks: every production coefficient stays in the GLM's CI.
    assert t["production_coefficient"].is_between(t["ci_low"], t["ci_high"]).all()
    assert r.max_penalty_shift < 0.25
    assert ((t["ci_low"] <= t["coefficient"]) & (t["coefficient"] <= t["ci_high"])).all()
    assert (t["vif"] >= 1).all()
    assert (t["lr_p_value"].is_between(0, 1)).all()
    assert 0 < r.pseudo_r2 < 1


def test_hosmer_lemeshow_flags_a_shifted_pd() -> None:
    rng = np.random.default_rng(0)
    pd = rng.uniform(0.02, 0.3, 20_000)
    y = (rng.random(20_000) < pd).astype(np.int64)
    assert hosmer_lemeshow(y, pd).p_value > 0.01
    assert hosmer_lemeshow(y, pd * 0.7).p_value < 1e-6
    assert hosmer_lemeshow(y, pd).groups.height == 10


def test_sql_target_matches_the_python_pipeline(data: pl.DataFrame, split: Split) -> None:
    sql = pytest.importorskip("pdscore.sql")
    pytest.importorskip("duckdb")
    table = sql.modeling_table(data, min(split.oot["vintage"].to_list()))
    py = data.filter(pl.col("booked")).sort("application_id")
    assert table["application_id"].to_list() == py["application_id"].to_list()
    assert table["bad_12m"].to_list() == py["bad_12m"].to_list()
    assert table["fpd30"].to_list() == py["fpd30"].to_list()
    assert table["mob_bad"].to_list() == py["mob_bad"].to_list()
    assert table.filter(pl.col("sample") == "oot").height == split.oot.height
    assert not set(sql.OUTCOMES) & set(sql.raw_tables(data)[0].columns)


def test_sql_vintage_curves_match_python(data: pl.DataFrame) -> None:
    sql = pytest.importorskip("pdscore.sql")
    pytest.importorskip("duckdb")
    joined = sql.vintage_curves(data).join(
        performance_curves(data), on=["vintage", "mob"], suffix="_py"
    )
    assert joined.height == performance_curves(data).height
    for c in ("ever30", "ever90", "over90"):
        assert (joined[c] - joined[f"{c}_py"]).abs().max() < 1e-12


def test_model_card_is_written_from_the_study(study: Study) -> None:
    card = model_card(study)
    for heading in (
        "Intended use",
        "Data and target",
        "statistical tests",
        "Challengers",
        "Monitoring plan",
        "Sign-off",
    ):
        assert heading in card
    for c in study.challengers:
        assert c.name in card
    assert f"{study.psi_grade:.3f}" in card
    assert "synthetic" in card


def test_study_carries_the_new_checks(study: Study) -> None:
    assert set(study.hosmer_lemeshow) == {"test", "oot"}
    assert study.explanations is not None
    assert {c.name for c in study.challengers} == set(CHALLENGERS)
    assert any(d.stage == "explainability" for d in study.log.entries)


def test_mlflow_run_reloads_the_model_with_parity(study: Study, tmp_path: Path) -> None:
    pytest.importorskip("mlflow")
    from pdscore.tracking import log_study, sqlite_uri

    run = log_study(study, sqlite_uri(tmp_path / "mlflow.db"))
    assert run.parity_max_abs_diff < 1e-12
    assert run.challenger_runs == len(study.challengers)

    import mlflow

    got = mlflow.get_run(run.run_id).data
    assert got.metrics["gini_oot"] == pytest.approx(
        next(m for m in study.metrics if m.sample == "oot").gini.estimate
    )
    assert got.params["seed"] == str(study.seed)
