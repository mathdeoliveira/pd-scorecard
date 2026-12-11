from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from pdscore import DecisionLog, PDModel, Split
from pdscore.calibration import Calibration, MasterScale, anchor
from pdscore.challengers import AcceptanceRule, run_challengers
from pdscore.scorecard import Scaling
from pdscore.validation import (
    Interval,
    auc,
    bootstrap_gini,
    calibration_table,
    gini,
    jeffreys_pvalue,
    ks,
    log_loss,
    psi,
    psi_by_label,
)


def test_scaling_puts_base_score_at_base_odds() -> None:
    s = Scaling(base_score=600, base_odds=50, pdo=20)
    assert math.isclose(s.factor, 20 / math.log(2))
    assert math.isclose(s.offset + s.factor * math.log(50), 600)
    logit_at_base = s.score_to_logit(np.asarray([600.0]))[0]
    assert math.isclose(math.exp(-logit_at_base), 50)
    # 20 points more doubles the odds of good.
    assert math.isclose(math.exp(-s.score_to_logit(np.asarray([620.0]))[0]), 100)


def test_scorecard_coefficients_are_all_negative(model: PDModel) -> None:
    sc = model.scorecard
    assert sc.features
    assert all(c < 0 for c in sc.coefficients.values())


def test_points_reproduce_the_regression(model: PDModel, split: Split) -> None:
    sc = model.scorecard
    score = sc.score(split.test).astype(np.float64)
    implied = sc.scaling.score_to_logit(score)
    rounding = len(sc.features) * 0.5 / sc.scaling.factor
    assert np.max(np.abs(implied - sc.logit(split.test))) <= rounding + 1e-9
    assert sc.table().height == sum(len(sc.points[f]) for f in sc.features)


def test_decision_log_records_each_step(built: tuple[PDModel, DecisionLog]) -> None:
    _, log = built
    stages = [d.stage for d in log.entries]
    assert "selection" in stages
    assert "fit" in stages
    assert stages.count("calibration") == 2
    md = log.to_markdown()
    assert md.startswith("# Decision log")
    assert "| D01 |" in md


def test_anchor_hits_target() -> None:
    cal = Calibration(intercept=-2.0, slope=1.0)
    s = np.linspace(-2, 2, 500)
    out = anchor(cal, s, 0.10)
    assert math.isclose(float(np.mean(out.pd(s))), 0.10, rel_tol=1e-6)
    with pytest.raises(ValueError):
        anchor(cal, s, 1.5)


def test_master_scale() -> None:
    scale = MasterScale()
    grades = scale.grade(np.asarray([0.0, 0.0199, 0.02, 0.5, 0.99]))
    assert list(grades) == ["A", "A", "B", "G", "G"]
    assert scale.lower("A") == 0.0
    assert scale.lower("B") == 0.02
    with pytest.raises(ValueError):
        MasterScale(labels=("A", "B"), upper=(0.5,))
    with pytest.raises(ValueError):
        MasterScale(labels=("A", "B"), upper=(0.5, 0.9))


def test_predict_columns(model: PDModel, split: Split) -> None:
    pred = model.predict(split.oot)
    assert pred.columns == ["application_id", "score", "pd", "grade"]
    assert pred["pd"].min() > 0  # type: ignore[operator]
    # Higher score, lower PD.
    assert np.corrcoef(pred["score"].to_numpy(), pred["pd"].to_numpy())[0, 1] < -0.9


def test_auc_gini_ks_by_hand() -> None:
    y = np.asarray([0, 0, 1, 1])
    assert auc(y, np.asarray([0.1, 0.2, 0.3, 0.4])) == 1.0
    assert gini(y, np.asarray([0.4, 0.3, 0.2, 0.1])) == -1.0
    assert auc(y, np.asarray([0.1, 0.3, 0.2, 0.4])) == 0.75
    assert ks(y, np.asarray([0.1, 0.2, 0.3, 0.4])) == 1.0
    assert ks(y, np.asarray([0.5, 0.5, 0.5, 0.5])) == 0.0
    with pytest.raises(ValueError):
        auc(np.asarray([1, 1]), np.asarray([0.1, 0.2]))


def test_log_loss_and_psi() -> None:
    assert log_loss(np.asarray([1, 0]), np.asarray([0.5, 0.5])) == pytest.approx(math.log(2))
    assert psi(np.asarray([1, 2, 3]), np.asarray([2, 4, 6])) == pytest.approx(0.0)
    assert psi(np.asarray([0.5, 0.5]), np.asarray([0.9, 0.1])) > 0.25
    a = pl.Series("g", ["A", "B", "B"])
    assert psi_by_label(a, pl.Series("g", ["B", "A", "B"])) == pytest.approx(0.0)


def test_jeffreys_flags_underestimation() -> None:
    assert jeffreys_pvalue(30, 100, 0.10) < 0.001
    assert jeffreys_pvalue(10, 100, 0.10) > 0.3


def test_bootstrap_interval_contains_estimate() -> None:
    rng = np.random.default_rng(0)
    risk = rng.random(2_000)
    y = (rng.random(2_000) < risk).astype(np.int64)
    ci = bootstrap_gini(y, risk, n_boot=100)
    assert ci.low <= ci.estimate <= ci.high
    assert ci.excludes_zero()
    assert not Interval(0.0, -0.1, 0.1).excludes_zero()


def test_calibration_table_order(model: PDModel, split: Split) -> None:
    pred = model.predict(split.oot)
    y = split.oot["bad_12m"].cast(pl.Int64).to_numpy()
    t = calibration_table(pred["grade"], pred["pd"].to_numpy(), y, order=model.scale.labels)
    assert t["grade"].to_list() == sorted(t["grade"].to_list())
    assert "true_pd" not in t.columns
    assert t["count"].sum() == split.oot.height


def test_acceptance_rule() -> None:
    rule = AcceptanceRule()
    good = Interval(0.05, 0.01, 0.09)
    bad = Interval(0.01, -0.01, 0.03)
    assert rule.accepts(good, good)
    assert not rule.accepts(good, bad)
    assert not rule.accepts(bad, good)
    assert AcceptanceRule(require_logloss_gain=False).accepts(good, bad)
    assert "log-loss" in rule.describe()


def test_challenger_rule_is_logged_before_results(split: Split, model: PDModel) -> None:
    log = DecisionLog()
    results = run_challengers(
        split, model, log, AcceptanceRule(n_boot=50), names=("logistic_raw", "boosting_monotone")
    )
    assert [r.name for r in results] == ["logistic_raw", "boosting_monotone"]
    assert log.entries[0].title.startswith("Acceptance rule")
    assert len(log.entries) == 3
    for r in results:
        assert 0 < r.gini_oot < 1
        assert r.gini_gain.low <= r.gini_gain.estimate <= r.gini_gain.high
