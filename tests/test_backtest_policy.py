from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from pdscore import Study
from pdscore.backtest import (
    INDICATORS,
    SCENARIOS,
    band,
    by_vintage,
    expected,
    indicator,
    warning_summary,
)
from pdscore.model import PDModel, recalibrate
from pdscore.policy import TreeRules, fit_policy_tree


def test_expected_weights_the_rate_card_by_mix() -> None:
    card = pl.DataFrame(
        {"grade": ["A", "B"], "loans": [10, 10], **{k: [0.02, 0.10] for k in INDICATORS}}
    )
    e = expected(card, ["A", "A", "A", "B"])
    assert e["ever90_m12"] == pytest.approx(0.75 * 0.02 + 0.25 * 0.10)
    assert expected(card, ["B"], factor=2.0)["fpd30"] == pytest.approx(0.20)


def test_band_narrows_with_volume() -> None:
    low1, high1 = band(0.05, 100)
    low2, high2 = band(0.05, 10_000)
    assert low1 < low2 < 0.05 < high2 < high1


def test_warning_summary_finds_first_alarm() -> None:
    ew = pl.DataFrame(
        {
            "vintage": ["v1"] * 3 + ["v2"] * 3,
            "indicator": ["fpd30", "ever30_m3", "ever90_m12"] * 2,
            "readable_at": [2, 3, 12] * 2,
            "breach": [False, True, True, False, False, True],
        }
    )
    w = warning_summary(ew)
    first = w.filter(pl.col("vintage") == "v1").row(0, named=True)
    assert first["target_breach"] and first["first_alarm_mob"] == 3
    # v2 breached only on the target itself: no early warning.
    second = w.filter(pl.col("vintage") == "v2").row(0, named=True)
    assert second["target_breach"] and second["first_alarm_mob"] is None


def test_recalibration_moves_only_the_level(model: PDModel, split) -> None:  # type: ignore[no-untyped-def]
    frame = split.oot
    moved = recalibrate(model, frame, 0.15)
    assert np.mean(moved.pd(frame)) == pytest.approx(0.15, abs=1e-6)
    assert moved.calibration.slope == model.calibration.slope
    assert moved.scorecard is model.scorecard
    # Ordering is unchanged: same ranking, so the same Gini.
    a, b = model.pd(frame), moved.pd(frame)
    assert np.array_equal(np.argsort(a, kind="mergesort"), np.argsort(b, kind="mergesort"))


def test_policy_tree_respects_constraints() -> None:
    rng = np.random.default_rng(1)
    n = 20_000
    risk = rng.random(n)
    noise = rng.random(n)
    y = (rng.random(n) < 0.02 + 0.2 * risk).astype(np.int64)
    rules = TreeRules(max_depth=2, min_share=0.10)
    tree = fit_policy_tree({"risk": risk, "noise": noise}, y, {"risk": 1, "noise": 1}, rules)
    seg = tree.segments
    assert float(seg["share"].to_numpy().min()) >= 0.10 - 1e-9
    assert seg["bad_rate"].is_sorted()
    # The pure-noise variable never gives a gap large enough to split on.
    assert all(v == "risk" for _, conds in tree.paths for v, _, _ in conds)
    assigned = tree.assign({"risk": risk, "noise": noise})
    assert (assigned > 0).all()
    assert set(seg["decision"]) <= {"approve", "review", "decline"}


def test_policy_tree_rejects_wrong_direction() -> None:
    rng = np.random.default_rng(2)
    x = rng.random(10_000)
    y = (rng.random(10_000) < 0.02 + 0.2 * x).astype(np.int64)
    tree = fit_policy_tree({"x": x}, y, {"x": -1})  # declared the opposite way
    assert tree.segments.height == 1
    assert tree.segments["rule"][0] == "all"


def test_study_before_and_after(study: Study) -> None:
    ba = study.before_after
    assert set(ba["scenario"]) == set(SCENARIOS)
    for window in ("development (in-sample)", "out of time"):
        part = {
            r["scenario"]: r for r in ba.filter(pl.col("window") == window).iter_rows(named=True)
        }
        assert part["before"]["kept"] == 1.0
        # Removing the riskiest loans lowers every indicator.
        for k in INDICATORS:
            assert part["with the model"][k] < part["before"][k]
        # The bureau keeps a similar volume, so the comparison is fair.
        assert part["bureau, same volume"]["kept"] == pytest.approx(
            part["with the model"]["kept"], abs=0.05
        )
    oot = {
        r["scenario"]: r for r in ba.filter(pl.col("window") == "out of time").iter_rows(named=True)
    }
    assert oot["with the model"]["ever90_m12"] < oot["bureau, same volume"]["ever90_m12"]

    curve = by_vintage(study.booked, study.masks, "fpd30")
    assert set(curve["scenario"]) == set(SCENARIOS)
    assert indicator(study.booked.head(0), "fpd30") != indicator(study.booked.head(0), "fpd30")


def test_study_versions_and_expectation(study: Study) -> None:
    v = study.versions
    assert v["version"].to_list()[0] == "calibrated"
    assert v["intercept_shift"][0] == 0.0
    assert (v["grades_passing"] <= v["grades"]).all()
    exp = study.expectation
    assert set(exp["indicator"]) == set(INDICATORS)
    assert (exp["alert_above"] > exp["expected"]).all()
    assert study.early_factor > 0
    seg = study.segments_oot
    assert {"segment", "observed", "expected", "psi"} <= set(seg.columns)
    assert (seg["psi"] >= 0).all()
