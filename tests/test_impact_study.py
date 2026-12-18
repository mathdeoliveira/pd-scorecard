from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from pdscore import Study
from pdscore.challengers import CHALLENGERS
from pdscore.cli import main
from pdscore.impact import (
    ImpactParams,
    _approve_top,
    approval_at_same_risk,
    break_even_rate,
    cutoff_comparison,
    profit,
    strategy_curve,
    swap_set,
)


def test_approve_top_keeps_lowest_risk() -> None:
    keep = _approve_top(np.asarray([0.9, 0.1, 0.5, 0.3]), 0.5)
    assert keep.tolist() == [False, True, False, True]


def test_profit_by_hand() -> None:
    p = ImpactParams(lgd=0.5, margin=0.2)
    y = np.asarray([0, 1, 0])
    amount = np.asarray([100.0, 100.0, 50.0])
    assert profit(y, amount, np.asarray([True, True, False]), p) == pytest.approx(20 - 50)


def test_swap_set_balances() -> None:
    rng = np.random.default_rng(0)
    y = (rng.random(1_000) < 0.1).astype(np.int64)
    amount = np.full(1_000, 10.0)
    new, old = rng.random(1_000), rng.random(1_000)
    s = swap_set(y, amount, new, old, 0.8)
    assert s.swap_in == s.swap_out
    assert s.kept + s.swap_in == 800
    assert isinstance(s.bads_avoided, float)


def test_break_even_rate() -> None:
    p = ImpactParams(lgd=0.6, funding_rate=0.10, cost_rate=0.05)
    assert break_even_rate(0.0, p)[()] == pytest.approx(0.15)
    assert break_even_rate(0.10, p)[()] == pytest.approx((0.06 + 0.15) / 0.9)


def test_strategy_curve_and_same_risk() -> None:
    rng = np.random.default_rng(1)
    risk = rng.random(5_000)
    y = (rng.random(5_000) < risk * 0.3).astype(np.int64)
    noisy = risk + rng.normal(0, 0.5, 5_000)
    curve = strategy_curve(y, np.ones(5_000), risk, noisy)
    at80 = curve.filter(pl.col("approval") == 0.8)
    assert at80["bad_rate_new"][0] < at80["bad_rate_old"][0]
    assert approval_at_same_risk(curve, 0.8) > 0.8
    full = curve.filter(pl.col("approval") == 1.0)
    assert full["bad_rate_new"][0] == pytest.approx(full["bad_rate_old"][0])


def test_cutoff_by_cost_beats_ks() -> None:
    rng = np.random.default_rng(3)
    pd_ = rng.beta(1.2, 12, 8_000)
    y = (rng.random(8_000) < pd_).astype(np.int64)
    ks, best = cutoff_comparison(y, np.ones(8_000), pd_, ImpactParams(lgd=0.6, margin=0.2))
    assert ks.rule == "maximum KS"
    assert best.profit >= ks.profit
    assert 0.2 < ks.approval < best.approval < 1


def test_study_headlines(study: Study) -> None:
    oot = next(m for m in study.metrics if m.sample == "oot")
    assert 0.15 < oot.gini.estimate < 0.6
    assert study.gain_over_bureau.estimate > 0
    assert study.swap.bad_rate_new <= study.swap.bad_rate_old
    assert study.same_risk_approval >= study.swap.approval
    assert len(study.challengers) == len(CHALLENGERS)
    assert study.pricing_oot["grade"].to_list() == sorted(study.pricing_oot["grade"].to_list())
    assert study.log.entries[0].stage == "data"
    assert study.provisions["stage"].to_list() == [1, 2, 3]
    s = study.provision_summary
    assert 0 < s.provision_rate < 0.5
    assert s.coverage_90 > 1  # provision covers more than the 90+ balance
    assert study.vintage_report.height == 24
    assert {b.sample for b in study.roll_backtest} == {"development", "out of time"}


def test_cli_build_writes_artifacts(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "out"
    assert main(["--n", "12000", "build", "--no-challengers", "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "OOT Gini gain over the bureau score" in text
    for name in ("scorecard.csv", "decisions.md", "calibration_oot.csv", "pricing_oot.csv"):
        assert (out / name).exists()


def test_stability_has_one_row_per_seed() -> None:
    from pdscore.pipeline import stability

    table = stability(seeds=(1, 2), n=12_000)
    assert table["seed"].to_list() == [1, 2]
    assert {"gain", "same_risk_approval", "logistic_raw_accepted"} <= set(table.columns)


def test_charts_render(study: Study, tmp_path: Path) -> None:
    from pdscore import report

    for name, plot in (
        ("gini.png", report.plot_gini_by_vintage),
        ("calibration.png", report.plot_calibration),
        ("strategy.png", report.plot_strategy_curve),
        ("vintages.png", report.plot_vintages),
        ("rolls.png", report.plot_roll_rates),
    ):
        plot(study, tmp_path / name)
        assert (tmp_path / name).stat().st_size > 10_000


def test_business_case_by_hand() -> None:
    from pdscore.impact import business_case

    y = np.asarray([0, 0, 1, 0, 1])
    amount = np.full(5, 100.0)
    old = np.asarray([0.1, 0.2, 0.3, 0.4, 0.5])  # approves the bad loan at position 2
    new = np.asarray([0.1, 0.2, 0.9, 0.3, 0.8])  # ranks both bad loans last
    p = ImpactParams(lgd=0.5, margin=0.2)
    bc = business_case(y, amount, new, old, approval=0.6, same_risk_approval=0.8, params=p)
    cur, vol, risk = bc.row(0, named=True), bc.row(1, named=True), bc.row(2, named=True)
    assert cur["lent"] == pytest.approx(100.0)
    assert cur["loss"] == pytest.approx(100 * 50 / 300)
    assert vol["loss"] == 0.0
    assert vol["result"] > cur["result"]
    assert risk["lent"] == pytest.approx(100 * 400 / 300)
    assert bc["result_vs_current"][0] == 0.0


def test_study_business_case(study: Study) -> None:
    bc = {r["scenario"]: r for r in study.business.iter_rows(named=True)}
    assert set(bc) == {
        "current policy (bureau ranking)",
        "scorecard, same volume",
        "scorecard, same risk",
    }
    assert bc["scorecard, same risk"]["approval"] >= bc["scorecard, same volume"]["approval"]
    assert (
        bc["scorecard, same volume"]["default_rate"]
        <= bc["current policy (bureau ranking)"]["default_rate"] + 0.01
    )
