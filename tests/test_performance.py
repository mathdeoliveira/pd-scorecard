from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from pdscore.data import DPD_COLUMNS
from pdscore.performance import (
    default_probability,
    ever_rate,
    over_rate,
    performance_curves,
    project,
    roll_backtest,
    roll_rate_matrix,
    roll_rate_table,
    transition_counts,
    vintage_table,
)
from pdscore.provisions import (
    ProvisionParams,
    outstanding_balance,
    portfolio_snapshot,
    provision_table,
    summarize,
)


def _frame(paths: list[list[int]]) -> pl.DataFrame:
    cols = {c: [p[k] for p in paths] for k, c in enumerate(DPD_COLUMNS)}
    return pl.DataFrame({"booked": [True] * len(paths), **cols})


# loan A cures after 31-60; loan B defaults at MOB 4 and is still 90+ at MOB 12;
# loan C reaches 90+ at MOB 5 and is brought current at MOB 8; loan D never misses.
A = [1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
B = [1, 2, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4]
C = [0, 1, 2, 3, 4, 4, 4, 0, 0, 0, 0, 0]
D = [0] * 12
TOY = _frame([A, B, C, D])


def test_ever_and_over_by_hand() -> None:
    assert ever_rate(TOY, 30, 2) == pytest.approx(0.50)  # A and B
    assert ever_rate(TOY, 30, 12) == pytest.approx(0.75)  # A, B and C
    assert ever_rate(TOY, 90, 4) == pytest.approx(0.25)
    assert ever_rate(TOY, 90, 12) == pytest.approx(0.50)
    assert over_rate(TOY, 90, 6) == pytest.approx(0.50)
    assert over_rate(TOY, 90, 12) == pytest.approx(0.25)  # C cured: over is a photograph
    with pytest.raises(ValueError):
        ever_rate(TOY, 45, 3)
    with pytest.raises(ValueError):
        over_rate(TOY, 90, 13)


def test_transitions_by_hand() -> None:
    counts = transition_counts(TOY)
    assert counts.sum() == 4 * 12
    assert counts[0, 1] == 3  # A, B and C each miss one installment from current
    assert counts[4, 0] == 1  # C is brought current from 90+
    m = roll_rate_matrix(TOY)
    assert np.allclose(m.sum(axis=1), 1.0)
    assert m[1, 2] == pytest.approx(1.0)  # every 1-30 loan rolled to 31-60
    assert roll_rate_table(m).columns == ["from", "current", "1-30", "31-60", "61-90", "90+"]


def test_markov_projection() -> None:
    m = np.array([[0.9, 0.1], [0.0, 1.0]])
    assert project(m, np.array([1.0, 0.0]), 2) == pytest.approx([0.81, 0.19])
    m5 = np.eye(5)
    m5[3] = [0.2, 0, 0, 0, 0.8]
    assert default_probability(m5, 3, 1) == pytest.approx(0.8)
    assert default_probability(m5, 0, 12) == pytest.approx(0.0)


def test_generated_paths_match_the_target(data: pl.DataFrame) -> None:
    booked = data.filter(pl.col("booked"))
    paths = booked.select(DPD_COLUMNS).to_numpy()
    ever90 = (paths == 4).any(axis=1)
    assert (ever90 == booked["bad_12m"].to_numpy()).all()
    assert ever_rate(data, 90, 12) == pytest.approx(booked["bad_12m"].mean())
    assert over_rate(data, 90, 12) < ever_rate(data, 90, 12)
    assert ever_rate(data, 30, 12) > ever_rate(data, 60, 12) > ever_rate(data, 90, 12)
    assert data.filter(~pl.col("booked"))["dpd_m1"].null_count() == data.height - booked.height


def test_vintage_reports(data: pl.DataFrame) -> None:
    v = performance_curves(data)
    for _, part in v.group_by("vintage"):
        values = part.sort("mob")["ever90"].to_list()
        assert values == sorted(values)
        assert values[2] == 0.0  # nobody reaches 90 days past due before month 4
    t = vintage_table(data)
    assert t.height == data["vintage"].n_unique()
    assert (t["over90_m12"] <= t["ever90_m12"]).all()


def test_roll_backtest_is_close_in_development(data: pl.DataFrame) -> None:
    booked = data.filter(pl.col("booked"))
    (bt,) = roll_backtest(booked, {"all": booked})
    assert bt.projected_over90 == pytest.approx(bt.observed_over90, abs=0.02)


def test_outstanding_balance() -> None:
    amount, term = np.array([1_000.0]), np.array([12])
    assert outstanding_balance(amount, term, 0.03, np.array([0])) == pytest.approx(1_000.0)
    assert outstanding_balance(amount, term, 0.03, np.array([12])) == pytest.approx(0.0)
    mid = outstanding_balance(amount, term, 0.0001, np.array([6]))[0]
    assert mid == pytest.approx(500.0, rel=0.01)


def test_provisions_by_stage(data: pl.DataFrame) -> None:
    booked = data.filter(pl.col("booked"))
    m = roll_rate_matrix(booked)
    pd_12m = booked["true_pd"].to_numpy()
    snap = portfolio_snapshot(booked, pd_12m, m, params=ProvisionParams(lgd=0.5))
    mob = snap["mob"].to_numpy()
    assert mob.min() >= 1
    assert mob.max() <= 12
    s3 = snap.filter(pl.col("stage") == 3)
    assert (s3["pd"] == 1.0).all()
    assert s3["ecl"].to_numpy() == pytest.approx(0.5 * s3["balance"].to_numpy())
    s2 = snap.filter(pl.col("stage") == 2)
    assert s2["pd"].mean() > snap.filter(pl.col("stage") == 1)["pd"].mean()  # type: ignore[operator]
    table = provision_table(snap)
    assert table["share_of_balance"].sum() == pytest.approx(1.0)
    summary = summarize(snap, ProvisionParams(lgd=0.5))
    assert summary.provision == pytest.approx(table["provision"].sum())
    assert summary.stage1_gap == pytest.approx(0.0)  # true PD used as the model's PD
