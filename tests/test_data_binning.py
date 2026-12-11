from __future__ import annotations

import itertools

import numpy as np
import polars as pl
import pytest

from pdscore.binning import MISSING, OTHER, fit_categorical, fit_numeric
from pdscore.data import FEATURES, ORACLE, Split, generate_applications, split_samples


def test_generator_is_deterministic() -> None:
    a = generate_applications(n=2_000, seed=1)
    b = generate_applications(n=2_000, seed=1)
    assert a.equals(b)


def test_outcomes_only_on_booked(data: pl.DataFrame) -> None:
    not_booked = data.filter(~pl.col("booked"))
    assert not_booked["bad_12m"].null_count() == not_booked.height
    booked = data.filter(pl.col("booked"))
    assert booked["bad_12m"].null_count() == 0
    assert booked.filter(pl.col("booked") & ~pl.col("approved_legacy")).height == 0
    bads = booked.filter(pl.col("bad_12m"))
    assert bads["mob_bad"].min() >= 4  # type: ignore[operator]
    assert bads["mob_bad"].max() <= 12  # type: ignore[operator]


def test_oracle_is_not_a_feature() -> None:
    assert not set(ORACLE) & set(FEATURES)


def test_downturn_raises_bad_rate_out_of_time(split: Split) -> None:
    dev = pl.concat([split.train, split.test])
    assert split.oot["vintage"].min() > dev["vintage"].max()  # type: ignore[operator]
    assert split.oot["bad_12m"].mean() > dev["bad_12m"].mean()  # type: ignore[operator]


@pytest.mark.parametrize(("n", "months"), [(0, 24), (100, 6)])
def test_generator_rejects_bad_arguments(n: int, months: int) -> None:
    with pytest.raises(ValueError):
        generate_applications(n=n, months=months)


def test_split_needs_enough_vintages(data: pl.DataFrame) -> None:
    with pytest.raises(ValueError):
        split_samples(data, oot_months=30)


def _toy(n: int = 4_000, seed: int = 0) -> tuple[pl.Series, pl.Series]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    bad = rng.random(n) < 1 / (1 + np.exp(2.0 + 1.2 * x))
    xs = pl.Series("x", np.where(rng.random(n) < 0.1, np.nan, x), nan_to_null=True)
    return xs, pl.Series("bad", bad)


def test_numeric_binning_is_monotonic_with_missing_bin() -> None:
    x, bad = _toy()
    b = fit_numeric("x", x, bad)
    numeric = [bin_ for bin_ in b.bins if not bin_.is_missing]
    rates = [bin_.bad_rate for bin_ in numeric]
    assert b.direction == -1  # higher x, lower risk
    assert all(r1 >= r2 for r1, r2 in itertools.pairwise(rates))
    assert b.bins[-1].label == MISSING
    assert b.iv > 0.1
    assert min(bin_.count for bin_ in numeric) >= 0.05 * len(x)
    # WoE is positive where the bin is safer than average.
    assert numeric[-1].woe > 0 > numeric[0].woe


def test_bin_index_follows_edges() -> None:
    x, bad = _toy()
    b = fit_numeric("x", x, bad)
    first_upper = b.bins[0].upper
    assert first_upper is not None
    idx = b.bin_index(pl.Series([first_upper - 1e-9, first_upper, None]))
    assert idx[0] == 0
    assert idx[1] == 1
    assert b.bins[int(idx[2])].is_missing


def test_null_without_missing_bin_falls_in_worst_bin() -> None:
    x, bad = _toy()
    b = fit_numeric("x", x.fill_null(0.0), bad)
    worst = int(np.argmin([bin_.woe for bin_ in b.bins]))
    assert b.bin_index(pl.Series([None], dtype=pl.Float64))[0] == worst


def test_categorical_pools_rare_values_and_maps_unknown() -> None:
    cats = pl.Series(["a"] * 500 + ["b"] * 480 + ["c"] * 10 + ["d"] * 10)
    bad = pl.Series([i % 5 == 0 for i in range(500)] + [i % 3 == 0 for i in range(500)])
    b = fit_categorical("cat", cats, bad, min_share=0.05)
    labels = [bin_.label for bin_ in b.bins]
    assert OTHER in labels
    assert "c" not in labels
    idx = b.bin_index(pl.Series(["c", "zzz", "a"]))
    assert b.bins[int(idx[0])].label == OTHER
    assert b.bins[int(idx[1])].label == OTHER
    assert b.bins[int(idx[2])].label == "a"
    assert b.table().height == len(b.bins)


def test_numeric_binning_needs_values() -> None:
    with pytest.raises(ValueError):
        fit_numeric("x", pl.Series([None, None], dtype=pl.Float64), pl.Series([True, False]))
