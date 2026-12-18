"""Raw bureau history, engineered variables as of the application date, and the leak."""

from __future__ import annotations

from datetime import timedelta

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from pdscore import Study
from pdscore.data import generate_applications
from pdscore.features import ENGINEERED, REBUILT, build_features
from pdscore.history import History, generate_history


@pytest.fixture(scope="module")
def history() -> History:
    return generate_history(n=6_000, seed=5)


def test_history_matches_the_application_snapshot(history: History) -> None:
    apps = generate_applications(n=6_000, seed=5)
    assert apps["application_id"].to_list() == history.applications["application_id"].to_list()
    apps_h = history.applications
    days = (apps_h["application_date"] - apps_h["vintage"]).dt.total_days().to_numpy()
    assert days.min() >= 0 and days.max() < 28
    f = build_features(history).join(apps, on="application_id")
    assert (f["inquiries_90d_rebuilt"] == f["inquiries_90d"]).all()
    gap = (f["revolving_utilization_rebuilt"] - f["revolving_utilization"]).abs()
    assert float(gap.fill_null(0.0).max()) < 1e-3  # type: ignore[arg-type]
    assert (
        f["revolving_utilization_rebuilt"].is_null() == f["revolving_utilization"].is_null()
    ).all()
    # thin-file applicants have no bureau rows
    thin = apps.filter(pl.col("credit_history_months").is_null())["application_id"]
    assert not history.bureau_monthly["application_id"].is_in(thin.implode()).any()


def test_variables_ignore_everything_after_the_decision(history: History) -> None:
    before = build_features(history)
    apps = history.applications.select("application_id", "application_date")
    # Flood the tables with records on and after the application date.
    extra_inq = apps.select(
        "application_id",
        (pl.col("application_date") + timedelta(days=0)).alias("inquiry_date"),
        pl.lit("market").alias("source"),
    )
    later_inq = extra_inq.with_columns(pl.col("inquiry_date") + timedelta(days=5))
    month = apps.select(
        "application_id",
        pl.col("application_date").dt.truncate("1mo").alias("reference_month"),
        pl.lit(1_000.0).alias("revolving_limit"),
        pl.lit(1_400.0).alias("revolving_balance"),
        pl.lit(4).cast(pl.Int64).alias("worst_dpd_bucket"),
    )
    flooded = History(
        history.applications,
        pl.concat([history.inquiries, extra_inq, extra_inq, later_inq]),
        pl.concat([history.bureau_monthly, month]),
    )
    after = build_features(flooded)
    # Same values; averages may differ in the last bit with the number of threads.
    assert_frame_equal(after, before, check_exact=False, abs_tol=1e-12)
    leaky = build_features(flooded, point_in_time=False)
    assert not leaky.equals(before)


def test_sql_features_match_python(history: History) -> None:
    sql = pytest.importorskip("pdscore.sql")
    pytest.importorskip("duckdb")
    py = build_features(history)
    joined = py.join(sql.engineered_features(history), on="application_id", suffix="_sql")
    assert joined.height == py.height
    for c in (*ENGINEERED, *REBUILT):
        a, b = joined[c].cast(pl.Float64), joined[f"{c}_sql"].cast(pl.Float64)
        assert (a.is_null() == b.is_null()).all(), c
        assert float((a - b).abs().fill_null(0.0).max()) < 1e-9, c  # type: ignore[arg-type]


def test_feature_study_in_the_study(study: Study) -> None:
    f = study.features
    assert f.snapshot_consistent
    assert f.catalog["feature"].to_list() == list(ENGINEERED)
    # the leak inflates the IV of every engineered variable
    assert (f.catalog["iv_if_leaky"] > f.catalog["iv"]).all()
    assert f.gain.low <= f.gain.estimate <= f.gain.high
    # The leaky build looks excellent in development and fails where it would be used.
    assert f.gini_test_leaky > f.gini_test_v2 + 0.2
    assert f.gini_oot_leaky_in_production < f.gini_oot_v2
    assert f.level_leaky_in_production < 0.7 < f.level_v2
    assert f.leaky_flagged
    titles = [d.title for d in study.log.entries if d.stage == "features"]
    assert len(titles) == 3 and titles[1].startswith("Scorecard v2")
