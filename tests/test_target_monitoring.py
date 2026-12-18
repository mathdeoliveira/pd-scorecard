"""Target definition study and the monthly monitoring report."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl
import pytest

from pdscore import Split, Study
from pdscore.cli import main
from pdscore.data import DPD_COLUMNS
from pdscore.model_card import model_card
from pdscore.monitoring import (
    MonitoringReport,
    add_months,
    indicator_flag,
    monitor,
    monitoring_history,
    monitoring_markdown,
)
from pdscore.target import CHOSEN, TARGETS, add_targets, maturity, point_of_no_return


def test_chosen_target_is_the_model_target(data: pl.DataFrame) -> None:
    t = add_targets(data)
    assert (t[CHOSEN] == t["bad_12m"]).all()
    # ever is at least over, and a longer window catches at least as many bads
    assert (t["ever90_m12"] | ~t["over90_m12"]).all()
    assert t["ever90_m6"].sum() <= t["ever90_m9"].sum() <= t["ever90_m12"].sum()
    assert t["ever90_m12"].sum() <= t["ever60_m12"].sum() <= t["ever30_m12"].sum()
    assert not (t["indeterminate"] & t[CHOSEN]).any()


def test_point_of_no_return_and_maturity(split: Split) -> None:
    dev = pl.concat([split.train, split.test])
    nr = point_of_no_return(dev)
    rolled = nr["went_on_to_90"].to_list()
    assert rolled == sorted(rolled)  # the deeper the delinquency, the more it rolls on
    assert rolled[-1] == pytest.approx(1.0)
    m = maturity(dev)
    assert m.height == len(DPD_COLUMNS)
    assert m["share_of_12m_bads"][-1] == pytest.approx(1.0)
    assert (m["ever90"].diff().drop_nulls() >= 0).all()


def test_target_study_in_the_study(study: Study) -> None:
    ts = study.target
    assert ts.comparison["target"].to_list() == list(TARGETS)
    chosen = ts.comparison.filter(pl.col("target") == CHOSEN).row(0, named=True)
    assert chosen["gini_oot_own"] == pytest.approx(chosen["gini_oot_chosen"])
    assert chosen["captures_chosen_bads"] == pytest.approx(1.0)
    short = ts.comparison.filter(pl.col("target") == "ever90_m6").row(0, named=True)
    assert short["captures_chosen_bads"] < 0.8
    assert ts.funnel["rows"].to_list() == sorted(ts.funnel["rows"].to_list(), reverse=True)
    ind = ts.indeterminates
    assert 0 < ind.share_dev < 0.2
    # Dropping the grey zone pushes the PD level up on the population the model will score
    assert ind.level_excluded > ind.level_kept
    assert any("Indeterminates" in d.title for d in study.log.entries)


def test_sql_target_definitions_match_python(data: pl.DataFrame) -> None:
    sql = pytest.importorskip("pdscore.sql")
    pytest.importorskip("duckdb")
    flags = sql.target_definitions(data)
    py = add_targets(data).select("application_id", *TARGETS, "indeterminate")
    joined = py.join(flags, on="application_id", suffix="_sql")
    assert joined.height == py.height
    for c in (*TARGETS, "indeterminate"):
        assert (joined[c] == joined[f"{c}_sql"]).all(), c


def test_monitoring_reads_only_what_is_known(study: Study) -> None:
    start = study.split.oot["vintage"].min()
    assert isinstance(start, date)
    first = monitor(study, start)
    assert isinstance(first, MonitoringReport)
    assert first.early.height == 0  # nothing booked live has a month on book yet
    assert first.calibration is None
    later = monitor(study, add_months(start, 5))
    assert (later.early["readable_at"] <= later.early["mob_available"]).all()
    assert later.stability["variable"][0] == "grade mix"
    assert later.stability.height == 1 + len(study.model.scorecard.features)
    last = monitor(study, add_months(start, 17))
    assert last.calibration is not None and last.hosmer_lemeshow is not None
    assert last.status in ("ok", "review", "act")
    text = monitoring_markdown(last)
    assert "## Triggers" in text and "Jeffreys" in text
    with pytest.raises(ValueError):
        monitor(study, add_months(start, -1))


def test_monitoring_history_and_flags(study: Study) -> None:
    hist = monitoring_history(study)
    assert hist.height == 18
    assert set(hist["overall"].to_list()) <= {"n/a", "ok", "review", "act"}
    assert hist["jeffreys_failing"][0] == "n/a"
    booked = study.booked
    assert (indicator_flag(booked, "fpd30") == booked["fpd30"].to_numpy()).all()
    assert (indicator_flag(booked, "ever90_m12") == booked["bad_12m"].to_numpy()).all()


def test_model_card_explains_the_target(study: Study) -> None:
    card = model_card(study)
    assert "Why 90 days" in card and "Why 12 months" in card
    assert "pdscore monitor" in card and "CSI" in card


def test_cli_monitor(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--n", "24000", "--seed", "3", "monitor", "--as-of", "2025-02"]) == 0
    assert "Monitoring report, 2025-02" in capsys.readouterr().out
    out = tmp_path / "mon"
    assert (
        main(["--n", "24000", "--seed", "3", "monitor", "--as-of", "2025-08", "--out", str(out)])
        == 0
    )
    assert (out / "monitoring_2025-08.md").exists()
    assert main(["--n", "24000", "--seed", "3", "monitor", "--history"]) == 0
    assert main(["--n", "24000", "--seed", "3", "monitor", "--as-of", "2020-01"]) == 2
