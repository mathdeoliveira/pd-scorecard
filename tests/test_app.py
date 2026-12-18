"""Smoke tests for the Streamlit pages (skipped when streamlit is not installed)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"


@pytest.fixture
def app_test(monkeypatch: pytest.MonkeyPatch) -> Callable[[str], Any]:
    testing = pytest.importorskip("streamlit.testing.v1")
    monkeypatch.syspath_prepend(str(APP))

    def run(page: str) -> Any:
        at = testing.AppTest.from_file(str(APP / "pages" / page), default_timeout=180)
        at.run()
        assert not at.exception, at.exception
        return at

    return run


def test_model_page(app_test: Callable[[str], Any]) -> None:
    at = app_test("model.py")
    assert at.title[0].value == "Model"
    assert len(at.metric) == 11  # 8 headline metrics + 3 on reason codes vs SHAP
    assert any(s.value == "Reason codes against SHAP" for s in at.subheader)
    assert at.metric[0].value.endswith("%")
    assert len(at.dataframe) >= 3


def test_calibration_page(app_test: Callable[[str], Any]) -> None:
    at = app_test("calibration.py")
    assert "of 7" in at.metric[0].value
    assert len(at.dataframe) == 2


def test_portfolio_page(app_test: Callable[[str], Any]) -> None:
    at = app_test("portfolio.py")
    assert at.title[0].value == "Portfolio and provisions"
    assert at.metric[0].value.endswith("%")
    at.slider[0].set_value(12).run()
    at.slider[1].set_value(0.80).run()
    assert not at.exception
    assert at.metric[-1].value.endswith("x")


def test_backtest_page(app_test: Callable[[str], Any]) -> None:
    at = app_test("backtest.py")
    assert at.title[0].value == "Backtest and outlook"
    assert at.metric[0].value.endswith("%")
    assert len(at.dataframe) == 3
    at.select_slider[0].set_value("D").run()
    assert not at.exception
    at.number_input[1].set_value(5_000).run()
    assert not at.exception


def test_impact_page(app_test: Callable[[str], Any]) -> None:
    at = app_test("impact.py")
    at.slider[0].set_value(0.70).run()
    assert not at.exception
    assert at.metric[3].value.endswith("%")


def test_explain_page(app_test: Callable[[str], Any]) -> None:
    at = app_test("explain.py")
    assert at.success or at.error
    assert any("Faithfulness check: passed" in s.value for s in at.success)
    for name in ("flip_decision", "inject_number", "protected_term"):
        at.selectbox[2].set_value(name).run()
        assert not at.exception
        assert any(s.value.startswith("Caught") for s in at.success)
    at.radio[0].set_value("pt-BR").run()
    assert not at.exception
