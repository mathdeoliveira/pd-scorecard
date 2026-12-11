"""Shared state and formatting for the Streamlit pages."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import streamlit as st

from pdscore.pipeline import Study, run_study


@st.cache_resource(show_spinner="Building the scorecard on synthetic data (a few seconds)...")
def load_study(seed: int) -> Study:
    return run_study(seed=seed)


def sidebar() -> Study:
    """Data controls shared by every page; returns the study for the chosen seed."""
    with st.sidebar:
        st.markdown("### Data")
        seed = int(st.number_input("Seed", min_value=0, value=42, step=1, key="seed"))
        st.caption(
            "72,000 synthetic personal-loan applications over 24 monthly vintages. "
            "A new seed draws a new dataset and rebuilds the whole model. "
            "No number here comes from a real lender."
        )
    return load_study(seed)


STABILITY = Path(__file__).resolve().parents[1] / "docs" / "stability.csv"


@st.cache_data
def load_stability() -> pl.DataFrame | None:
    """The study re-run on 20 synthetic datasets (written by examples/case_study.py)."""
    return pl.read_csv(STABILITY) if STABILITY.exists() else None


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%"


def pct_cols(frame: pl.DataFrame, cols: list[str], digits: int = 1) -> pl.DataFrame:
    return frame.with_columns(
        pl.col(c).map_elements(lambda x: pct(x, digits), return_dtype=pl.String) for c in cols
    )
