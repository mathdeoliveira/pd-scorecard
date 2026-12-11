from __future__ import annotations

import polars as pl
import pytest

from pdscore import DecisionLog, PDModel, Split, Study, build_model, run_study, split_samples
from pdscore.data import generate_applications


@pytest.fixture(scope="session")
def data() -> pl.DataFrame:
    return generate_applications(n=24_000, seed=3)


@pytest.fixture(scope="session")
def split(data: pl.DataFrame) -> Split:
    return split_samples(data)


@pytest.fixture(scope="session")
def built(split: Split) -> tuple[PDModel, DecisionLog]:
    log = DecisionLog()
    return build_model(split, log), log


@pytest.fixture(scope="session")
def model(built: tuple[PDModel, DecisionLog]) -> PDModel:
    return built[0]


@pytest.fixture(scope="session")
def study() -> Study:
    return run_study(n=24_000, seed=3)
