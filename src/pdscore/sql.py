"""The modeling table and the vintage curves, written in SQL.

In a lender the data do not arrive as one tidy frame: applications sit in one table and the
monthly delinquency history in another, and the target is defined in SQL before any model
is fitted. This module splits the synthetic data into those two raw tables and rebuilds the
modeling table and the vintage curves with the queries in ``pdscore/sql/``, run on DuckDB.
The tests check that the SQL and the Python pipeline agree row by row.

Needs the ``sql`` extra: ``pip install "pd-scorecard[sql]"``.
"""

from __future__ import annotations

from datetime import date
from importlib.resources import files
from typing import Any

import polars as pl

from pdscore.data import DPD_COLUMNS
from pdscore.history import History

OUTCOMES: tuple[str, ...] = (*DPD_COLUMNS, "bad_12m", "fpd30", "mob_bad", "true_pd")


def query_text(name: str) -> str:
    """The SQL of ``pdscore/sql/<name>.sql``."""
    return files("pdscore").joinpath("sql", f"{name}.sql").read_text(encoding="utf-8")


def raw_tables(frame: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Split the generated data into ``applications`` and the long ``performance`` table.

    ``applications`` keeps what is known at the decision; ``performance`` holds one row per
    booked loan and month on book, with the delinquency bucket at that month end.
    """
    applications = frame.drop(OUTCOMES)
    performance = (
        frame.filter(pl.col("booked"))
        .select("application_id", *DPD_COLUMNS)
        .unpivot(index="application_id", variable_name="column", value_name="dpd_bucket")
        .with_columns(
            pl.col("column").str.strip_prefix("dpd_m").cast(pl.Int64).alias("mob"),
            pl.col("dpd_bucket").cast(pl.Int64),
        )
        .select("application_id", "mob", "dpd_bucket")
        .sort("application_id", "mob")
    )
    return applications, performance


def _run(
    sql: str, tables: dict[str, pl.DataFrame], params: dict[str, Any] | None = None
) -> pl.DataFrame:
    import duckdb

    con = duckdb.connect()
    try:
        for name, table in tables.items():
            con.register(name, table.to_arrow())
        table = con.sql(sql, params=params or None).to_arrow_table()
        return pl.DataFrame(pl.from_arrow(table))
    finally:
        con.close()


def modeling_table(frame: pl.DataFrame, oot_start: date) -> pl.DataFrame:
    """One row per booked loan: features, ``bad_12m``, ``mob_bad``, ``fpd30`` and sample."""
    applications, performance = raw_tables(frame)
    return _run(
        query_text("modeling_table"),
        {"applications": applications, "performance": performance},
        {"oot_start": oot_start},
    )


def vintage_curves(frame: pl.DataFrame) -> pl.DataFrame:
    """Ever 30, ever 90 and over 90 by vintage and month on book."""
    applications, performance = raw_tables(frame)
    return _run(
        query_text("vintage_curves"),
        {"applications": applications, "performance": performance},
    )


def target_definitions(frame: pl.DataFrame) -> pl.DataFrame:
    """The candidate targets of :mod:`pdscore.target`, one row per booked loan."""
    _, performance = raw_tables(frame)
    return _run(query_text("target_definitions"), {"performance": performance})


def engineered_features(history: History) -> pl.DataFrame:
    """The variables of :mod:`pdscore.features`, built in SQL from the raw history."""
    return _run(
        query_text("features"),
        {
            "applications": history.applications,
            "inquiries": history.inquiries,
            "bureau_monthly": history.bureau_monthly,
        },
    )
