"""The monthly monitoring report of the model in production.

The model goes live at the first out-of-time vintage. For any month from then on, the
report reads only what was known at that month end, the way a credit team would run it:

* **Stability:** PSI of the grade mix and of every scorecard variable (characteristic
  stability, CSI) between the development applicants and the applicants of the month.
* **Early indicators:** FPD30, Ever30 at MOB 3 and 6 and Ever90 at MOB 12 of every live
  vintage that can already be read, against the level the rate card expects for its grade
  mix, with a tolerance band.
* **Discrimination:** Gini of the PD on the three latest vintages where each indicator can
  be read, against the same Gini on the development vintages. The trigger uses the most
  mature indicator with three vintages and at least 100 events: a Gini on 30 defaults is
  noise.
* **Calibration:** Jeffreys test by grade and Hosmer-Lemeshow on the vintages that have
  reached the 12-month target.
* **Triggers:** each check against the review and action levels of the model card, so the
  report ends in a status, not in a table to interpret.

The synthetic data stop booking at the last vintage. For later months the stability section
uses the last month with applications; the performance sections keep maturing.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from itertools import pairwise

import numpy as np
import polars as pl

from pdscore.backtest import INDICATORS, early_warning
from pdscore.data import DPD_COLUMNS
from pdscore.glm import HosmerLemeshow, hosmer_lemeshow
from pdscore.performance import THRESHOLDS
from pdscore.pipeline import Study
from pdscore.validation import calibration_table, gini, psi, psi_by_label

#: Indicators read in the report, from the earliest to the target.
READ: tuple[str, ...] = ("fpd30", "ever30_m3", "ever30_m6", "ever90_m12")
#: Trigger name -> (review level, action level), as in the model card.
LEVELS: dict[str, tuple[float, float]] = {
    "psi_grade": (0.10, 0.25),
    "csi_max": (0.10, 0.25),
    "gini_drop_points": (5.0, 10.0),
    "jeffreys_failing": (2.0, 3.0),
    "early_breaches": (1.0, 2.0),
    "hl_p_value": (0.05, 0.01),
}
STATUS_ORDER: tuple[str, ...] = ("n/a", "ok", "review", "act")
#: A Gini enters the trigger only on three vintages with at least this many events.
MIN_EVENTS = 100


def months_between(start: date, end: date) -> int:
    return (end.year - start.year) * 12 + end.month - start.month


def add_months(d: date, k: int) -> date:
    m = d.month - 1 + k
    return date(d.year + m // 12, m % 12 + 1, 1)


def indicator_flag(frame: pl.DataFrame, name: str) -> np.ndarray:
    """Per loan, whether the indicator fired (read only up to its month on book)."""
    kind, days, mob = INDICATORS[name]
    if kind == "fpd":
        return np.asarray(frame["fpd30"].cast(pl.Boolean).to_numpy(), dtype=bool)
    p = frame.select(DPD_COLUMNS).to_numpy().astype(np.int64)
    b = THRESHOLDS[days]
    if kind == "ever":
        return np.asarray((p[:, :mob] >= b).any(axis=1), dtype=bool)
    return np.asarray(p[:, mob - 1] >= b, dtype=bool)


def _status(name: str, value: float | None) -> str:
    if value is None or np.isnan(value):
        return "n/a"
    review, act = LEVELS[name]
    if name == "hl_p_value":  # small p-values are bad
        return "act" if value < act else "review" if value < review else "ok"
    return "act" if value >= act else "review" if value >= review else "ok"


@dataclass(frozen=True)
class MonitoringReport:
    as_of: date
    #: Month whose applicants are compared with development in the stability section.
    population_month: date
    stability: pl.DataFrame
    early: pl.DataFrame
    discrimination: pl.DataFrame
    #: Jeffreys by grade on the matured live vintages; ``None`` before the first matures.
    calibration: pl.DataFrame | None
    hosmer_lemeshow: HosmerLemeshow | None
    triggers: pl.DataFrame

    @property
    def status(self) -> str:
        return str(max(self.triggers["status"].to_list(), key=STATUS_ORDER.index))


def _stability(study: Study, month: date, oot_start: date) -> pl.DataFrame:
    model = study.model
    ref = study.data.filter(pl.col("vintage") < oot_start)
    cur = study.data.filter(pl.col("vintage") == month)
    rows = [
        {
            "variable": "grade mix",
            "psi": psi_by_label(model.predict(ref)["grade"], model.predict(cur)["grade"]),
        }
    ]
    for f in model.scorecard.features:
        b = model.scorecard.binnings[f]
        k = len(b.bins)
        e = np.bincount(b.bin_index(ref[f]), minlength=k).astype(np.float64)
        a = np.bincount(b.bin_index(cur[f]), minlength=k).astype(np.float64)
        rows.append({"variable": f, "psi": psi(e, a)})
    return pl.DataFrame(rows).with_columns(
        pl.col("psi")
        .map_elements(lambda v: _status("csi_max", v), return_dtype=pl.String)
        .alias("status")
    )


def monitor(study: Study, as_of: date) -> MonitoringReport:
    """The report for the month ending ``as_of`` (first day of the month)."""
    oot_start = study.split.oot["vintage"].min()
    last = study.data["vintage"].max()
    assert isinstance(oot_start, date) and isinstance(last, date)
    if not oot_start <= as_of <= add_months(last, 12):
        raise ValueError(f"as_of must be between {oot_start} and {add_months(last, 12)}")
    month = min(as_of, last)
    stab = _stability(study, month, oot_start)

    model, booked = study.model, study.booked
    vint = booked["vintage"].to_list()
    available = np.asarray([months_between(v, as_of) for v in vint], dtype=np.int64)
    live = np.asarray([oot_start <= v <= as_of for v in vint], dtype=bool)
    keep = study.masks["with the model"] & live
    grades = model.predict(booked)["grade"].to_list()
    ew = early_warning(booked, grades, study.rate_card, keep, READ)
    mob_of = pl.DataFrame({"vintage": vint, "mob_available": available}).unique("vintage")
    early = (
        ew.join(mob_of, on="vintage")
        .filter(pl.col("readable_at") <= pl.col("mob_available"))
        .sort("vintage", "readable_at")
    )

    pd_all = model.pd(booked)
    dev_mask = np.asarray([v < oot_start for v in vint], dtype=bool)
    disc = []
    for name in READ:
        readable = sorted(early.filter(pl.col("indicator") == name)["vintage"].unique().to_list())[
            -3:
        ]
        if not readable:
            continue
        in_read = np.isin(np.asarray(vint, dtype=object), np.asarray(readable, dtype=object))
        sel = keep & in_read
        flag = indicator_flag(booked, name)
        g = gini(flag[sel].astype(np.int64), pd_all[sel])
        g_dev = gini(flag[dev_mask].astype(np.int64), pd_all[dev_mask])
        disc.append(
            {
                "indicator": name,
                "vintages": f"{readable[0]:%Y-%m} to {readable[-1]:%Y-%m}",
                "loans": int(sel.sum()),
                "events": int(flag[sel].sum()),
                "complete": len(readable) == 3,
                "gini": g,
                "gini_development": g_dev,
                "drop_points": 100 * (g_dev - g),
            }
        )
    discrimination = pl.DataFrame(
        disc,
        schema={
            "indicator": pl.String,
            "vintages": pl.String,
            "loans": pl.Int64,
            "events": pl.Int64,
            "complete": pl.Boolean,
            "gini": pl.Float64,
            "gini_development": pl.Float64,
            "drop_points": pl.Float64,
        },
    )

    matured = keep & (available >= 12)
    calib: pl.DataFrame | None = None
    hl: HosmerLemeshow | None = None
    if matured.sum() >= 200:
        part = booked.filter(pl.Series(matured))
        y = part["bad_12m"].cast(pl.Int64).to_numpy()
        pd_part = pd_all[matured]
        calib = calibration_table(
            pl.Series("grade", np.asarray(grades, dtype=object)[matured].tolist()),
            pd_part,
            y,
            order=model.scale.labels,
        )
        hl = hosmer_lemeshow(y, pd_part)

    early_main = early.filter(pl.col("indicator").is_in(["fpd30", "ever30_m3"]))
    by_vintage = early_main.group_by("vintage").agg(pl.col("breach").any()).sort("vintage").tail(3)
    flags = by_vintage["breach"].to_list()
    in_a_row = any(a and b for a, b in pairwise(flags))
    breaches = 2.0 if in_a_row else float(any(flags)) if flags else float("nan")

    gini_row = next(
        (
            r
            for r in reversed(discrimination.to_dicts())
            if r["complete"] and r["events"] >= MIN_EVENTS
        ),
        None,
    )
    values: list[tuple[str, str, float | None, str]] = [
        ("psi_grade", "PSI of the grade mix", float(stab["psi"][0]), ""),
        (
            "csi_max",
            "Largest variable PSI (CSI)",
            float(stab["psi"][1:].max()),  # type: ignore[arg-type]
            str(stab.slice(1).sort("psi", descending=True)["variable"][0]),
        ),
        (
            "gini_drop_points",
            "Gini drop against development, in points",
            gini_row["drop_points"] if gini_row else None,
            f"on {gini_row['indicator']}, {gini_row['vintages']}"
            if gini_row
            else f"no indicator with 3 vintages and {MIN_EVENTS} events yet",
        ),
        (
            "jeffreys_failing",
            "Grades failing the Jeffreys test",
            float((~calib["passes"]).sum()) if calib is not None else None,
            "matured live vintages" if calib is not None else "no live vintage at MOB 12 yet",
        ),
        (
            "early_breaches",
            "Early indicators above the band (FPD30, Ever30 MOB 3)",
            breaches,
            "2 means two vintages in a row" if flags else "",
        ),
        (
            "hl_p_value",
            "Hosmer-Lemeshow p-value",
            hl.p_value if hl is not None else None,
            "matured live vintages" if hl is not None else "no live vintage at MOB 12 yet",
        ),
    ]
    triggers = pl.DataFrame(
        {
            "check": [v[0] for v in values],
            "description": [v[1] for v in values],
            "value": [v[2] for v in values],
            "review_at": [LEVELS[v[0]][0] for v in values],
            "act_at": [LEVELS[v[0]][1] for v in values],
            "status": [_status(v[0], v[2]) for v in values],
            "note": [v[3] for v in values],
        },
        schema_overrides={"value": pl.Float64},
    )
    return MonitoringReport(as_of, month, stab, early, discrimination, calib, hl, triggers)


def monitoring_history(study: Study, months: list[date] | None = None) -> pl.DataFrame:
    """The status of every trigger, month by month, from go-live to the last read."""
    oot_start = study.split.oot["vintage"].min()
    last = study.data["vintage"].max()
    assert isinstance(oot_start, date) and isinstance(last, date)
    if months is None:
        n = months_between(oot_start, add_months(last, 12))
        months = [add_months(oot_start, k) for k in range(n + 1)]
    rows = []
    for m in months:
        r = monitor(study, m)
        row: dict[str, object] = {"as_of": m}
        row.update(dict(zip(r.triggers["check"], r.triggers["status"], strict=True)))
        row["overall"] = r.status
        rows.append(row)
    return pl.DataFrame(rows)


def _fmt(check: str, value: float | None) -> str:
    if value is None or np.isnan(value):
        return "-"
    if check in ("jeffreys_failing", "early_breaches"):
        return f"{value:.0f}"
    if check == "hl_p_value":
        return f"{value:.1e}" if value < 0.001 else f"{value:.3f}"
    if check == "gini_drop_points":
        return f"{value:+.1f}"
    return f"{value:.3f}"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return out + ["| " + " | ".join(r) + " |" for r in rows]


def monitoring_markdown(report: MonitoringReport) -> str:
    """The report as markdown: triggers first, then the evidence behind each one."""
    r = report
    lines = [
        f"# Monitoring report, {r.as_of:%Y-%m}",
        "",
        f"**Overall status: {r.status}.** Synthetic data; every number illustrates the method.",
        "",
        "## Triggers",
        "",
        *_table(
            ["Check", "Value", "Review at", "Act at", "Status", "Note"],
            [
                [
                    t["description"],
                    _fmt(t["check"], t["value"]),
                    _fmt(t["check"], t["review_at"]),
                    _fmt(t["check"], t["act_at"]),
                    t["status"],
                    t["note"],
                ]
                for t in r.triggers.to_dicts()
            ],
        ),
        "",
        f"## Stability: applicants of {r.population_month:%Y-%m} against development",
        "",
        *_table(
            ["Variable", "PSI", "Status"],
            [[s["variable"], f"{s['psi']:.3f}", s["status"]] for s in r.stability.to_dicts()],
        ),
        "",
        "## Early indicators of the live vintages",
        "",
        *_table(
            ["Vintage", "Indicator", "Loans", "Expected", "Observed", "Upper band", "Above"],
            [
                [
                    f"{e['vintage']:%Y-%m}",
                    e["indicator"],
                    str(e["loans"]),
                    f"{e['expected']:.2%}",
                    f"{e['observed']:.2%}",
                    f"{e['upper_band']:.2%}",
                    "yes" if e["breach"] else "",
                ]
                for e in r.early.to_dicts()
            ],
        ),
        "",
        "## Discrimination on the latest readable vintages",
        "",
        *_table(
            [
                "Indicator",
                "Vintages",
                "Loans",
                "Events",
                "Gini",
                "Gini in development",
                "Drop (points)",
            ],
            [
                [
                    d["indicator"],
                    d["vintages"],
                    str(d["loans"]),
                    str(d["events"]),
                    f"{d['gini']:.3f}",
                    f"{d['gini_development']:.3f}",
                    f"{d['drop_points']:+.1f}",
                ]
                for d in r.discrimination.to_dicts()
            ],
        ),
        "",
        "## Calibration on the matured live vintages",
        "",
    ]
    if r.calibration is None:
        lines.append("No live vintage has reached month 12 yet: the early indicators lead.")
    else:
        lines += _table(
            ["Grade", "Loans", "Mean PD", "Observed", "Jeffreys p", "Passes"],
            [
                [
                    c["grade"],
                    str(c["count"]),
                    f"{c['mean_pd']:.2%}",
                    f"{c['observed']:.2%}",
                    f"{c['jeffreys_p']:.3f}",
                    "yes" if c["passes"] else "no",
                ]
                for c in r.calibration.to_dicts()
            ],
        )
    return "\n".join(lines) + "\n"
