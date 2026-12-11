"""Static charts for reports (needs the ``plots`` extra: ``pip install .[plots]``)."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import polars as pl

from pdscore.pipeline import Study

# Reference palette: categorical slots 1-3, neutral context, text inks.
BLUE = "#257de0"
ORANGE = "#f47230"
AQUA = "#00b894"
CONTEXT = "#c9c9c9"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
FONTS = ("Inter", "Segoe UI", "Helvetica Neue", "Arial")


def _pyplot() -> Any:
    try:
        import matplotlib as mpl

        mpl.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise ImportError("charts need matplotlib: pip install 'pd-scorecard[plots]'") from exc
    from matplotlib import font_manager

    installed = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in FONTS if f in installed), "DejaVu Sans")
    plt.rcParams.update(
        {
            "font.family": family,
            "font.size": 10,
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT_2,
            "axes.titlecolor": TEXT,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": TEXT_2,
            "ytick.color": TEXT_2,
            "legend.frameon": False,
            "figure.dpi": 150,
        }
    )
    return plt


def _save(fig: Any, path: str | Path | None) -> Any:
    fig.tight_layout()
    if path:
        fig.savefig(path, bbox_inches="tight", facecolor="white")
    return fig


def _oot_start(study: Study) -> date:
    start = study.split.oot["vintage"].min()
    assert isinstance(start, date)
    return start


def plot_gini_by_vintage(
    study: Study,
    path: str | Path | None = None,
    title: str | None = "The model keeps ordering risk out of time",
) -> Any:
    """Gini of the model and of the bureau score alone, vintage by vintage."""
    from pdscore.validation import gini_by_vintage

    plt = _pyplot()
    booked = pl.concat([study.split.train, study.split.test, study.split.oot]).sort("vintage")
    bureau = gini_by_vintage(booked, -booked["bureau_score"].cast(pl.Float64).to_numpy())
    model = study.gini_vintage
    fig, ax = plt.subplots(figsize=(8, 4.2))
    oot = _oot_start(study)
    ax.axvspan(oot, model["vintage"].max(), color=GRID, alpha=0.6, linewidth=0, zorder=0)
    ax.annotate(
        "out of time",
        xy=(oot, 1),
        xycoords=("data", "axes fraction"),
        xytext=(4, -14),
        textcoords="offset points",
        color=TEXT_2,
        fontsize=9,
    )
    ax.plot(
        model["vintage"],
        model["gini"],
        color=BLUE,
        linewidth=2,
        marker="o",
        markersize=3.5,
        label="PD scorecard",
    )
    ax.plot(
        bureau["vintage"],
        bureau["gini"],
        color=ORANGE,
        linewidth=2,
        marker="o",
        markersize=3.5,
        label="bureau score alone",
    )
    ax.set_ylabel("Gini by vintage")
    ax.set_ylim(0, max(0.5, float(model["gini"].max()) * 1.15))  # type: ignore[arg-type]
    ax.legend(loc="lower left")
    if title:
        ax.set_title(title)
    return _save(fig, path)


def plot_calibration(
    study: Study,
    path: str | Path | None = None,
    title: str | None = "Out of time, the PD orders well but sits too low",
) -> Any:
    """Predicted PD, observed default rate and true PD by grade, out-of-time sample."""
    plt = _pyplot()
    t = study.calibration_oot
    grades = t["grade"].to_list()
    x = list(range(len(grades)))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(x, t["mean_pd"] * 100, width=0.55, color=CONTEXT, label="predicted PD", zorder=1)
    ax.scatter(
        x,
        t["observed"] * 100,
        s=46,
        color=ORANGE,
        edgecolors="white",
        linewidths=1.5,
        label="observed default rate",
        zorder=3,
    )
    if "true_pd" in t.columns:
        ax.scatter(
            x,
            t["true_pd"] * 100,
            s=46,
            marker="D",
            color=AQUA,
            edgecolors="white",
            linewidths=1.5,
            label="true PD (synthetic data only)",
            zorder=2,
        )
    for i, ok in enumerate(t["passes"].to_list()):
        if not ok:
            ax.annotate(
                "fails",
                xy=(i, float(t["observed"][i]) * 100),
                xytext=(0, 9),
                textcoords="offset points",
                ha="center",
                color=TEXT_2,
                fontsize=8.5,
            )
    ax.set_xticks(x, grades)
    ax.set_xlabel("grade (Jeffreys test at 5%)")
    ax.set_ylabel("12-month default rate (%)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left")
    if title:
        ax.set_title(title)
    return _save(fig, path)


def plot_strategy_curve(
    study: Study,
    path: str | Path | None = None,
    title: str | None = "Same approval, fewer defaults; or same risk, more approvals",
) -> Any:
    """Bad rate by approval rate when booked loans are ranked by each model."""
    plt = _pyplot()
    c = study.curve
    s = study.swap
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.plot(
        c["approval"] * 100,
        c["bad_rate_new"] * 100,
        color=BLUE,
        linewidth=2,
        label="ranked by the PD scorecard",
    )
    ax.plot(
        c["approval"] * 100,
        c["bad_rate_old"] * 100,
        color=ORANGE,
        linewidth=2,
        label="ranked by the bureau score",
    )
    ax.axhline(s.bad_rate_old * 100, color=TEXT_2, linewidth=1, linestyle=(0, (4, 3)))
    ax.scatter(
        [s.approval * 100],
        [s.bad_rate_old * 100],
        s=60,
        color=ORANGE,
        edgecolors="white",
        linewidths=2,
        zorder=3,
    )
    ax.scatter(
        [s.approval * 100],
        [s.bad_rate_new * 100],
        s=60,
        color=BLUE,
        edgecolors="white",
        linewidths=2,
        zorder=3,
    )
    ax.scatter(
        [study.same_risk_approval * 100],
        [s.bad_rate_old * 100],
        s=60,
        color=BLUE,
        edgecolors="white",
        linewidths=2,
        zorder=3,
    )
    ax.annotate(
        f"same risk at {study.same_risk_approval:.0%} approval",
        xy=(study.same_risk_approval * 100, s.bad_rate_old * 100),
        xytext=(8, -16),
        textcoords="offset points",
        ha="left",
        color=TEXT_2,
        fontsize=9,
    )
    ax.set_xlabel("approval rate among booked loans (%)")
    ax.set_ylabel("12-month default rate of the approved (%)")
    ax.legend(loc="upper left")
    if title:
        ax.set_title(title)
    return _save(fig, path)


def plot_vintages(
    study: Study,
    path: str | Path | None = None,
    title: str | None = "Vintage curves: the last six vintages run worse",
    metric: str = "ever90",
) -> Any:
    """A delinquency rate (``ever30``, ``ever90`` or ``over90``) by month on book, one line
    per vintage."""
    plt = _pyplot()
    v = study.vintages
    oot = _oot_start(study)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    seen: set[str] = set()
    for (vintage,), part in v.group_by("vintage", maintain_order=True):
        is_oot = vintage >= oot
        label = "out-of-time vintages" if is_oot else "development vintages"
        ax.plot(
            part["mob"],
            part[metric] * 100,
            color=BLUE if is_oot else CONTEXT,
            linewidth=2 if is_oot else 1.2,
            label=None if label in seen else label,
            zorder=2 if is_oot else 1,
        )
        seen.add(label)
    ax.set_xlabel("month on book")
    kind, days = metric[:-2], metric[-2:]
    ax.set_ylabel(f"loans {kind} {days}+ days past due (%)")
    ax.set_xticks(range(1, 13))
    ax.legend(loc="upper left")
    if title:
        ax.set_title(title)
    return _save(fig, path)


def plot_roll_rates(
    study: Study,
    path: str | Path | None = None,
    title: str | None = "Roll rates: where each bucket goes the next month",
) -> Any:
    """Month-to-month transition matrix between delinquency buckets, as a heat map."""
    from matplotlib.colors import LinearSegmentedColormap

    from pdscore.data import BUCKETS

    plt = _pyplot()
    m = study.roll_rates * 100
    cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cfe3fa", BLUE, "#0b3d78"])
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.imshow(m, cmap=cmap, vmin=0, vmax=100)
    ax.grid(False)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(
                j,
                i,
                f"{m[i, j]:.0f}%" if m[i, j] >= 0.5 else "·",
                ha="center",
                va="center",
                fontsize=10,
                color="white" if m[i, j] > 55 else TEXT,
            )
    labels = [f"{b} dpd" if b not in ("current", "90+") else b for b in BUCKETS]
    ax.set_xticks(range(len(BUCKETS)), labels)
    ax.set_yticks(range(len(BUCKETS)), labels)
    ax.set_xlabel("bucket next month")
    ax.set_ylabel("bucket this month")
    ax.tick_params(length=0)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    if title:
        ax.set_title(title)
    return _save(fig, path)
