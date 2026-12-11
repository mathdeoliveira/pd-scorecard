"""Monotonic binning and Weight of Evidence.

Convention: ``WoE = ln(share of goods / share of bads)``. A positive WoE means the bin is
safer than the average; IV is the usual ``sum((share_good - share_bad) * WoE)``.

Numeric features start from quantile bins and adjacent bins are merged until the bad rate
moves in one direction only, and every bin holds a minimum share of the sample. Missing
values get their own bin. Categorical features keep one bin per category, with rare
categories pooled into ``"(other)"``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import polars as pl

MISSING = "(missing)"
OTHER = "(other)"


@dataclass
class _Cell:
    goods: float
    bads: float

    @property
    def total(self) -> float:
        return self.goods + self.bads

    @property
    def bad_rate(self) -> float:
        return self.bads / self.total if self.total else 0.0


@dataclass(frozen=True)
class Bin:
    """One bin of a feature, with its counts and Weight of Evidence."""

    label: str
    count: int
    bads: int
    woe: float
    lower: float | None = None  # numeric bins: lower <= x < upper
    upper: float | None = None
    categories: tuple[str, ...] = ()
    is_missing: bool = False

    @property
    def bad_rate(self) -> float:
        return self.bads / self.count if self.count else 0.0


@dataclass(frozen=True)
class FeatureBinning:
    """Binning of one feature, fitted on a development sample."""

    feature: str
    kind: Literal["numeric", "categorical"]
    bins: tuple[Bin, ...]
    iv: float
    #: +1 when the bad rate rises with the value, -1 when it falls, 0 for categoricals.
    direction: int = 0
    _lookup: dict[str, int] = field(default_factory=dict, compare=False, repr=False)

    def bin_index(self, values: pl.Series) -> np.ndarray:
        """Index of the bin each value falls in."""
        n = len(values)
        out = np.full(n, -1, dtype=np.int64)
        missing_idx = next((i for i, b in enumerate(self.bins) if b.is_missing), -1)
        null = values.is_null().to_numpy()
        if self.kind == "numeric":
            x = values.cast(pl.Float64).fill_null(np.nan).to_numpy()
            edges = [b.upper for b in self.bins if not b.is_missing][:-1]
            ok = ~null
            out[ok] = np.searchsorted(np.asarray(edges, dtype=np.float64), x[ok], side="right")
        else:
            other = self._lookup.get(OTHER, -1)
            cats = values.cast(pl.String).to_list()
            for i, c in enumerate(cats):
                if c is not None:
                    out[i] = self._lookup.get(c, other)
        out[null] = missing_idx
        # Values never seen in development (a null with no missing bin, an unknown category
        # with no "other" bin) fall in the riskiest bin: the conservative choice.
        worst = int(np.argmin([b.woe for b in self.bins]))
        out[out < 0] = worst
        return out

    def woe(self, values: pl.Series) -> np.ndarray:
        idx = self.bin_index(values)
        table = np.asarray([b.woe for b in self.bins], dtype=np.float64)
        return np.asarray(table[idx], dtype=np.float64)

    def table(self) -> pl.DataFrame:
        total = sum(b.count for b in self.bins)
        return pl.DataFrame(
            {
                "feature": [self.feature] * len(self.bins),
                "bin": [b.label for b in self.bins],
                "count": [b.count for b in self.bins],
                "share": [b.count / total for b in self.bins],
                "bad_rate": [b.bad_rate for b in self.bins],
                "woe": [b.woe for b in self.bins],
            }
        )


def _woe_values(cells: list[_Cell], smoothing: float = 0.5) -> list[float]:
    goods = sum(c.goods for c in cells)
    bads = sum(c.bads for c in cells)
    k = len(cells)
    return [
        math.log((c.goods + smoothing) / (goods + smoothing * k))
        - math.log((c.bads + smoothing) / (bads + smoothing * k))
        for c in cells
    ]


def _iv(cells: list[_Cell], woes: list[float]) -> float:
    goods = sum(c.goods for c in cells)
    bads = sum(c.bads for c in cells)
    return float(
        sum((c.goods / goods - c.bads / bads) * w for c, w in zip(cells, woes, strict=True))
    )


def _fmt(x: float) -> str:
    return f"{x:,.0f}" if abs(x) >= 100 else f"{x:.4g}"


def _merge(cells: list[_Cell], edges: list[float], i: int) -> None:
    """Merge bin ``i`` with bin ``i + 1`` in place."""
    cells[i] = _Cell(cells[i].goods + cells[i + 1].goods, cells[i].bads + cells[i + 1].bads)
    del cells[i + 1]
    del edges[i + 1]


def _direction(cells: list[_Cell]) -> int:
    rates = np.asarray([c.bad_rate for c in cells])
    weights = np.asarray([c.total for c in cells])
    pos = np.arange(len(cells), dtype=np.float64)
    mean_pos = np.average(pos, weights=weights)
    mean_rate = np.average(rates, weights=weights)
    cov = float(np.average((pos - mean_pos) * (rates - mean_rate), weights=weights))
    return 1 if cov >= 0 else -1


def fit_numeric(
    feature: str,
    x: pl.Series,
    bad: pl.Series,
    max_bins: int = 20,
    min_share: float = 0.05,
) -> FeatureBinning:
    """Monotonic binning of one numeric feature."""
    xs = x.cast(pl.Float64).to_numpy()
    ys = bad.cast(pl.Float64).to_numpy()
    null = np.isnan(xs)
    xv, yv = xs[~null], ys[~null]
    n_total = len(xs)
    if len(xv) == 0:
        raise ValueError(f"{feature}: no non-missing values")

    qs = np.unique(np.quantile(xv, np.linspace(0, 1, max_bins + 1)[1:-1]))
    edges: list[float] = [-math.inf, *[float(q) for q in qs], math.inf]
    idx = np.searchsorted(np.asarray(edges[1:-1]), xv, side="right")
    cells = [
        _Cell(float(np.sum((idx == i) & (yv == 0))), float(np.sum((idx == i) & (yv == 1))))
        for i in range(len(edges) - 1)
    ]
    keep = [i for i, c in enumerate(cells) if c.total > 0]
    cells = [cells[i] for i in keep]
    edges = [edges[0], *[edges[i + 1] for i in keep[:-1]], math.inf]

    direction = _direction(cells) if len(cells) > 1 else 1

    def violation(i: int) -> float:
        step = cells[i + 1].bad_rate - cells[i].bad_rate
        return -step * direction  # positive when the pair breaks the monotone direction

    def merge_with_neighbour(i: int) -> None:
        if i == len(cells) - 1:
            j = i - 1
        elif i == 0:
            j = 0
        else:
            left = abs(cells[i].bad_rate - cells[i - 1].bad_rate)
            right = abs(cells[i].bad_rate - cells[i + 1].bad_rate)
            j = i - 1 if left <= right else i
        _merge(cells, edges, j)

    while len(cells) > 1:
        pure = [i for i, c in enumerate(cells) if c.bads == 0 or c.goods == 0]
        if pure:
            merge_with_neighbour(pure[0])
            continue
        worst = max(range(len(cells) - 1), key=violation)
        if violation(worst) > 0:
            _merge(cells, edges, worst)
            continue
        small = [i for i, c in enumerate(cells) if c.total < min_share * n_total]
        if not small:
            break
        merge_with_neighbour(small[0])

    numeric_cells = list(cells)
    all_cells = list(cells)
    n_missing = int(null.sum())
    if n_missing:
        ym = ys[null]
        all_cells.append(_Cell(float(np.sum(ym == 0)), float(np.sum(ym == 1))))
    woes = _woe_values(all_cells)

    bins: list[Bin] = []
    for i, c in enumerate(numeric_cells):
        lo, hi = edges[i], edges[i + 1]
        if lo == -math.inf:
            label = f"< {_fmt(hi)}" if hi != math.inf else "all"
        elif hi == math.inf:
            label = f">= {_fmt(lo)}"
        else:
            label = f"[{_fmt(lo)}, {_fmt(hi)})"
        bins.append(Bin(label, int(c.total), int(c.bads), woes[i], lower=lo, upper=hi))
    if n_missing:
        c = all_cells[-1]
        bins.append(Bin(MISSING, int(c.total), int(c.bads), woes[-1], is_missing=True))
    return FeatureBinning(feature, "numeric", tuple(bins), _iv(all_cells, woes), direction)


def fit_categorical(
    feature: str, x: pl.Series, bad: pl.Series, min_share: float = 0.02
) -> FeatureBinning:
    """One bin per category; categories rarer than ``min_share`` are pooled."""
    frame = pl.DataFrame({"x": x.cast(pl.String).fill_null(MISSING), "y": bad.cast(pl.Int64)})
    stats = frame.group_by("x").agg(pl.len().alias("n"), pl.col("y").sum().alias("b"))
    n_total = frame.height
    groups: dict[str, list[str]] = {}
    for row in stats.iter_rows(named=True):
        key = row["x"] if row["n"] >= min_share * n_total or row["x"] == MISSING else OTHER
        groups.setdefault(key, []).append(row["x"])
    cells: list[_Cell] = []
    labels: list[str] = []
    for key, members in sorted(groups.items()):
        sub = stats.filter(pl.col("x").is_in(members))
        n, b = int(sub["n"].sum()), int(sub["b"].sum())
        cells.append(_Cell(float(n - b), float(b)))
        labels.append(key)
    woes = _woe_values(cells)
    bins = tuple(
        Bin(
            label,
            int(c.total),
            int(c.bads),
            w,
            categories=tuple(groups[label]),
            is_missing=label == MISSING,
        )
        for label, c, w in zip(labels, cells, woes, strict=True)
    )
    lookup = {cat: i for i, b in enumerate(bins) for cat in b.categories}
    if OTHER in labels:
        lookup[OTHER] = labels.index(OTHER)
    return FeatureBinning(feature, "categorical", bins, _iv(cells, woes), 0, lookup)


def fit_binning(
    frame: pl.DataFrame, features: list[str] | tuple[str, ...], target: str = "bad_12m"
) -> dict[str, FeatureBinning]:
    """Fit a binning for every feature; strings are categorical, the rest numeric."""
    bad = frame[target]
    out: dict[str, FeatureBinning] = {}
    for f in features:
        col = frame[f]
        if col.dtype in (pl.String, pl.Categorical, pl.Boolean):
            out[f] = fit_categorical(f, col, bad)
        else:
            out[f] = fit_numeric(f, col, bad)
    return out


def woe_matrix(
    frame: pl.DataFrame, binnings: dict[str, FeatureBinning], features: list[str]
) -> np.ndarray:
    """Columns of WoE values, one per feature, in the given order."""
    return np.column_stack([binnings[f].woe(frame[f]) for f in features])
