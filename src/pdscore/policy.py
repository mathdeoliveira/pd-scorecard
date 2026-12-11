"""From score to decision: a policy written as rules a credit committee can read.

A shallow tree over the model's PD and a few policy variables, in the spirit of the
WOE policy tree described by Gebara (2026). A split is accepted only if:

* each side keeps a minimum share of loans, of bad loans and of good loans;
* the two sides differ by a minimum gap in weight of evidence (a real difference in risk,
  not 8.1% against 8.4%);
* risk moves in the declared direction of the variable (more debt-to-income, more risk).

Among the accepted splits, the one with the highest information value wins. Each leaf is a
segment with a rule, a bad rate and a decision (approve, review or decline) set by risk
appetite thresholds. The segments are then monitored by vintage: volume, PSI and observed
against expected bad rate.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import polars as pl


@dataclass(frozen=True)
class TreeRules:
    max_depth: int = 3
    min_share: float = 0.05
    min_bads: int = 30
    min_goods: int = 30
    min_woe_gap: float = 0.25
    candidates: int = 19
    #: Decision thresholds on the segment's bad rate: approve below, decline at or above.
    approve_below: float = 0.10
    decline_from: float = 0.16


@dataclass
class Node:
    rule: tuple[str, ...]
    index: np.ndarray
    bad_rate: float
    left: Node | None = None
    right: Node | None = None
    split: tuple[str, float] | None = None
    leaves: list[Node] = field(default_factory=list, repr=False)


def _woe(bads: float, goods: float, total_bads: float, total_goods: float) -> float:
    return float(np.log(((goods + 0.5) / total_goods) / ((bads + 0.5) / total_bads)))


def _fmt(x: float, percent: bool = False) -> str:
    if percent:
        return f"{x:.1%}"
    return f"{x:.2f}" if abs(x) < 10 else f"{x:.0f}"


def _readable(conds: tuple[tuple[str, str, float], ...], percent: tuple[str, ...]) -> str:
    """Collapse the path into one range per variable: ``5.0% < pd <= 7.0%``."""
    bounds: dict[str, list[float]] = {}
    for var, op, thr in conds:
        lo, hi = bounds.setdefault(var, [-np.inf, np.inf])
        bounds[var] = [lo, min(hi, thr)] if op == "<=" else [max(lo, thr), hi]
    parts = []
    for var, (lo, hi) in bounds.items():
        pc = var in percent
        if np.isfinite(lo) and np.isfinite(hi):
            parts.append(f"{_fmt(lo, pc)} < {var} <= {_fmt(hi, pc)}")
        elif np.isfinite(hi):
            parts.append(f"{var} <= {_fmt(hi, pc)}")
        else:
            parts.append(f"{var} > {_fmt(lo, pc)}")
    return " and ".join(parts) or "all"


@dataclass(frozen=True)
class PolicyTree:
    variables: tuple[str, ...]
    directions: dict[str, int]
    rules: TreeRules
    segments: pl.DataFrame
    #: (segment id, list of (variable, operator, threshold)) to assign new loans.
    paths: tuple[tuple[int, tuple[tuple[str, str, float], ...]], ...]

    def assign(self, x: dict[str, np.ndarray]) -> np.ndarray:
        n = len(next(iter(x.values())))
        out = np.full(n, -1, dtype=np.int64)
        for seg, conds in self.paths:
            mask = np.ones(n, dtype=bool)
            for var, op, thr in conds:
                mask &= x[var] <= thr if op == "<=" else x[var] > thr
            out[mask] = seg
        return out


def fit_policy_tree(
    x: dict[str, np.ndarray],
    y: np.ndarray,
    directions: dict[str, int],
    rules: TreeRules | None = None,
    percent: tuple[str, ...] = ("pd",),
) -> PolicyTree:
    """Grow the tree on ``x`` (variable -> values, no missing) and binary outcome ``y``.

    ``directions[var]`` is +1 if risk should rise with the variable, -1 if it should fall.
    """
    r = rules or TreeRules()
    yy = np.asarray(y, dtype=bool)
    n = len(yy)
    tb, tg = float(yy.sum()), float((~yy).sum())
    paths: list[tuple[tuple[str, str, float], ...]] = []

    def grow(idx: np.ndarray, depth: int, path: tuple[tuple[str, str, float], ...]) -> None:
        best: tuple[float, str, float] | None = None
        if depth < r.max_depth:
            for var, sign in directions.items():
                v = x[var][idx]
                cuts = np.unique(np.quantile(v, np.linspace(0, 1, r.candidates + 2)[1:-1]))
                for c in cuts:
                    left = v <= c
                    nl, nr = int(left.sum()), int((~left).sum())
                    if min(nl, nr) < r.min_share * n:
                        continue
                    bl, br = float(yy[idx][left].sum()), float(yy[idx][~left].sum())
                    gl, gr = nl - bl, nr - br
                    if min(bl, br) < r.min_bads or min(gl, gr) < r.min_goods:
                        continue
                    if sign * (br / nr - bl / nl) <= 0:  # risk must move the declared way
                        continue
                    wl, wr = _woe(bl, gl, tb, tg), _woe(br, gr, tb, tg)
                    if abs(wl - wr) < r.min_woe_gap:
                        continue
                    iv = ((gl / tg - bl / tb) * wl) + ((gr / tg - br / tb) * wr)
                    if best is None or iv > best[0]:
                        best = (iv, var, float(c))
        if best is None:
            paths.append(path)
            return
        _, var, c = best
        left = x[var][idx] <= c
        grow(idx[left], depth + 1, (*path, (var, "<=", c)))
        grow(idx[~left], depth + 1, (*path, (var, ">", c)))

    grow(np.arange(n), 0, ())
    rows = []
    numbered = []
    for seg, conds in enumerate(paths, start=1):
        mask = np.ones(n, dtype=bool)
        for var, op, thr in conds:
            mask &= x[var] <= thr if op == "<=" else x[var] > thr
        br = float(yy[mask].mean())
        decision = (
            "approve" if br < r.approve_below else "decline" if br >= r.decline_from else "review"
        )
        rule = _readable(conds, percent)
        rows.append(
            {
                "segment": seg,
                "rule": rule,
                "loans": int(mask.sum()),
                "share": float(mask.mean()),
                "bad_rate": br,
                "decision": decision,
            }
        )
        numbered.append((seg, conds))
    segments = pl.DataFrame(rows).sort("bad_rate")
    return PolicyTree(tuple(directions), directions, r, segments, tuple(numbered))


def segment_monitoring(
    tree: PolicyTree, x: dict[str, np.ndarray], y: np.ndarray, vintage: pl.Series
) -> pl.DataFrame:
    """Per segment and vintage: share of loans, bad rate observed, bad rate expected
    (development) and the PSI of the segment mix against development."""
    seg = tree.assign(x)
    frame = pl.DataFrame(
        {"segment": seg, "bad": np.asarray(y, dtype=np.float64), "vintage": vintage}
    )
    exp = tree.segments.select("segment", pl.col("share").alias("dev_share"), "bad_rate")
    by = (
        frame.group_by("vintage", "segment")
        .agg(pl.len().alias("loans"), pl.col("bad").mean().alias("observed"))
        .with_columns((pl.col("loans") / pl.col("loans").sum().over("vintage")).alias("share"))
        .join(exp, on="segment", how="left")
        .sort("vintage", "segment")
    )
    psi = (
        by.with_columns(
            (
                (pl.col("share") - pl.col("dev_share"))
                * (pl.col("share") / pl.col("dev_share")).log()
            ).alias("psi_part")
        )
        .group_by("vintage")
        .agg(pl.col("psi_part").sum().alias("psi"))
    )
    return by.join(psi, on="vintage").rename({"bad_rate": "expected"})
