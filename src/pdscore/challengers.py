"""Machine-learning challengers, judged by a rule fixed before they are scored.

Each challenger sees every candidate feature (the scorecard kept only some), is fitted on
the same train sample, recalibrated the same way (Platt on test, anchored to the central
tendency) and judged out of time. The acceptance rule is written to the decision log
**before** any challenger is scored, so the result cannot shape the rule.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from pdscore.binning import fit_binning
from pdscore.calibration import anchor, fit_platt
from pdscore.data import FEATURES, Split
from pdscore.decisions import DecisionLog
from pdscore.model import PDModel, central_tendency
from pdscore.validation import Interval, bootstrap_gini_gain, bootstrap_logloss_gain, gini


@dataclass(frozen=True)
class AcceptanceRule:
    """A challenger replaces the champion only if both gains are credible out of time."""

    min_gini_gain: float = 0.0
    require_logloss_gain: bool = True
    level: float = 0.95
    n_boot: int = 300

    def describe(self) -> str:
        parts = [
            f"OOT Gini gain over the champion with the {self.level:.0%} paired-bootstrap "
            f"interval entirely above {self.min_gini_gain:+.2f}"
        ]
        if self.require_logloss_gain:
            parts.append("and an OOT log-loss gain whose interval is entirely above zero")
        return " ".join(parts) + ". Otherwise the champion stays: simpler and explainable."

    def accepts(self, gini_gain: Interval, logloss_gain: Interval) -> bool:
        ok = gini_gain.low > self.min_gini_gain
        if self.require_logloss_gain:
            ok = ok and logloss_gain.low > 0
        return ok


@dataclass(frozen=True)
class ChallengerResult:
    name: str
    description: str
    gini_test: float
    gini_oot: float
    gini_gain: Interval
    logloss_gain: Interval
    accepted: bool


class _Design:
    """Numeric matrix for scikit-learn: categories as codes, missing values as NaN."""

    def __init__(self, train: pl.DataFrame, features: tuple[str, ...]) -> None:
        self.features = features
        self.categorical = [f for f in features if train[f].dtype == pl.String]
        self.codes = {
            f: {c: i for i, c in enumerate(sorted(train[f].drop_nulls().unique().to_list()))}
            for f in self.categorical
        }

    def matrix(self, frame: pl.DataFrame) -> np.ndarray:
        cols = []
        for f in self.features:
            if f in self.categorical:
                m = self.codes[f]
                cols.append(
                    np.asarray([m.get(v, np.nan) for v in frame[f].to_list()], dtype=np.float64)
                )
            else:
                cols.append(frame[f].cast(pl.Float64).fill_null(np.nan).to_numpy())
        return np.column_stack(cols)

    @property
    def categorical_mask(self) -> list[bool]:
        return [f in self.categorical for f in self.features]


class _LinearDesign(_Design):
    """One-hot categories, median-imputed numerics with missing flags, standardized."""

    def __init__(self, train: pl.DataFrame, features: tuple[str, ...]) -> None:
        super().__init__(train, features)
        self.medians = {
            f: float(train[f].cast(pl.Float64).median() or 0.0)  # type: ignore[arg-type]
            for f in features
            if f not in self.categorical
        }
        self.with_missing = [f for f in self.medians if train[f].null_count() > 0]
        self.scaler = StandardScaler().fit(self._raw(train))

    def _raw(self, frame: pl.DataFrame) -> np.ndarray:
        cols = []
        for f in self.features:
            if f in self.categorical:
                for c in list(self.codes[f])[1:]:
                    cols.append((frame[f] == c).fill_null(False).cast(pl.Float64).to_numpy())
            else:
                x = frame[f].cast(pl.Float64)
                cols.append(x.fill_null(self.medians[f]).to_numpy())
                if f in self.with_missing:
                    cols.append(x.is_null().cast(pl.Float64).to_numpy())
        return np.column_stack(cols)

    def matrix(self, frame: pl.DataFrame) -> np.ndarray:
        return np.asarray(self.scaler.transform(self._raw(frame)), dtype=np.float64)


Fitter = Callable[[pl.DataFrame, np.ndarray], Callable[[pl.DataFrame], np.ndarray]]


def _logistic_raw(train: pl.DataFrame, y: np.ndarray) -> Callable[[pl.DataFrame], np.ndarray]:
    design = _LinearDesign(train, FEATURES)
    model = LogisticRegression(alpha=1.0, max_iter=3_000).fit(design.matrix(train), y)
    return lambda f: np.asarray(model.predict_proba(design.matrix(f))[:, 1])


def _boosting(monotone: bool) -> Fitter:
    def fit(train: pl.DataFrame, y: np.ndarray) -> Callable[[pl.DataFrame], np.ndarray]:
        design = _Design(train, FEATURES)
        cst = None
        if monotone:
            binnings = fit_binning(train, list(FEATURES))
            cst = [0 if f in design.categorical else binnings[f].direction for f in FEATURES]
        model = HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=400,
            max_leaf_nodes=15,
            min_samples_leaf=100,
            l2_regularization=1.0,
            categorical_features=design.categorical_mask,
            monotonic_cst=cst,
            early_stopping=True,
            validation_fraction=0.15,
            random_state=0,
        ).fit(design.matrix(train), y)
        return lambda f: np.asarray(model.predict_proba(design.matrix(f))[:, 1])

    return fit


CHALLENGERS: dict[str, tuple[str, Fitter]] = {
    "logistic_raw": (
        "Logistic regression on all raw features (one-hot, missing flags, standardized)",
        _logistic_raw,
    ),
    "boosting_monotone": (
        "Gradient boosting with monotonic constraints taken from the binning",
        _boosting(monotone=True),
    ),
    "boosting_free": ("Gradient boosting without constraints", _boosting(monotone=False)),
}


def _logit(p: np.ndarray) -> np.ndarray:
    q = np.clip(p, 1e-9, 1 - 1e-9)
    return np.asarray(np.log(q / (1 - q)), dtype=np.float64)


def run_challengers(
    split: Split,
    champion: PDModel,
    log: DecisionLog,
    rule: AcceptanceRule | None = None,
    names: tuple[str, ...] | None = None,
    target: str = "bad_12m",
) -> list[ChallengerResult]:
    r = rule or AcceptanceRule()
    log.add(
        "challengers",
        "Acceptance rule fixed before scoring the challengers",
        r.describe(),
        f"challengers: {', '.join(names or tuple(CHALLENGERS))}",
    )
    y_train = split.train[target].cast(pl.Int64).to_numpy()
    y_test = split.test[target].cast(pl.Int64).to_numpy()
    y_oot = split.oot[target].cast(pl.Int64).to_numpy()
    dev = pl.concat([split.train, split.test])
    ct = central_tendency(dev, target)
    champ_oot = champion.pd(split.oot)

    results = []
    for name in names or tuple(CHALLENGERS):
        description, fitter = CHALLENGERS[name]
        predict = fitter(split.train, y_train)
        cal = fit_platt(_logit(predict(split.test)), y_test)
        cal = anchor(cal, _logit(predict(dev)), ct)

        pd_test = cal.pd(_logit(predict(split.test)))
        pd_oot = cal.pd(_logit(predict(split.oot)))
        g_gain = bootstrap_gini_gain(y_oot, pd_oot, champ_oot, n_boot=r.n_boot, level=r.level)
        ll_gain = bootstrap_logloss_gain(y_oot, pd_oot, champ_oot, n_boot=r.n_boot, level=r.level)
        accepted = r.accepts(g_gain, ll_gain)
        res = ChallengerResult(
            name=name,
            description=description,
            gini_test=gini(y_test, pd_test),
            gini_oot=gini(y_oot, pd_oot),
            gini_gain=g_gain,
            logloss_gain=ll_gain,
            accepted=accepted,
        )
        results.append(res)
        log.add(
            "challengers",
            f"{name}: {'passes the rule' if accepted else 'rejected'}",
            description
            + (
                ". Next step: independent validation before it replaces the champion."
                if accepted
                else ""
            ),
            f"OOT Gini {res.gini_oot:.3f}; gain {g_gain.estimate:+.3f} "
            f"[{g_gain.low:+.3f}, {g_gain.high:+.3f}]; log-loss gain {ll_gain.estimate:+.4f} "
            f"[{ll_gain.low:+.4f}, {ll_gain.high:+.4f}]",
        )
    return results
