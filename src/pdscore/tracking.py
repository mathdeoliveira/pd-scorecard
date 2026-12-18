"""Experiment tracking with MLflow: one run per study, one nested run per challenger.

The champion run holds the parameters that define the model (seed, variables, scaling,
selection rules), its metrics by sample, the decision log, the scorecard table and the model
card, and the model itself as an MLflow pyfunc. The model is then loaded back from the
tracking store and scored again: production parity is checked, not assumed.

Needs the ``tracking`` extra: ``pip install "pd-scorecard[tracking]"``.
"""

from __future__ import annotations

import os
import pickle
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import polars as pl

from pdscore.model_card import model_card
from pdscore.pipeline import Study
from pdscore.scorecard import SelectionRules

PYFUNC_CODE = Path(__file__).with_name("mlflow_pyfunc.py")


@dataclass(frozen=True)
class TrackedRun:
    run_id: str
    model_uri: str
    #: Largest absolute PD gap between the in-memory model and the one loaded from MLflow.
    parity_max_abs_diff: float
    challenger_runs: int


def _serving_frame(study: Study) -> pl.DataFrame:
    """Out-of-time rows as the serving layer sends them: numbers as floats, nulls allowed."""
    features = study.model.scorecard.features
    return study.split.oot.select(
        "application_id",
        *(
            pl.col(f).cast(pl.Float64) if study.split.oot[f].dtype.is_numeric() else pl.col(f)
            for f in features
        ),
    )


def log_study(
    study: Study,
    tracking_uri: str,
    experiment: str = "pd-scorecard",
    rules: SelectionRules | None = None,
    artifact_location: str | Path | None = None,
) -> TrackedRun:
    """Log the study to ``tracking_uri`` (for example ``sqlite:///mlflow.db``).

    Artifacts go to ``artifact_location`` when the experiment is created; for a SQLite store
    the default is an ``mlartifacts`` folder next to the database file.
    """
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    if artifact_location is None and tracking_uri.startswith("sqlite:///"):
        artifact_location = Path(tracking_uri.removeprefix("sqlite:///")).parent / "mlartifacts"
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(
            experiment,
            artifact_location=Path(artifact_location).resolve().as_uri()
            if artifact_location
            else None,
        )
    mlflow.set_experiment(experiment)
    sc = study.model.scorecard
    r = rules or SelectionRules()

    with mlflow.start_run(run_name=f"scorecard-seed-{study.seed}") as run:
        mlflow.set_tags({"model": "application PD scorecard", "data": "synthetic"})
        mlflow.log_params(
            {
                "seed": study.seed,
                "applications": study.n,
                "target": "ever 90+ dpd by MOB 12",
                "variables": ",".join(sc.features),
                "n_variables": len(sc.features),
                "base_score": sc.scaling.base_score,
                "base_odds": sc.scaling.base_odds,
                "pdo": sc.scaling.pdo,
                **{f"selection_{k}": v for k, v in asdict(r).items() if k != "keep"},
            }
        )
        for m in study.metrics:
            mlflow.log_metrics(
                {
                    f"gini_{m.sample}": m.gini.estimate,
                    f"ks_{m.sample}": m.ks,
                    f"brier_{m.sample}": m.brier,
                    f"log_loss_{m.sample}": m.log_loss,
                }
            )
        mlflow.log_metrics(
            {
                "gini_gain_over_bureau_oot": study.gain_over_bureau.estimate,
                "psi_grade_oot": study.psi_grade,
                "jeffreys_grades_failing_oot": float((~study.calibration_oot["passes"]).sum()),
                "hosmer_lemeshow_p_test": study.hosmer_lemeshow["test"].p_value,
                "hosmer_lemeshow_p_oot": study.hosmer_lemeshow["oot"].p_value,
                "glm_max_p_value": float(study.glm.coefficients["p_value"].max()),  # type: ignore[arg-type]
                "glm_max_vif": float(study.glm.coefficients["vif"].max()),  # type: ignore[arg-type]
            }
        )
        mlflow.log_text(sc.table().write_csv(), "scorecard.csv")
        mlflow.log_text(model_card(study), "model_card.md")
        mlflow.log_text(
            "\n".join(f"{d.id} [{d.stage}] {d.title}: {d.evidence}" for d in study.log.entries),
            "decisions.txt",
        )

        for c in study.challengers:
            with mlflow.start_run(run_name=c.name, nested=True):
                mlflow.log_param("description", c.description)
                mlflow.log_metrics(
                    {
                        "gini_test": c.gini_test,
                        "gini_oot": c.gini_oot,
                        "gini_gain_oot": c.gini_gain.estimate,
                        "gini_gain_low": c.gini_gain.low,
                        "log_loss_gain_low": c.logloss_gain.low,
                        "accepted": float(c.accepted),
                    }
                )

        sample = _serving_frame(study).head(5).to_pandas()
        with tempfile.TemporaryDirectory() as tmp:
            artifact = Path(tmp) / "pd_model.pkl"
            artifact.write_bytes(pickle.dumps(study.model))
            info = mlflow.pyfunc.log_model(
                name="pd_model",
                python_model=str(PYFUNC_CODE),
                artifacts={"pd_model": str(artifact)},
                input_example=sample,
                code_paths=[str(Path(__file__).parent)],
                pip_requirements=["polars", "pandas", "numpy", "scikit-learn", "scipy", "pydantic"],
            )

    loaded = mlflow.pyfunc.load_model(info.model_uri)
    frame = _serving_frame(study)
    served = np.asarray(loaded.predict(frame.to_pandas())["pd"])
    diff = float(np.max(np.abs(served - study.model.pd(frame))))
    with mlflow.start_run(run_id=run.info.run_id):
        mlflow.log_metric("serving_parity_max_abs_diff", diff)
    return TrackedRun(
        run_id=run.info.run_id,
        model_uri=info.model_uri,
        parity_max_abs_diff=diff,
        challenger_runs=len(study.challengers),
    )


def sqlite_uri(path: str | Path) -> str:
    """Tracking URI for a local SQLite file."""
    return "sqlite:///" + Path(path).resolve().as_posix()


__all__ = ["TrackedRun", "log_study", "sqlite_uri"]
