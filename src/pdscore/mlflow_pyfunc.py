"""MLflow pyfunc wrapper of the PD model, logged as code (MLflow "models from code").

The fitted :class:`~pdscore.model.PDModel` travels as a pickle artifact; this file is the
model's code. Loaded with ``mlflow.pyfunc.load_model``, it takes a pandas frame with
``application_id`` and the model's variables and returns score, PD and grade.
"""

from __future__ import annotations

import pickle
from typing import Any

import mlflow
import pandas as pd
import polars as pl


class PDModelPyfunc(mlflow.pyfunc.PythonModel):  # type: ignore[misc,name-defined]
    def load_context(self, context: Any) -> None:
        with open(context.artifacts["pd_model"], "rb") as fh:  # noqa: PTH123
            self.model = pickle.load(fh)  # our own artifact, written by log_study

    def predict(self, context: Any, model_input: pd.DataFrame, params: Any = None) -> pd.DataFrame:
        return self.model.predict(pl.from_pandas(model_input)).to_pandas()


mlflow.models.set_model(PDModelPyfunc())
