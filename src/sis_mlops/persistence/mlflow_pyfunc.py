"""Envoltorio MLflow PyFunc para registrar y servir el `ModelBundle` de sis-mlops."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from mlflow.pyfunc import PythonModel, PythonModelContext

from sis_mlops.persistence.joblib_manager import ModelBundle, load_model_bundle


class SisForecastPyFuncModel(PythonModel):
    """Modelo PyFunc de MLflow que encapsula `ModelBundle`."""

    def __init__(self) -> None:
        self._bundle: ModelBundle | None = None

    def load_context(self, context: PythonModelContext) -> None:
        bundle_path = Path(context.artifacts["model_bundle"])
        self._bundle = load_model_bundle(bundle_path)

    def predict(
        self,
        context: PythonModelContext,
        model_input: pd.DataFrame,
        params: dict[str, Any] | None = None,
    ) -> Any:
        del context, params
        if self._bundle is None:
            msg = "El contexto del modelo PyFunc no ha sido inicializado."
            raise RuntimeError(msg)
        return self._bundle.model.predict(model_input)
