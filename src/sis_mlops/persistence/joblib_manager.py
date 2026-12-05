"""Persistencia de bundles de modelo con Joblib (`model.joblib`)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib

from sis_mlops.exceptions import ModelNotFoundError
from sis_mlops.features.feature_engineering import FeatureEngineer
from sis_mlops.training.trainer import ModelStrategy


@dataclass
class ModelBundle:
    """Empaqueta el modelo entrenado, el transformador de features y sus metadatos."""

    model: ModelStrategy
    feature_engineer: FeatureEngineer
    metadata: dict[str, Any]


def save_model_bundle(bundle: ModelBundle, path: Path) -> Path:
    """Guarda el `ModelBundle` en disco con compresión moderada."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path, compress=3)
    return path


def load_model_bundle(path: Path) -> ModelBundle:
    """Carga un `ModelBundle` desde disco o lanza `ModelNotFoundError` si no existe."""
    if not path.exists():
        msg = f"No existe el bundle de modelo en {path}. Ejecute primero: python main.py train"
        raise ModelNotFoundError(msg)
    bundle = joblib.load(path)
    if not isinstance(bundle, ModelBundle):
        msg = f"El archivo {path} no contiene un ModelBundle válido."
        raise ModelNotFoundError(msg)
    return bundle
