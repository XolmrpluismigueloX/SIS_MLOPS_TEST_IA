"""Módulo de persistencia: bundles Joblib, registro champion/challenger local y MLflow."""

from __future__ import annotations

from sis_mlops.persistence.joblib_manager import ModelBundle, load_model_bundle, save_model_bundle
from sis_mlops.persistence.model_registry import (
    LocalModelRegistry,
    MLflowModelRegistry,
    ModelRegistryService,
    RegistryEntry,
    should_promote,
)

__all__ = [
    "LocalModelRegistry",
    "MLflowModelRegistry",
    "ModelBundle",
    "ModelRegistryService",
    "RegistryEntry",
    "load_model_bundle",
    "save_model_bundle",
    "should_promote",
]
