"""Módulo de entrenamiento: partición temporal, estrategias, evaluación y optimización."""

from __future__ import annotations

from sis_mlops.training.evaluator import (
    EvaluationReport,
    ModelEvaluator,
    compute_metrics,
    is_higher_better,
)
from sis_mlops.training.optimization import HyperparameterOptimizer, OptimizationReport
from sis_mlops.training.split import TemporalSplit, expanding_window_cv_splits, temporal_split
from sis_mlops.training.trainer import (
    HOLDOUT_PREDICTIONS_FILENAME,
    MODEL_BUNDLE_FILENAME,
    MODEL_METADATA_FILENAME,
    ModelFactory,
    ModelStrategy,
    ModelTrainer,
    RandomForestStrategy,
    TrainingResult,
    XGBoostStrategy,
)

__all__ = [
    "HOLDOUT_PREDICTIONS_FILENAME",
    "MODEL_BUNDLE_FILENAME",
    "MODEL_METADATA_FILENAME",
    "EvaluationReport",
    "HyperparameterOptimizer",
    "ModelEvaluator",
    "ModelFactory",
    "ModelStrategy",
    "ModelTrainer",
    "OptimizationReport",
    "RandomForestStrategy",
    "TemporalSplit",
    "TrainingResult",
    "XGBoostStrategy",
    "compute_metrics",
    "expanding_window_cv_splits",
    "is_higher_better",
    "temporal_split",
]
