"""Optimización de hiperparámetros con Optuna (TPE + MedianPruner) y CV de ventana expansiva."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import optuna
import pandas as pd

from sis_mlops.features.feature_engineering import FeatureEngineer
from sis_mlops.logging_config import get_logger
from sis_mlops.settings import AppConfig, HyperparametersConfig, SearchParamSpec
from sis_mlops.training.evaluator import compute_metrics, is_higher_better
from sis_mlops.training.split import expanding_window_cv_splits
from sis_mlops.training.trainer import BEST_PARAMS_FILENAME, ModelFactory

logger = get_logger(__name__)

OPTUNA_TRIALS_FILENAME = "optuna_trials.csv"


@dataclass
class OptimizationReport:
    """Resumen de la búsqueda de hiperparámetros con Optuna."""

    timestamp: str
    algorithm: str
    primary_metric: str
    n_trials: int
    best_value: float
    best_params: dict[str, Any]
    best_params_path: str
    trials_path: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        return path


def _suggest_param(trial: optuna.Trial, name: str, spec: SearchParamSpec) -> Any:
    if spec.type == "int":
        return trial.suggest_int(name, int(spec.low or 1), int(spec.high or 10), log=spec.log)
    if spec.type == "float":
        return trial.suggest_float(
            name, float(spec.low or 0.0), float(spec.high or 1.0), log=spec.log
        )
    return trial.suggest_categorical(name, list(spec.choices or []))


class HyperparameterOptimizer:
    """Optimiza los hiperparámetros del algoritmo activo mediante Optuna y CV temporal."""

    def __init__(
        self,
        config: AppConfig,
        hyperparameters: HyperparametersConfig,
    ) -> None:
        self._config = config
        self._hyperparameters = hyperparameters

    def optimize(
        self,
        features_df: pd.DataFrame,
        feature_engineer: FeatureEngineer,
        n_trials: int | None = None,
        timeout_seconds: int | None = None,
    ) -> OptimizationReport:
        """Ejecuta Optuna y guarda `best_params.json` y `optuna_trials.csv` en `experiments/`."""
        algorithm = self._config.model.algorithm
        alg_cfg = self._hyperparameters.get_algorithm_config(algorithm)
        primary = self._config.evaluation.primary_metric
        target_col = self._config.data.columns.monthly_target
        feature_names = list(feature_engineer.feature_names_)

        cv_splits = expanding_window_cv_splits(
            features_df,
            cv_folds=self._config.split.cv_folds,
            validation_months=self._config.split.validation_months,
        )

        direction: Literal["minimize", "maximize"] = (
            "maximize" if is_higher_better(primary) else "minimize"
        )
        sampler = optuna.samplers.TPESampler(seed=self._config.project.random_state)
        pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1)
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        study = optuna.create_study(direction=direction, sampler=sampler, pruner=pruner)

        def objective(trial: optuna.Trial) -> float:
            trial_params = dict(alg_cfg.params)
            for name, spec in alg_cfg.search_space.items():
                trial_params[name] = _suggest_param(trial, name, spec)

            fold_scores: list[float] = []
            for fold_idx, (train_fold, val_fold) in enumerate(cv_splits):
                strategy = ModelFactory.create(
                    algorithm=algorithm,
                    params=trial_params,
                    target_transform=self._config.model.target_transform,
                    early_stopping_rounds=self._config.model.early_stopping_rounds,
                    random_state=self._config.project.random_state,
                )
                strategy.fit(
                    train_fold[feature_names],
                    train_fold[target_col],
                    X_val=val_fold[feature_names],
                    y_val=val_fold[target_col],
                )
                preds = strategy.predict(val_fold[feature_names])
                metrics = compute_metrics(val_fold[target_col].to_numpy(dtype=float), preds)
                score = metrics[primary]
                fold_scores.append(score)

                trial.report(float(np.mean(fold_scores)), step=fold_idx)
                if trial.should_prune():
                    raise optuna.TrialPruned

            return float(np.mean(fold_scores))

        trials_to_run = n_trials or self._hyperparameters.optimization.n_trials
        timeout = timeout_seconds or self._hyperparameters.optimization.timeout_seconds
        study.optimize(objective, n_trials=trials_to_run, timeout=timeout)

        exp_dir = self._config.paths.experiments
        exp_dir.mkdir(parents=True, exist_ok=True)

        best_params_path = exp_dir / BEST_PARAMS_FILENAME
        best_payload = {
            "timestamp": datetime.now(UTC).isoformat(),
            "algorithm": algorithm,
            "primary_metric": primary,
            "best_value": round(float(study.best_value), 6),
            "best_params": study.best_params,
        }
        best_params_path.write_text(
            json.dumps(best_payload, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )

        trials_path = exp_dir / OPTUNA_TRIALS_FILENAME
        trials_df = study.trials_dataframe()
        trials_df.to_csv(trials_path, index=False, encoding="utf-8")

        report = OptimizationReport(
            timestamp=datetime.now(UTC).isoformat(),
            algorithm=algorithm,
            primary_metric=primary,
            n_trials=len(study.trials),
            best_value=round(float(study.best_value), 6),
            best_params=dict(study.best_params),
            best_params_path=str(best_params_path),
            trials_path=str(trials_path),
        )
        report.save(self._config.paths.reports / "optimization" / "optimization_report.json")

        logger.info(
            "Optimización Optuna finalizada (%d trials) | mejor %s=%.4f",
            len(study.trials),
            primary.upper(),
            study.best_value,
        )
        return report
