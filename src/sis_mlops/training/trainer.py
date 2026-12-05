"""Estrategias de modelado (Strategy + Factory) y entrenador principal.

Soporta algoritmos intercambiables por configuración (`XGBoostStrategy`,
`RandomForestStrategy`), partición temporal, early stopping, reentrenamiento final
con todo el histórico y persistencia en Joblib + formato nativo (UBJSON para XGBoost).
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from sis_mlops import PERIOD_COLUMN, PREDICTION_COLUMN, __version__
from sis_mlops.exceptions import ConfigurationError
from sis_mlops.features.feature_engineering import FeatureEngineer
from sis_mlops.logging_config import get_logger
from sis_mlops.settings import AppConfig, HyperparametersConfig
from sis_mlops.training.evaluator import compute_metrics
from sis_mlops.training.split import temporal_split

logger = get_logger(__name__)

MODEL_BUNDLE_FILENAME = "model.joblib"
MODEL_METADATA_FILENAME = "metadata.json"
HOLDOUT_PREDICTIONS_FILENAME = "holdout_predictions.parquet"
BEST_PARAMS_FILENAME = "best_params.json"


# =============================================================================
# Strategy
# =============================================================================


class ModelStrategy(ABC):
    """Contrato común para los algoritmos de regresión de series de tiempo."""

    name: ClassVar[str]
    native_extension: ClassVar[str]

    def __init__(
        self,
        params: dict[str, Any],
        target_transform: str = "none",
        early_stopping_rounds: int | None = None,
        random_state: int = 42,
    ) -> None:
        self.params = dict(params)
        self.target_transform = target_transform
        self.early_stopping_rounds = early_stopping_rounds
        self.random_state = random_state
        self.feature_names_: list[str] = []
        self.best_iteration_: int | None = None

    def _transform_target(self, y: pd.Series | np.ndarray) -> np.ndarray:
        arr = np.asarray(y, dtype=float)
        if self.target_transform == "log1p":
            return np.log1p(np.clip(arr, 0.0, None))
        return arr

    def _inverse_target(self, y_pred: np.ndarray) -> np.ndarray:
        arr = np.asarray(y_pred, dtype=float)
        if self.target_transform == "log1p":
            arr = np.expm1(arr)
        return np.clip(arr, 0.0, None)

    @abstractmethod
    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | None = None,
    ) -> ModelStrategy:
        """Entrena el modelo sobre `(X, y)` con conjunto de validación opcional."""

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Genera predicciones no negativas para `X`."""

    @abstractmethod
    def feature_importances(self) -> dict[str, float]:
        """Devuelve un diccionario `{variable: importancia}`."""

    @abstractmethod
    def save_native(self, directory: Path) -> Path:
        """Guarda el modelo en el formato nativo del algoritmo."""


class XGBoostStrategy(ModelStrategy):
    """Estrategia XGBoost Regressor con soporte nativo para categóricas y formato UBJSON."""

    name: ClassVar[str] = "xgboost"
    native_extension: ClassVar[str] = ".ubj"

    def __init__(
        self,
        params: dict[str, Any],
        target_transform: str = "none",
        early_stopping_rounds: int | None = 50,
        random_state: int = 42,
    ) -> None:
        super().__init__(params, target_transform, early_stopping_rounds, random_state)
        self._model: XGBRegressor | None = None

    def _prepare(self, X: pd.DataFrame) -> pd.DataFrame:
        work = X.copy()
        for col in work.columns:
            if work[col].dtype == "object" or str(work[col].dtype) == "string":
                work[col] = work[col].astype("category")
        return work

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | None = None,
    ) -> XGBoostStrategy:
        self.feature_names_ = list(X.columns)
        X_prep = self._prepare(X)
        y_prep = self._transform_target(y)

        init_params = {
            **self.params,
            "random_state": self.random_state,
            "enable_categorical": True,
        }
        use_es = X_val is not None and y_val is not None and self.early_stopping_rounds is not None
        if use_es:
            init_params["early_stopping_rounds"] = self.early_stopping_rounds
        else:
            init_params.pop("early_stopping_rounds", None)

        model = XGBRegressor(**init_params)
        if use_es and X_val is not None and y_val is not None:
            X_val_prep = self._prepare(X_val)
            y_val_prep = self._transform_target(y_val)
            model.fit(
                X_prep,
                y_prep,
                eval_set=[(X_val_prep, y_val_prep)],
                verbose=False,
            )
            best_it = getattr(model, "best_iteration", None)
            self.best_iteration_ = int(best_it) + 1 if best_it is not None else None
        else:
            model.fit(X_prep, y_prep, verbose=False)
            self.best_iteration_ = int(init_params.get("n_estimators", 100))

        self._model = model
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self._model is None:
            msg = "El modelo XGBoost todavía no ha sido entrenado."
            raise RuntimeError(msg)
        X_prep = self._prepare(X[self.feature_names_])
        raw_preds = self._model.predict(X_prep)
        return self._inverse_target(raw_preds)

    def feature_importances(self) -> dict[str, float]:
        if self._model is None:
            return {}
        importances = self._model.feature_importances_
        return {
            name: round(float(val), 6)
            for name, val in zip(self.feature_names_, importances, strict=False)
        }

    def save_native(self, directory: Path) -> Path:
        if self._model is None:
            msg = "No hay un modelo XGBoost entrenado para exportar."
            raise RuntimeError(msg)
        directory.mkdir(parents=True, exist_ok=True)
        native_path = directory / f"model{self.native_extension}"
        self._model.get_booster().save_model(str(native_path))
        return native_path


class RandomForestStrategy(ModelStrategy):
    """Estrategia alternativa Random Forest Regressor (intercambiable vía Strategy)."""

    name: ClassVar[str] = "random_forest"
    native_extension: ClassVar[str] = ".rf.joblib"

    def __init__(
        self,
        params: dict[str, Any],
        target_transform: str = "none",
        early_stopping_rounds: int | None = None,
        random_state: int = 42,
    ) -> None:
        super().__init__(params, target_transform, early_stopping_rounds, random_state)
        self._model: RandomForestRegressor | None = None
        self._category_maps: dict[str, dict[str, int]] = {}

    def _prepare(self, X: pd.DataFrame, *, fit: bool = False) -> pd.DataFrame:
        work = X.copy()
        for col in work.columns:
            if isinstance(work[col].dtype, pd.CategoricalDtype) or work[col].dtype == "object":
                if fit:
                    cats = sorted(work[col].astype(str).dropna().unique().tolist())
                    self._category_maps[col] = {c: idx for idx, c in enumerate(cats)}
                mapping = self._category_maps.get(col, {})
                work[col] = work[col].astype(str).map(mapping).fillna(-1).astype(int)
        return work.fillna(0.0)

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | None = None,
    ) -> RandomForestStrategy:
        self.feature_names_ = list(X.columns)
        X_prep = self._prepare(X, fit=True)
        y_prep = self._transform_target(y)

        init_params = {**self.params, "random_state": self.random_state}
        model = RandomForestRegressor(**init_params)
        model.fit(X_prep, y_prep)
        self._model = model
        self.best_iteration_ = int(init_params.get("n_estimators", 100))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self._model is None:
            msg = "El modelo Random Forest todavía no ha sido entrenado."
            raise RuntimeError(msg)
        X_prep = self._prepare(X[self.feature_names_], fit=False)
        raw_preds = self._model.predict(X_prep)
        return self._inverse_target(raw_preds)

    def feature_importances(self) -> dict[str, float]:
        if self._model is None:
            return {}
        importances = self._model.feature_importances_
        return {
            name: round(float(val), 6)
            for name, val in zip(self.feature_names_, importances, strict=False)
        }

    def save_native(self, directory: Path) -> Path:
        if self._model is None:
            msg = "No hay un modelo Random Forest entrenado para exportar."
            raise RuntimeError(msg)
        directory.mkdir(parents=True, exist_ok=True)
        native_path = directory / f"model{self.native_extension}"
        joblib.dump(self._model, native_path)
        return native_path


# =============================================================================
# Factory
# =============================================================================


class ModelFactory:
    """Fábrica de estrategias de modelado por nombre de algoritmo."""

    _REGISTRY: ClassVar[dict[str, type[ModelStrategy]]] = {
        XGBoostStrategy.name: XGBoostStrategy,
        RandomForestStrategy.name: RandomForestStrategy,
    }

    @classmethod
    def create(
        cls,
        algorithm: str,
        params: dict[str, Any],
        target_transform: str = "none",
        early_stopping_rounds: int | None = 50,
        random_state: int = 42,
    ) -> ModelStrategy:
        if algorithm not in cls._REGISTRY:
            available = sorted(cls._REGISTRY)
            msg = f"Algoritmo '{algorithm}' no soportado. Disponibles: {available}"
            raise ConfigurationError(msg)
        strategy_cls = cls._REGISTRY[algorithm]
        return strategy_cls(
            params=params,
            target_transform=target_transform,
            early_stopping_rounds=early_stopping_rounds,
            random_state=random_state,
        )


# =============================================================================
# Entrenador principal
# =============================================================================


@dataclass
class TrainingResult:
    """Resumen y artefactos producidos por el entrenamiento."""

    timestamp: str
    algorithm: str
    package_version: str
    params: dict[str, Any]
    feature_names: list[str]
    train_periods: tuple[str, str]
    validation_periods: tuple[str, str]
    test_periods: tuple[str, str]
    validation_metrics: dict[str, float]
    test_metrics: dict[str, float]
    best_iteration: int | None
    refit_on_full_data: bool
    bundle_path: str
    native_model_path: str
    metadata_path: str
    holdout_path: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ModelTrainer:
    """Ejecuta el ciclo de entrenamiento con partición temporal, holdout y refit final."""

    def __init__(
        self,
        config: AppConfig,
        hyperparameters: HyperparametersConfig,
    ) -> None:
        self._config = config
        self._hyperparameters = hyperparameters

    def _resolve_params(
        self, algorithm: str, override_params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        base = dict(self._hyperparameters.get_algorithm_config(algorithm).params)
        best_file = self._config.paths.experiments / BEST_PARAMS_FILENAME
        if override_params:
            base.update(override_params)
        elif best_file.exists():
            try:
                saved = json.loads(best_file.read_text(encoding="utf-8"))
                if saved.get("algorithm") == algorithm and isinstance(
                    saved.get("best_params"), dict
                ):
                    base.update(saved["best_params"])
                    logger.info("Cargados mejores hiperparámetros de Optuna desde %s", best_file)
            except Exception as exc:
                logger.warning(
                    "No se pudo leer %s, usando parámetros por defecto: %s", best_file, exc
                )
        return base

    def train(
        self,
        features_df: pd.DataFrame,
        feature_engineer: FeatureEngineer,
        override_params: dict[str, Any] | None = None,
    ) -> tuple[ModelStrategy, pd.DataFrame, TrainingResult]:
        """Entrena, evalúa en holdout, reentrena en histórico completo y guarda artefactos."""
        from sis_mlops.persistence.joblib_manager import ModelBundle, save_model_bundle

        algorithm = self._config.model.algorithm
        target_col = self._config.data.columns.monthly_target
        feature_names = list(feature_engineer.feature_names_)
        params = self._resolve_params(algorithm, override_params=override_params)

        split = temporal_split(
            features_df,
            validation_months=self._config.split.validation_months,
            test_months=self._config.split.test_months,
        )

        # 1. Entrenamiento con early stopping en validación
        holdout_model = ModelFactory.create(
            algorithm=algorithm,
            params=params,
            target_transform=self._config.model.target_transform,
            early_stopping_rounds=self._config.model.early_stopping_rounds,
            random_state=self._config.project.random_state,
        )
        holdout_model.fit(
            split.train[feature_names],
            split.train[target_col],
            X_val=split.validation[feature_names],
            y_val=split.validation[target_col],
        )

        val_preds = holdout_model.predict(split.validation[feature_names])
        val_metrics = compute_metrics(split.validation[target_col].to_numpy(dtype=float), val_preds)

        test_preds = holdout_model.predict(split.test[feature_names])
        test_metrics = compute_metrics(split.test[target_col].to_numpy(dtype=float), test_preds)

        holdout_df = split.test.copy()
        holdout_df[PREDICTION_COLUMN] = test_preds

        # 2. Reentrenamiento final con todo el histórico usando el número óptimo de árboles
        final_model = holdout_model
        final_params = dict(params)
        if self._config.model.refit_on_full_data:
            if holdout_model.best_iteration_ is not None and algorithm == "xgboost":
                final_params["n_estimators"] = max(10, holdout_model.best_iteration_)
            final_model = ModelFactory.create(
                algorithm=algorithm,
                params=final_params,
                target_transform=self._config.model.target_transform,
                early_stopping_rounds=None,
                random_state=self._config.project.random_state,
            )
            final_model.fit(features_df[feature_names], features_df[target_col])

        # 3. Persistencia: Joblib bundle + nativo + metadata.json + holdout_predictions.parquet
        models_dir = self._config.paths.models
        models_dir.mkdir(parents=True, exist_ok=True)

        native_path = final_model.save_native(models_dir)
        holdout_path = models_dir / HOLDOUT_PREDICTIONS_FILENAME
        holdout_df.to_parquet(holdout_path, index=False)

        timestamp = datetime.now(UTC).isoformat()
        metadata: dict[str, Any] = {
            "timestamp": timestamp,
            "project": self._config.project.name,
            "package_version": __version__,
            "algorithm": algorithm,
            "params": final_params,
            "feature_names": feature_names,
            "group_columns": list(self._config.data.columns.group_columns),
            "target_column": target_col,
            "train_periods": list(split.train_periods),
            "validation_periods": list(split.validation_periods),
            "test_periods": list(split.test_periods),
            "validation_metrics": val_metrics,
            "test_metrics": test_metrics,
            "primary_metric": self._config.evaluation.primary_metric,
            "best_iteration": holdout_model.best_iteration_,
            "refit_on_full_data": self._config.model.refit_on_full_data,
            "feature_importances": final_model.feature_importances(),
            "last_training_period": pd.Timestamp(features_df[PERIOD_COLUMN].max()).strftime(
                "%Y-%m"
            ),
        }

        metadata_path = models_dir / MODEL_METADATA_FILENAME
        metadata_path.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )

        bundle = ModelBundle(
            model=final_model,
            feature_engineer=feature_engineer,
            metadata=metadata,
        )
        bundle_path = save_model_bundle(bundle, models_dir / MODEL_BUNDLE_FILENAME)

        result = TrainingResult(
            timestamp=timestamp,
            algorithm=algorithm,
            package_version=__version__,
            params=final_params,
            feature_names=feature_names,
            train_periods=split.train_periods,
            validation_periods=split.validation_periods,
            test_periods=split.test_periods,
            validation_metrics=val_metrics,
            test_metrics=test_metrics,
            best_iteration=holdout_model.best_iteration_,
            refit_on_full_data=self._config.model.refit_on_full_data,
            bundle_path=str(bundle_path),
            native_model_path=str(native_path),
            metadata_path=str(metadata_path),
            holdout_path=str(holdout_path),
        )

        report_path = self._config.paths.reports / "training" / "training_report.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(result.to_dict(), indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )

        logger.info(
            "Entrenamiento finalizado (%s) | val WAPE=%.4f | test WAPE=%.4f | test R²=%.4f",
            algorithm,
            val_metrics["wape"],
            test_metrics["wape"],
            test_metrics["r2"],
        )
        return final_model, holdout_df, result
