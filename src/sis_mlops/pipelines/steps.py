"""Etapas del pipeline (patrones Pipeline y Dependency Injection).

Cada etapa recibe un `PipelineContext` con configuración, hiperparámetros, variables
de entorno, estado en memoria y opciones. Si una entrada no está en memoria, `StageStore`
la carga del disco; si falta, indica el comando exacto a ejecutar.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from sis_mlops.data.eda import EdaGenerator
from sis_mlops.data.ingestion import RAW_DATASET_FILENAME, DataIngestor, build_repository
from sis_mlops.data.preprocessing import INTERIM_DATASET_FILENAME, Preprocessor
from sis_mlops.data.validation import DataValidator
from sis_mlops.exceptions import DataSourceError, ModelNotFoundError, PipelineError, SisMlopsError
from sis_mlops.features.feature_engineering import (
    FEATURE_ENGINEER_FILENAME,
    FEATURES_DATASET_FILENAME,
    FeatureEngineer,
)
from sis_mlops.inference.predictor import Predictor
from sis_mlops.logging_config import get_logger
from sis_mlops.monitoring.data_drift import DataDriftMonitor
from sis_mlops.monitoring.model_performance import ModelPerformanceMonitor
from sis_mlops.persistence.model_registry import LocalModelRegistry, ModelRegistryService
from sis_mlops.settings import AppConfig, EnvSettings, HyperparametersConfig
from sis_mlops.training.evaluator import ModelEvaluator
from sis_mlops.training.optimization import HyperparameterOptimizer
from sis_mlops.training.trainer import (
    HOLDOUT_PREDICTIONS_FILENAME,
    MODEL_METADATA_FILENAME,
    ModelTrainer,
)

logger = get_logger(__name__)


# =============================================================================
# Contexto y almacenamiento entre etapas
# =============================================================================


@dataclass
class PipelineContext:
    """Contenedor de inyección de dependencias compartido por las etapas del pipeline."""

    config: AppConfig
    hyperparameters: HyperparametersConfig
    settings: EnvSettings
    state: dict[str, Any] = field(default_factory=dict)
    options: dict[str, Any] = field(default_factory=dict)


class StageStore:
    """Resuelve artefactos intermedios desde memoria o disco con mensajes accionables."""

    def __init__(self, context: PipelineContext) -> None:
        self._ctx = context

    def _require_file(self, path: Path, previous_command: str) -> Path:
        if not path.exists():
            msg = f"No existe {path}. Ejecute primero: python main.py {previous_command}"
            raise DataSourceError(msg)
        return path

    def get_raw_df(self) -> pd.DataFrame:
        if "raw_df" in self._ctx.state:
            return self._ctx.state["raw_df"]
        path = self._require_file(
            self._ctx.config.paths.raw / RAW_DATASET_FILENAME,
            "ingest",
        )
        df = pd.read_parquet(path)
        self._ctx.state["raw_df"] = df
        return df

    def get_monthly_df(self) -> pd.DataFrame:
        if "monthly_df" in self._ctx.state:
            return self._ctx.state["monthly_df"]
        path = self._require_file(
            self._ctx.config.paths.interim / INTERIM_DATASET_FILENAME,
            "preprocess",
        )
        df = pd.read_parquet(path)
        self._ctx.state["monthly_df"] = df
        return df

    def get_features_df(self) -> pd.DataFrame:
        if "features_df" in self._ctx.state:
            return self._ctx.state["features_df"]
        path = self._require_file(
            self._ctx.config.paths.processed / FEATURES_DATASET_FILENAME,
            "features",
        )
        df = pd.read_parquet(path)
        self._ctx.state["features_df"] = df
        return df

    def get_feature_engineer(self) -> FeatureEngineer:
        if "feature_engineer" in self._ctx.state:
            return self._ctx.state["feature_engineer"]
        path = self._require_file(
            self._ctx.config.paths.processed / FEATURE_ENGINEER_FILENAME,
            "features",
        )
        fe = FeatureEngineer.load(path)
        self._ctx.state["feature_engineer"] = fe
        return fe

    def get_holdout_df(self) -> pd.DataFrame:
        if "holdout_df" in self._ctx.state:
            return self._ctx.state["holdout_df"]
        path = self._require_file(
            self._ctx.config.paths.models / HOLDOUT_PREDICTIONS_FILENAME,
            "train",
        )
        df = pd.read_parquet(path)
        self._ctx.state["holdout_df"] = df
        return df

    def get_metadata(self) -> dict[str, Any]:
        if "metadata" in self._ctx.state:
            return self._ctx.state["metadata"]
        path = self._ctx.config.paths.models / MODEL_METADATA_FILENAME
        if not path.exists():
            msg = f"No existe {path}. Ejecute primero: python main.py train"
            raise ModelNotFoundError(msg)
        meta = json.loads(path.read_text(encoding="utf-8"))
        self._ctx.state["metadata"] = meta
        return meta


# =============================================================================
# Contrato de etapa y Pipeline
# =============================================================================


class PipelineStep(ABC):
    """Contrato base para una etapa ejecutable del pipeline."""

    name: str

    @abstractmethod
    def run(self, context: PipelineContext) -> Any:
        """Ejecuta la etapa actualizando `context.state`."""


class Pipeline:
    """Compone y ejecuta secuencialmente una lista de `PipelineStep`."""

    def __init__(self, steps: list[PipelineStep]) -> None:
        self._steps = steps

    def run(self, context: PipelineContext) -> PipelineContext:
        for step in self._steps:
            logger.info("=== Iniciando etapa: %s ===", step.name)
            try:
                step.run(context)
            except SisMlopsError:
                raise
            except Exception as exc:
                raise PipelineError(step.name, str(exc), original_error=exc) from exc
        return context


# =============================================================================
# Etapas concretas
# =============================================================================


class IngestStep(PipelineStep):
    name = "ingest"

    def run(self, context: PipelineContext) -> Any:
        repo = build_repository(context.config, context.settings)
        ingestor = DataIngestor(context.config, repo)
        df, report = ingestor.run()
        context.state["raw_df"] = df
        context.state["ingestion_report"] = report
        return report


class ValidateStep(PipelineStep):
    name = "validate"

    def run(self, context: PipelineContext) -> Any:
        store = StageStore(context)
        raw_df = store.get_raw_df()
        validator = DataValidator(context.config)
        report = validator.validate(raw_df)
        context.state["validation_report"] = report
        return report


class EdaStep(PipelineStep):
    name = "eda"

    def run(self, context: PipelineContext) -> Any:
        store = StageStore(context)
        monthly_df = store.get_monthly_df()
        eda = EdaGenerator(context.config)
        report = eda.run(monthly_df)
        context.state["eda_report"] = report
        return report


class PreprocessStep(PipelineStep):
    name = "preprocess"

    def run(self, context: PipelineContext) -> Any:
        store = StageStore(context)
        raw_df = store.get_raw_df()
        preprocessor = Preprocessor(context.config)
        monthly_df, report = preprocessor.run(raw_df)
        context.state["monthly_df"] = monthly_df
        context.state["preprocessing_report"] = report
        return report


class FeaturesStep(PipelineStep):
    name = "features"

    def run(self, context: PipelineContext) -> Any:
        store = StageStore(context)
        monthly_df = store.get_monthly_df()
        fe = FeatureEngineer(context.config)
        features_df, report = fe.run(monthly_df)
        context.state["features_df"] = features_df
        context.state["feature_engineer"] = fe
        context.state["features_report"] = report
        return report


class OptimizeStep(PipelineStep):
    name = "optimize"

    def run(self, context: PipelineContext) -> Any:
        store = StageStore(context)
        features_df = store.get_features_df()
        fe = store.get_feature_engineer()
        optimizer = HyperparameterOptimizer(context.config, context.hyperparameters)
        report = optimizer.optimize(
            features_df=features_df,
            feature_engineer=fe,
            n_trials=context.options.get("n_trials"),
            timeout_seconds=context.options.get("timeout_seconds"),
        )
        context.state["optimization_report"] = report
        return report


class TrainStep(PipelineStep):
    name = "train"

    def run(self, context: PipelineContext) -> Any:
        store = StageStore(context)
        features_df = store.get_features_df()
        fe = store.get_feature_engineer()
        trainer = ModelTrainer(context.config, context.hyperparameters)
        model, holdout_df, result = trainer.train(features_df, fe)
        context.state["model"] = model
        context.state["holdout_df"] = holdout_df
        context.state["training_result"] = result
        return result


class EvaluateStep(PipelineStep):
    name = "evaluate"

    def run(self, context: PipelineContext) -> Any:
        store = StageStore(context)
        holdout_df = store.get_holdout_df()
        metadata = store.get_metadata()
        evaluator = ModelEvaluator(context.config)
        report = evaluator.evaluate(
            holdout_df=holdout_df,
            feature_importances=metadata.get("feature_importances"),
        )
        context.state["evaluation_report"] = report
        return report


class RegisterStep(PipelineStep):
    name = "register"

    def run(self, context: PipelineContext) -> Any:
        service = ModelRegistryService(context.config, context.settings)
        entry = service.register_latest(
            force_promote=bool(context.options.get("force_promote", False))
        )
        context.state["registry_entry"] = entry
        return entry


class PredictStep(PipelineStep):
    name = "predict"

    def run(self, context: PipelineContext) -> Any:
        store = StageStore(context)
        monthly_df = store.get_monthly_df()
        predictor = Predictor(context.config)
        forecasts, report = predictor.predict(
            history_df=monthly_df,
            horizon=context.options.get("horizon"),
            region=context.options.get("region"),
            nivel_eess=context.options.get("nivel_eess"),
            save_outputs=True,
        )
        context.state["forecasts"] = forecasts
        context.state["prediction_report"] = report
        return report


class MonitorStep(PipelineStep):
    name = "monitor"

    def run(self, context: PipelineContext) -> Any:
        store = StageStore(context)
        features_df = store.get_features_df()
        registry = LocalModelRegistry(context.config.paths.models)
        bundle, version = registry.load_champion_bundle()

        drift_monitor = DataDriftMonitor(context.config)
        drift_report = drift_monitor.evaluate(
            features_df=features_df,
            feature_names=bundle.feature_engineer.feature_names_,
        )

        perf_monitor = ModelPerformanceMonitor(context.config)
        perf_report = perf_monitor.evaluate(features_df=features_df, bundle=bundle)

        needs_retrain = drift_report.drift_detected or perf_report.degraded
        retrained = False

        if needs_retrain and bool(context.options.get("retrain", False)):
            logger.warning("Alerta de monitoreo detectada: disparando reentrenamiento condicional.")
            retrain_pipeline = Pipeline([TrainStep(), EvaluateStep(), RegisterStep()])
            retrain_pipeline.run(context)
            retrained = True

        combined = {
            "timestamp": datetime.now(UTC).isoformat(),
            "model_version": version,
            "drift": drift_report.to_dict(),
            "performance": perf_report.to_dict(),
            "needs_retrain": needs_retrain,
            "retrained": retrained,
        }
        report_path = context.config.paths.reports / "monitoring" / "monitoring_report.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(combined, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        context.state["monitoring_report"] = combined
        return combined
