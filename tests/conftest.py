"""Fixtures aisladas en `tmp_path` para pruebas unitarias y de extremo a extremo."""

from __future__ import annotations

from pathlib import Path

import pytest

from sis_mlops.data.synthetic import generate_synthetic_silver_dataset
from sis_mlops.pipelines.steps import PipelineContext
from sis_mlops.settings import (
    AlgorithmHyperparamsConfig,
    AppConfig,
    EnvSettings,
    HyperparametersConfig,
    OptimizationConfig,
    PathsConfig,
    SearchParamSpec,
)


@pytest.fixture
def test_settings(tmp_path: Path) -> EnvSettings:
    """Configuración de entorno aislada sin depender de `.env` del host."""
    return EnvSettings(
        _env_file=None,
        sis_env="test",
        sis_data_source="local",
        sis_project_root=tmp_path,
        log_level="WARNING",
        api_key="clave-secreta-test",
    )


@pytest.fixture
def test_config(tmp_path: Path) -> AppConfig:
    """Configuración liviana y aislada en `tmp_path` (sin MLflow ni MinIO)."""
    cfg = AppConfig()
    cfg = cfg.model_copy(
        update={
            "paths": PathsConfig().resolve_all(tmp_path),
            "data": cfg.data.model_copy(
                update={
                    "source": "local",
                    "validation": cfg.data.validation.model_copy(
                        update={"min_rows": 20, "min_months": 12}
                    ),
                }
            ),
            "features": cfg.features.model_copy(
                update={"lags": [1, 2, 3, 6], "rolling_windows": [3, 6]}
            ),
            "split": cfg.split.model_copy(
                update={"validation_months": 3, "test_months": 3, "cv_folds": 2}
            ),
            "model": cfg.model.model_copy(update={"early_stopping_rounds": 15}),
            "mlflow": cfg.mlflow.model_copy(update={"enabled": False, "required": False}),
            "artifacts": cfg.artifacts.model_copy(update={"upload_to_minio": False}),
            "inference": cfg.inference.model_copy(update={"exclude_values": {"nivel_eess": ["0"]}}),
            "monitoring": cfg.monitoring.model_copy(update={"current_window_months": 3}),
        }
    )
    return cfg


@pytest.fixture
def test_hyperparameters() -> HyperparametersConfig:
    """Hiperparámetros livianos para pruebas rápidas."""
    return HyperparametersConfig(
        optimization=OptimizationConfig(n_trials=3, timeout_seconds=120),
        models={
            "xgboost": AlgorithmHyperparamsConfig(
                params={
                    "n_estimators": 80,
                    "learning_rate": 0.1,
                    "max_depth": 4,
                    "subsample": 0.8,
                    "colsample_bytree": 0.8,
                    "objective": "reg:squarederror",
                    "tree_method": "hist",
                    "n_jobs": 2,
                },
                search_space={
                    "learning_rate": SearchParamSpec(type="float", low=0.05, high=0.2, log=True),
                    "max_depth": SearchParamSpec(type="int", low=3, high=6),
                },
            ),
            "random_forest": AlgorithmHyperparamsConfig(
                params={
                    "n_estimators": 40,
                    "max_depth": 8,
                    "n_jobs": 2,
                },
                search_space={
                    "n_estimators": SearchParamSpec(type="int", low=20, high=60),
                    "max_depth": SearchParamSpec(type="int", low=4, high=10),
                },
            ),
        },
    )


@pytest.fixture
def seeded_source(test_config: AppConfig) -> Path:
    """Genera un dataset sintético Silver reducido (3 años, 3 regiones, 4 niveles)."""
    generate_synthetic_silver_dataset(
        output_dir=test_config.paths.source,
        start_year=2022,
        end_year=2024,
        regions=("LIMA", "ÁNCASH", "CUSCO"),
        levels=("0", "I", "II", "III"),
        rows_per_series_month=2,
        seed=42,
    )
    return test_config.paths.source


@pytest.fixture
def pipeline_context(
    test_config: AppConfig,
    test_hyperparameters: HyperparametersConfig,
    test_settings: EnvSettings,
) -> PipelineContext:
    """Contexto listo para ejecutar cualquier etapa o pipeline."""
    return PipelineContext(
        config=test_config,
        hyperparameters=test_hyperparameters,
        settings=test_settings,
    )
