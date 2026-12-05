"""Configuración tipada con Pydantic (patrón Configuration: YAML + .env).

El comportamiento del proyecto vive en `config/config.yaml` y `config/hyperparameters.yaml`.
Los secretos y parámetros dependientes del entorno viven únicamente en `.env`.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from sis_mlops.exceptions import ConfigurationError

DEFAULT_CONFIG_FILE = "config/config.yaml"
DEFAULT_HYPERPARAMS_FILE = "config/hyperparameters.yaml"


class _StrictModel(BaseModel):
    """Modelo base estricto: rechaza claves desconocidas en los archivos YAML."""

    model_config = ConfigDict(extra="forbid")


# =============================================================================
# Secciones de config/config.yaml
# =============================================================================


class ProjectConfig(_StrictModel):
    name: str = "sis-mlops"
    version: str = "0.1.0"
    random_state: int = Field(default=42, ge=0)


class PathsConfig(_StrictModel):
    source: Path = Path("datasets/source")
    raw: Path = Path("datasets/raw")
    interim: Path = Path("datasets/interim")
    processed: Path = Path("datasets/processed")
    models: Path = Path("models")
    experiments: Path = Path("experiments")
    reports: Path = Path("reports")
    logs: Path = Path("logs")

    def resolve_all(self, root: Path) -> PathsConfig:
        """Resuelve todas las rutas relativas respecto a la raíz del proyecto."""
        resolved: dict[str, Path] = {}
        for field_name in type(self).model_fields:
            value: Path = getattr(self, field_name)
            resolved[field_name] = value if value.is_absolute() else (root / value)
        return PathsConfig(**resolved)


class MinioDataConfig(_StrictModel):
    bucket: str = "analitica-datos"
    prefix: str = "silver/sis/"


class LocalDataConfig(_StrictModel):
    pattern: str = "**/*.parquet"


class ColumnsConfig(_StrictModel):
    date_column: str | None = None
    year_column: str = "ano"
    month_column: str = "mes"
    target_column: str = "atenciones"
    group_columns: list[str] = Field(default_factory=lambda: ["region", "nivel_eess"])
    categorical_columns: list[str] = Field(default_factory=lambda: ["region", "nivel_eess"])
    monthly_target: str = "atenciones"


class IngestionConfig(_StrictModel):
    select_columns: bool = True
    aggregate_on_read: bool = True
    count_column: str = "registros_origen"


class ValidationConfig(_StrictModel):
    min_rows: int = Field(default=100, ge=1)
    min_months: int = Field(default=18, ge=2)
    max_null_ratio: float = Field(default=0.05, ge=0.0, le=1.0)
    max_duplicate_ratio: float = Field(default=0.05, ge=0.0, le=1.0)
    allow_negative_target: bool = False
    fail_on_error: bool = True


class DataConfig(_StrictModel):
    source: Literal["local", "minio"] = "local"
    minio: MinioDataConfig = Field(default_factory=MinioDataConfig)
    local: LocalDataConfig = Field(default_factory=LocalDataConfig)
    columns: ColumnsConfig = Field(default_factory=ColumnsConfig)
    ingestion: IngestionConfig = Field(default_factory=IngestionConfig)
    validation: ValidationConfig = Field(default_factory=ValidationConfig)


class OutliersConfig(_StrictModel):
    method: Literal["none", "iqr"] = "iqr"
    factor: float = Field(default=3.0, gt=0.0)


class PreprocessingConfig(_StrictModel):
    unknown_label: str = "DESCONOCIDO"
    strip_accents: bool = True
    drop_duplicates: bool = True
    fill_missing_months: bool = True
    drop_incomplete_last_month: bool = True
    incomplete_month_ratio: float = Field(default=0.60, gt=0.0, le=1.0)
    exclude_values: dict[str, list[str]] = Field(default_factory=dict)
    outliers: OutliersConfig = Field(default_factory=OutliersConfig)


class FeaturesConfig(_StrictModel):
    horizon: int = Field(default=1, ge=1)
    lags: list[int] = Field(default_factory=lambda: [1, 2, 3, 6, 12])
    rolling_windows: list[int] = Field(default_factory=lambda: [3, 6, 12])
    ewm_alpha: float = Field(default=0.3, gt=0.0, le=1.0)
    calendar_features: bool = True
    include_group_features: bool = True
    drop_warmup: bool = True

    @field_validator("lags", "rolling_windows")
    @classmethod
    def _validate_positive_ints(cls, values: list[int]) -> list[int]:
        if any(v <= 0 for v in values):
            msg = "Los lags y ventanas móviles deben ser enteros positivos."
            raise ValueError(msg)
        return sorted(set(values))


class SplitConfig(_StrictModel):
    validation_months: int = Field(default=6, ge=1)
    test_months: int = Field(default=6, ge=1)
    cv_folds: int = Field(default=3, ge=1)


class ModelConfig(_StrictModel):
    algorithm: Literal["xgboost", "random_forest"] = "xgboost"
    target_transform: Literal["none", "log1p"] = "none"
    early_stopping_rounds: int = Field(default=50, ge=1)
    refit_on_full_data: bool = True


class EvaluationConfig(_StrictModel):
    primary_metric: Literal["mae", "rmse", "mape", "smape", "wape", "r2"] = "wape"
    promotion_tolerance: float = Field(default=0.0, ge=0.0)


class MlflowConfig(_StrictModel):
    enabled: bool = True
    required: bool = False
    experiment_name: str = "sis-atenciones-forecast"
    registered_model_name: str = "sis-xgb-atenciones"
    champion_alias: str = "champion"


class ArtifactsConfig(_StrictModel):
    upload_to_minio: bool = False
    bucket: str = "mlops-artifacts"
    prefix: str = "sis-mlops/"


class InferenceConfig(_StrictModel):
    default_horizon: int = Field(default=3, ge=1)
    max_horizon: int = Field(default=12, ge=1)
    exclude_values: dict[str, list[str]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_horizon_bounds(self) -> InferenceConfig:
        if self.default_horizon > self.max_horizon:
            msg = "inference.default_horizon no puede ser mayor que inference.max_horizon."
            raise ValueError(msg)
        return self


class MonitoringConfig(_StrictModel):
    current_window_months: int = Field(default=6, ge=1)
    psi_threshold: float = Field(default=0.20, gt=0.0)
    ks_pvalue_threshold: float = Field(default=0.05, gt=0.0, lt=1.0)
    drift_share_threshold: float = Field(default=0.30, gt=0.0, le=1.0)
    max_metric_degradation: float = Field(default=0.15, gt=0.0)


class ApiConfig(_StrictModel):
    title: str = "SIS MLOps - API de Pronóstico de Atenciones"
    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)


class AppConfig(_StrictModel):
    """Configuración completa de comportamiento cargada desde `config/config.yaml`."""

    project: ProjectConfig = Field(default_factory=ProjectConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)
    features: FeaturesConfig = Field(default_factory=FeaturesConfig)
    split: SplitConfig = Field(default_factory=SplitConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    mlflow: MlflowConfig = Field(default_factory=MlflowConfig)
    artifacts: ArtifactsConfig = Field(default_factory=ArtifactsConfig)
    inference: InferenceConfig = Field(default_factory=InferenceConfig)
    monitoring: MonitoringConfig = Field(default_factory=MonitoringConfig)
    api: ApiConfig = Field(default_factory=ApiConfig)


# =============================================================================
# Secciones de config/hyperparameters.yaml
# =============================================================================


class OptimizationConfig(_StrictModel):
    n_trials: int = Field(default=30, ge=1)
    timeout_seconds: int = Field(default=1800, ge=10)


class SearchParamSpec(_StrictModel):
    type: Literal["int", "float", "categorical"]
    low: float | None = None
    high: float | None = None
    log: bool = False
    choices: list[Any] | None = None


class AlgorithmHyperparamsConfig(_StrictModel):
    params: dict[str, Any] = Field(default_factory=dict)
    search_space: dict[str, SearchParamSpec] = Field(default_factory=dict)


class HyperparametersConfig(_StrictModel):
    optimization: OptimizationConfig = Field(default_factory=OptimizationConfig)
    models: dict[str, AlgorithmHyperparamsConfig] = Field(default_factory=dict)

    def get_algorithm_config(self, algorithm: str) -> AlgorithmHyperparamsConfig:
        if algorithm not in self.models:
            msg = f"No existen hiperparámetros configurados para el algoritmo '{algorithm}'."
            raise ConfigurationError(msg)
        return self.models[algorithm]


# =============================================================================
# Variables de entorno (.env)
# =============================================================================


class EnvSettings(BaseSettings):
    """Variables de entorno y secretos (nunca se versionan en YAML)."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    sis_env: Literal["development", "test", "staging", "production"] = "development"
    sis_data_source: Literal["local", "minio"] | None = None
    sis_project_root: Path | None = None
    sis_config_path: Path | None = None
    log_level: str = "INFO"

    minio_endpoint: str = "localhost:9000"
    minio_access_key: SecretStr = SecretStr("")
    minio_secret_key: SecretStr = SecretStr("")
    minio_secure: bool = False
    mlflow_bucket: str = "mlflow"

    mlflow_tracking_uri: str = "sqlite:///mlruns.db"

    api_key: SecretStr | None = None
    api_bind: str = "127.0.0.1"
    api_port: int = 8000


# =============================================================================
# Resolución de raíz y cargadores cacheados
# =============================================================================


def find_project_root(start: Path | None = None) -> Path:
    """Encuentra la raíz del proyecto buscando `config/config.yaml` hacia arriba."""
    env_root = os.environ.get("SIS_PROJECT_ROOT")
    if env_root:
        candidate = Path(env_root).resolve()
        if (candidate / DEFAULT_CONFIG_FILE).exists():
            return candidate
        return candidate

    current = (start or Path.cwd()).resolve()
    for parent in (current, *current.parents):
        if (parent / DEFAULT_CONFIG_FILE).exists():
            return parent

    package_root = Path(__file__).resolve().parents[2]
    if (package_root / DEFAULT_CONFIG_FILE).exists():
        return package_root

    return current


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        msg = f"No se encontró el archivo de configuración: {path}"
        raise ConfigurationError(msg)
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        msg = f"YAML inválido en {path}: {exc}"
        raise ConfigurationError(msg) from exc
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        msg = f"El archivo {path} debe contener un mapeo YAML en la raíz."
        raise ConfigurationError(msg)
    return raw


def load_config(
    config_path: Path | None = None,
    settings: EnvSettings | None = None,
    project_root: Path | None = None,
) -> AppConfig:
    """Carga y valida `config/config.yaml`, resolviendo rutas y aplicando overrides del entorno."""
    env_settings = settings or get_settings()
    root = project_root or env_settings.sis_project_root or find_project_root()
    path = config_path or env_settings.sis_config_path or (root / DEFAULT_CONFIG_FILE)
    if not path.is_absolute():
        path = root / path

    raw = _read_yaml(path)
    try:
        config = AppConfig.model_validate(raw)
    except Exception as exc:
        msg = f"Error de validación en {path}: {exc}"
        raise ConfigurationError(msg) from exc

    config = config.model_copy(update={"paths": config.paths.resolve_all(root)})

    if env_settings.sis_data_source is not None:
        updated_data = config.data.model_copy(update={"source": env_settings.sis_data_source})
        config = config.model_copy(update={"data": updated_data})

    return config


def load_hyperparameters(
    hyperparams_path: Path | None = None,
    project_root: Path | None = None,
) -> HyperparametersConfig:
    """Carga y valida `config/hyperparameters.yaml`."""
    root = project_root or find_project_root()
    path = hyperparams_path or (root / DEFAULT_HYPERPARAMS_FILE)
    if not path.is_absolute():
        path = root / path

    raw = _read_yaml(path)
    try:
        return HyperparametersConfig.model_validate(raw)
    except Exception as exc:
        msg = f"Error de validación en {path}: {exc}"
        raise ConfigurationError(msg) from exc


@lru_cache(maxsize=1)
def get_settings() -> EnvSettings:
    """Devuelve la instancia cacheada de variables de entorno."""
    return EnvSettings()


@lru_cache(maxsize=1)
def get_config() -> AppConfig:
    """Devuelve la instancia cacheada de configuración de la aplicación."""
    return load_config()


@lru_cache(maxsize=1)
def get_hyperparameters() -> HyperparametersConfig:
    """Devuelve la instancia cacheada de hiperparámetros."""
    return load_hyperparameters()


def clear_config_cache() -> None:
    """Limpia los cachés de configuración (útil en pruebas y recarga en caliente)."""
    get_settings.cache_clear()
    get_config.cache_clear()
    get_hyperparameters.cache_clear()
