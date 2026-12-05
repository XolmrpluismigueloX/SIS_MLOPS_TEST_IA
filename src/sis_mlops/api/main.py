"""Servicio REST FastAPI para inferencia y gobierno del modelo champion.

Nota: este módulo omite intencionalmente `from __future__ import annotations`
para que FastAPI evalúe directamente las anotaciones de dependencias.
"""

import secrets
from pathlib import Path

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, status

from sis_mlops import FORECAST_COLUMN, PERIOD_COLUMN, __version__
from sis_mlops.api.schemas import (
    ForecastItem,
    HealthResponse,
    ModelInfoResponse,
    PredictRequest,
    PredictResponse,
    ReloadResponse,
)
from sis_mlops.data.preprocessing import INTERIM_DATASET_FILENAME
from sis_mlops.exceptions import DataValidationError, ModelNotFoundError
from sis_mlops.inference.predictor import Predictor
from sis_mlops.logging_config import get_logger, setup_logging
from sis_mlops.persistence.joblib_manager import ModelBundle
from sis_mlops.persistence.model_registry import LocalModelRegistry
from sis_mlops.settings import AppConfig, EnvSettings, get_config, get_settings

logger = get_logger(__name__)


class ModelService:
    """Fachada que mantiene en memoria el modelo champion y el histórico mensual."""

    def __init__(self, config: AppConfig, settings: EnvSettings) -> None:
        self.config = config
        self.settings = settings
        self.bundle: ModelBundle | None = None
        self.model_version: int | None = None
        self._history_df: pd.DataFrame | None = None
        self.try_load()

    def try_load(self) -> bool:
        """Intenta cargar el champion desde disco sin fallar si todavía no fue entrenado."""
        try:
            self.reload()
            return True
        except ModelNotFoundError:
            logger.warning("No se encontró un modelo champion al iniciar la API.")
            self.bundle = None
            self.model_version = None
            return False

    def reload(self) -> None:
        """Recarga el modelo champion y el histórico mensual desde disco."""
        registry = LocalModelRegistry(self.config.paths.models)
        bundle, version = registry.load_champion_bundle()
        self.bundle = bundle
        self.model_version = version
        self._history_df = None
        logger.info("Modelo recargado en la API (versión=%s).", version)

    def _get_history(self) -> pd.DataFrame:
        if self._history_df is None:
            path: Path = self.config.paths.interim / INTERIM_DATASET_FILENAME
            if not path.exists():
                msg = (
                    f"No existe el histórico mensual en {path}. "
                    "Ejecute primero: python main.py preprocess"
                )
                raise ModelNotFoundError(msg)
            self._history_df = pd.read_parquet(path)
        return self._history_df

    def predict(
        self,
        horizon: int | None = None,
        region: str | None = None,
        nivel_eess: str | None = None,
    ) -> PredictResponse:
        if self.bundle is None:
            msg = "No hay un modelo cargado. Entrene un modelo y llame a POST /model/reload."
            raise ModelNotFoundError(msg)

        steps = horizon if horizon is not None else self.config.inference.default_horizon
        predictor = Predictor(
            config=self.config,
            bundle=self.bundle,
            model_version=self.model_version,
        )
        forecasts_df, _ = predictor.predict(
            history_df=self._get_history(),
            horizon=steps,
            region=region,
            nivel_eess=nivel_eess,
            save_outputs=False,
        )

        items = [
            ForecastItem(
                region=str(row["region"]),
                nivel_eess=str(row["nivel_eess"]),
                periodo=pd.Timestamp(row[PERIOD_COLUMN]).strftime("%Y-%m"),
                pronostico=round(float(row[FORECAST_COLUMN]), 2),
            )
            for _, row in forecasts_df.iterrows()
        ]
        return PredictResponse(
            model_version=self.model_version,
            algorithm=str(self.bundle.metadata.get("algorithm", "unknown")),
            horizon=steps,
            total_records=len(items),
            forecasts=items,
        )


def create_app(
    config: AppConfig | None = None,
    settings: EnvSettings | None = None,
) -> FastAPI:
    """Construye la aplicación FastAPI con inyección de configuración."""
    app_settings = settings or get_settings()
    app_config = config or get_config()
    setup_logging(level=app_settings.log_level, log_dir=app_config.paths.logs)

    service = ModelService(config=app_config, settings=app_settings)

    app = FastAPI(
        title=app_config.api.title,
        version=__version__,
        description="API REST para pronóstico de atenciones mensuales del SIS (Perú).",
    )
    app.state.model_service = service

    def verify_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
        expected = app_settings.api_key.get_secret_value() if app_settings.api_key else ""
        if not expected:
            return
        if not x_api_key or not secrets.compare_digest(x_api_key, expected):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="API key inválida o ausente en el encabezado X-API-Key.",
            )

    @app.get("/health", response_model=HealthResponse, tags=["sistema"])
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            environment=app_settings.sis_env,
            package_version=__version__,
            model_loaded=service.bundle is not None,
            model_version=service.model_version,
        )

    @app.get("/model/info", response_model=ModelInfoResponse, tags=["modelo"])
    def model_info() -> ModelInfoResponse:
        if service.bundle is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="No hay un modelo champion cargado en el servicio.",
            )
        meta = service.bundle.metadata
        return ModelInfoResponse(
            model_version=service.model_version,
            algorithm=str(meta.get("algorithm", "unknown")),
            package_version=str(meta.get("package_version", __version__)),
            primary_metric=str(meta.get("primary_metric", app_config.evaluation.primary_metric)),
            test_metrics=dict(meta.get("test_metrics", {})),
            feature_count=len(meta.get("feature_names", [])),
            feature_names=list(meta.get("feature_names", [])),
            last_training_period=meta.get("last_training_period"),
            trained_at=meta.get("timestamp"),
        )

    @app.post("/predict", response_model=PredictResponse, tags=["modelo"])
    def predict(request: PredictRequest) -> PredictResponse:
        try:
            return service.predict(
                horizon=request.horizon,
                region=request.region,
                nivel_eess=request.nivel_eess,
            )
        except ModelNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc
        except DataValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(exc),
            ) from exc

    @app.post(
        "/model/reload",
        response_model=ReloadResponse,
        tags=["modelo"],
        dependencies=[Depends(verify_api_key)],
    )
    def reload_model() -> ReloadResponse:
        try:
            service.reload()
        except ModelNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
        meta = service.bundle.metadata if service.bundle else {}
        return ReloadResponse(
            status="reloaded",
            model_version=service.model_version,
            algorithm=str(meta.get("algorithm", "unknown")),
            metadata={
                "primary_metric": meta.get("primary_metric"),
                "test_metrics": meta.get("test_metrics", {}),
                "last_training_period": meta.get("last_training_period"),
            },
        )

    return app


app = create_app()
