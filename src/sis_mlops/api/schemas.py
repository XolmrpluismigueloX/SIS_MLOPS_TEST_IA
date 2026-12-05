"""Esquemas Pydantic de entrada y salida para la API FastAPI de sis-mlops."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Estado de salud del servicio y disponibilidad del modelo."""

    status: str
    environment: str
    package_version: str
    model_loaded: bool
    model_version: int | None


class ModelInfoResponse(BaseModel):
    """Metadatos del modelo champion actualmente cargado en memoria."""

    model_version: int | None
    algorithm: str
    package_version: str
    primary_metric: str
    test_metrics: dict[str, float]
    feature_count: int
    feature_names: list[str]
    last_training_period: str | None
    trained_at: str | None


class PredictRequest(BaseModel):
    """Solicitud de pronóstico multi-mes."""

    horizon: int | None = Field(default=None, ge=1, le=24, description="Meses a pronosticar.")
    region: str | None = Field(default=None, description="Filtro opcional por región.")
    nivel_eess: str | None = Field(
        default=None, description="Filtro opcional por nivel de establecimiento (I, II, III)."
    )


class ForecastItem(BaseModel):
    """Registro individual de pronóstico mensual."""

    region: str
    nivel_eess: str
    periodo: str
    pronostico: float


class PredictResponse(BaseModel):
    """Respuesta de pronóstico multi-mes."""

    model_version: int | None
    algorithm: str
    horizon: int
    total_records: int
    forecasts: list[ForecastItem]


class ReloadResponse(BaseModel):
    """Confirmación de recarga en caliente del modelo champion."""

    status: str
    model_version: int | None
    algorithm: str
    metadata: dict[str, Any]
