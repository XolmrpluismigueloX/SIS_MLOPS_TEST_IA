"""Paquete principal de sis-mlops para pronóstico de atenciones mensuales del SIS (Perú)."""

from __future__ import annotations

__version__ = "0.1.0"

PERIOD_COLUMN = "periodo"
FORECAST_COLUMN = "pronostico"
PREDICTION_COLUMN = "prediccion"

__all__ = [
    "FORECAST_COLUMN",
    "PERIOD_COLUMN",
    "PREDICTION_COLUMN",
    "__version__",
]
