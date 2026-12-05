"""Jerarquía de excepciones de dominio de sis-mlops."""

from __future__ import annotations

from typing import Any


class SisMlopsError(Exception):
    """Excepción base para todos los errores controlados de sis-mlops."""


class ConfigurationError(SisMlopsError):
    """Error al cargar o validar archivos de configuración o variables de entorno."""


class DataSourceError(SisMlopsError):
    """Error al leer o escribir datos desde MinIO o el sistema de archivos local."""


class DataValidationError(SisMlopsError):
    """Error lanzado cuando los datos incumplen las reglas de calidad configuradas."""

    def __init__(self, message: str, report: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.report = report or {}


class ModelNotFoundError(SisMlopsError):
    """Error lanzado cuando no existe un modelo entrenado o una versión solicitada."""


class PipelineError(SisMlopsError):
    """Error durante la ejecución de una etapa del pipeline."""

    def __init__(self, stage: str, message: str, original_error: Exception | None = None) -> None:
        super().__init__(f"[{stage}] {message}")
        self.stage = stage
        self.original_error = original_error
