"""Módulo de datos: MinIO, ingesta escalable, validación, preprocesamiento, EDA y sintéticos."""

from __future__ import annotations

from sis_mlops.data.eda import EdaGenerator, EdaReport
from sis_mlops.data.ingestion import (
    DataIngestor,
    DataRepository,
    IngestionReport,
    LocalParquetRepository,
    MinioParquetRepository,
    build_repository,
)
from sis_mlops.data.minio_client import MinioStorage
from sis_mlops.data.preprocessing import PreprocessingReport, Preprocessor
from sis_mlops.data.synthetic import SILVER_COLUMNS, generate_synthetic_silver_dataset
from sis_mlops.data.validation import DataValidator, ValidationReport

__all__ = [
    "SILVER_COLUMNS",
    "DataIngestor",
    "DataRepository",
    "DataValidator",
    "EdaGenerator",
    "EdaReport",
    "IngestionReport",
    "LocalParquetRepository",
    "MinioParquetRepository",
    "MinioStorage",
    "PreprocessingReport",
    "Preprocessor",
    "ValidationReport",
    "build_repository",
    "generate_synthetic_silver_dataset",
]
