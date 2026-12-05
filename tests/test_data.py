"""Pruebas unitarias de datos: sintéticos, ingesta, validación y preprocesamiento."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from sis_mlops import PERIOD_COLUMN
from sis_mlops.data.ingestion import DataIngestor, LocalParquetRepository
from sis_mlops.data.preprocessing import Preprocessor, normalize_text
from sis_mlops.data.synthetic import SILVER_COLUMNS
from sis_mlops.data.validation import DataValidator
from sis_mlops.exceptions import DataSourceError, DataValidationError
from sis_mlops.settings import AppConfig


def test_synthetic_silver_schema_and_success_marker(seeded_source: Path) -> None:
    parquet_files = list(seeded_source.rglob("*.parquet"))
    success_files = list(seeded_source.rglob("_SUCCESS.json"))
    assert len(parquet_files) == 6
    assert len(success_files) == 3

    sample = pd.read_parquet(parquet_files[0])
    assert list(sample.columns) == list(SILVER_COLUMNS)
    assert all(str(dtype) == "string" for dtype in sample.dtypes)


def test_ingestion_ignores_non_parquet_and_preaggregates(
    test_config: AppConfig,
    seeded_source: Path,
) -> None:
    repo = LocalParquetRepository(seeded_source, test_config.data.local.pattern)
    files = repo.list_files()
    assert len(files) == 6
    assert all(f.endswith(".parquet") for f in files)

    ingestor = DataIngestor(test_config, repo)
    raw_df, report = ingestor.run()

    assert report.files_processed == 6
    assert report.files_failed == 0
    assert report.output_rows < report.input_rows
    assert (test_config.paths.reports / "ingestion" / "ingestion_report.json").exists()
    assert not raw_df.empty


def test_ingestion_raises_when_source_empty(test_config: AppConfig) -> None:
    test_config.paths.source.mkdir(parents=True, exist_ok=True)
    repo = LocalParquetRepository(test_config.paths.source)
    ingestor = DataIngestor(test_config, repo)
    with pytest.raises(DataSourceError):
        ingestor.run()


def test_validation_passes_on_valid_data(test_config: AppConfig, seeded_source: Path) -> None:
    repo = LocalParquetRepository(seeded_source)
    raw_df, _ = DataIngestor(test_config, repo).run()
    report = DataValidator(test_config).validate(raw_df)

    assert report.passed is True
    assert report.month_count == 36
    assert report.negative_target_count == 0
    assert (test_config.paths.reports / "validation" / "validation_report.json").exists()


def test_validation_fails_on_negative_target(test_config: AppConfig, seeded_source: Path) -> None:
    repo = LocalParquetRepository(seeded_source)
    raw_df, _ = DataIngestor(test_config, repo).run()
    raw_df.loc[0, "atenciones"] = -10.0

    with pytest.raises(DataValidationError) as exc_info:
        DataValidator(test_config).validate(raw_df)
    assert exc_info.value.report["negative_target_count"] == 1


def test_normalize_text_strips_accents() -> None:
    assert normalize_text("  Áncash  ", strip_accents=True) == "ANCASH"
    assert normalize_text("", strip_accents=True, unknown_label="DESCONOCIDO") == "DESCONOCIDO"
    assert normalize_text(None, strip_accents=True) == "DESCONOCIDO"


def test_preprocessing_unifies_accents_and_drops_incomplete_last_month(
    test_config: AppConfig,
    seeded_source: Path,
) -> None:
    repo = LocalParquetRepository(seeded_source)
    raw_df, _ = DataIngestor(test_config, repo).run()

    # Simular un último mes incompleto (2025-01 con muy pocas atenciones)
    incomplete_row = pd.DataFrame(
        [
            {
                "ano": "2025",
                "mes": "01",
                "region": "LIMA",
                "nivel_eess": "I",
                "atenciones": 5.0,
                "registros_origen": 1,
            }
        ]
    )
    raw_with_partial = pd.concat([raw_df, incomplete_row], ignore_index=True)

    monthly_df, report = Preprocessor(test_config).run(raw_with_partial)

    assert "ÁNCASH" not in set(monthly_df["region"].unique())
    assert "ANCASH" in set(monthly_df["region"].unique())
    assert report.incomplete_last_month_dropped == "2025-01"
    assert pd.Timestamp(monthly_df[PERIOD_COLUMN].max()).strftime("%Y-%m") == "2024-12"
