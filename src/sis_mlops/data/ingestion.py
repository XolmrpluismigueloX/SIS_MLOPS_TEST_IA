"""Ingesta escalable de archivos Parquet desde disco local o MinIO.

Implementa los patrones Repository (`DataRepository`, `LocalParquetRepository`,
`MinioParquetRepository`) y Factory (`build_repository`).

Para soportar ~75M filas sin desbordar RAM, proyecta únicamente las columnas necesarias
y pre-agrega por periodo y grupo al leer cada archivo Parquet.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import pandas as pd
import pyarrow.parquet as pq

from sis_mlops.data.minio_client import MinioStorage
from sis_mlops.exceptions import DataSourceError
from sis_mlops.logging_config import get_logger
from sis_mlops.settings import AppConfig, EnvSettings

logger = get_logger(__name__)

RAW_DATASET_FILENAME = "atenciones_raw.parquet"
INGESTION_REPORT_FILENAME = "ingestion_report.json"


# =============================================================================
# Reporte serializable
# =============================================================================


@dataclass
class IngestionReport:
    """Resumen auditable del proceso de ingesta."""

    timestamp: str
    source: str
    files_discovered: int
    files_processed: int
    files_failed: int
    input_rows: int
    invalid_target_rows: int
    output_rows: int
    columns_loaded: list[str]
    aggregated_on_read: bool
    output_path: str
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        return path


# =============================================================================
# Repository (Protocol + implementaciones)
# =============================================================================


class DataRepository(Protocol):
    """Contrato común para leer archivos Parquet independientemente de su origen."""

    source_name: str

    def list_files(self) -> list[str]:
        """Lista los identificadores de archivos Parquet disponibles."""
        ...

    def read_parquet(self, file_id: str, columns: list[str] | None = None) -> pd.DataFrame:
        """Lee un archivo Parquet proyectando opcionalmente sus columnas."""
        ...


class LocalParquetRepository:
    """Repositorio que lee archivos Parquet particionados desde el disco local."""

    source_name: str = "local"

    def __init__(self, base_dir: Path, pattern: str = "**/*.parquet") -> None:
        self._base_dir = base_dir
        self._pattern = pattern

    def list_files(self) -> list[str]:
        if not self._base_dir.exists():
            msg = f"No existe la carpeta de origen local: {self._base_dir}"
            raise DataSourceError(msg)
        files = sorted(
            str(path)
            for path in self._base_dir.glob(self._pattern)
            if path.is_file() and path.suffix.lower() == ".parquet"
        )
        return files

    def read_parquet(self, file_id: str, columns: list[str] | None = None) -> pd.DataFrame:
        path = Path(file_id)
        try:
            schema_cols = pq.read_schema(path).names
            selected = [c for c in columns if c in schema_cols] if columns else None
            return pd.read_parquet(path, columns=selected)
        except Exception as exc:
            msg = f"Error leyendo Parquet local {path}: {exc}"
            raise DataSourceError(msg) from exc


class MinioParquetRepository:
    """Repositorio que lee archivos Parquet particionados desde un bucket MinIO."""

    source_name: str = "minio"

    def __init__(self, storage: MinioStorage, bucket: str, prefix: str) -> None:
        self._storage = storage
        self._bucket = bucket
        self._prefix = prefix

    def list_files(self) -> list[str]:
        return self._storage.list_parquet_objects(self._bucket, self._prefix)

    def read_parquet(self, file_id: str, columns: list[str] | None = None) -> pd.DataFrame:
        buffer = self._storage.read_bytes(self._bucket, file_id)
        try:
            pf = pq.ParquetFile(buffer)
            schema_cols = pf.schema_arrow.names
            selected = [c for c in columns if c in schema_cols] if columns else None
            return pf.read(columns=selected).to_pandas()
        except Exception as exc:
            msg = f"Error leyendo Parquet desde MinIO ({file_id}): {exc}"
            raise DataSourceError(msg) from exc


# =============================================================================
# Factory
# =============================================================================


def build_repository(config: AppConfig, settings: EnvSettings) -> DataRepository:
    """Construye el repositorio de datos según `config.data.source`."""
    if config.data.source == "minio":
        storage = MinioStorage.from_settings(settings)
        return MinioParquetRepository(
            storage=storage,
            bucket=config.data.minio.bucket,
            prefix=config.data.minio.prefix,
        )
    return LocalParquetRepository(
        base_dir=config.paths.source,
        pattern=config.data.local.pattern,
    )


# =============================================================================
# Ingestor
# =============================================================================


class DataIngestor:
    """Orquesta la ingesta escalable con proyección de columnas y pre-agregación."""

    def __init__(self, config: AppConfig, repository: DataRepository) -> None:
        self._config = config
        self._repository = repository

    def _required_columns(self) -> list[str]:
        cols = self._config.data.columns
        required: list[str] = []
        if cols.date_column:
            required.append(cols.date_column)
        else:
            required.extend([cols.year_column, cols.month_column])
        required.extend(cols.group_columns)
        required.append(cols.target_column)
        return list(dict.fromkeys(required))

    def _aggregate_chunk(self, df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
        cols = self._config.data.columns
        key_cols = (
            [cols.date_column, *cols.group_columns]
            if cols.date_column
            else [cols.year_column, cols.month_column, *cols.group_columns]
        )
        missing_keys = [c for c in [*key_cols, cols.target_column] if c not in df.columns]
        if missing_keys:
            msg = f"Faltan columnas requeridas en el archivo Parquet: {missing_keys}"
            raise DataSourceError(msg)

        work = df[[*key_cols, cols.target_column]].copy()
        target_numeric = pd.to_numeric(work[cols.target_column], errors="coerce")
        invalid_count = int(target_numeric.isna().sum())
        work[cols.target_column] = target_numeric
        work = work.dropna(subset=[cols.target_column])

        for col in key_cols:
            work[col] = work[col].astype("string").fillna("")

        count_col = self._config.data.ingestion.count_column
        grouped = work.groupby(key_cols, dropna=False, as_index=False).agg(
            **{
                cols.target_column: (cols.target_column, "sum"),
                count_col: (cols.target_column, "size"),
            }
        )
        return grouped, invalid_count

    def run(self) -> tuple[pd.DataFrame, IngestionReport]:
        """Ejecuta la ingesta, guarda el parquet crudo y su reporte JSON."""
        files = self._repository.list_files()
        if not files:
            msg = (
                f"No se encontraron archivos Parquet en la fuente "
                f"'{self._repository.source_name}'. "
                "Si trabaja en local, ejecute primero: python main.py seed"
            )
            raise DataSourceError(msg)

        selected_cols = (
            self._required_columns() if self._config.data.ingestion.select_columns else None
        )
        aggregate = self._config.data.ingestion.aggregate_on_read
        chunks: list[pd.DataFrame] = []
        errors: list[str] = []
        input_rows = 0
        invalid_target_rows = 0
        files_processed = 0

        for file_id in files:
            try:
                chunk = self._repository.read_parquet(file_id, columns=selected_cols)
                input_rows += len(chunk)
                if aggregate:
                    agg_chunk, inv = self._aggregate_chunk(chunk)
                    invalid_target_rows += inv
                    chunks.append(agg_chunk)
                else:
                    chunks.append(chunk)
                files_processed += 1
            except Exception as exc:
                logger.warning("Error procesando %s: %s", file_id, exc)
                errors.append(f"{file_id}: {exc}")

        if not chunks:
            msg = f"No se pudo ingestar ningún archivo Parquet. Errores: {errors[:3]}"
            raise DataSourceError(msg)

        combined = pd.concat(chunks, ignore_index=True)

        if aggregate:
            cols = self._config.data.columns
            key_cols = (
                [cols.date_column, *cols.group_columns]
                if cols.date_column
                else [cols.year_column, cols.month_column, *cols.group_columns]
            )
            count_col = self._config.data.ingestion.count_column
            combined = combined.groupby(key_cols, dropna=False, as_index=False).agg(
                **{
                    cols.target_column: (cols.target_column, "sum"),
                    count_col: (count_col, "sum"),
                }
            )

        output_path = self._config.paths.raw / RAW_DATASET_FILENAME
        output_path.parent.mkdir(parents=True, exist_ok=True)
        combined.to_parquet(output_path, index=False)

        report = IngestionReport(
            timestamp=datetime.now(UTC).isoformat(),
            source=self._repository.source_name,
            files_discovered=len(files),
            files_processed=files_processed,
            files_failed=len(errors),
            input_rows=input_rows,
            invalid_target_rows=invalid_target_rows,
            output_rows=len(combined),
            columns_loaded=list(combined.columns),
            aggregated_on_read=aggregate,
            output_path=str(output_path),
            errors=errors,
        )
        report_path = self._config.paths.reports / "ingestion" / INGESTION_REPORT_FILENAME
        report.save(report_path)

        logger.info(
            "Ingesta completada: %d archivos, %d filas leídas → %d filas guardadas en %s",
            files_processed,
            input_rows,
            len(combined),
            output_path,
        )
        return combined, report
