"""Preprocesamiento de series mensuales de atenciones del SIS.

Normaliza texto y tildes, descarta registros inválidos (y los reporta), agrega a nivel
mensual por grupo (`region × nivel_eess`), completa meses vacíos con 0, detecta y descarta
el último mes incompleto y recorta outliers por serie mediante IQR configurable.
"""

from __future__ import annotations

import json
import unicodedata
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sis_mlops import PERIOD_COLUMN
from sis_mlops.logging_config import get_logger
from sis_mlops.settings import AppConfig

logger = get_logger(__name__)

INTERIM_DATASET_FILENAME = "atenciones_mensual.parquet"
PREPROCESSING_REPORT_FILENAME = "preprocessing_report.json"


def normalize_text(
    value: Any, strip_accents: bool = True, unknown_label: str = "DESCONOCIDO"
) -> str:
    """Normaliza un texto: recorta espacios, mayúsculas y opcionalmente elimina tildes."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return unknown_label
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null", "<na>"}:
        return unknown_label
    text = " ".join(text.split()).upper()
    if strip_accents:
        normalized = unicodedata.normalize("NFKD", text)
        text = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    return text or unknown_label


@dataclass
class PreprocessingReport:
    """Resumen auditable de las transformaciones de preprocesamiento."""

    timestamp: str
    input_rows: int
    invalid_period_rows: int
    invalid_target_rows: int
    negative_target_rows: int
    excluded_rows: int
    duplicates_dropped: int
    incomplete_last_month_dropped: str | None
    filled_missing_months: int
    outliers_clipped: int
    output_rows: int
    series_count: int
    min_period: str | None
    max_period: str | None
    output_path: str
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        return path


class Preprocessor:
    """Construye el panel mensual limpio a partir de los datos crudos."""

    def __init__(self, config: AppConfig) -> None:
        self._config = config

    def _parse_period(self, df: pd.DataFrame) -> pd.Series:
        cols = self._config.data.columns
        if cols.date_column and cols.date_column in df.columns:
            return (
                pd.to_datetime(df[cols.date_column], errors="coerce")
                .dt.to_period("M")
                .dt.to_timestamp()
            )
        year_s = df[cols.year_column].astype(str).str.strip()
        month_s = df[cols.month_column].astype(str).str.strip().str.zfill(2)
        return pd.to_datetime(year_s + "-" + month_s + "-01", format="%Y-%m-%d", errors="coerce")

    def _fill_missing_months(self, monthly: pd.DataFrame) -> tuple[pd.DataFrame, int]:
        cols = self._config.data.columns
        group_cols = cols.group_columns
        target_col = cols.monthly_target

        min_p = monthly[PERIOD_COLUMN].min()
        max_p = monthly[PERIOD_COLUMN].max()
        all_periods = pd.date_range(start=min_p, end=max_p, freq="MS")

        unique_groups = monthly[group_cols].drop_duplicates()
        grid = unique_groups.merge(
            pd.DataFrame({PERIOD_COLUMN: all_periods}),
            how="cross",
        )
        merged = grid.merge(monthly, on=[*group_cols, PERIOD_COLUMN], how="left")
        filled_count = int(merged[target_col].isna().sum())
        merged[target_col] = merged[target_col].fillna(0.0)
        return merged, filled_count

    def _clip_outliers(self, monthly: pd.DataFrame) -> tuple[pd.DataFrame, int]:
        cfg = self._config.preprocessing.outliers
        if cfg.method == "none":
            return monthly, 0

        cols = self._config.data.columns
        group_cols = cols.group_columns
        target_col = cols.monthly_target
        work = monthly.copy()
        clipped_total = 0

        for _, idx in work.groupby(group_cols).groups.items():
            values = work.loc[idx, target_col]
            q1 = float(values.quantile(0.25))
            q3 = float(values.quantile(0.75))
            iqr = q3 - q1
            if iqr <= 0:
                continue
            lower = max(0.0, q1 - cfg.factor * iqr)
            upper = q3 + cfg.factor * iqr
            clipped = values.clip(lower=lower, upper=upper)
            clipped_total += int((clipped != values).sum())
            work.loc[idx, target_col] = clipped

        return work, clipped_total

    def run(self, df: pd.DataFrame) -> tuple[pd.DataFrame, PreprocessingReport]:  # noqa: PLR0915
        """Ejecuta el preprocesamiento completo y guarda el panel mensual y su reporte."""
        cols = self._config.data.columns
        prep = self._config.preprocessing
        target_in = cols.target_column
        target_out = cols.monthly_target
        group_cols = cols.group_columns

        work = df.copy()
        input_rows = len(work)
        notes: list[str] = []

        # 1. Construir periodo
        work[PERIOD_COLUMN] = self._parse_period(work)
        invalid_period_rows = int(work[PERIOD_COLUMN].isna().sum())
        work = work.dropna(subset=[PERIOD_COLUMN])

        # 2. Normalizar columnas categóricas / de grupo
        for col in group_cols:
            work[col] = work[col].map(
                lambda v: normalize_text(
                    v,
                    strip_accents=prep.strip_accents,
                    unknown_label=prep.unknown_label,
                )
            )

        # 3. Convertir objetivo a numérico y descartar inválidos / negativos
        work[target_in] = pd.to_numeric(work[target_in], errors="coerce")
        invalid_target_rows = int(work[target_in].isna().sum())
        work = work.dropna(subset=[target_in])

        negative_target_rows = int((work[target_in] < 0).sum())
        if negative_target_rows > 0:
            work = work[work[target_in] >= 0]

        # 4. Excluir valores configurados (si existen)
        excluded_rows = 0
        for col, values in prep.exclude_values.items():
            if col in work.columns and values:
                norm_values = {
                    normalize_text(
                        v, strip_accents=prep.strip_accents, unknown_label=prep.unknown_label
                    )
                    for v in values
                }
                mask = work[col].isin(norm_values)
                excluded_rows += int(mask.sum())
                work = work[~mask]

        # 5. Eliminar duplicados exactos si corresponde
        duplicates_dropped = 0
        if prep.drop_duplicates:
            before = len(work)
            work = work.drop_duplicates()
            duplicates_dropped = before - len(work)

        # 6. Agregar mensualmente por serie
        monthly = (
            work.groupby([*group_cols, PERIOD_COLUMN], as_index=False)[target_in]
            .sum()
            .rename(columns={target_in: target_out})
        )

        # 7. Detectar último mes incompleto
        incomplete_dropped: str | None = None
        if prep.drop_incomplete_last_month and not monthly.empty:
            totals_by_month = monthly.groupby(PERIOD_COLUMN)[target_out].sum().sort_index()
            if len(totals_by_month) >= 4:
                last_period = totals_by_month.index[-1]
                last_total = float(totals_by_month.iloc[-1])
                recent_median = float(totals_by_month.iloc[-7:-1].median())
                if recent_median > 0 and last_total < prep.incomplete_month_ratio * recent_median:
                    incomplete_dropped = pd.Timestamp(last_period).strftime("%Y-%m")
                    monthly = monthly[monthly[PERIOD_COLUMN] < last_period].copy()
                    notes.append(
                        f"Se descartó el último mes incompleto {incomplete_dropped} "
                        f"({last_total:.0f} < {prep.incomplete_month_ratio:.0%} "
                        f"de mediana {recent_median:.0f})."
                    )
                    logger.warning("%s", notes[-1])

        # 8. Completar meses vacíos con 0
        filled_missing = 0
        if prep.fill_missing_months and not monthly.empty:
            monthly, filled_missing = self._fill_missing_months(monthly)

        # 9. Recortar outliers por serie (IQR)
        outliers_clipped = 0
        if not monthly.empty:
            monthly, outliers_clipped = self._clip_outliers(monthly)

        monthly = monthly.sort_values([*group_cols, PERIOD_COLUMN]).reset_index(drop=True)

        output_path = self._config.paths.interim / INTERIM_DATASET_FILENAME
        output_path.parent.mkdir(parents=True, exist_ok=True)
        monthly.to_parquet(output_path, index=False)

        series_count = (
            int(monthly[group_cols].drop_duplicates().shape[0]) if not monthly.empty else 0
        )
        min_period = (
            pd.Timestamp(monthly[PERIOD_COLUMN].min()).strftime("%Y-%m")
            if not monthly.empty
            else None
        )
        max_period = (
            pd.Timestamp(monthly[PERIOD_COLUMN].max()).strftime("%Y-%m")
            if not monthly.empty
            else None
        )

        report = PreprocessingReport(
            timestamp=datetime.now(UTC).isoformat(),
            input_rows=input_rows,
            invalid_period_rows=invalid_period_rows,
            invalid_target_rows=invalid_target_rows,
            negative_target_rows=negative_target_rows,
            excluded_rows=excluded_rows,
            duplicates_dropped=duplicates_dropped,
            incomplete_last_month_dropped=incomplete_dropped,
            filled_missing_months=filled_missing,
            outliers_clipped=outliers_clipped,
            output_rows=len(monthly),
            series_count=series_count,
            min_period=min_period,
            max_period=max_period,
            output_path=str(output_path),
            notes=notes,
        )
        report_path = self._config.paths.reports / "preprocessing" / PREPROCESSING_REPORT_FILENAME
        report.save(report_path)

        logger.info(
            "Preprocesamiento completado: %d filas → %d filas mensuales (%d series, %s a %s).",
            input_rows,
            len(monthly),
            series_count,
            min_period,
            max_period,
        )
        return monthly, report
