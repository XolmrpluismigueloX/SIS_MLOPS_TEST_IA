"""Validación de calidad de datos con reporte JSON auditable.

Verifica columnas requeridas, volumen mínimo, proporción de nulos, validez numérica
y signo del objetivo, duplicados, cobertura por grupo y continuidad temporal.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from sis_mlops.exceptions import DataValidationError
from sis_mlops.logging_config import get_logger
from sis_mlops.settings import AppConfig

logger = get_logger(__name__)

VALIDATION_REPORT_FILENAME = "validation_report.json"


@dataclass
class ValidationReport:
    """Resultado estructurado de las reglas de calidad de datos."""

    timestamp: str
    passed: bool
    row_count: int
    month_count: int
    min_period: str | None
    max_period: str | None
    missing_months: list[str]
    null_ratios: dict[str, float]
    duplicate_ratio: float
    invalid_target_count: int
    negative_target_count: int
    group_coverage: dict[str, int]
    checks: dict[str, bool] = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        return path


class DataValidator:
    """Validador de reglas de calidad sobre el dataset ingestado."""

    def __init__(self, config: AppConfig) -> None:
        self._config = config

    def _build_periods(self, df: pd.DataFrame) -> pd.Series:
        cols = self._config.data.columns
        if cols.date_column and cols.date_column in df.columns:
            parsed = pd.to_datetime(df[cols.date_column], errors="coerce")
            return parsed.dt.to_period("M").dt.to_timestamp()

        year_s = df[cols.year_column].astype(str).str.strip()
        month_s = df[cols.month_column].astype(str).str.strip().str.zfill(2)
        return pd.to_datetime(year_s + "-" + month_s + "-01", format="%Y-%m-%d", errors="coerce")

    def validate(self, df: pd.DataFrame) -> ValidationReport:  # noqa: PLR0912, PLR0915
        """Ejecuta las validaciones configuradas, guarda el reporte y falla si `fail_on_error`."""
        cols = self._config.data.columns
        rules = self._config.data.validation

        required = (
            [cols.date_column, *cols.group_columns, cols.target_column]
            if cols.date_column
            else [cols.year_column, cols.month_column, *cols.group_columns, cols.target_column]
        )
        missing_cols = [c for c in required if c not in df.columns]

        checks: dict[str, bool] = {}
        failures: list[str] = []

        checks["required_columns"] = len(missing_cols) == 0
        if missing_cols:
            failures.append(f"Faltan columnas requeridas: {missing_cols}")

        row_count = len(df)
        checks["min_rows"] = row_count >= rules.min_rows
        if not checks["min_rows"]:
            failures.append(f"Filas insuficientes: {row_count} < {rules.min_rows}")

        null_ratios: dict[str, float] = {}
        for col in [c for c in required if c in df.columns]:
            series = df[col]
            is_empty = series.isna() | (series.astype(str).str.strip() == "")
            ratio = float(is_empty.mean()) if row_count > 0 else 1.0
            null_ratios[col] = round(ratio, 6)
            if ratio > rules.max_null_ratio:
                failures.append(
                    f"Columna '{col}' supera el máximo de nulos/vacíos: "
                    f"{ratio:.2%} > {rules.max_null_ratio:.2%}"
                )
        checks["null_ratios"] = all(r <= rules.max_null_ratio for r in null_ratios.values())

        invalid_target_count = 0
        negative_target_count = 0
        if cols.target_column in df.columns:
            target_num = pd.to_numeric(df[cols.target_column], errors="coerce")
            invalid_target_count = int(target_num.isna().sum())
            negative_target_count = int((target_num < 0).sum())
            checks["target_numeric"] = invalid_target_count == 0
            if invalid_target_count > 0:
                failures.append(
                    f"Valores no numéricos en '{cols.target_column}': {invalid_target_count}"
                )
            if not rules.allow_negative_target:
                checks["target_non_negative"] = negative_target_count == 0
                if negative_target_count > 0:
                    failures.append(
                        f"Valores negativos en '{cols.target_column}': {negative_target_count}"
                    )
            else:
                checks["target_non_negative"] = True
        else:
            checks["target_numeric"] = False
            checks["target_non_negative"] = False

        key_cols = [c for c in required if c != cols.target_column and c in df.columns]
        duplicate_ratio = (
            float(df.duplicated(subset=key_cols).mean()) if row_count > 0 and key_cols else 0.0
        )
        checks["duplicate_ratio"] = duplicate_ratio <= rules.max_duplicate_ratio
        if not checks["duplicate_ratio"]:
            failures.append(
                f"Proporción de duplicados supera el umbral: "
                f"{duplicate_ratio:.2%} > {rules.max_duplicate_ratio:.2%}"
            )

        month_count = 0
        min_period: str | None = None
        max_period: str | None = None
        missing_months: list[str] = []
        if not missing_cols and row_count > 0:
            periods = self._build_periods(df).dropna()
            unique_periods = sorted(periods.unique())
            month_count = len(unique_periods)
            if unique_periods:
                min_ts = pd.Timestamp(unique_periods[0])
                max_ts = pd.Timestamp(unique_periods[-1])
                min_period = min_ts.strftime("%Y-%m")
                max_period = max_ts.strftime("%Y-%m")
                expected_range = pd.date_range(start=min_ts, end=max_ts, freq="MS")
                present_set = {pd.Timestamp(p) for p in unique_periods}
                missing_months = [
                    ts.strftime("%Y-%m") for ts in expected_range if ts not in present_set
                ]

        checks["min_months"] = month_count >= rules.min_months
        if not checks["min_months"]:
            failures.append(f"Meses insuficientes: {month_count} < {rules.min_months}")

        checks["temporal_continuity"] = len(missing_months) == 0
        if missing_months:
            logger.warning("Se detectaron meses faltantes en la serie global: %s", missing_months)

        group_coverage = {
            col: int(df[col].nunique(dropna=True))
            for col in cols.group_columns
            if col in df.columns
        }

        passed = len(failures) == 0
        report = ValidationReport(
            timestamp=datetime.now(UTC).isoformat(),
            passed=passed,
            row_count=row_count,
            month_count=month_count,
            min_period=min_period,
            max_period=max_period,
            missing_months=missing_months,
            null_ratios=null_ratios,
            duplicate_ratio=round(duplicate_ratio, 6),
            invalid_target_count=invalid_target_count,
            negative_target_count=negative_target_count,
            group_coverage=group_coverage,
            checks=checks,
            failures=failures,
        )

        report_path = self._config.paths.reports / "validation" / VALIDATION_REPORT_FILENAME
        report.save(report_path)

        if not passed:
            logger.error("Validación de datos fallida (%d errores): %s", len(failures), failures)
            if rules.fail_on_error:
                msg = "Validación de calidad fallida: " + "; ".join(failures)
                raise DataValidationError(msg, report=report.to_dict())
        else:
            logger.info(
                "Validación aprobada: %d filas, %d meses (%s a %s).",
                row_count,
                month_count,
                min_period,
                max_period,
            )

        return report
