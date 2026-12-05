"""Inferencia recursiva multi-mes usando el modelo `champion` registrado.

Cada predicción mensual retroalimenta los lags y ventanas móviles del mes siguiente.
Aplica `inference.exclude_values` para omitir en la publicación series ruidosas usadas
solo durante el entrenamiento (p. ej. `nivel_eess = "0"`).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sis_mlops import FORECAST_COLUMN, PERIOD_COLUMN
from sis_mlops.data.preprocessing import normalize_text
from sis_mlops.exceptions import DataValidationError
from sis_mlops.logging_config import get_logger
from sis_mlops.persistence.joblib_manager import ModelBundle
from sis_mlops.persistence.model_registry import LocalModelRegistry
from sis_mlops.settings import AppConfig

logger = get_logger(__name__)


@dataclass
class PredictionReport:
    """Resumen de una ejecución de inferencia batch."""

    timestamp: str
    horizon: int
    model_version: int | None
    algorithm: str
    series_predicted: int
    rows_predicted: int
    first_forecast_period: str
    last_forecast_period: str
    csv_path: str
    parquet_path: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        return path


class Predictor:
    """Ejecuta pronósticos recursivos multi-paso a partir del histórico mensual."""

    def __init__(
        self,
        config: AppConfig,
        bundle: ModelBundle | None = None,
        model_version: int | None = None,
    ) -> None:
        self._config = config
        if bundle is None:
            registry = LocalModelRegistry(config.paths.models)
            bundle, model_version = registry.load_champion_bundle()
        self.bundle = bundle
        self.model_version = model_version

    def _apply_exclusions(self, df: pd.DataFrame) -> pd.DataFrame:
        work = df.copy()
        for col, excluded in self._config.inference.exclude_values.items():
            if col in work.columns and excluded:
                norm_excl = {
                    normalize_text(v, strip_accents=self._config.preprocessing.strip_accents)
                    for v in excluded
                }
                work = work[~work[col].astype(str).isin(norm_excl)]
        return work.reset_index(drop=True)

    def predict(  # noqa: PLR0915
        self,
        history_df: pd.DataFrame,
        horizon: int | None = None,
        region: str | None = None,
        nivel_eess: str | None = None,
        save_outputs: bool = True,
    ) -> tuple[pd.DataFrame, PredictionReport | None]:
        """Genera el pronóstico recursivo para `horizon` meses futuros."""
        steps = horizon if horizon is not None else self._config.inference.default_horizon
        if steps < 1 or steps > self._config.inference.max_horizon:
            msg = (
                f"Horizonte inválido ({steps}). Debe estar entre 1 y "
                f"{self._config.inference.max_horizon}."
            )
            raise DataValidationError(msg)

        cols = self._config.data.columns
        group_cols = cols.group_columns
        target_col = cols.monthly_target

        history = history_df[[*group_cols, PERIOD_COLUMN, target_col]].copy()
        history[PERIOD_COLUMN] = pd.to_datetime(history[PERIOD_COLUMN])
        history = history.sort_values([*group_cols, PERIOD_COLUMN]).reset_index(drop=True)

        if history.empty:
            msg = "El histórico mensual está vacío; no es posible generar pronósticos."
            raise DataValidationError(msg)

        last_period = pd.Timestamp(history[PERIOD_COLUMN].max())
        unique_groups = history[group_cols].drop_duplicates().reset_index(drop=True)

        fe = self.bundle.feature_engineer
        model = self.bundle.model
        feature_names = list(fe.feature_names_)

        forecast_frames: list[pd.DataFrame] = []
        working_history = history.copy()

        for step in range(1, steps + 1):
            next_period = last_period + pd.DateOffset(months=step)
            future_rows = unique_groups.copy()
            future_rows[PERIOD_COLUMN] = next_period
            future_rows[target_col] = np.nan

            combined = pd.concat([working_history, future_rows], ignore_index=True)
            transformed = fe.transform(combined, drop_warmup=False)
            step_rows = transformed[transformed[PERIOD_COLUMN] == next_period].copy()

            preds = np.clip(model.predict(step_rows[feature_names]), 0.0, None)
            step_rows[FORECAST_COLUMN] = np.round(preds, 2)
            step_rows[target_col] = preds

            forecast_frames.append(step_rows[[*group_cols, PERIOD_COLUMN, FORECAST_COLUMN]].copy())
            working_history = pd.concat(
                [working_history, step_rows[[*group_cols, PERIOD_COLUMN, target_col]]],
                ignore_index=True,
            )

        forecasts = pd.concat(forecast_frames, ignore_index=True)
        forecasts = self._apply_exclusions(forecasts)

        if region is not None and "region" in forecasts.columns:
            norm_reg = normalize_text(
                region, strip_accents=self._config.preprocessing.strip_accents
            )
            forecasts = forecasts[forecasts["region"] == norm_reg]
        if nivel_eess is not None and "nivel_eess" in forecasts.columns:
            norm_lvl = normalize_text(
                nivel_eess, strip_accents=self._config.preprocessing.strip_accents
            )
            forecasts = forecasts[forecasts["nivel_eess"] == norm_lvl]

        forecasts = forecasts.sort_values([*group_cols, PERIOD_COLUMN]).reset_index(drop=True)

        report: PredictionReport | None = None
        if save_outputs:
            out_dir = self._config.paths.reports / "inference"
            out_dir.mkdir(parents=True, exist_ok=True)
            first_p = (
                pd.Timestamp(forecasts[PERIOD_COLUMN].min()) if not forecasts.empty else last_period
            )
            last_p = (
                pd.Timestamp(forecasts[PERIOD_COLUMN].max()) if not forecasts.empty else last_period
            )
            stem = f"forecast_{first_p.strftime('%Y%m')}_h{steps}"
            csv_path = out_dir / f"{stem}.csv"
            parquet_path = out_dir / f"{stem}.parquet"

            export_df = forecasts.copy()
            export_df[PERIOD_COLUMN] = pd.to_datetime(export_df[PERIOD_COLUMN]).dt.strftime("%Y-%m")
            export_df.to_csv(csv_path, index=False, encoding="utf-8")
            forecasts.to_parquet(parquet_path, index=False)

            report = PredictionReport(
                timestamp=datetime.now(UTC).isoformat(),
                horizon=steps,
                model_version=self.model_version,
                algorithm=str(self.bundle.metadata.get("algorithm", "unknown")),
                series_predicted=int(forecasts[group_cols].drop_duplicates().shape[0])
                if not forecasts.empty
                else 0,
                rows_predicted=len(forecasts),
                first_forecast_period=first_p.strftime("%Y-%m"),
                last_forecast_period=last_p.strftime("%Y-%m"),
                csv_path=str(csv_path),
                parquet_path=str(parquet_path),
            )
            report.save(out_dir / "inference_report.json")
            logger.info(
                "Inferencia completada: %d filas pronosticadas (%s a %s) guardadas en %s",
                len(forecasts),
                report.first_forecast_period,
                report.last_forecast_period,
                csv_path,
            )

        return forecasts, report
