"""Monitoreo de degradación de desempeño del modelo en ventana reciente."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from sis_mlops import PERIOD_COLUMN
from sis_mlops.logging_config import get_logger
from sis_mlops.persistence.joblib_manager import ModelBundle
from sis_mlops.settings import AppConfig
from sis_mlops.training.evaluator import compute_metrics, is_higher_better

logger = get_logger(__name__)


@dataclass
class PerformanceMonitorReport:
    """Resultado de la comparación de desempeño actual frente a la línea base de entrenamiento."""

    timestamp: str
    primary_metric: str
    baseline_value: float
    current_value: float
    relative_degradation: float
    degraded: bool
    current_metrics: dict[str, float]
    evaluated_rows: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        return path


class ModelPerformanceMonitor:
    """Evalúa si el modelo champion presenta degradación en los meses recientes."""

    def __init__(self, config: AppConfig) -> None:
        self._config = config

    def evaluate(
        self,
        features_df: pd.DataFrame,
        bundle: ModelBundle,
    ) -> PerformanceMonitorReport:
        """Compara la métrica principal en la ventana reciente contra el holdout original."""
        primary = self._config.evaluation.primary_metric
        target_col = self._config.data.columns.monthly_target
        mon = self._config.monitoring

        work = features_df.copy()
        work[PERIOD_COLUMN] = pd.to_datetime(work[PERIOD_COLUMN])
        periods = sorted(work[PERIOD_COLUMN].dropna().unique())
        window = min(mon.current_window_months, len(periods))
        recent = work[work[PERIOD_COLUMN].isin(periods[-window:])].copy()

        feature_names = list(bundle.feature_engineer.feature_names_)
        preds = bundle.model.predict(recent[feature_names])
        current_metrics = compute_metrics(recent[target_col].to_numpy(dtype=float), preds)

        baseline_val = float(bundle.metadata.get("test_metrics", {}).get(primary, 0.0))
        current_val = float(current_metrics[primary])

        if baseline_val == 0.0:
            degradation = 0.0
        elif is_higher_better(primary):
            degradation = (baseline_val - current_val) / max(abs(baseline_val), 1e-9)
        else:
            degradation = (current_val - baseline_val) / max(abs(baseline_val), 1e-9)

        degraded = degradation > mon.max_metric_degradation
        report = PerformanceMonitorReport(
            timestamp=datetime.now(UTC).isoformat(),
            primary_metric=primary,
            baseline_value=round(baseline_val, 6),
            current_value=round(current_val, 6),
            relative_degradation=round(degradation, 6),
            degraded=degraded,
            current_metrics=current_metrics,
            evaluated_rows=len(recent),
        )
        logger.info(
            "Monitoreo de desempeño | %s base=%.4f actual=%.4f degradación=%.2f%% | alerta=%s",
            primary.upper(),
            baseline_val,
            current_val,
            degradation * 100.0,
            degraded,
        )
        return report
