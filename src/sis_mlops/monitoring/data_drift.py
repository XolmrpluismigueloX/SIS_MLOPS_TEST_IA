"""Detección de drift de datos mediante PSI (Population Stability Index) y test KS."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from sis_mlops import PERIOD_COLUMN
from sis_mlops.logging_config import get_logger
from sis_mlops.settings import AppConfig

logger = get_logger(__name__)


def compute_psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Calcula el Population Stability Index (PSI) entre dos distribuciones numéricas."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if len(ref) < 2 or len(cur) < 2:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 3:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf
    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    eps = 1e-6
    ref_pct = np.clip(ref_counts / max(len(ref), 1), eps, None)
    cur_pct = np.clip(cur_counts / max(len(cur), 1), eps, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


@dataclass
class DataDriftReport:
    """Reporte de drift por variable y decisión global."""

    timestamp: str
    reference_rows: int
    current_rows: int
    features_evaluated: int
    drifted_features: list[str]
    drift_share: float
    drift_detected: bool
    feature_details: dict[str, dict[str, float | bool]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        return path


class DataDriftMonitor:
    """Compara la ventana reciente contra el histórico de referencia (PSI + KS)."""

    def __init__(self, config: AppConfig) -> None:
        self._config = config

    def evaluate(
        self,
        features_df: pd.DataFrame,
        feature_names: list[str],
    ) -> DataDriftReport:
        """Evalúa drift en las variables numéricas del modelo."""
        mon = self._config.monitoring
        work = features_df.copy()
        work[PERIOD_COLUMN] = pd.to_datetime(work[PERIOD_COLUMN])
        periods = sorted(work[PERIOD_COLUMN].dropna().unique())

        window = min(mon.current_window_months, max(1, len(periods) // 3))
        current_periods = periods[-window:]
        reference_periods = periods[:-window]

        ref_df = work[work[PERIOD_COLUMN].isin(reference_periods)]
        cur_df = work[work[PERIOD_COLUMN].isin(current_periods)]

        numeric_features = [
            col
            for col in feature_names
            if col in work.columns and pd.api.types.is_numeric_dtype(work[col])
        ]

        details: dict[str, dict[str, float | bool]] = {}
        drifted: list[str] = []

        for col in numeric_features:
            ref_vals = ref_df[col].dropna().to_numpy(dtype=float)
            cur_vals = cur_df[col].dropna().to_numpy(dtype=float)
            psi = compute_psi(ref_vals, cur_vals)
            if len(ref_vals) >= 2 and len(cur_vals) >= 2:
                ks_res = ks_2samp(ref_vals, cur_vals)
                ks_stat = float(ks_res.statistic)
                ks_p = float(ks_res.pvalue)
            else:
                ks_stat, ks_p = 0.0, 1.0

            is_drifted = (psi >= mon.psi_threshold) and (ks_p < mon.ks_pvalue_threshold)
            if is_drifted:
                drifted.append(col)
            details[col] = {
                "psi": round(psi, 6),
                "ks_statistic": round(ks_stat, 6),
                "ks_pvalue": round(ks_p, 6),
                "drifted": is_drifted,
            }

        evaluated = len(numeric_features)
        drift_share = (len(drifted) / evaluated) if evaluated > 0 else 0.0
        drift_detected = drift_share >= mon.drift_share_threshold

        report = DataDriftReport(
            timestamp=datetime.now(UTC).isoformat(),
            reference_rows=len(ref_df),
            current_rows=len(cur_df),
            features_evaluated=evaluated,
            drifted_features=drifted,
            drift_share=round(drift_share, 6),
            drift_detected=drift_detected,
            feature_details=details,
        )
        logger.info(
            "Monitoreo de drift: %d/%d variables con drift (%.1f%%) | alerta=%s",
            len(drifted),
            evaluated,
            drift_share * 100.0,
            drift_detected,
        )
        return report
