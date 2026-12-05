"""Evaluación del modelo, comparación contra baselines y gráficos de desempeño.

Calcula MAE, RMSE, MAPE, sMAPE, WAPE (métrica principal) y R², compara contra
baselines naive (último valor) y seasonal naive (mismo mes año anterior), genera
métricas por serie (`metrics_by_group.csv`) y gráficos PNG en `reports/evaluation/`.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sis_mlops import PERIOD_COLUMN, PREDICTION_COLUMN
from sis_mlops.logging_config import get_logger
from sis_mlops.settings import AppConfig

logger = get_logger(__name__)

EVALUATION_REPORT_FILENAME = "evaluation_report.json"
METRICS_BY_GROUP_FILENAME = "metrics_by_group.csv"


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Calcula las métricas de regresión para series de tiempo."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    abs_err = np.abs(yt - yp)

    mae = float(np.mean(abs_err)) if len(yt) else 0.0
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2))) if len(yt) else 0.0

    nonzero = yt != 0
    mape = float(np.mean(abs_err[nonzero] / np.abs(yt[nonzero]))) if np.any(nonzero) else 0.0

    denom_smape = np.abs(yt) + np.abs(yp)
    valid_smape = denom_smape > 0
    smape = (
        float(np.mean(2.0 * abs_err[valid_smape] / denom_smape[valid_smape]))
        if np.any(valid_smape)
        else 0.0
    )

    total_abs_true = float(np.sum(np.abs(yt)))
    wape = float(np.sum(abs_err) / total_abs_true) if total_abs_true > 0 else 0.0

    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2)) if len(yt) else 0.0
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0

    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "mape": round(mape, 6),
        "smape": round(smape, 6),
        "wape": round(wape, 6),
        "r2": round(r2, 6),
    }


def is_higher_better(metric_name: str) -> bool:
    """Indica si una métrica mejora al crecer (solo `r2`)."""
    return metric_name.lower() == "r2"


@dataclass
class EvaluationReport:
    """Resultado completo de la evaluación sobre el conjunto holdout de prueba."""

    timestamp: str
    primary_metric: str
    model_metrics: dict[str, float]
    baselines: dict[str, dict[str, float]]
    improvement_vs_best_baseline: float
    group_metrics_path: str
    charts: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        return path


class ModelEvaluator:
    """Evalúa predicciones holdout contra baselines y produce reportes y gráficos."""

    def __init__(self, config: AppConfig) -> None:
        self._config = config

    def evaluate(  # noqa: PLR0915
        self,
        holdout_df: pd.DataFrame,
        feature_importances: dict[str, float] | None = None,
    ) -> EvaluationReport:
        """Evalúa el holdout, calcula baselines, métricas por grupo y genera gráficos."""
        cols = self._config.data.columns
        target_col = cols.monthly_target
        group_cols = cols.group_columns
        primary = self._config.evaluation.primary_metric

        eval_dir = self._config.paths.reports / "evaluation"
        eval_dir.mkdir(parents=True, exist_ok=True)

        y_true = holdout_df[target_col].to_numpy(dtype=float)
        y_pred = holdout_df[PREDICTION_COLUMN].to_numpy(dtype=float)
        model_metrics = compute_metrics(y_true, y_pred)

        # Baselines obligatorios: naive (lag_1) y seasonal naive (lag_12)
        baselines: dict[str, dict[str, float]] = {}
        if "lag_1" in holdout_df.columns:
            naive_pred = holdout_df["lag_1"].fillna(0.0).to_numpy(dtype=float)
            baselines["naive"] = compute_metrics(y_true, naive_pred)
        if "lag_12" in holdout_df.columns:
            fallback = holdout_df["lag_1"] if "lag_1" in holdout_df.columns else 0.0
            snaive_pred = holdout_df["lag_12"].fillna(fallback).fillna(0.0).to_numpy(dtype=float)
            baselines["seasonal_naive"] = compute_metrics(y_true, snaive_pred)

        improvement = 0.0
        if baselines:
            if is_higher_better(primary):
                best_base = max(m[primary] for m in baselines.values())
                improvement = round(model_metrics[primary] - best_base, 6)
            else:
                best_base = min(m[primary] for m in baselines.values())
                if best_base > 0:
                    improvement = round((best_base - model_metrics[primary]) / best_base, 6)

        # Métricas por grupo
        group_rows: list[dict[str, Any]] = []
        for keys, grp in holdout_df.groupby(group_cols):
            key_tuple = keys if isinstance(keys, tuple) else (keys,)
            row: dict[str, Any] = dict(zip(group_cols, key_tuple, strict=False))
            row["n_obs"] = len(grp)
            row["total_real"] = round(float(grp[target_col].sum()), 2)
            row.update(
                compute_metrics(
                    grp[target_col].to_numpy(dtype=float),
                    grp[PREDICTION_COLUMN].to_numpy(dtype=float),
                )
            )
            group_rows.append(row)

        group_df = pd.DataFrame(group_rows).sort_values(
            primary, ascending=not is_higher_better(primary)
        )
        group_metrics_path = eval_dir / METRICS_BY_GROUP_FILENAME
        group_df.to_csv(group_metrics_path, index=False, encoding="utf-8")

        charts: list[str] = []

        # Gráfico 1: Real vs Predicho agregado por periodo
        agg = (
            holdout_df.assign(**{PERIOD_COLUMN: pd.to_datetime(holdout_df[PERIOD_COLUMN])})
            .groupby(PERIOD_COLUMN)[[target_col, PREDICTION_COLUMN]]
            .sum()
            .sort_index()
        )
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(agg.index, agg[target_col], marker="o", label="Real")
        ax.plot(agg.index, agg[PREDICTION_COLUMN], marker="s", linestyle="--", label="Predicho")
        ax.set_title(f"Real vs Predicho en Test ({primary.upper()} = {model_metrics[primary]:.4f})")
        ax.set_xlabel("Periodo")
        ax.set_ylabel("Atenciones totales")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        chart_1 = eval_dir / "real_vs_predicho.png"
        fig.savefig(chart_1, dpi=120)
        plt.close(fig)
        charts.append(str(chart_1))

        # Gráfico 2: Importancia de variables
        if feature_importances:
            top_imp = sorted(feature_importances.items(), key=lambda x: x[1], reverse=True)[:15]
            names = [k for k, _ in reversed(top_imp)]
            vals = [v for _, v in reversed(top_imp)]
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.barh(names, vals)
            ax.set_title("Top 15 variables más importantes")
            ax.set_xlabel("Importancia")
            ax.grid(axis="x", alpha=0.3)
            fig.tight_layout()
            chart_2 = eval_dir / "importancia_variables.png"
            fig.savefig(chart_2, dpi=120)
            plt.close(fig)
            charts.append(str(chart_2))

        report = EvaluationReport(
            timestamp=datetime.now(UTC).isoformat(),
            primary_metric=primary,
            model_metrics=model_metrics,
            baselines=baselines,
            improvement_vs_best_baseline=improvement,
            group_metrics_path=str(group_metrics_path),
            charts=charts,
        )
        report.save(eval_dir / EVALUATION_REPORT_FILENAME)

        logger.info(
            "Evaluación completada | %s=%.4f | R²=%.4f | mejora vs mejor baseline=%.2f%%",
            primary.upper(),
            model_metrics[primary],
            model_metrics["r2"],
            improvement * 100.0,
        )
        return report
