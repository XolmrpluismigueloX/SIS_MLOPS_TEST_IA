"""Análisis Exploratorio de Datos (EDA) reproducible.

Genera un resumen JSON, un reporte en Markdown y gráficos PNG en `reports/eda/`.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sis_mlops import PERIOD_COLUMN
from sis_mlops.logging_config import get_logger
from sis_mlops.settings import AppConfig

logger = get_logger(__name__)

EDA_REPORT_JSON = "eda_report.json"
EDA_REPORT_MD = "eda_report.md"


@dataclass
class EdaReport:
    """Resumen estadístico y rutas de artefactos del EDA."""

    timestamp: str
    row_count: int
    series_count: int
    month_count: int
    min_period: str | None
    max_period: str | None
    total_target: float
    mean_monthly_series: float
    median_monthly_series: float
    zero_share: float
    top_regions: dict[str, float]
    by_level: dict[str, float]
    charts: list[str]
    markdown_path: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        return path


class EdaGenerator:
    """Genera reportes y gráficos exploratorios sobre el panel mensual."""

    def __init__(self, config: AppConfig) -> None:
        self._config = config

    def run(self, df: pd.DataFrame) -> EdaReport:  # noqa: PLR0915
        """Produce el resumen JSON, reporte Markdown y gráficos PNG en `reports/eda/`."""
        cols = self._config.data.columns
        target = cols.monthly_target
        group_cols = cols.group_columns
        eda_dir = self._config.paths.reports / "eda"
        eda_dir.mkdir(parents=True, exist_ok=True)

        work = df.copy()
        work[PERIOD_COLUMN] = pd.to_datetime(work[PERIOD_COLUMN])
        charts: list[str] = []

        # 1. Tendencia mensual total
        monthly_total = work.groupby(PERIOD_COLUMN)[target].sum().sort_index()
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(monthly_total.index, monthly_total.values, marker="o", linewidth=1.8)
        ax.set_title("Tendencia mensual de atenciones SIS")
        ax.set_xlabel("Periodo")
        ax.set_ylabel("Atenciones")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        chart_1 = eda_dir / "01_tendencia_mensual.png"
        fig.savefig(chart_1, dpi=120)
        plt.close(fig)
        charts.append(str(chart_1))

        # 2. Estacionalidad por mes calendario
        seasonal = (
            work.assign(mes_num=work[PERIOD_COLUMN].dt.month).groupby("mes_num")[target].mean()
        )
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(seasonal.index.astype(str), seasonal.values)
        ax.set_title("Estacionalidad promedio por mes del año")
        ax.set_xlabel("Mes")
        ax.set_ylabel("Atenciones promedio por serie")
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        chart_2 = eda_dir / "02_estacionalidad.png"
        fig.savefig(chart_2, dpi=120)
        plt.close(fig)
        charts.append(str(chart_2))

        # 3. Top regiones
        top_regions: dict[str, float] = {}
        if "region" in work.columns:
            reg = work.groupby("region")[target].sum().sort_values(ascending=False).head(10)
            top_regions = {str(k): round(float(v), 2) for k, v in reg.items()}
            fig, ax = plt.subplots(figsize=(9, 4.5))
            reg.sort_values().plot(kind="barh", ax=ax)
            ax.set_title("Top regiones por volumen acumulado de atenciones")
            ax.set_xlabel("Atenciones acumuladas")
            ax.grid(axis="x", alpha=0.3)
            fig.tight_layout()
            chart_3 = eda_dir / "03_top_regiones.png"
            fig.savefig(chart_3, dpi=120)
            plt.close(fig)
            charts.append(str(chart_3))

        # 4. Distribución por nivel de establecimiento
        by_level: dict[str, float] = {}
        if "nivel_eess" in work.columns:
            lvl = work.groupby("nivel_eess")[target].sum().sort_values(ascending=False)
            by_level = {str(k): round(float(v), 2) for k, v in lvl.items()}
            fig, ax = plt.subplots(figsize=(7, 4))
            lvl.plot(kind="bar", ax=ax)
            ax.set_title("Atenciones acumuladas por nivel de establecimiento")
            ax.set_xlabel("Nivel EESS")
            ax.set_ylabel("Atenciones acumuladas")
            ax.grid(axis="y", alpha=0.3)
            fig.tight_layout()
            chart_4 = eda_dir / "04_distribucion_nivel_eess.png"
            fig.savefig(chart_4, dpi=120)
            plt.close(fig)
            charts.append(str(chart_4))

        series_count = int(work[group_cols].drop_duplicates().shape[0]) if not work.empty else 0
        month_count = int(work[PERIOD_COLUMN].nunique())
        min_period = (
            pd.Timestamp(work[PERIOD_COLUMN].min()).strftime("%Y-%m") if not work.empty else None
        )
        max_period = (
            pd.Timestamp(work[PERIOD_COLUMN].max()).strftime("%Y-%m") if not work.empty else None
        )

        md_path = eda_dir / EDA_REPORT_MD
        report = EdaReport(
            timestamp=datetime.now(UTC).isoformat(),
            row_count=len(work),
            series_count=series_count,
            month_count=month_count,
            min_period=min_period,
            max_period=max_period,
            total_target=round(float(work[target].sum()), 2),
            mean_monthly_series=round(float(work[target].mean()), 2) if not work.empty else 0.0,
            median_monthly_series=round(float(work[target].median()), 2) if not work.empty else 0.0,
            zero_share=round(float((work[target] == 0).mean()), 6) if not work.empty else 0.0,
            top_regions=top_regions,
            by_level=by_level,
            charts=charts,
            markdown_path=str(md_path),
        )
        report.save(eda_dir / EDA_REPORT_JSON)

        md_lines = [
            "# Reporte de Análisis Exploratorio (EDA) — SIS MLOps",
            "",
            f"- **Generado:** {report.timestamp}",
            f"- **Filas mensuales:** {report.row_count}",
            f"- **Series (`{' × '.join(group_cols)}`):** {report.series_count}",
            f"- **Cobertura temporal:** {report.min_period} a {report.max_period} "
            f"({report.month_count} meses)",
            f"- **Total de atenciones:** {report.total_target:,.0f}",
            f"- **Media / Mediana por serie-mes:** {report.mean_monthly_series:,.2f} / "
            f"{report.median_monthly_series:,.2f}",
            f"- **Proporción de ceros:** {report.zero_share:.2%}",
            "",
            "## Gráficos generados",
            "",
            *[f"- `{Path(c).name}`" for c in charts],
            "",
        ]
        md_path.write_text("\n".join(md_lines), encoding="utf-8")

        logger.info("EDA completado: %d gráficos y reporte guardados en %s", len(charts), eda_dir)
        return report
