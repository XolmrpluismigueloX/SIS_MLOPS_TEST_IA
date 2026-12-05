"""Ingeniería de características para series de tiempo mensuales sin fuga de información.

Cada fila correspondiente al periodo `t` utiliza exclusivamente información disponible
hasta `t - horizon` (lags, ventanas móviles, EWM, media expansiva, momentum, calendario
cíclico y categóricas nativas). El transformador es persistible junto al modelo.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from sis_mlops import PERIOD_COLUMN
from sis_mlops.logging_config import get_logger
from sis_mlops.settings import AppConfig

logger = get_logger(__name__)

FEATURES_DATASET_FILENAME = "features.parquet"
FEATURE_ENGINEER_FILENAME = "feature_engineer.joblib"
FEATURES_REPORT_FILENAME = "features_report.json"


@dataclass
class FeatureEngineeringReport:
    """Resumen serializable de la etapa de ingeniería de características."""

    timestamp: str
    input_rows: int
    output_rows: int
    dropped_warmup_rows: int
    feature_count: int
    feature_names: list[str]
    categorical_columns: list[str]
    output_path: str
    transformer_path: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        return path


class FeatureEngineer:
    """Transformador fit/transform de variables temporales y categóricas."""

    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self.feature_names_: list[str] = []
        self.categorical_columns_: list[str] = []
        self.categories_: dict[str, list[str]] = {}
        self.is_fitted_: bool = False

    def fit(self, df: pd.DataFrame) -> FeatureEngineer:
        """Aprende las categorías de las variables categóricas del dominio."""
        cols = self._config.data.columns
        self.categorical_columns_ = (
            list(cols.categorical_columns) if self._config.features.include_group_features else []
        )
        self.categories_ = {}
        for col in self.categorical_columns_:
            if col in df.columns:
                cats = sorted(df[col].astype(str).dropna().unique().tolist())
                self.categories_[col] = cats
        self.is_fitted_ = True
        return self

    def transform(  # noqa: PLR0915
        self, df: pd.DataFrame, *, drop_warmup: bool | None = None
    ) -> pd.DataFrame:
        """Genera las características respetando la causalidad temporal."""
        if not self.is_fitted_:
            self.fit(df)

        cols = self._config.data.columns
        feat_cfg = self._config.features
        group_cols = cols.group_columns
        target_col = cols.monthly_target
        horizon = feat_cfg.horizon

        work = df.copy()
        work[PERIOD_COLUMN] = pd.to_datetime(work[PERIOD_COLUMN])
        work = work.sort_values([*group_cols, PERIOD_COLUMN]).reset_index(drop=True)

        grouped_target = work.groupby(group_cols, sort=False)[target_col]
        shifted_base = grouped_target.shift(horizon)

        feature_cols: list[str] = []

        # 1. Lags estrictamente pasados (t - k)
        for lag in feat_cfg.lags:
            effective_lag = max(lag, horizon)
            col_name = f"lag_{lag}"
            work[col_name] = grouped_target.shift(effective_lag)
            feature_cols.append(col_name)

        # 2. Ventanas móviles sobre la serie desplazada (sin fuga)
        for window in feat_cfg.rolling_windows:
            mean_col = f"rolling_mean_{window}"
            std_col = f"rolling_std_{window}"
            work[mean_col] = shifted_base.groupby(
                [work[c] for c in group_cols], sort=False
            ).transform(lambda s, w=window: s.rolling(w, min_periods=1).mean())
            work[std_col] = (
                shifted_base.groupby([work[c] for c in group_cols], sort=False)
                .transform(lambda s, w=window: s.rolling(w, min_periods=2).std())
                .fillna(0.0)
            )
            feature_cols.extend([mean_col, std_col])

        # 3. Media exponencial ponderada (EWM) y media expansiva sobre serie desplazada
        work["ewm_mean"] = shifted_base.groupby(
            [work[c] for c in group_cols], sort=False
        ).transform(lambda s: s.ewm(alpha=feat_cfg.ewm_alpha, adjust=False).mean())
        work["expanding_mean"] = shifted_base.groupby(
            [work[c] for c in group_cols], sort=False
        ).transform(lambda s: s.expanding(min_periods=1).mean())
        feature_cols.extend(["ewm_mean", "expanding_mean"])

        # 4. Momentum reciente (diferencia y razón entre lag_1 y tendencia corta)
        if "lag_1" in work.columns and "rolling_mean_3" in work.columns:
            work["momentum_diff_1_3"] = work["lag_1"] - work["rolling_mean_3"]
            denom = work["rolling_mean_3"].replace(0.0, np.nan)
            work["momentum_ratio_1_3"] = (work["lag_1"] / denom).fillna(1.0)
            feature_cols.extend(["momentum_diff_1_3", "momentum_ratio_1_3"])

        if "lag_1" in work.columns and "lag_12" in work.columns:
            work["yoy_diff"] = work["lag_1"] - work["lag_12"]
            feature_cols.append("yoy_diff")

        # 5. Calendario cíclico
        if feat_cfg.calendar_features:
            month_num = work[PERIOD_COLUMN].dt.month
            work["mes_num"] = month_num.astype(int)
            work["trimestre"] = work[PERIOD_COLUMN].dt.quarter.astype(int)
            work["anio_num"] = work[PERIOD_COLUMN].dt.year.astype(int)
            work["mes_sin"] = np.sin(2.0 * np.pi * month_num / 12.0)
            work["mes_cos"] = np.cos(2.0 * np.pi * month_num / 12.0)
            feature_cols.extend(["mes_num", "trimestre", "anio_num", "mes_sin", "mes_cos"])

        # 6. Categóricas nativas con vocabulario fijo
        for col in self.categorical_columns_:
            if col in work.columns:
                cats = self.categories_.get(col, sorted(work[col].astype(str).unique().tolist()))
                cat_feature = f"cat_{col}"
                work[cat_feature] = pd.Categorical(work[col].astype(str), categories=cats)
                feature_cols.append(cat_feature)

        self.feature_names_ = list(dict.fromkeys(feature_cols))

        should_drop = feat_cfg.drop_warmup if drop_warmup is None else drop_warmup
        if should_drop:
            lag_cols = [f"lag_{lag}" for lag in feat_cfg.lags if f"lag_{lag}" in work.columns]
            if lag_cols:
                work = work.dropna(subset=lag_cols).reset_index(drop=True)

        return work

    def fit_transform(self, df: pd.DataFrame, *, drop_warmup: bool | None = None) -> pd.DataFrame:
        """Ajusta y transforma el dataset mensual."""
        return self.fit(df).transform(df, drop_warmup=drop_warmup)

    def run(self, df: pd.DataFrame) -> tuple[pd.DataFrame, FeatureEngineeringReport]:
        """Ejecuta `fit_transform`, persiste `features.parquet`, el transformador y el reporte."""
        input_rows = len(df)
        features_df = self.fit_transform(df)
        output_rows = len(features_df)

        output_path = self._config.paths.processed / FEATURES_DATASET_FILENAME
        output_path.parent.mkdir(parents=True, exist_ok=True)
        features_df.to_parquet(output_path, index=False)

        transformer_path = self._config.paths.processed / FEATURE_ENGINEER_FILENAME
        self.save(transformer_path)

        report = FeatureEngineeringReport(
            timestamp=datetime.now(UTC).isoformat(),
            input_rows=input_rows,
            output_rows=output_rows,
            dropped_warmup_rows=input_rows - output_rows,
            feature_count=len(self.feature_names_),
            feature_names=list(self.feature_names_),
            categorical_columns=list(self.categorical_columns_),
            output_path=str(output_path),
            transformer_path=str(transformer_path),
        )
        report_path = self._config.paths.reports / "features" / FEATURES_REPORT_FILENAME
        report.save(report_path)

        logger.info(
            "Features generadas: %d variables, %d filas útiles (%d descartadas en warmup).",
            len(self.feature_names_),
            output_rows,
            input_rows - output_rows,
        )
        return features_df, report

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @classmethod
    def load(cls, path: Path) -> FeatureEngineer:
        return joblib.load(path)
