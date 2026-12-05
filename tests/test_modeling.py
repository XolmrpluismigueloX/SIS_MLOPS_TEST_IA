"""Pruebas unitarias de features, partición temporal, estrategias, métricas y registro."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sis_mlops import PERIOD_COLUMN
from sis_mlops.data.ingestion import DataIngestor, LocalParquetRepository
from sis_mlops.data.preprocessing import Preprocessor
from sis_mlops.features.feature_engineering import FeatureEngineer
from sis_mlops.monitoring.data_drift import compute_psi
from sis_mlops.persistence.model_registry import LocalModelRegistry, should_promote
from sis_mlops.settings import AppConfig, HyperparametersConfig
from sis_mlops.training.evaluator import compute_metrics
from sis_mlops.training.split import expanding_window_cv_splits, temporal_split
from sis_mlops.training.trainer import ModelFactory, ModelTrainer


def _prepare_monthly(config: AppConfig, seeded_source: Path) -> pd.DataFrame:
    repo = LocalParquetRepository(seeded_source)
    raw_df, _ = DataIngestor(config, repo).run()
    monthly_df, _ = Preprocessor(config).run(raw_df)
    return monthly_df


def test_feature_engineering_no_leakage(test_config: AppConfig, seeded_source: Path) -> None:
    monthly_df = _prepare_monthly(test_config, seeded_source)
    fe = FeatureEngineer(test_config)
    features_df, report = fe.run(monthly_df)

    assert report.feature_count == len(fe.feature_names_)
    assert "lag_1" in fe.feature_names_
    assert "mes_sin" in fe.feature_names_

    # Verificar que lag_1 de una serie coincide exactamente con el valor del mes anterior
    one_series = features_df[
        (features_df["region"] == "LIMA") & (features_df["nivel_eess"] == "I")
    ].sort_values(PERIOD_COLUMN)
    orig_series = monthly_df[
        (monthly_df["region"] == "LIMA") & (monthly_df["nivel_eess"] == "I")
    ].sort_values(PERIOD_COLUMN)
    merged = one_series.merge(
        orig_series[[PERIOD_COLUMN, "atenciones"]].rename(columns={"atenciones": "prev_val"}),
        left_on=one_series[PERIOD_COLUMN] - pd.DateOffset(months=1),
        right_on=PERIOD_COLUMN,
        how="inner",
    )
    assert np.allclose(merged["lag_1"].to_numpy(), merged["prev_val"].to_numpy())


def test_temporal_split_and_cv_are_chronological(
    test_config: AppConfig,
    seeded_source: Path,
) -> None:
    monthly_df = _prepare_monthly(test_config, seeded_source)
    fe = FeatureEngineer(test_config)
    features_df = fe.fit_transform(monthly_df)

    split = temporal_split(features_df, validation_months=3, test_months=3)
    assert split.train[PERIOD_COLUMN].max() < split.validation[PERIOD_COLUMN].min()
    assert split.validation[PERIOD_COLUMN].max() < split.test[PERIOD_COLUMN].min()

    cv_splits = expanding_window_cv_splits(features_df, cv_folds=2, validation_months=3)
    assert len(cv_splits) == 2
    for tr, va in cv_splits:
        assert tr[PERIOD_COLUMN].max() < va[PERIOD_COLUMN].min()


@pytest.mark.parametrize("algorithm", ["xgboost", "random_forest"])
def test_model_strategies_train_and_predict_non_negative(
    algorithm: str,
    test_config: AppConfig,
    test_hyperparameters: HyperparametersConfig,
    seeded_source: Path,
) -> None:
    cfg = test_config.model_copy(
        update={"model": test_config.model.model_copy(update={"algorithm": algorithm})}
    )
    monthly_df = _prepare_monthly(cfg, seeded_source)
    fe = FeatureEngineer(cfg)
    features_df = fe.fit_transform(monthly_df)

    trainer = ModelTrainer(cfg, test_hyperparameters)
    model, holdout_df, result = trainer.train(features_df, fe)

    assert result.algorithm == algorithm
    assert Path(result.bundle_path).exists()
    assert Path(result.native_model_path).exists()
    assert (holdout_df["prediccion"] >= 0.0).all()
    assert len(model.feature_importances()) == len(fe.feature_names_)


def test_model_factory_rejects_unknown_algorithm() -> None:
    with pytest.raises(Exception, match="no soportado"):
        ModelFactory.create("unknown_algo", {})


def test_metrics_and_promotion_logic() -> None:
    y_true = np.array([100.0, 200.0, 300.0])
    y_pred = np.array([110.0, 190.0, 300.0])
    metrics = compute_metrics(y_true, y_pred)
    assert pytest.approx(metrics["wape"], abs=1e-4) == 20.0 / 600.0
    assert metrics["r2"] > 0.9

    assert should_promote(0.05, None, "wape") is True
    assert should_promote(0.04, 0.05, "wape") is True
    assert should_promote(0.06, 0.05, "wape") is False
    assert should_promote(0.95, 0.90, "r2") is True


def test_local_registry_register_and_manual_promote(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True)
    (models_dir / "metadata.json").write_text("{}", encoding="utf-8")

    reg = LocalModelRegistry(models_dir)
    e1 = reg.register(models_dir, {"algorithm": "xgboost", "test_metrics": {"wape": 0.10}}, "wape")
    e2 = reg.register(models_dir, {"algorithm": "xgboost", "test_metrics": {"wape": 0.15}}, "wape")

    assert e1.promoted is True
    assert e2.promoted is False
    champ, versions = reg.list_versions()
    assert champ == 1
    assert len(versions) == 2

    reg.promote(2)
    champ_after, _ = reg.list_versions()
    assert champ_after == 2


def test_psi_detects_shift() -> None:
    rng = np.random.default_rng(7)
    ref = rng.normal(100.0, 10.0, size=500)
    same = rng.normal(100.0, 10.0, size=500)
    shifted = rng.normal(150.0, 10.0, size=500)

    assert compute_psi(ref, same) < 0.15
    assert compute_psi(ref, shifted) > 0.5
