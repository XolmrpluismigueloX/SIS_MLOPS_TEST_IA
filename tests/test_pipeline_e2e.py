"""Pruebas de integración de extremo a extremo: pipeline completo + monitoreo + API FastAPI."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from sis_mlops.api.main import create_app
from sis_mlops.pipelines.inference_pipeline import run_inference_pipeline, run_monitoring_pipeline
from sis_mlops.pipelines.steps import PipelineContext
from sis_mlops.pipelines.training_pipeline import run_training_pipeline


@pytest.mark.integration
def test_full_pipeline_inference_monitoring_and_api(
    pipeline_context: PipelineContext,
    seeded_source: Path,
) -> None:
    del seeded_source

    # 1. Pipeline completo de entrenamiento (con EDA y Optuna liviano)
    run_training_pipeline(
        pipeline_context,
        run_eda=True,
        run_optimize=True,
        run_register=True,
    )

    assert pipeline_context.state["validation_report"].passed is True
    assert len(pipeline_context.state["eda_report"].charts) == 4
    assert pipeline_context.state["registry_entry"].promoted is True
    assert (pipeline_context.config.paths.reports / "evaluation" / "metrics_by_group.csv").exists()

    # 2. Inferencia batch recursiva multi-mes (excluyendo nivel_eess = "0")
    pipeline_context.options["horizon"] = 3
    run_inference_pipeline(pipeline_context, refresh_data=False)
    forecasts = pipeline_context.state["forecasts"]
    assert not forecasts.empty
    assert "0" not in set(forecasts["nivel_eess"].unique())
    assert (forecasts["pronostico"] >= 0.0).all()

    # 3. Monitoreo (drift + desempeño)
    run_monitoring_pipeline(pipeline_context, refresh_data=False, retrain_on_alert=False)
    mon_report = pipeline_context.state["monitoring_report"]
    assert "drift" in mon_report
    assert "performance" in mon_report

    # 4. API FastAPI (health, model/info, predict, model/reload con API key)
    app = create_app(config=pipeline_context.config, settings=pipeline_context.settings)
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["model_loaded"] is True
    assert r_health.json()["model_version"] == 1

    r_info = client.get("/model/info")
    assert r_info.status_code == 200
    assert r_info.json()["algorithm"] == "xgboost"

    r_pred = client.post("/predict", json={"horizon": 2, "region": "LIMA"})
    assert r_pred.status_code == 200
    body = r_pred.json()
    assert body["horizon"] == 2
    assert body["total_records"] > 0
    assert all(item["region"] == "LIMA" for item in body["forecasts"])
    assert all(item["nivel_eess"] != "0" for item in body["forecasts"])

    # /model/reload sin API key debe devolver 401
    r_reload_unauth = client.post("/model/reload")
    assert r_reload_unauth.status_code == 401

    # /model/reload con API key válida debe devolver 200
    r_reload_ok = client.post("/model/reload", headers={"X-API-Key": "clave-secreta-test"})
    assert r_reload_ok.status_code == 200
    assert r_reload_ok.json()["status"] == "reloaded"
