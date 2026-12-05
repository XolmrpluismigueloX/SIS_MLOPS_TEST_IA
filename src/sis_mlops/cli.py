"""Interfaz de línea de comandos (CLI) única de sis-mlops con Typer.

Punto de control para todas las etapas: seed, ingest, validate, eda, preprocess,
features, optimize, train, evaluate, register, models, promote, predict, monitor,
pipeline, serve e info.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import typer

from sis_mlops import __version__
from sis_mlops.exceptions import SisMlopsError
from sis_mlops.logging_config import get_logger, setup_logging
from sis_mlops.settings import get_config, get_hyperparameters, get_settings

logger = get_logger(__name__)

app = typer.Typer(
    name="sis-mlops",
    help="CLI de sis-mlops: pronóstico de atenciones mensuales del SIS (Perú).",
    no_args_is_help=True,
)


def _build_context(options: dict[str, Any] | None = None) -> Any:
    from sis_mlops.pipelines.steps import PipelineContext

    settings = get_settings()
    config = get_config()
    hyperparams = get_hyperparameters()
    setup_logging(level=settings.log_level, log_dir=config.paths.logs)
    return PipelineContext(
        config=config,
        hyperparameters=hyperparams,
        settings=settings,
        options=options or {},
    )


def _execute(fn: Callable[[], Any]) -> None:
    try:
        fn()
    except SisMlopsError as exc:
        logger.error("Error de ejecución: %s", exc)
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from None


@app.command()
def seed(
    start_year: int = typer.Option(2021, help="Año inicial de datos sintéticos."),
    end_year: int = typer.Option(2024, help="Año final de datos sintéticos."),
    rows_per_series_month: int = typer.Option(3, help="Filas crudas Silver por serie y mes."),
) -> None:
    """Genera datos sintéticos con el esquema Silver en `datasets/source/`."""

    def _run() -> None:
        from sis_mlops.data.synthetic import generate_synthetic_silver_dataset

        ctx = _build_context()
        files = generate_synthetic_silver_dataset(
            output_dir=ctx.config.paths.source,
            start_year=start_year,
            end_year=end_year,
            rows_per_series_month=rows_per_series_month,
            seed=ctx.config.project.random_state,
        )
        typer.echo(
            f"Generados {len(files)} archivos Parquet sintéticos en {ctx.config.paths.source}"
        )

    _execute(_run)


@app.command()
def ingest() -> None:
    """Ingesta archivos Parquet desde MinIO o disco local con pre-agregación."""

    def _run() -> None:
        from sis_mlops.pipelines.steps import IngestStep, Pipeline

        ctx = _build_context()
        Pipeline([IngestStep()]).run(ctx)
        rep = ctx.state["ingestion_report"]
        typer.echo(f"Ingesta OK: {rep.files_processed} archivos → {rep.output_rows} filas")

    _execute(_run)


@app.command()
def validate() -> None:
    """Ejecuta las validaciones de calidad sobre el dataset ingestado."""

    def _run() -> None:
        from sis_mlops.pipelines.steps import Pipeline, ValidateStep

        ctx = _build_context()
        Pipeline([ValidateStep()]).run(ctx)
        rep = ctx.state["validation_report"]
        typer.echo(f"Validación OK: {rep.row_count} filas, {rep.month_count} meses")

    _execute(_run)


@app.command()
def eda() -> None:
    """Genera el reporte de EDA (JSON, Markdown y gráficos PNG)."""

    def _run() -> None:
        from sis_mlops.pipelines.steps import EdaStep, Pipeline

        ctx = _build_context()
        Pipeline([EdaStep()]).run(ctx)
        rep = ctx.state["eda_report"]
        typer.echo(f"EDA OK: {len(rep.charts)} gráficos y reporte en {rep.markdown_path}")

    _execute(_run)


@app.command()
def preprocess() -> None:
    """Limpia, normaliza y agrega el dataset a panel mensual."""

    def _run() -> None:
        from sis_mlops.pipelines.steps import Pipeline, PreprocessStep

        ctx = _build_context()
        Pipeline([PreprocessStep()]).run(ctx)
        rep = ctx.state["preprocessing_report"]
        typer.echo(
            f"Preprocesamiento OK: {rep.output_rows} filas mensuales ({rep.series_count} series)"
        )

    _execute(_run)


@app.command()
def features() -> None:
    """Construye variables temporales sin fuga y persiste el transformador."""

    def _run() -> None:
        from sis_mlops.pipelines.steps import FeaturesStep, Pipeline

        ctx = _build_context()
        Pipeline([FeaturesStep()]).run(ctx)
        rep = ctx.state["features_report"]
        typer.echo(f"Features OK: {rep.feature_count} variables, {rep.output_rows} filas útiles")

    _execute(_run)


@app.command()
def optimize(
    n_trials: int | None = typer.Option(None, help="Número de ensayos Optuna."),
    timeout: int | None = typer.Option(None, help="Tiempo máximo en segundos."),
) -> None:
    """Optimiza hiperparámetros con Optuna y CV temporal de ventana expansiva."""

    def _run() -> None:
        from sis_mlops.pipelines.steps import OptimizeStep, Pipeline

        ctx = _build_context({"n_trials": n_trials, "timeout_seconds": timeout})
        Pipeline([OptimizeStep()]).run(ctx)
        rep = ctx.state["optimization_report"]
        typer.echo(
            f"Optuna OK ({rep.n_trials} trials): "
            f"mejor {rep.primary_metric.upper()}={rep.best_value:.4f}"
        )

    _execute(_run)


@app.command()
def train() -> None:
    """Entrena el modelo con partición temporal y guarda los artefactos."""

    def _run() -> None:
        from sis_mlops.pipelines.steps import Pipeline, TrainStep

        ctx = _build_context()
        Pipeline([TrainStep()]).run(ctx)
        res = ctx.state["training_result"]
        primary = ctx.config.evaluation.primary_metric
        typer.echo(
            f"Entrenamiento OK ({res.algorithm}): "
            f"test {primary.upper()}={res.test_metrics[primary]:.4f}"
        )

    _execute(_run)


@app.command()
def evaluate() -> None:
    """Evalúa el modelo holdout contra baselines y genera métricas y gráficos."""

    def _run() -> None:
        from sis_mlops.pipelines.steps import EvaluateStep, Pipeline

        ctx = _build_context()
        Pipeline([EvaluateStep()]).run(ctx)
        rep = ctx.state["evaluation_report"]
        p = rep.primary_metric
        typer.echo(
            f"Evaluación OK: {p.upper()}={rep.model_metrics[p]:.4f} | "
            f"mejora vs baseline={rep.improvement_vs_best_baseline:.2%}"
        )

    _execute(_run)


@app.command()
def register(
    force_promote: bool = typer.Option(
        False, "--force-promote", help="Promueve esta versión como champion sin comparar."
    ),
) -> None:
    """Registra el último modelo entrenado en el registro local y en MLflow."""

    def _run() -> None:
        from sis_mlops.pipelines.steps import Pipeline, RegisterStep

        ctx = _build_context({"force_promote": force_promote})
        Pipeline([RegisterStep()]).run(ctx)
        entry = ctx.state["registry_entry"]
        typer.echo(
            f"Registro OK: v{entry.version:04d} | "
            f"{entry.primary_metric.upper()}={entry.metric_value:.4f} | "
            f"champion={entry.promoted}"
        )

    _execute(_run)


@app.command()
def models() -> None:
    """Lista las versiones registradas en el registro local y marca el champion."""

    def _run() -> None:
        from sis_mlops.persistence.model_registry import LocalModelRegistry

        ctx = _build_context()
        registry = LocalModelRegistry(ctx.config.paths.models)
        champ, versions = registry.list_versions()
        if not versions:
            typer.echo("No hay modelos registrados todavía.")
            return
        for item in versions:
            v = int(item["version"])
            marker = " [CHAMPION]" if v == champ else ""
            metric = str(item.get("primary_metric", "wape")).upper()
            val = float(item.get("metric_value", 0.0))
            typer.echo(
                f"v{v:04d}{marker} | {item.get('algorithm')} | "
                f"{metric}={val:.4f} | {item.get('created_at')}"
            )

    _execute(_run)


@app.command()
def promote(
    version: int = typer.Argument(..., help="Número de versión a promover (ej. 2)."),
) -> None:
    """Promueve manualmente una versión existente del registro local como champion."""

    def _run() -> None:
        from sis_mlops.persistence.model_registry import LocalModelRegistry

        ctx = _build_context()
        registry = LocalModelRegistry(ctx.config.paths.models)
        entry = registry.promote(version)
        typer.echo(f"Versión v{int(entry['version']):04d} promovida manualmente a champion.")

    _execute(_run)


@app.command()
def predict(
    horizon: int | None = typer.Option(None, help="Horizonte en meses."),
    region: str | None = typer.Option(None, help="Filtro opcional por región."),
    nivel_eess: str | None = typer.Option(None, help="Filtro opcional por nivel EESS."),
    refresh: bool = typer.Option(
        False, "--refresh", help="Re-ingesta y preprocesa antes de predecir."
    ),
) -> None:
    """Genera pronósticos recursivos multi-mes usando el modelo champion."""

    def _run() -> None:
        from sis_mlops.pipelines.inference_pipeline import run_inference_pipeline

        ctx = _build_context({"horizon": horizon, "region": region, "nivel_eess": nivel_eess})
        run_inference_pipeline(ctx, refresh_data=refresh)
        rep = ctx.state["prediction_report"]
        typer.echo(
            f"Pronóstico OK: {rep.rows_predicted} filas ({rep.first_forecast_period} a "
            f"{rep.last_forecast_period}) en {rep.csv_path}"
        )

    _execute(_run)


@app.command()
def monitor(
    retrain: bool = typer.Option(
        False, "--retrain", help="Dispara reentrenamiento automático si hay drift o degradación."
    ),
    refresh: bool = typer.Option(False, "--refresh", help="Actualiza datos antes de monitorear."),
) -> None:
    """Evalúa drift de datos (PSI + KS) y degradación de desempeño del modelo."""

    def _run() -> None:
        from sis_mlops.pipelines.inference_pipeline import run_monitoring_pipeline

        ctx = _build_context()
        run_monitoring_pipeline(ctx, refresh_data=refresh, retrain_on_alert=retrain)
        rep = ctx.state["monitoring_report"]
        typer.echo(
            f"Monitoreo OK | drift={rep['drift']['drift_detected']} | "
            f"degradación={rep['performance']['degraded']} | reentrenado={rep['retrained']}"
        )

    _execute(_run)


@app.command()
def pipeline(
    eda_flag: bool = typer.Option(False, "--eda", help="Ejecutar etapa de EDA."),
    optimize_flag: bool = typer.Option(False, "--optimize", help="Ejecutar optimización Optuna."),
    n_trials: int | None = typer.Option(None, help="Número de ensayos Optuna si --optimize."),
    no_register: bool = typer.Option(False, "--no-register", help="Omitir registro final."),
) -> None:
    """Ejecuta el pipeline completo de entrenamiento de extremo a extremo."""

    def _run() -> None:
        from sis_mlops.pipelines.training_pipeline import run_training_pipeline

        ctx = _build_context({"n_trials": n_trials})
        run_training_pipeline(
            ctx,
            run_eda=eda_flag,
            run_optimize=optimize_flag,
            run_register=not no_register,
        )
        ev = ctx.state["evaluation_report"]
        p = ev.primary_metric
        typer.echo(f"Pipeline completo OK | test {p.upper()}={ev.model_metrics[p]:.4f}")

    _execute(_run)


@app.command()
def serve(
    host: str | None = typer.Option(None, help="Dirección de escucha (ej. 0.0.0.0)."),
    port: int | None = typer.Option(None, help="Puerto HTTP de la API."),
    reload: bool = typer.Option(False, "--reload", help="Recarga automática en desarrollo."),
) -> None:
    """Levanta la API REST FastAPI con Uvicorn."""

    def _run() -> None:
        import uvicorn

        ctx = _build_context()
        bind_host = host or ctx.config.api.host
        bind_port = port or ctx.settings.api_port or ctx.config.api.port
        uvicorn.run(
            "sis_mlops.api.main:app",
            host=bind_host,
            port=bind_port,
            reload=reload,
        )

    _execute(_run)


@app.command()
def info() -> None:
    """Muestra un resumen de la configuración activa del proyecto."""

    def _run() -> None:
        ctx = _build_context()
        payload = {
            "project": ctx.config.project.name,
            "package_version": __version__,
            "environment": ctx.settings.sis_env,
            "data_source": ctx.config.data.source,
            "algorithm": ctx.config.model.algorithm,
            "primary_metric": ctx.config.evaluation.primary_metric,
            "mlflow_enabled": ctx.config.mlflow.enabled,
            "paths": {k: str(v) for k, v in ctx.config.paths.model_dump().items()},
        }
        typer.echo(json.dumps(payload, indent=2, ensure_ascii=False))

    _execute(_run)
