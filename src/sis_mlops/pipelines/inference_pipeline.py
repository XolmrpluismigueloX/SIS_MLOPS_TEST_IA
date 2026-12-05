"""Composición de los pipelines de inferencia batch y monitoreo."""

from __future__ import annotations

from sis_mlops.pipelines.steps import (
    FeaturesStep,
    IngestStep,
    MonitorStep,
    Pipeline,
    PipelineContext,
    PipelineStep,
    PredictStep,
    PreprocessStep,
    ValidateStep,
)


def run_inference_pipeline(
    context: PipelineContext,
    *,
    refresh_data: bool = False,
) -> PipelineContext:
    """Ejecuta `[ingest → validate → preprocess] → predict`."""
    steps: list[PipelineStep] = []
    if refresh_data:
        steps.extend([IngestStep(), ValidateStep(), PreprocessStep()])
    steps.append(PredictStep())
    return Pipeline(steps).run(context)


def run_monitoring_pipeline(
    context: PipelineContext,
    *,
    refresh_data: bool = False,
    retrain_on_alert: bool = False,
) -> PipelineContext:
    """Ejecuta `[ingest → validate → preprocess → features] → monitor`."""
    context.options["retrain"] = retrain_on_alert
    steps: list[PipelineStep] = []
    if refresh_data:
        steps.extend([IngestStep(), ValidateStep(), PreprocessStep(), FeaturesStep()])
    steps.append(MonitorStep())
    return Pipeline(steps).run(context)
