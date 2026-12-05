"""Composición del pipeline completo de entrenamiento."""

from __future__ import annotations

from sis_mlops.pipelines.steps import (
    EdaStep,
    EvaluateStep,
    FeaturesStep,
    IngestStep,
    OptimizeStep,
    Pipeline,
    PipelineContext,
    PipelineStep,
    PreprocessStep,
    RegisterStep,
    TrainStep,
    ValidateStep,
)


def run_training_pipeline(
    context: PipelineContext,
    *,
    run_eda: bool = False,
    run_optimize: bool = False,
    run_register: bool = True,
) -> PipelineContext:
    """Ejecuta el pipeline completo de entrenamiento de extremo a extremo."""
    steps: list[PipelineStep] = [
        IngestStep(),
        ValidateStep(),
        PreprocessStep(),
    ]
    if run_eda:
        steps.append(EdaStep())
    steps.append(FeaturesStep())
    if run_optimize:
        steps.append(OptimizeStep())
    steps.extend([TrainStep(), EvaluateStep()])
    if run_register:
        steps.append(RegisterStep())

    return Pipeline(steps).run(context)
