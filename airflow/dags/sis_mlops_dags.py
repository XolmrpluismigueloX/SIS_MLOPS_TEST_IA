"""DAGs de Apache Airflow para orquestar entrenamiento, monitoreo e inferencia batch.

Airflow únicamente orquesta invocando la CLI (`python main.py <comando>`);
toda la lógica de negocio vive en el paquete `sis_mlops`.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator

PROJECT_DIR = os.environ.get("SIS_PROJECT_ROOT", "/opt/sis-mlops")

DEFAULT_ARGS = {
    "owner": "mlops",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=10),
    "execution_timeout": timedelta(hours=3),
}

with DAG(
    dag_id="sis_mlops_training",
    description="Entrenamiento mensual completo del pronóstico de atenciones SIS.",
    default_args=DEFAULT_ARGS,
    start_date=datetime(2025, 1, 1),
    schedule="0 3 5 * *",  # Día 5 de cada mes a las 03:00 (tras la carga mensual a Silver)
    catchup=False,
    tags=["sis-mlops", "training"],
) as training_dag:
    run_pipeline = BashOperator(
        task_id="run_training_pipeline",
        bash_command=f"cd {PROJECT_DIR} && python main.py pipeline --eda",
    )

with DAG(
    dag_id="sis_mlops_monitoring",
    description="Monitoreo semanal de drift (PSI + KS) y degradación con reentrenamiento condicional.",
    default_args=DEFAULT_ARGS,
    start_date=datetime(2025, 1, 1),
    schedule="0 4 * * 1",  # Todos los lunes a las 04:00
    catchup=False,
    tags=["sis-mlops", "monitoring"],
) as monitoring_dag:
    run_monitor = BashOperator(
        task_id="run_monitoring",
        bash_command=f"cd {PROJECT_DIR} && python main.py monitor --refresh --retrain",
    )

with DAG(
    dag_id="sis_mlops_batch_inference",
    description="Generación mensual de pronósticos batch multi-mes.",
    default_args=DEFAULT_ARGS,
    start_date=datetime(2025, 1, 1),
    schedule="0 5 6 * *",  # Día 6 de cada mes a las 05:00
    catchup=False,
    tags=["sis-mlops", "inference"],
) as inference_dag:
    run_predict = BashOperator(
        task_id="run_batch_inference",
        bash_command=f"cd {PROJECT_DIR} && python main.py predict --refresh --horizon 3",
    )
