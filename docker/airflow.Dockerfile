# syntax=docker/dockerfile:1.7
FROM apache/airflow:2.10.2-python3.12

USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

USER airflow
COPY --chown=airflow:root pyproject.toml README.md /opt/sis-mlops/
COPY --chown=airflow:root src /opt/sis-mlops/src

RUN pip install --no-cache-dir /opt/sis-mlops
