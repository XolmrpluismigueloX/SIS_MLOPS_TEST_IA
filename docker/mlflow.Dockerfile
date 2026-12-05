# syntax=docker/dockerfile:1.7
ARG PYTHON_VERSION=3.12
FROM python:${PYTHON_VERSION}-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# SQLAlchemy <2.1 fijado por compatibilidad comprobada con MLflow 2.x
RUN pip install --no-cache-dir \
    "mlflow>=2.16.0,<3.0.0" \
    "sqlalchemy>=2.0.0,<2.1.0" \
    "boto3>=1.35.0"

WORKDIR /mlflow
EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS http://127.0.0.1:5000/health || exit 1
