# syntax=docker/dockerfile:1.7
ARG PYTHON_VERSION=3.12

# =============================================================================
# Etapa 1: Builder (compila wheels del paquete y dependencias)
# =============================================================================
FROM python:${PYTHON_VERSION}-slim AS builder

WORKDIR /build
RUN pip install --no-cache-dir --upgrade pip wheel build

COPY pyproject.toml README.md ./
COPY src ./src

RUN pip wheel --no-cache-dir --wheel-dir /wheels .

# =============================================================================
# Etapa 2: Runtime mínimo con usuario no root (UID 1000)
# =============================================================================
FROM python:${PYTHON_VERSION}-slim AS runtime

LABEL org.opencontainers.image.title="sis-mlops" \
      org.opencontainers.image.description="Sistema MLOps para pronóstico de atenciones mensuales del SIS (Perú)" \
      org.opencontainers.image.version="0.1.0"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SIS_PROJECT_ROOT=/app \
    SIS_ENV=production

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd --gid 1000 appuser \
    && useradd --uid 1000 --gid 1000 --create-home --shell /bin/bash appuser

WORKDIR /app

COPY --from=builder /wheels /wheels
RUN pip install --no-cache-dir /wheels/*.whl && rm -rf /wheels

COPY config ./config
COPY main.py ./

RUN mkdir -p datasets/source datasets/raw datasets/interim datasets/processed \
             experiments logs models reports \
    && chown -R 1000:1000 /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["uvicorn", "sis_mlops.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
