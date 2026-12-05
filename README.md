# sis-mlops

Sistema MLOps en Python para el **pronóstico de atenciones mensuales del Seguro Integral de Salud (SIS, Perú)** mediante aprendizaje supervisado sobre series de tiempo (**XGBoost Regressor**, intercambiable por **Random Forest**).

Cubre el ciclo de vida completo: ingesta escalable desde la capa Silver en MinIO (o disco local), validación de calidad, EDA reproducible, preprocesamiento, ingeniería de características sin fuga de información, entrenamiento temporal, optimización con Optuna, registro *champion/challenger* (local + MLflow), inferencia recursiva multi-mes, API REST FastAPI, monitoreo de drift/degradación y despliegue reproducible con Docker Compose, DVC, Airflow y CI/CD.

---

## Arquitectura

Monolito modular instalable (`src/sis_mlops/`) con separación estricta por responsabilidad:

```mermaid
flowchart LR
    subgraph MINIO["MinIO · Data Lake"]
        S["silver/sis/<br/>Parquet particionado"]
    end
    subgraph APP["sis-mlops (monolito modular)"]
        direction TB
        D["data/<br/>ingesta · validación · preprocesamiento · EDA"]
        F["features/<br/>variables sin fuga"]
        T["training/<br/>split temporal · Strategy · Optuna · métricas"]
        P["persistence/<br/>Joblib + UBJSON · champion/challenger"]
        I["inference/<br/>pronóstico recursivo"]
        M["monitoring/<br/>PSI + KS · degradación"]
        A["api/<br/>FastAPI"]
        D --> F --> T --> P --> I --> A
        P --> M
    end
    S -->|"proyección + pre-agregación"| D
    P -.-> MLF["MLflow Registry"]
    A --> U["Usuarios / sistemas"]
    AF["Airflow"] -.->|orquesta CLI| APP
```

---

## Estructura de carpetas

```text
sis-mlops/
├── .github/workflows/sis-mlops-deploy.yml
├── airflow/dags/sis_mlops_dags.py
├── config/
│   ├── config.yaml
│   └── hyperparameters.yaml
├── datasets/{source,raw,interim,processed}/
├── docker/{mlflow,airflow}.Dockerfile
├── docs/PROMPT_Y_ARQUITECTURA.md
├── experiments/
├── logs/
├── models/
├── notebooks/01_eda_silver_sis.ipynb
├── postman/sis-mlops.postman_collection.json
├── reports/
├── src/sis_mlops/
│   ├── api/ · data/ · features/ · inference/ · monitoring/
│   ├── persistence/ · pipelines/ · training/
│   ├── cli.py · exceptions.py · logging_config.py · settings.py
├── tests/
│   ├── conftest.py · test_data.py · test_modeling.py · test_pipeline_e2e.py
├── check_deploy.sh
├── docker-compose.yml · Dockerfile · dvc.yaml
├── main.py · pyproject.toml
└── README.md
```

---

## Instalación local

```bash
python -m venv .venv
# Git Bash (Windows):
source .venv/Scripts/activate
# Linux / macOS:
# source .venv/bin/activate

pip install --upgrade pip
pip install -e ".[dev]"
cp .env.example .env
```

---

## Comandos CLI

Todas las etapas se ejecutan a través de `python main.py <comando>` (o `sis-mlops <comando>`):

```bash
python main.py seed                           # Genera datos sintéticos con esquema Silver
python main.py ingest                         # Ingesta con proyección y pre-agregación
python main.py validate                       # Validación de calidad y reporte JSON
python main.py preprocess                     # Limpieza, normalización y panel mensual
python main.py eda                            # EDA reproducible (JSON, Markdown y PNG)
python main.py features                       # Variables temporales sin fuga + transformador
python main.py optimize --n-trials 30         # Búsqueda de hiperparámetros con Optuna
python main.py train                          # Entrenamiento temporal + refit final
python main.py evaluate                       # Evaluación vs baselines + gráficos
python main.py register                       # Registro champion/challenger local + MLflow
python main.py models                         # Lista versiones registradas y champion
python main.py promote 2                      # Promoción manual de versión
python main.py predict --horizon 3            # Pronóstico recursivo multi-mes
python main.py monitor --retrain              # Drift (PSI + KS) y degradación
python main.py pipeline --eda --optimize      # Pipeline completo de extremo a extremo
python main.py serve                          # Levanta la API FastAPI
python main.py info                           # Muestra configuración activa
```

---

## Metodología ML

- **Sin fuga de información:** cada fila del periodo $t$ usa únicamente datos hasta $t - h$.
- **Partición estrictamente temporal:** `train → validation (early stopping) → test`.
- **Validación cruzada temporal:** ventana expansiva (`cv_folds`) para Optuna.
- **Baselines obligatorios:** *naive* (`lag_1`) y *seasonal naive* (`lag_12`).
- **Métrica principal:** WAPE ($\sum |y - \hat{y}| / \sum |y|$), complementada con MAE, RMSE, MAPE, sMAPE y $R^2$, más métricas desagregadas por serie (`metrics_by_group.csv`).
- **Entrenar ≠ publicar:** las series de `nivel_eess = "0"` aportan señal al entrenamiento global, pero se excluyen de la publicación en inferencia mediante `inference.exclude_values`.

---

## API REST

| Método | Endpoint | Descripción |
|---|---|---|
| `GET` | `/health` | Estado del servicio y del modelo cargado |
| `GET` | `/model/info` | Metadatos y métricas del modelo champion |
| `POST` | `/predict` | Pronóstico recursivo (`horizon`, filtros opcionales `region`, `nivel_eess`) |
| `POST` | `/model/reload` | Recarga en caliente del champion (protegido con `X-API-Key` si `API_KEY` está configurada) |

Se incluye colección lista para importar en [postman/sis-mlops.postman_collection.json](postman/sis-mlops.postman_collection.json).

---

## Calidad y pruebas

```bash
ruff check src tests
ruff format --check src tests
mypy
pytest --cov=sis_mlops
```

---

## Despliegue en servidor (Docker Compose)

1. Copiar `.env.example` a `.env` en `/u01/sis-mlops` y completar credenciales de MinIO y `API_PORT` (ej. `8010` si Kong ocupa `8000`).
2. Ejecutar verificación previa (solo lectura):
   ```bash
   bash check_deploy.sh
   ```
3. Levantar MLflow y API:
   ```bash
   docker compose build api mlflow
   docker compose up -d mlflow api
   ```
4. Ejecutar el primer entrenamiento:
   ```bash
   docker compose --profile jobs run --rm trainer pipeline --eda
   ```
5. *(Opcional)* Levantar Airflow:
   ```bash
   docker compose --profile airflow up -d airflow
   ```

Consulta [docs/PROMPT_Y_ARQUITECTURA.md](docs/PROMPT_Y_ARQUITECTURA.md) para decisiones arquitectónicas (ADRs), patrones aplicados y detalle técnico completo.
