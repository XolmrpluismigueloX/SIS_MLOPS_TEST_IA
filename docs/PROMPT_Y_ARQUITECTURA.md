# Arquitectura y Decisiones Técnicas — `sis-mlops`

## 1. Decisiones arquitectónicas (ADRs)

### ADR-001: Monolito modular en Python
- **Contexto:** Equipo compacto operando un pipeline de series de tiempo desde MinIO Silver hasta una API de predicción, desplegado en un único VPS Linux.
- **Decisión:** Construir un monolito modular instalable (`src/sis_mlops/`) separado por dominios (`data`, `features`, `training`, `persistence`, `inference`, `monitoring`, `pipelines`, `api`), integrando MinIO, MLflow, Airflow y Kong como servicios externos.
- **Alternativas descartadas:** Microservicios independientes por etapa (mayor sobrecarga operativa y latencia de serialización sin beneficio en esta escala).
- **Consecuencias:** Código simple de probar y desplegar, manteniendo fronteras limpias que permiten extraer módulos a servicios independientes en el futuro.

### ADR-002: Ingesta con proyección de columnas y pre-agregación por archivo
- **Contexto:** La capa Silver en MinIO supera ~75 millones de filas en cientos de archivos Parquet con 21 columnas en formato texto (`string`).
- **Decisión:** Proyectar solo las columnas necesarias (`ano`, `mes`, `region`, `nivel_eess`, `atenciones`) y pre-agregar por periodo y grupo al leer cada archivo.
- **Alternativas descartadas:** Cargar todos los Parquet en memoria con `pd.read_parquet` sobre la carpeta completa (desborda RAM) o desplegar Spark solo para una agregación mensual.
- **Consecuencias:** Consumo constante y bajo de RAM; la ingesta produce un dataset compacto listo para validación y preprocesamiento.

### ADR-003: WAPE como métrica principal y separación entre entrenamiento y publicación
- **Contexto:** Series de bajo volumen (`nivel_eess = "0"`) distorsionan el MAPE global, pero eliminarlas del entrenamiento degrada la precisión en niveles I, II y III.
- **Decisión:** Adoptar WAPE como métrica principal de evaluación y promoción champion/challenger, entrenar el modelo global con todos los niveles y filtrar `nivel_eess = "0"` únicamente en publicación (`inference.exclude_values`).
- **Alternativas descartadas:** Optimizar por MAPE global o excluir `nivel_eess = "0"` en preprocesamiento.
- **Consecuencias:** Mejor generalización global y salidas limpias para consumo operativo.

### ADR-004: Transformación del objetivo (`target_transform: none`)
- **Contexto:** Se evaluó aplicar `log1p` sobre `atenciones` para estabilizar varianza.
- **Decisión:** Mantener `target_transform: none` por defecto y conservar `log1p` como opción configurable para futuros experimentos.
- **Alternativas descartadas:** Forzar `log1p` (en pruebas con datos reales empeoró el WAPE de ~4.8 % a ~8.8 %).
- **Consecuencias:** Menor error en el volumen agregado sin perder la capacidad de experimentar por YAML.

---

## 2. Patrones de diseño implementados

| Patrón | Implementación en `sis_mlops` |
|---|---|
| **Pipeline** | `Pipeline`, `PipelineStep`, `IngestStep`, `ValidateStep`, `PreprocessStep`, `FeaturesStep`, `OptimizeStep`, `TrainStep`, `EvaluateStep`, `RegisterStep`, `PredictStep`, `MonitorStep` |
| **Strategy** | `ModelStrategy` → `XGBoostStrategy`, `RandomForestStrategy` |
| **Factory** | `ModelFactory`, `build_repository()` |
| **Repository** | `DataRepository` (`Protocol`) → `LocalParquetRepository`, `MinioParquetRepository` |
| **Adapter** | `MinioStorage`, `MLflowModelRegistry` |
| **Dependency Injection** | `PipelineContext(config, hyperparameters, settings, state, options)` |
| **Configuration** | `AppConfig`, `HyperparametersConfig`, `EnvSettings` (Pydantic `extra="forbid"` + `.env`) |
| **Facade / Service** | `ModelRegistryService`, `ModelService` |

---

## 3. Vista de despliegue

```mermaid
flowchart TB
    subgraph HOST["VPS Contabo · Ubuntu 24.04 · /u01"]
        MINIO["MinIO (systemd) :9000 / :9001"]
        KONG["Kong API Gateway :8000"]
        subgraph DOCKER["Docker Compose · /u01/sis-mlops"]
            API["sis-mlops-api · 127.0.0.1:${API_PORT}"]
            TR["sis-mlops-trainer (job)"]
            MLF["sis-mlops-mlflow · 127.0.0.1:5000"]
            AF["sis-mlops-airflow (perfil) · 127.0.0.1:8080"]
        end
        VOL[("datasets · models · reports · experiments · logs")]
    end
    TR -->|host.docker.internal:9000| MINIO
    MLF -->|artefactos S3| MINIO
    API --- VOL
    TR --- VOL
    AF -->|ejecuta CLI| TR
    KONG -.->|HTTPS + API_KEY| API
```

---

## 4. Verificación y resultados

Los resultados de referencia sobre datos reales (test jul–dic 2025) alcanzan WAPE de **4.85 %** con XGBoost frente a **6.44 %** del mejor baseline ($R^2 = 0.991$). Para desarrollo local y CI sin acceso al data lake, el generador sintético (`python main.py seed`) replica el esquema Silver completo de 21 columnas `string`.
