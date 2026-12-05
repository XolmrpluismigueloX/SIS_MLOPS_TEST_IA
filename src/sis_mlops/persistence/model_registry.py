"""Registro champion/challenger local + adaptador MLflow + subida opcional a MinIO.

Implementa los patrones Adapter (`MLflowModelRegistry`) y Facade/Service (`ModelRegistryService`).
Las versiones locales se guardan en `models/registry/vNNNN/` con índice `registry.json`.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sis_mlops.data.minio_client import MinioStorage
from sis_mlops.exceptions import ModelNotFoundError, SisMlopsError
from sis_mlops.logging_config import get_logger
from sis_mlops.persistence.joblib_manager import ModelBundle, load_model_bundle
from sis_mlops.settings import AppConfig, EnvSettings
from sis_mlops.training.evaluator import is_higher_better
from sis_mlops.training.trainer import (
    HOLDOUT_PREDICTIONS_FILENAME,
    MODEL_BUNDLE_FILENAME,
    MODEL_METADATA_FILENAME,
)

logger = get_logger(__name__)

REGISTRY_DIRNAME = "registry"
REGISTRY_INDEX_FILENAME = "registry.json"


def should_promote(
    challenger_value: float,
    champion_value: float | None,
    primary_metric: str,
    tolerance: float = 0.0,
) -> bool:
    """Determina si el challenger mejora al champion respetando `promotion_tolerance`."""
    if champion_value is None:
        return True
    if is_higher_better(primary_metric):
        return challenger_value >= champion_value + tolerance
    return challenger_value <= champion_value - tolerance


@dataclass
class RegistryEntry:
    """Metadatos de una versión almacenada en el registro local."""

    version: int
    version_dir: str
    created_at: str
    algorithm: str
    primary_metric: str
    metric_value: float
    test_metrics: dict[str, float]
    promoted: bool
    mlflow_run_id: str | None = None
    minio_uris: list[str] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# =============================================================================
# Registro local (models/registry/)
# =============================================================================


class LocalModelRegistry:
    """Gestiona versiones inmutables (`v0001/`, `v0002/`, ...) y el puntero `champion`."""

    def __init__(self, models_dir: Path) -> None:
        self._models_dir = models_dir
        self._registry_dir = models_dir / REGISTRY_DIRNAME
        self._index_path = self._registry_dir / REGISTRY_INDEX_FILENAME

    def _load_index(self) -> dict[str, Any]:
        if not self._index_path.exists():
            return {"champion_version": None, "versions": []}
        return json.loads(self._index_path.read_text(encoding="utf-8"))

    def _save_index(self, data: dict[str, Any]) -> None:
        self._registry_dir.mkdir(parents=True, exist_ok=True)
        self._index_path.write_text(
            json.dumps(data, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )

    def list_versions(self) -> tuple[int | None, list[dict[str, Any]]]:
        """Devuelve `(champion_version, lista_de_versiones)`."""
        index = self._load_index()
        return index.get("champion_version"), list(index.get("versions", []))

    def get_champion_entry(self) -> dict[str, Any] | None:
        champion_version, versions = self.list_versions()
        if champion_version is None:
            return None
        for item in versions:
            if item.get("version") == champion_version:
                return item
        return None

    def register(
        self,
        source_dir: Path,
        metadata: dict[str, Any],
        primary_metric: str,
        tolerance: float = 0.0,
        force_promote: bool = False,
        mlflow_run_id: str | None = None,
        minio_uris: list[str] | None = None,
    ) -> RegistryEntry:
        """Copia los artefactos entrenados a una nueva versión y decide promoción champion."""
        index = self._load_index()
        versions: list[dict[str, Any]] = list(index.get("versions", []))
        next_version = max((int(v["version"]) for v in versions), default=0) + 1
        version_name = f"v{next_version:04d}"
        version_dir = self._registry_dir / version_name
        version_dir.mkdir(parents=True, exist_ok=True)

        for fname in (
            MODEL_BUNDLE_FILENAME,
            MODEL_METADATA_FILENAME,
            HOLDOUT_PREDICTIONS_FILENAME,
            "model.ubj",
            "model.rf.joblib",
        ):
            src = source_dir / fname
            if src.exists():
                shutil.copy2(src, version_dir / fname)

        test_metrics: dict[str, float] = dict(metadata.get("test_metrics", {}))
        challenger_val = float(test_metrics.get(primary_metric, 0.0))

        champion_entry = self.get_champion_entry()
        champion_val = float(champion_entry["metric_value"]) if champion_entry else None
        promoted = force_promote or should_promote(
            challenger_value=challenger_val,
            champion_value=champion_val,
            primary_metric=primary_metric,
            tolerance=tolerance,
        )

        entry = RegistryEntry(
            version=next_version,
            version_dir=str(version_dir),
            created_at=datetime.now(UTC).isoformat(),
            algorithm=str(metadata.get("algorithm", "unknown")),
            primary_metric=primary_metric,
            metric_value=round(challenger_val, 6),
            test_metrics=test_metrics,
            promoted=promoted,
            mlflow_run_id=mlflow_run_id,
            minio_uris=minio_uris,
        )
        versions.append(entry.to_dict())
        index["versions"] = versions
        if promoted:
            index["champion_version"] = next_version
        self._save_index(index)

        logger.info(
            "Modelo registrado en %s | %s=%.4f | promovido=%s",
            version_name,
            primary_metric.upper(),
            challenger_val,
            promoted,
        )
        return entry

    def promote(self, version: int) -> dict[str, Any]:
        """Promueve manualmente una versión existente como `champion`."""
        index = self._load_index()
        versions: list[dict[str, Any]] = list(index.get("versions", []))
        target = next((v for v in versions if int(v["version"]) == version), None)
        if target is None:
            msg = f"No existe la versión v{version:04d} en el registro local."
            raise ModelNotFoundError(msg)

        index["champion_version"] = version
        for item in versions:
            item["promoted"] = int(item["version"]) == version
        self._save_index(index)
        logger.info("Versión v%04d promovida manualmente a champion.", version)
        return target

    def load_champion_bundle(self) -> tuple[ModelBundle, int | None]:
        """Carga el `ModelBundle` del champion registrado (o el último modelo en `models/`)."""
        champion = self.get_champion_entry()
        if champion is not None:
            bundle_path = Path(champion["version_dir"]) / MODEL_BUNDLE_FILENAME
            if bundle_path.exists():
                return load_model_bundle(bundle_path), int(champion["version"])

        fallback = self._models_dir / MODEL_BUNDLE_FILENAME
        return load_model_bundle(fallback), None


# =============================================================================
# Adapter MLflow
# =============================================================================


class MLflowModelRegistry:
    """Adaptador de MLflow para registrar métricas, parámetros, artefactos y alias champion."""

    def __init__(self, config: AppConfig, settings: EnvSettings) -> None:
        self._config = config
        self._settings = settings

    def log_and_register(
        self,
        models_dir: Path,
        metadata: dict[str, Any],
        promote: bool,
    ) -> str | None:
        """Registra la corrida y el modelo PyFunc en MLflow; devuelve `run_id` si tuvo éxito."""
        if not self._config.mlflow.enabled:
            return None

        try:
            import mlflow
            from mlflow.tracking import MlflowClient

            from sis_mlops.persistence.mlflow_pyfunc import SisForecastPyFuncModel

            mlflow.set_tracking_uri(self._settings.mlflow_tracking_uri)
            mlflow.set_experiment(self._config.mlflow.experiment_name)

            with mlflow.start_run(run_name=f"train-{metadata.get('algorithm', 'model')}") as run:
                run_id = run.info.run_id
                mlflow.log_params(
                    {
                        "algorithm": metadata.get("algorithm"),
                        "package_version": metadata.get("package_version"),
                        "refit_on_full_data": metadata.get("refit_on_full_data"),
                        **{f"hp_{k}": v for k, v in dict(metadata.get("params", {})).items()},
                    }
                )
                for split_key in ("validation_metrics", "test_metrics"):
                    prefix = "val" if split_key == "validation_metrics" else "test"
                    for m_name, m_val in dict(metadata.get(split_key, {})).items():
                        mlflow.log_metric(f"{prefix}_{m_name}", float(m_val))

                bundle_path = models_dir / MODEL_BUNDLE_FILENAME
                metadata_path = models_dir / MODEL_METADATA_FILENAME
                if metadata_path.exists():
                    mlflow.log_artifact(str(metadata_path))

                model_info = mlflow.pyfunc.log_model(
                    artifact_path="model",
                    python_model=SisForecastPyFuncModel(),
                    artifacts={"model_bundle": str(bundle_path)},
                    registered_model_name=self._config.mlflow.registered_model_name,
                )

                if promote and model_info.registered_model_version:
                    client = MlflowClient()
                    client.set_registered_model_alias(
                        name=self._config.mlflow.registered_model_name,
                        alias=self._config.mlflow.champion_alias,
                        version=str(model_info.registered_model_version),
                    )
                logger.info("Modelo registrado en MLflow (run_id=%s).", run_id)
                return run_id
        except Exception as exc:
            if self._config.mlflow.required:
                msg = f"Fallo obligatorio al registrar en MLflow: {exc}"
                raise SisMlopsError(msg) from exc
            logger.warning("MLflow no disponible (%s); continuando con registro local.", exc)
            return None


# =============================================================================
# Facade / Service
# =============================================================================


class ModelRegistryService:
    """Fachada que coordina el registro local, MLflow y la subida de artefactos a MinIO."""

    def __init__(self, config: AppConfig, settings: EnvSettings) -> None:
        self._config = config
        self._settings = settings
        self.local = LocalModelRegistry(config.paths.models)
        self.mlflow = MLflowModelRegistry(config, settings)

    def register_latest(self, force_promote: bool = False) -> RegistryEntry:
        """Registra el modelo recién entrenado en `models/` en local, MLflow y MinIO."""
        models_dir = self._config.paths.models
        metadata_path = models_dir / MODEL_METADATA_FILENAME
        if not metadata_path.exists():
            msg = f"No existe {metadata_path}. Ejecute primero: python main.py train"
            raise ModelNotFoundError(msg)

        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        primary = self._config.evaluation.primary_metric
        tolerance = self._config.evaluation.promotion_tolerance

        champion_entry = self.local.get_champion_entry()
        champion_val = float(champion_entry["metric_value"]) if champion_entry else None
        challenger_val = float(metadata.get("test_metrics", {}).get(primary, 0.0))
        will_promote = force_promote or should_promote(
            challenger_val, champion_val, primary, tolerance
        )

        run_id = self.mlflow.log_and_register(models_dir, metadata, promote=will_promote)

        minio_uris: list[str] = []
        if self._config.artifacts.upload_to_minio:
            try:
                storage = MinioStorage.from_settings(self._settings)
                prefix = self._config.artifacts.prefix.rstrip("/")
                stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
                for fname in (MODEL_BUNDLE_FILENAME, MODEL_METADATA_FILENAME, "model.ubj"):
                    fpath = models_dir / fname
                    if fpath.exists():
                        uri = storage.upload_file(
                            bucket=self._config.artifacts.bucket,
                            object_name=f"{prefix}/{stamp}/{fname}",
                            local_path=fpath,
                        )
                        minio_uris.append(uri)
            except Exception as exc:
                logger.warning("No se pudieron subir artefactos a MinIO: %s", exc)

        entry = self.local.register(
            source_dir=models_dir,
            metadata=metadata,
            primary_metric=primary,
            tolerance=tolerance,
            force_promote=force_promote,
            mlflow_run_id=run_id,
            minio_uris=minio_uris or None,
        )

        report_path = self._config.paths.reports / "registry" / "registry_report.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(entry.to_dict(), indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        return entry
