"""Adaptador para el cliente de MinIO (patrón Adapter).

Encapsula el SDK oficial `minio` para listar objetos Parquet, descargarlos en memoria
y subir artefactos del proyecto sin exponer detalles del SDK al resto del dominio.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

from minio import Minio
from minio.error import S3Error

from sis_mlops.exceptions import DataSourceError
from sis_mlops.logging_config import get_logger
from sis_mlops.settings import EnvSettings

logger = get_logger(__name__)


class MinioStorage:
    """Adaptador de acceso a objetos S3/MinIO."""

    def __init__(
        self,
        endpoint: str,
        access_key: str,
        secret_key: str,
        secure: bool = False,
    ) -> None:
        if not endpoint:
            msg = "MINIO_ENDPOINT no puede estar vacío."
            raise DataSourceError(msg)
        self._endpoint = endpoint
        self._client = Minio(
            endpoint=endpoint,
            access_key=access_key,
            secret_key=secret_key,
            secure=secure,
        )

    @classmethod
    def from_settings(cls, settings: EnvSettings) -> MinioStorage:
        """Crea el adaptador desde `EnvSettings` sin registrar secretos en logs."""
        return cls(
            endpoint=settings.minio_endpoint,
            access_key=settings.minio_access_key.get_secret_value(),
            secret_key=settings.minio_secret_key.get_secret_value(),
            secure=settings.minio_secure,
        )

    def list_parquet_objects(self, bucket: str, prefix: str) -> list[str]:
        """Lista objetos `*.parquet` bajo el prefijo indicado (ignora `_SUCCESS.json`, etc.)."""
        try:
            objects = self._client.list_objects(bucket, prefix=prefix, recursive=True)
            parquet_keys = sorted(
                obj.object_name
                for obj in objects
                if obj.object_name and obj.object_name.lower().endswith(".parquet")
            )
        except S3Error as exc:
            msg = f"Error al listar objetos en MinIO ({bucket}/{prefix}): {exc}"
            raise DataSourceError(msg) from exc
        except Exception as exc:
            msg = f"No se pudo conectar a MinIO en {self._endpoint}: {exc}"
            raise DataSourceError(msg) from exc

        logger.info(
            "Encontrados %d archivos Parquet en s3://%s/%s", len(parquet_keys), bucket, prefix
        )
        return parquet_keys

    def read_bytes(self, bucket: str, object_name: str) -> BytesIO:
        """Descarga un objeto de MinIO en memoria como `BytesIO`."""
        response = None
        try:
            response = self._client.get_object(bucket, object_name)
            return BytesIO(response.read())
        except Exception as exc:
            msg = f"Error al leer s3://{bucket}/{object_name}: {exc}"
            raise DataSourceError(msg) from exc
        finally:
            if response is not None:
                response.close()
                response.release_conn()

    def ensure_bucket(self, bucket: str) -> None:
        """Crea el bucket si todavía no existe."""
        try:
            if not self._client.bucket_exists(bucket):
                self._client.make_bucket(bucket)
                logger.info("Bucket '%s' creado en MinIO.", bucket)
        except Exception as exc:
            msg = f"No se pudo verificar/crear el bucket '{bucket}': {exc}"
            raise DataSourceError(msg) from exc

    def upload_file(self, bucket: str, object_name: str, local_path: Path) -> str:
        """Sube un archivo local a MinIO y devuelve su URI `s3://`."""
        if not local_path.exists():
            msg = f"No existe el archivo local a subir: {local_path}"
            raise DataSourceError(msg)
        self.ensure_bucket(bucket)
        try:
            self._client.fput_object(bucket, object_name, str(local_path))
        except Exception as exc:
            msg = f"Error al subir {local_path} a s3://{bucket}/{object_name}: {exc}"
            raise DataSourceError(msg) from exc
        uri = f"s3://{bucket}/{object_name}"
        logger.info("Artefacto subido a %s", uri)
        return uri
