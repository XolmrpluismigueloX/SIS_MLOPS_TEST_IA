"""Generador de datos sintéticos con el esquema exacto de la capa Silver del SIS.

Permite desarrollar, depurar y ejecutar pruebas de extremo a extremo sin acceso a MinIO.
Todas las 21 columnas se generan como `string`, replicando tildes inconsistentes,
niveles de establecimiento (0, I, II, III) y archivos auxiliares como `_SUCCESS.json`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from sis_mlops.logging_config import get_logger

logger = get_logger(__name__)

SILVER_COLUMNS: tuple[str, ...] = (
    "ano",
    "mes",
    "region",
    "provincia",
    "ubigeo_distrito",
    "distrito",
    "cod_unidad_ejecutora",
    "desc_unidad_ejecutora",
    "cod_ipress",
    "ipress",
    "nivel_eess",
    "plan_seguro",
    "cod_servicio",
    "desc_servicio",
    "sexo",
    "grupo_edad",
    "atenciones",
    "_anio_origen",
    "_semestre_origen",
    "_archivo_origen",
    "_archivo_interno",
)

DEFAULT_REGIONS: tuple[str, ...] = (
    "LIMA",
    "ÁNCASH",
    "AREQUIPA",
    "CUSCO",
    "PIURA",
    "LA LIBERTAD",
)

DEFAULT_LEVELS: tuple[str, ...] = ("0", "I", "II", "III")

_SERVICES: tuple[tuple[str, str], ...] = (
    ("056", "CONSULTA EXTERNA"),
    ("062", "ATENCION DE EMERGENCIA"),
    ("071", "CONTROL PRENATAL"),
    ("001", "CONTROL DE CRECIMIENTO Y DESARROLLO"),
)


def generate_synthetic_silver_dataset(
    output_dir: Path,
    start_year: int = 2021,
    end_year: int = 2024,
    regions: tuple[str, ...] = DEFAULT_REGIONS,
    levels: tuple[str, ...] = DEFAULT_LEVELS,
    rows_per_series_month: int = 3,
    seed: int = 42,
    include_accent_variants: bool = True,
) -> list[Path]:
    """Genera Parquet particionados por año/semestre con las 21 columnas `str` de Silver."""
    rng = np.random.default_rng(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    written_files: list[Path] = []

    region_base = {region: float(rng.uniform(400.0, 2500.0)) for region in regions}
    level_scale = {"0": 0.04, "I": 1.4, "II": 0.9, "III": 0.65}

    total_months = (end_year - start_year + 1) * 12
    month_index = 0

    for year in range(start_year, end_year + 1):
        for semester in (1, 2):
            months = range(1, 7) if semester == 1 else range(7, 13)
            rows: list[dict[str, str]] = []
            part_dir = output_dir / f"anio={year}" / f"atenciones_sis_{year}"
            part_dir.mkdir(parents=True, exist_ok=True)
            filename = f"part-{semester:03d}-00001.parquet"
            file_path = part_dir / filename

            for month in months:
                month_index += 1
                trend = 1.0 + 0.18 * (month_index / max(total_months, 1))
                seasonality = 1.0 + 0.15 * np.sin(2.0 * np.pi * month / 12.0)

                for region in regions:
                    for level in levels:
                        base = region_base[region] * level_scale.get(level, 0.5)
                        monthly_mean = base * trend * seasonality
                        per_row_mean = max(monthly_mean / max(rows_per_series_month, 1), 1.0)

                        for idx in range(rows_per_series_month):
                            val = int(max(1, round(rng.normal(per_row_mean, per_row_mean * 0.08))))
                            svc_code, svc_desc = _SERVICES[(month + idx) % len(_SERVICES)]
                            raw_region = region
                            if include_accent_variants and region == "ÁNCASH" and (month % 2 == 0):
                                raw_region = "ANCASH"

                            rows.append(
                                {
                                    "ano": str(year),
                                    "mes": f"{month:02d}",
                                    "region": raw_region,
                                    "provincia": "" if idx == 0 else f"PROV_{raw_region[:4]}",
                                    "ubigeo_distrito": f"{(abs(hash(region)) % 25) + 1:02d}0101",
                                    "distrito": "" if idx == 0 else f"DIST_{raw_region[:4]}",
                                    "cod_unidad_ejecutora": f"UE{idx + 1:03d}",
                                    "desc_unidad_ejecutora": f"RED DE SALUD {raw_region}",
                                    "cod_ipress": f"{10000 + idx:08d}",
                                    "ipress": f"EESS {raw_region} {level}",
                                    "nivel_eess": level,
                                    "plan_seguro": "SIS GRATUITO",
                                    "cod_servicio": svc_code,
                                    "desc_servicio": svc_desc,
                                    "sexo": "F" if idx % 2 == 0 else "M",
                                    "grupo_edad": "18-29" if idx % 2 == 0 else "30-59",
                                    "atenciones": str(val),
                                    "_anio_origen": str(year),
                                    "_semestre_origen": f"S{semester}",
                                    "_archivo_origen": f"sis_{year}_s{semester}.zip",
                                    "_archivo_interno": f"atenciones_{year}_{month:02d}.csv",
                                }
                            )

            df = pd.DataFrame(rows, columns=list(SILVER_COLUMNS)).astype("string")
            df.to_parquet(file_path, index=False)
            written_files.append(file_path)

            success_marker = part_dir / "_SUCCESS.json"
            success_marker.write_text(
                json.dumps({"status": "ok", "year": year, "semester": semester}, indent=2),
                encoding="utf-8",
            )

    logger.info(
        "Dataset sintético Silver generado: %d archivos Parquet en %s (%d-%d).",
        len(written_files),
        output_dir,
        start_year,
        end_year,
    )
    return written_files
