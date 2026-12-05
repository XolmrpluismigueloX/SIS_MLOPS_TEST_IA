"""Punto de entrada único de la CLI de sis-mlops.

Funciona tanto con el paquete instalado (`pip install -e .`) como sin instalar,
agregando `src/` al `sys.path` cuando corresponde.
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
if SRC_DIR.exists() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sis_mlops.cli import app  # noqa: E402

if __name__ == "__main__":
    app()
