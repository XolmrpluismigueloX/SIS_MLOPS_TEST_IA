#!/usr/bin/env bash
# Script de verificación de solo lectura antes del primer entrenamiento/despliegue en VPS.
set -euo pipefail

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

ok()   { echo -e "${GREEN}[OK]${NC} $1"; }
warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }
fail() { echo -e "${RED}[FAIL]${NC} $1"; }

echo "=== Verificación de despliegue sis-mlops (solo lectura) ==="
echo "Directorio actual: $(pwd)"

# 1. Archivos clave del proyecto
for f in main.py pyproject.toml Dockerfile docker-compose.yml config/config.yaml config/hyperparameters.yaml; do
  if [ -f "$f" ]; then ok "Existe $f"; else fail "Falta $f"; fi
done

# 2. Restos copiados desde Windows
for bad in .venv __pycache__ .mypy_cache .pytest_cache; do
  if [ -e "$bad" ]; then
    warn "Se encontró '$bad' en el servidor (desplegar siempre vía Git, no copiando carpetas de Windows)."
  else
    ok "Sin restos de '$bad'"
  fi
done

# 3. Archivo .env
if [ -f ".env" ]; then
  ok "Existe .env"
  if grep -q "cambiar" .env; then
    warn "El archivo .env todavía contiene valores por defecto ('cambiar')."
  fi
else
  fail "Falta .env (copia .env.example a .env y completa las credenciales)."
fi

# 4. Permisos UID 1000 en carpetas montadas
for d in datasets models reports experiments logs; do
  if [ -d "$d" ]; then
    uid=$(stat -c '%u' "$d" 2>/dev/null || echo "desconocido")
    if [ "$uid" = "1000" ]; then
      ok "Carpeta $d pertenece a UID 1000"
    else
      warn "Carpeta $d pertenece a UID $uid (el contenedor usa UID 1000; ajusta con: sudo chown -R 1000:1000 $d)"
    fi
  else
    warn "No existe la carpeta $d"
  fi
done

# 5. Docker y Docker Compose
if command -v docker >/dev/null 2>&1; then
  ok "Docker instalado: $(docker --version)"
  if docker compose version >/dev/null 2>&1; then
    ok "Docker Compose disponible: $(docker compose version)"
  else
    fail "docker compose no disponible"
  fi
else
  fail "Docker no está instalado"
fi

# 6. Puertos ocupados en el host
if command -v ss >/dev/null 2>&1; then
  echo "--- Puertos en escucha relevantes (8000, 8010, 5000, 8080, 9000) ---"
  ss -tlnp 2>/dev/null | grep -E ':(8000|8010|5000|8080|9000)\b' || echo "Ninguno de esos puertos aparece ocupado."
fi

# 7. MinIO en el host
if curl -fsS http://127.0.0.1:9000/minio/health/live >/dev/null 2>&1; then
  ok "MinIO responde en 127.0.0.1:9000"
else
  warn "MinIO no respondió en 127.0.0.1:9000 (verifica servicio systemd y escucha en 0.0.0.0:9000)"
fi

echo "=== Fin de la verificación ==="
