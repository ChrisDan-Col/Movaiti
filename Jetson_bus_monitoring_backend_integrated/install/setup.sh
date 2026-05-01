#!/usr/bin/env bash
# =============================================================================
# Movaiti — Instalador automático para Jetson Nano (JetPack 4.6.x)
#
# Crea el entorno Python y deja la aplicación lista para ejecutarse desde
# Jetson_bus_monitoring_backend_integrated/. Idempotente: se puede re-ejecutar.
#
# Modos:
#   --mode venv    (recomendado) usa el Python 3.6 del sistema con
#                  `python3.6 -m venv --system-site-packages`. TensorRT y
#                  OpenCV del sistema quedan disponibles automáticamente.
#                  Más liviano y rápido en una Jetson 2 GB.
#
#   --mode conda   crea un env Miniforge (lo instala si falta). Útil si ya
#                  trabajas con conda. Requiere ~1 GB de disco extra para
#                  Miniforge, y exporta PYTHONPATH para acceder a TensorRT/cv2.
#
# Uso:
#   bash install/setup.sh                          # default: --mode venv --env-name movaiti_venv
#   bash install/setup.sh --mode venv --env-name miprueba
#   bash install/setup.sh --mode conda --env-name movaiti_env
#
# Tras finalizar, ejecuta:
#   source install/activate-<env-name>.sh
#   python install/verify.py --load-engines
#   python main.py --no-qr-validation --mode terminal
# =============================================================================

set -euo pipefail

# Forzar locale UTF-8: pip antiguo cae a ASCII si LC_* está vacío y falla al
# leer archivos con caracteres no ASCII.
export LC_ALL="${LC_ALL:-C.UTF-8}"
export LANG="${LANG:-C.UTF-8}"

# --- Argumentos ---
MODE="venv"
ENV_NAME=""
SKIP_APT="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)        MODE="$2"; shift 2 ;;
    --env-name)    ENV_NAME="$2"; shift 2 ;;
    --skip-apt)    SKIP_APT="1"; shift ;;
    -h|--help)
      sed -n '2,30p' "$0"
      exit 0
      ;;
    *) echo "Argumento desconocido: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "$ENV_NAME" ]]; then
  if [[ "$MODE" == "venv" ]]; then ENV_NAME="movaiti_venv"; else ENV_NAME="movaiti_env"; fi
fi

# --- Helpers ---
log()   { echo "[setup] $*"; }
warn()  { echo "[setup] WARN: $*" >&2; }
die()   { echo "[setup] ERROR: $*" >&2; exit 1; }

# --- Rutas ---
INSTALL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$INSTALL_DIR/.." && pwd)"
REQ_FILE="$INSTALL_DIR/requirements.txt"
ENV_FILE="$INSTALL_DIR/environment.yml"

# --- 1. Verificar plataforma ---
log "Verificando plataforma..."
[[ -f /etc/nv_tegra_release ]] || die "/etc/nv_tegra_release no existe. Este instalador es solo para Jetson."
L4T_HEAD="$(head -1 /etc/nv_tegra_release)"
L4T_MAJOR="$(echo "$L4T_HEAD" | grep -oP 'R\K\d+' | head -1 || true)"
log "L4T detectado: $L4T_HEAD"

# Este instalador está afinado para JetPack 4.6.x (L4T R32, Python 3.6, CUDA 10.2,
# TensorRT 8.2). En JetPack 5.x / 6.x cambian Python (3.8/3.10), CUDA (11.4/12.x)
# y la ruta de las bindings, así que abortamos en lugar de instalar mal.
if [[ "$L4T_MAJOR" != "32" ]]; then
  warn "Este instalador soporta JetPack 4.6.x (L4T R32). Detectado L4T R${L4T_MAJOR:-?}."
  warn "Para JetPack 5.x (Orin) o 6.x deberás adaptar versiones de pycuda/numpy/python en"
  warn "install/requirements.txt y los paths /usr/local/cuda-XX.Y / python3.X/dist-packages."
  warn "Continúo en modo best-effort: reportaré los errores específicos."
fi

# Detectar la versión de Python que usa JetPack (3.6 para R32, 3.8 para R35, 3.10 para R36).
PY_DIST=""
for ver in 3.6 3.8 3.10; do
  if [[ -d "/usr/lib/python${ver}/dist-packages/tensorrt" ]]; then
    PY_DIST="/usr/lib/python${ver}/dist-packages"
    PY_VER="$ver"
    break
  fi
done
[[ -n "$PY_DIST" ]] || die "No se encuentran las bindings de TensorRT en /usr/lib/python3.{6,8,10}/dist-packages/tensorrt. Reinstala el componente 'tensorrt' de JetPack."
log "Python de JetPack: $PY_VER  (bindings en $PY_DIST)"
[[ -d "$PY_DIST/cv2" ]] || die "No se encuentra OpenCV de NVIDIA en $PY_DIST/cv2."

# Detectar CUDA (10.2 en JetPack 4.6, 11.4 en 5.x, 12.x en 6.x).
CUDA_PATH=""
for ver in 10.2 11.4 12.2 12.6; do
  if [[ -d "/usr/local/cuda-${ver}" ]]; then
    CUDA_PATH="/usr/local/cuda-${ver}"
    CUDA_VER="$ver"
    break
  fi
done
[[ -n "$CUDA_PATH" ]] || die "No se encuentra CUDA en /usr/local/cuda-*. ¿JetPack está completo?"
CUDA_TARGET="$CUDA_PATH/targets/aarch64-linux"
log "CUDA: $CUDA_VER  ($CUDA_PATH)"

# --- 2. Paquetes APT ---
if [[ "$SKIP_APT" == "0" ]]; then
  log "Instalando paquetes apt (libzbar0, ffmpeg, build-essential, libffi-dev, libssl-dev)..."
  sudo apt-get update -y
  sudo apt-get install -y --no-install-recommends \
    libzbar0 ffmpeg build-essential pkg-config \
    libffi-dev libssl-dev \
    python3.6 python3.6-dev python3.6-venv \
    python3-pip
  log "Paquetes apt OK."
else
  log "Saltando paso apt (--skip-apt)."
fi

# --- 3. Variables de entorno necesarias para compilar pycuda y correr numpy ---
export PATH="$CUDA_PATH/bin:${PATH}"
export LD_LIBRARY_PATH="$CUDA_PATH/lib64:${LD_LIBRARY_PATH:-}"
export CPATH="$CUDA_TARGET/include:${CPATH:-}"
export LIBRARY_PATH="$CUDA_TARGET/lib:${LIBRARY_PATH:-}"
# Workaround imprescindible en Jetson Nano (Tegra X1, Cortex-A57): los wheels
# de numpy 1.19+ incluyen kernels SIMD que disparan SIGILL en este chip.
# Forzando ARMV8 a OpenBLAS evita el "Illegal instruction (core dumped)".
export OPENBLAS_CORETYPE="${OPENBLAS_CORETYPE:-ARMV8}"

# --- 4. Crear entorno y activador ---
ACTIVATOR="$INSTALL_DIR/activate-$ENV_NAME.sh"

case "$MODE" in
  venv)
    # Forzar el Python DEL SISTEMA (no el de un conda activo). Usamos la versión
    # detectada arriba a partir de las bindings de TensorRT instaladas por JetPack.
    SYS_PY="/usr/bin/python${PY_VER}"
    [[ -x "$SYS_PY" ]] || die "$SYS_PY no encontrado. Instala 'python${PY_VER}' del sistema antes de continuar."

    # Si hay un conda activo, lo "soltamos" para esta invocación: el venv
    # heredaría su site-packages y crearía un entorno mestizo.
    unset PYTHONHOME PYTHONPATH || true
    if [[ -n "${CONDA_PREFIX:-}" ]]; then
      warn "Detectado conda activo ($CONDA_PREFIX). Lo desactivo temporalmente para crear el venv."
      # Sólo se aplica a este script: no toca el shell del usuario.
      # shellcheck disable=SC1091
      source "$(conda info --base 2>/dev/null)/etc/profile.d/conda.sh" 2>/dev/null || true
      while [[ -n "${CONDA_PREFIX:-}" ]]; do conda deactivate || break; done
    fi

    VENV_PATH="$PROJECT_DIR/.venvs/$ENV_NAME"
    log "Creando venv en $VENV_PATH (con $SYS_PY + system-site-packages)..."
    if [[ ! -d "$VENV_PATH" ]]; then
      "$SYS_PY" -m venv --system-site-packages "$VENV_PATH"
    else
      log "venv ya existe; reutilizando."
    fi

    # Actualiza pip/wheel/setuptools dentro del venv. Para Python 3.6 fijamos
    # versiones antiguas (pip 22+ y setuptools 60+ requieren Python >= 3.7).
    if [[ "$PY_VER" == "3.6" ]]; then
      "$VENV_PATH/bin/python" -m pip install --upgrade "pip<22" "wheel<0.38" "setuptools<60"
    else
      "$VENV_PATH/bin/python" -m pip install --upgrade pip wheel setuptools
    fi

    log "Instalando dependencias pip..."
    "$VENV_PATH/bin/pip" install --no-cache-dir -r "$REQ_FILE"

    cat > "$ACTIVATOR" <<EOF
# Activador del entorno venv "$ENV_NAME" para Movaiti.
# Genera un shell con CUDA + venv listo. Source-lo, no lo ejecutes:
#     source install/activate-$ENV_NAME.sh
export PATH="$CUDA_PATH/bin:\${PATH}"
export LD_LIBRARY_PATH="$CUDA_PATH/lib64:\${LD_LIBRARY_PATH:-}"
export CPATH="$CUDA_TARGET/include:\${CPATH:-}"
export LIBRARY_PATH="$CUDA_TARGET/lib:\${LIBRARY_PATH:-}"
# Workaround Tegra X1: numpy >=1.19 lanza SIGILL si OpenBLAS detecta SIMD no
# soportada. Necesario en Nano (Maxwell/Cortex-A57); inocuo en Orin/Xavier.
export OPENBLAS_CORETYPE="\${OPENBLAS_CORETYPE:-ARMV8}"
# Anteponer dist-packages de JetPack al PYTHONPATH para que 'import cv2'
# devuelva la build NVIDIA (4.x con CUDA/GStreamer) en vez del cv2 3.2.0 de
# Ubuntu 18.04, y para asegurar tensorrt/graphsurgeon/uff accesibles.
# Esa carpeta solo contiene paquetes JetPack: no colisiona con el venv.
# (Un .pth en el venv no funciona: las dist-packages del sistema todavia
# no estan en sys.path cuando site.py procesa el .pth del venv.)
export PYTHONPATH="$PY_DIST\${PYTHONPATH:+:\$PYTHONPATH}"
source "$VENV_PATH/bin/activate"
EOF
    chmod +x "$ACTIVATOR"
    log "Activador creado: $ACTIVATOR"
    ;;

  conda)
    # Localizar / instalar Miniforge.
    if command -v conda >/dev/null 2>&1; then
      CONDA_BASE="$(conda info --base)"
    elif [[ -d "$HOME/miniforge3" ]]; then
      CONDA_BASE="$HOME/miniforge3"
    else
      log "Miniforge no detectado, descargándolo..."
      MF_INSTALLER="/tmp/Miniforge3-Linux-aarch64.sh"
      curl -L -o "$MF_INSTALLER" https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-aarch64.sh
      bash "$MF_INSTALLER" -b -p "$HOME/miniforge3"
      rm -f "$MF_INSTALLER"
      CONDA_BASE="$HOME/miniforge3"
    fi
    # shellcheck disable=SC1091
    source "$CONDA_BASE/etc/profile.d/conda.sh"

    if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
      log "Conda env '$ENV_NAME' ya existe; actualizando dependencias pip..."
      conda env update -n "$ENV_NAME" -f "$ENV_FILE"
    else
      log "Creando conda env '$ENV_NAME' desde $ENV_FILE..."
      # Generar un environment.yml temporal con el nombre solicitado.
      TMP_ENV="$(mktemp)"
      sed "s/^name:.*/name: $ENV_NAME/" "$ENV_FILE" > "$TMP_ENV"
      conda env create -f "$TMP_ENV"
      rm -f "$TMP_ENV"
    fi

    cat > "$ACTIVATOR" <<EOF
# Activador conda "$ENV_NAME" para Movaiti.
# Source-lo:  source install/activate-$ENV_NAME.sh
export PATH="$CUDA_PATH/bin:\${PATH}"
export LD_LIBRARY_PATH="$CUDA_PATH/lib64:\${LD_LIBRARY_PATH:-}"
export CPATH="$CUDA_TARGET/include:\${CPATH:-}"
export LIBRARY_PATH="$CUDA_TARGET/lib:\${LIBRARY_PATH:-}"
# Workaround Tegra X1: numpy >=1.19 lanza SIGILL si OpenBLAS detecta SIMD no
# soportada. Necesario en Nano (Maxwell/Cortex-A57); inocuo en Orin/Xavier.
export OPENBLAS_CORETYPE="\${OPENBLAS_CORETYPE:-ARMV8}"
# Conda no hereda PYTHONPATH del sistema; lo añadimos para acceder a
# tensorrt y cv2 instalados por JetPack.
export PYTHONPATH="$PY_DIST:\${PYTHONPATH:-}"
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"
EOF
    chmod +x "$ACTIVATOR"
    log "Activador creado: $ACTIVATOR"
    ;;

  *)
    die "Modo desconocido: '$MODE'. Usa --mode venv|conda."
    ;;
esac

# --- 5. Verificación ---
# Ejecutamos verify.py en un subshell *limpio* (env -i) que sólo carga el
# activador. Así reproducimos exactamente el entorno con el que el usuario
# va a trabajar, sin contaminación de PYTHONPATH/CONDA del shell padre.
log "Ejecutando verify.py para confirmar que todo importa..."
env -i HOME="$HOME" TERM="${TERM:-xterm}" PATH="/usr/bin:/bin" \
  bash -lc "source '$ACTIVATOR' && python '$INSTALL_DIR/verify.py'"

log ""
log "================================================================"
log " Instalación completada. Entorno: $ENV_NAME ($MODE)"
log ""
log " Próximos pasos:"
log "   source install/activate-$ENV_NAME.sh"
log "   python install/verify.py --load-engines     # opcional"
log "   python main.py --no-qr-validation --mode terminal"
log "================================================================"
