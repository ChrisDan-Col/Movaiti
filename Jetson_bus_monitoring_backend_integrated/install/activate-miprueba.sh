# Activador del entorno venv "miprueba" para Movaiti.
# Genera un shell con CUDA + venv listo. Source-lo, no lo ejecutes:
#     source install/activate-miprueba.sh
export PATH="/usr/local/cuda-10.2/bin:${PATH}"
export LD_LIBRARY_PATH="/usr/local/cuda-10.2/lib64:${LD_LIBRARY_PATH:-}"
export CPATH="/usr/local/cuda-10.2/targets/aarch64-linux/include:${CPATH:-}"
export LIBRARY_PATH="/usr/local/cuda-10.2/targets/aarch64-linux/lib:${LIBRARY_PATH:-}"
# Workaround Tegra X1: numpy >=1.19 lanza SIGILL si OpenBLAS detecta SIMD no
# soportada. Necesario en Nano (Maxwell/Cortex-A57); inocuo en Orin/Xavier.
export OPENBLAS_CORETYPE="${OPENBLAS_CORETYPE:-ARMV8}"
# Anteponer dist-packages de JetPack al PYTHONPATH para que 'import cv2'
# devuelva la build NVIDIA (4.x con CUDA/GStreamer) en vez del cv2 3.2.0 de
# Ubuntu 18.04, y para asegurar tensorrt/graphsurgeon/uff accesibles.
# Esa carpeta solo contiene paquetes JetPack: no colisiona con el venv.
# (Un .pth en el venv no funciona: las dist-packages del sistema todavia
# no estan en sys.path cuando site.py procesa el .pth del venv.)
export PYTHONPATH="/usr/lib/python3.6/dist-packages${PYTHONPATH:+:$PYTHONPATH}"
source "/home/christian/Desktop/Movaiti/Jetson_bus_monitoring_backend_integrated/.venvs/miprueba/bin/activate"
