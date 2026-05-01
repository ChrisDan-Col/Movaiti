# Activador del entorno venv "movaiti_test_venv" para Movaiti.
# Genera un shell con CUDA + venv listo. Source-lo, no lo ejecutes:
#     source install/activate-movaiti_test_venv.sh
export PATH="/usr/local/cuda-10.2/bin:${PATH}"
export LD_LIBRARY_PATH="/usr/local/cuda-10.2/lib64:${LD_LIBRARY_PATH:-}"
export CPATH="/usr/local/cuda-10.2/targets/aarch64-linux/include:${CPATH:-}"
export LIBRARY_PATH="/usr/local/cuda-10.2/targets/aarch64-linux/lib:${LIBRARY_PATH:-}"
source "/home/christian/Desktop/Movaiti/Jetson_bus_monitoring_backend_integrated/.venvs/movaiti_test_venv/bin/activate"
