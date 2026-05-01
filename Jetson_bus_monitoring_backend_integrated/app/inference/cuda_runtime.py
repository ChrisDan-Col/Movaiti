"""
Singleton de runtime CUDA / TensorRT.

Centraliza la inicialización de CUDA y TensorRT para que todos los modelos
(driver_monitoring, road_monitoring, futuros detectores) compartan un único
contexto en lugar de crear uno por instancia.

Beneficios en la Jetson Nano 2 GB:
- Un solo `cuda.Context` reduce ~80–150 MB de RAM frente al esquema previo.
- Un solo `trt.Runtime` y `trt.Logger` evita estructuras duplicadas.
- Cada `TensorRTModel` mantiene su propio `cuda.Stream` para que las
  inferencias de los dos hilos puedan solaparse en GPU.

Uso típico:

    from app.inference import cuda_runtime
    cuda_runtime.init()                     # idempotente, una sola vez
    ctx = cuda_runtime.get_context()
    runtime = cuda_runtime.get_runtime()
    # ... crear modelos que usen ctx/runtime ...
    cuda_runtime.shutdown()                 # al finalizar la app
"""

from threading import Lock
from typing import Optional

import pycuda.driver as cuda
import tensorrt as trt


_lock = Lock()
_initialized: bool = False
_context: Optional["cuda.Context"] = None
_runtime: Optional[trt.Runtime] = None
_logger: Optional[trt.Logger] = None


def init() -> None:
    """
    Inicializa CUDA y TensorRT una sola vez. Llamadas posteriores son no-op.

    Tras crear el contexto se hace `pop()` para que el hilo principal no lo
    deje activo en su stack — los hilos de inferencia harán `push()`/`pop()`
    a su antojo en cada llamada a `infer()`.
    """
    global _initialized, _context, _runtime, _logger
    with _lock:
        if _initialized:
            return
        cuda.init()
        _context = cuda.Device(0).make_context()
        # El thread que crea el contexto lo deja en su stack: lo sacamos
        # para no interferir con los hilos de inferencia.
        _context.pop()
        _logger = trt.Logger(trt.Logger.WARNING)
        _runtime = trt.Runtime(_logger)
        _initialized = True


def get_context() -> "cuda.Context":
    """Devuelve el contexto CUDA compartido. Llama a `init()` si hace falta."""
    if not _initialized:
        init()
    return _context  # type: ignore[return-value]


def get_runtime() -> trt.Runtime:
    """Devuelve el `trt.Runtime` compartido. Llama a `init()` si hace falta."""
    if not _initialized:
        init()
    return _runtime  # type: ignore[return-value]


def shutdown() -> None:
    """Libera el contexto CUDA. Idempotente."""
    global _initialized, _context, _runtime, _logger
    with _lock:
        if not _initialized:
            return
        try:
            if _context is not None:
                _context.detach()
        except Exception:
            pass
        _context = None
        _runtime = None
        _logger = None
        _initialized = False
