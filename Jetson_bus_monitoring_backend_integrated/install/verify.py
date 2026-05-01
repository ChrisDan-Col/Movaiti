"""
Smoke test post-instalación.

Importa y reporta versiones de las dependencias críticas. Si algo falta,
imprime un diagnóstico claro y sale con código no-cero para que setup.sh
pueda fallar en consecuencia.

Uso:
    python install/verify.py
    python install/verify.py --load-engines      # también deserializa los .engine
"""

from __future__ import print_function

import argparse
import os
import platform
import sys
import traceback
from typing import List, Tuple


REQUIRED = [
    ("numpy", "1.19"),
    ("cv2", "4."),
    ("tensorrt", "8."),
    ("pycuda", None),
    ("sqlalchemy", "1.4"),
    ("pyzbar", None),
    ("psutil", None),
    ("requests", None),
]


def _ok(msg: str) -> None:
    print(f"  [OK]   {msg}")


def _fail(msg: str) -> None:
    print(f"  [FAIL] {msg}")


def check_platform() -> bool:
    print("== Plataforma ==")
    print(f"  Python:  {platform.python_version()}  ({sys.executable})")
    print(f"  Arch:    {platform.machine()}")
    print(f"  Kernel:  {platform.release()}")
    nv_release = "/etc/nv_tegra_release"
    if os.path.isfile(nv_release):
        with open(nv_release) as f:
            print(f"  L4T:     {f.readline().strip()}")
        return True
    print("  [WARN] No se detecta /etc/nv_tegra_release: no parece ser una Jetson.")
    return True


def check_imports() -> List[Tuple[str, str, bool]]:
    print("\n== Dependencias Python ==")
    results: List[Tuple[str, str, bool]] = []
    for name, expected_prefix in REQUIRED:
        try:
            mod = __import__(name)
            ver = getattr(mod, "__version__", None) or getattr(mod, "VERSION_TEXT", "?")
            ok = expected_prefix is None or str(ver).startswith(expected_prefix)
            (_ok if ok else _fail)(f"{name:<14} {ver}")
            results.append((name, str(ver), ok))
        except Exception as e:
            _fail(f"{name:<14} no se puede importar: {e}")
            results.append((name, "", False))
    return results


def check_cuda() -> bool:
    print("\n== Acceso a CUDA ==")
    try:
        import pycuda.driver as cuda  # noqa: F401
        cuda.init()
        device_count = cuda.Device.count()
        print(f"  GPUs detectadas: {device_count}")
        if device_count == 0:
            _fail("No hay GPUs accesibles desde PyCUDA.")
            return False
        dev = cuda.Device(0)
        print(f"  Device 0: {dev.name()}, compute {dev.compute_capability()}")
        ctx = dev.make_context()
        ctx.pop()
        ctx.detach()
        _ok("Contexto CUDA creado y liberado.")
        return True
    except Exception as e:
        _fail(f"PyCUDA no funciona: {e}")
        traceback.print_exc()
        return False


def check_engines() -> bool:
    """
    Replica el patron de cuda_runtime del proyecto: crear contexto, hacer pop
    inmediato, y push/pop en cada operacion. Esto evita el segfault al cierre
    del interprete que se observa con TensorRT 8.2 + PyCUDA 2020.1 cuando el
    contexto sigue activo en el stack del hilo principal mientras se libera el
    runtime.
    """
    print("\n== Carga de engines TensorRT ==")
    try:
        import ctypes
        import tensorrt as trt
        import pycuda.driver as cuda
    except Exception as e:
        _fail(f"No se pudo importar TensorRT/PyCUDA: {e}")
        return False

    cuda.init()
    context = cuda.Device(0).make_context()
    context.pop()  # mismo patron que app/inference/cuda_runtime.py

    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    paths = {
        "road":   (os.path.join(base, "models/road/build_320/tiny_320.engine"),
                   os.path.join(base, "models/road/build_320/libmyplugins.so")),
        "driver": (os.path.join(base, "models/driver_monitoring/build_driver_monitoring_tiny_320/driver_monitoring_tiny_320_best.engine"),
                   os.path.join(base, "models/driver_monitoring/build_driver_monitoring_tiny_320/libmyplugins.so")),
    }

    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    ok = True

    for name, (engine_path, plugin_path) in paths.items():
        if not os.path.isfile(engine_path) or not os.path.isfile(plugin_path):
            _fail(f"{name}: faltan {engine_path} o {plugin_path}")
            ok = False
            continue
        try:
            ctypes.CDLL(plugin_path)
            with open(engine_path, "rb") as f:
                blob = f.read()
            context.push()
            try:
                engine = runtime.deserialize_cuda_engine(blob)
            finally:
                context.pop()
            if engine is None:
                _fail(f"{name}: deserialize_cuda_engine devolvio None")
                ok = False
                continue
            batch = engine.max_batch_size
            _ok(f"{name}: engine cargado ({batch}-batch)")
            del engine  # liberar antes de soltar el contexto
        except Exception as e:
            _fail(f"{name}: {e}")
            traceback.print_exc()
            ok = False

    del runtime
    del logger
    try:
        context.detach()
    except Exception:
        pass
    return ok


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--load-engines", action="store_true",
                        help="Además, intenta deserializar los .engine de driver/road.")
    args = parser.parse_args()

    check_platform()
    results = check_imports()
    cuda_ok = check_cuda()
    engines_ok = check_engines() if args.load_engines else True

    print("\n== Resumen ==")
    failed = [r for r in results if not r[2]]
    if failed or not cuda_ok or not engines_ok:
        print("  [FAIL] Hay fallos. Revisa los mensajes anteriores.")
        return 1
    print("  [OK]   Entorno verificado.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
