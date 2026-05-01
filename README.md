# Movaiti — Sistema de Monitoreo de Buses en Tiempo Real

Sistema embebido para **NVIDIA Jetson Nano (2 GB)** que ejecuta de forma simultánea, en tiempo real, dos modelos **YOLOv7-tiny** optimizados con **TensorRT**:

1. **Driver Monitoring** — modelo entrenado a medida que detecta el comportamiento del conductor (`SafeDriving`, `DangerousDriving`, `Distracted`, `Drinking`, `SleepyDriving`, `Yawn`).
2. **Road Monitoring** — modelo COCO preentrenado que detecta vehículos y peatones (`car`, `truck`, `bus`, `motorcycle`, `person`) y los combina con un detector de carril (Hough + ROI) para generar alertas de proximidad.

El sistema:

- Identifica al conductor mediante **código QR** (UUID) al iniciar la sesión.
- Registra eventos y alertas en una **BD local SQLite** (`edge_data.db`).
- Graba **clips de video sincronizados** (carretera + conductor) cuando se dispara una alerta crítica, con buffer pre-alerta.
- Envía telemetría del dispositivo (CPU, RAM, disco, temperatura) y los eventos a una **API en la nube** (sincronización diferida).
- Está diseñado para sobrevivir a caídas de red: todo se persiste localmente y se sincroniza cuando hay conexión.

> Probado en **Jetson Nano 2 GB** con **JetPack 4.6.x** (L4T R32.7.6, Python 3.6, CUDA 10.2, TensorRT 8.2.1.8, OpenCV 4.1.1).

---

## Tabla de contenidos

- [Instalación rápida (nueva Jetson)](#instalación-rápida-nueva-jetson)
  - [1. Prerrequisitos del sistema](#1-prerrequisitos-del-sistema)
  - [2. Clonar el repositorio](#2-clonar-el-repositorio)
  - [3. Descargar los modelos TensorRT](#3-descargar-los-modelos-tensorrt)
  - [4. Ejecutar el instalador](#4-ejecutar-el-instalador)
  - [5. Verificar y ejecutar](#5-verificar-y-ejecutar)
- [¿Qué hace el instalador?](#qué-hace-el-instalador)
- [Replicar en otras Jetson (5.x / 6.x)](#replicar-en-otras-jetson-5x--6x)
- [Hardware requerido](#hardware-requerido)
- [Estructura del repositorio](#estructura-del-repositorio)
- [Arquitectura](#arquitectura)
- [Ejecución](#ejecución)
- [Configuración](#configuración)
- [Re-entrenar y reconvertir los modelos](#re-entrenar-y-reconvertir-los-modelos)
- [Solución de problemas](#solución-de-problemas)
- [Licencia](#licencia)

---

## Instalación rápida (nueva Jetson)

> Si solo quieres correr el sistema en una Jetson Nano nueva con los `.engine` ya generados, esta sección es todo lo que necesitas. Para entrenar/recompilar los modelos, ver [Re-entrenar y reconvertir los modelos](#re-entrenar-y-reconvertir-los-modelos).

### 1. Prerrequisitos del sistema

La Jetson debe tener **JetPack 4.6.x** ya flasheado (L4T R32). Comprueba con:

```bash
head -1 /etc/nv_tegra_release
# # R32 (release), REVISION: 7.6, ...
```

JetPack instala automáticamente:

- Python 3.6, CUDA 10.2, cuDNN 8.2.1
- TensorRT 8.2.1.8 (`/usr/lib/python3.6/dist-packages/tensorrt`)
- OpenCV 4.1.1 con CUDA/GStreamer (`/usr/lib/python3.6/dist-packages/cv2`)

Si falta alguno reinstálalo desde el SDK Manager o con `sudo apt-get install nvidia-jetpack`.

### 2. Clonar el repositorio

```bash
git clone https://github.com/ChrisDan-Col/Movaiti.git
cd Movaiti
```

### 3. Descargar los modelos TensorRT

Los engines `.engine` y sus plugins nativos `libmyplugins.so` **no están en el repo** (los `.engine` son específicos del hardware y muy pesados). Se distribuyen — junto con tres videos de muestra adicionales — como adjunto del [Release v1.0.0](https://github.com/ChrisDan-Col/Movaiti/releases/tag/v1.0.0).

Contenido de `Movaiti_models.tar.gz`:

| Archivo | Tamaño | Para qué |
|---|---|---|
| `models/road/build_320/tiny_320.engine` | 14 MB | Engine TRT del road monitoring |
| `models/road/build_320/libmyplugins.so` | <1 MB | Plugin nativo del road |
| `models/driver_monitoring/build_driver_monitoring_tiny_320/driver_monitoring_tiny_320_best.engine` | 14 MB | Engine TRT del driver monitoring |
| `models/driver_monitoring/build_driver_monitoring_tiny_320/libmyplugins.so` | <1 MB | Plugin nativo del driver |
| `samples/videos/project_video_2.mp4` | 102 MB | Video de prueba extra (carretera) |
| `samples/videos/project_video_3.mp4` | 90 MB | Video de prueba extra (carretera) |
| `samples/videos/road_video_2.mp4` | 50 MB | Video de prueba extra (carretera) |

> Los videos `project_video.mp4` (25 MB) y `solidWhiteRight.mp4` (2.6 MB) ya vienen con el repo, así que el sistema funciona sin descargar el tarball — pero los `.engine` sí son obligatorios.

Desde la **raíz del repo** (`Movaiti/`), descarga y descomprime directamente dentro del backend:

```bash
curl -L -o /tmp/Movaiti_models.tar.gz \
  https://github.com/ChrisDan-Col/Movaiti/releases/download/v1.0.0/Movaiti_models.tar.gz
tar -xzvf /tmp/Movaiti_models.tar.gz \
    -C Jetson_bus_monitoring_backend_integrated --strip-components=1
rm /tmp/Movaiti_models.tar.gz
```

> El tar interno tiene la forma `Movaiti_models/{models,samples}/...`. La flag `--strip-components=1` descarta ese prefijo y `-C Jetson_bus_monitoring_backend_integrated` extrae el resto directamente sobre `models/` y `samples/` del backend, sin pasos manuales de `mv`/`cp`.

Verifica que los archivos quedaron en su sitio:

```bash
# Engines + plugins (obligatorios)
ls -lh Jetson_bus_monitoring_backend_integrated/models/road/build_320/tiny_320.engine \
       Jetson_bus_monitoring_backend_integrated/models/road/build_320/libmyplugins.so \
       Jetson_bus_monitoring_backend_integrated/models/driver_monitoring/build_driver_monitoring_tiny_320/driver_monitoring_tiny_320_best.engine \
       Jetson_bus_monitoring_backend_integrated/models/driver_monitoring/build_driver_monitoring_tiny_320/libmyplugins.so

# Videos de muestra extras
ls -lh Jetson_bus_monitoring_backend_integrated/samples/videos/*.mp4
```

> **Nota**: los `.engine` están serializados para Jetson Nano con **JetPack 4.6.x + TensorRT 8.2.1.8** (compute capability 5.3). Si tu Jetson es otra versión (Xavier / Orin / JetPack 5.x+), tendrás que regenerar los engines tú mismo — ver [Re-entrenar y reconvertir los modelos](#re-entrenar-y-reconvertir-los-modelos).

```bash
cd Jetson_bus_monitoring_backend_integrated
```

### 4. Ejecutar el instalador

Hay **dos modos** (elige uno):

**Modo `venv` (recomendado, más liviano):**

```bash
bash install/setup.sh --mode venv
# Crea .venvs/movaiti_venv usando /usr/bin/python3.6 + --system-site-packages.
# TensorRT y OpenCV del sistema quedan disponibles automáticamente.
# Genera install/activate-movaiti_venv.sh con todos los exports necesarios.
```

**Modo `conda` (si prefieres Miniforge):**

```bash
bash install/setup.sh --mode conda
# Si Miniforge no está instalado lo descarga (~100 MB). Crea el env
# 'movaiti_env' con Python 3.6 y las mismas deps. Necesita ~1 GB extra.
```

Opciones útiles:

| Flag | Descripción |
|------|-------------|
| `--mode venv\|conda` | Tipo de entorno. `venv` por defecto. |
| `--env-name <nombre>` | Nombre del entorno. Default: `movaiti_venv` o `movaiti_env`. |
| `--skip-apt` | No correr `sudo apt-get install` (útil si ya tienes los paquetes). |
| `-h`, `--help` | Mostrar ayuda. |

El instalador es **idempotent**: puedes re-ejecutarlo y solo actualizará lo que falte.

Al terminar deberías ver:

```
[setup] ================================================================
[setup]  Instalación completada. Entorno: movaiti_venv (venv)
[setup]
[setup]  Próximos pasos:
[setup]    source install/activate-movaiti_venv.sh
[setup]    python install/verify.py --load-engines     # opcional
[setup]    python main.py --no-qr-validation --mode terminal
[setup] ================================================================
```

### 5. Verificar y ejecutar

```bash
source install/activate-movaiti_venv.sh

# Confirmar que TensorRT puede deserializar los engines reales:
python install/verify.py --load-engines

# Ejecutar la app (modo terminal, sin login QR para una primera prueba):
python main.py --no-qr-validation --mode terminal
```

Si `verify.py --load-engines` falla con `faltan ... .engine`, todavía no has descargado los engines del Release. Vuelve al [paso 3](#3-descargar-los-modelos-tensorrt). Si quieres regenerarlos tú mismo (Jetson distinta a Nano JetPack 4.6.x), ver [Re-entrenar y reconvertir los modelos](#re-entrenar-y-reconvertir-los-modelos).

---

## ¿Qué hace el instalador?

`install/setup.sh` automatiza todos los pasos que tradicionalmente hay que hacer a mano en una Jetson nueva. Resumen de lo que ejecuta:

1. **Detecta plataforma y versiones**: lee `/etc/nv_tegra_release`, ubica `/usr/local/cuda-X.Y` y `/usr/lib/pythonX.Y/dist-packages/tensorrt`. Aborta con mensaje claro si falta JetPack.
2. **Instala paquetes apt**: `libzbar0`, `ffmpeg`, `build-essential`, `libffi-dev`, `libssl-dev`, `python3.6-dev`, `python3.6-venv`.
3. **Crea el entorno** Python 3.6 (venv o conda):
   - `venv` usa `--system-site-packages` para heredar TensorRT y OpenCV de JetPack sin re-instalarlos (no existen wheels de pip para aarch64 + CUDA 10.2).
   - `conda` añade `PYTHONPATH=/usr/lib/python3.6/dist-packages` al activador.
4. **Instala dependencias pip** desde `install/requirements.txt`:
   - `numpy==1.19.5`, `SQLAlchemy==1.4.54`, `pycuda==2020.1` (compilado contra CUDA 10.2), `pyzbar`, `psutil`, etc.
   - `tensorrt` y `opencv-python` quedan **fuera** porque vienen de JetPack.
5. **Genera un activador** `install/activate-<env-name>.sh` que:
   - Exporta `PATH/LD_LIBRARY_PATH/CPATH/LIBRARY_PATH` para CUDA.
   - Exporta `OPENBLAS_CORETYPE=ARMV8` (workaround obligatorio en Tegra X1: sin esto numpy ≥1.19 lanza `Illegal instruction (core dumped)` por instrucciones SIMD no soportadas).
   - Antepone `/usr/lib/python3.6/dist-packages` al `PYTHONPATH` para que `import cv2` devuelva la build NVIDIA 4.1.1 (con CUDA/GStreamer) en lugar del `cv2` 3.2.0 que el paquete `python3-opencv` de Ubuntu 18.04 deja en `/usr/lib/python3/dist-packages`.
   - Activa el venv/conda.
6. **Corre `verify.py`** en un subshell limpio (`env -i`) que solo carga el activador. Así reproduce exactamente el entorno final del usuario, sin contaminación de `PYTHONPATH`/`CONDA` heredados.

Ficheros generados:

```
install/
├── setup.sh                    # script principal
├── requirements.txt            # deps pip
├── environment.yml             # spec conda
├── verify.py                   # smoke test
└── activate-<env-name>.sh      # generado por setup.sh
```

---

## Replicar en otras Jetson (5.x / 6.x)

`setup.sh` está afinado para **JetPack 4.6.x** (L4T R32, Python 3.6, CUDA 10.2). Detecta automáticamente Python (3.6/3.8/3.10) y CUDA (10.2/11.4/12.x) si están en las rutas estándar, pero las **versiones pinneadas** en `requirements.txt` (numpy 1.19.5, pycuda 2020.1, SQLAlchemy 1.4) son específicas de Python 3.6.

Para JetPack **5.x (Orin)** o **6.x**:

1. El script imprimirá un `WARN` y continuará en modo *best-effort*. Probablemente fallará al instalar `pycuda==2020.1`.
2. Edita `install/requirements.txt`:
   - `pycuda==2022.2.2` para CUDA 11.4, `pycuda>=2024.1` para CUDA 12.x.
   - `numpy>=1.21` para Python 3.8, `numpy>=1.24` para Python 3.10.
   - `SQLAlchemy>=2.0` ya soporta Python ≥ 3.7.
   - Quitar `dataclasses==0.8` (es un backport para 3.6, ya está en stdlib desde 3.7).
3. `OPENBLAS_CORETYPE=ARMV8` es **inocuo** en Orin/Xavier (ARM v8 también), déjalo.
4. La ruta `/usr/lib/python3/dist-packages` con OpenCV viejo de Ubuntu 18.04 **no existe** en Ubuntu 20.04/22.04. El truco de `PYTHONPATH` sigue siendo correcto pero menos crítico.

Si conviertes el script a JetPack 5.x/6.x, contribuye un PR — el branching ya está preparado.

---

## Hardware requerido

- **NVIDIA Jetson Nano 2 GB** (recomendado JetPack 4.6.x — L4T 32.x). El sistema funciona también en Jetson Nano 4 GB, Xavier NX y Orin Nano (con los ajustes de `requirements.txt` arriba).
- **2 cámaras USB** (UVC) o **CSI**: una mirando al conductor, otra a la carretera.
- Lector de QR no es necesario: el escaneo se hace con la cámara del conductor (`pyzbar`).
- Almacenamiento mínimo recomendado: **64 GB** (los clips de alerta llenan disco rápido).
- Opcional: GPIOs para LED/zumbador físico (la lógica está preparada en `app/alerts/local_alerts.py`, comentada).

---

## Estructura del repositorio

```
Movaiti/
├── README.md                             # este archivo
├── .gitignore
├── yolov7/                               # entrenamiento (NO se ejecuta en la Jetson)
├── tensorrtx/                            # conversión .pt → .engine (en la Jetson)
└── Jetson_bus_monitoring_backend_integrated/   # backend de producción
    ├── main.py                           # punto de entrada
    ├── config.py                         # umbrales y rutas
    ├── install/                          # NEW: instalador automático
    │   ├── setup.sh
    │   ├── requirements.txt
    │   ├── environment.yml
    │   ├── verify.py
    │   └── activate-*.sh                 # generado
    ├── app/
    │   ├── inference/                    # cuda_runtime singleton + TensorRTModel
    │   ├── monitoring/                   # road_monitoring, driver_monitoring
    │   ├── alerts/                       # AlertSystem + recorder
    │   ├── config/                       # SQLAlchemy edge_database
    │   ├── cloud/                        # cliente HTTP a la API
    │   └── utils/
    ├── models/
    │   ├── road/build_320/               # tiny_320.engine + libmyplugins.so
    │   └── driver_monitoring/build_.../  # driver_monitoring_..._best.engine
    ├── recordings/                       # clips de alerta (.mp4)  [gitignored]
    ├── edge_data.db                      # SQLite local              [gitignored]
    └── samples/                          # videos de prueba
```

Las tres carpetas son **independientes**: `yolov7/` y `tensorrtx/` solo se usan para *generar* los `.engine`. La Jetson en producción solo necesita `Jetson_bus_monitoring_backend_integrated/`.

---

## Arquitectura

```
                 ┌──────────────────────────────────────────────────────┐
                 │                    Jetson Nano 2 GB                  │
                 │                                                      │
   Cam conductor─┤ driver_monitoring (TensorRT 320x320, FP16)           │
                 │        │                                             │
   Cam carretera─┤ road_monitoring (TensorRT 320x320 + Hough lanes)     │
                 │        │            │                                │
                 │        ▼            ▼                                │
                 │   alerts_queue ──► AlertConsumer ──► SQLite local    │
                 │                       │                              │
                 │                       ▼                              │
                 │            PairedVideoRecorder (mp4)                 │
                 │                                                      │
                 │   Tareas programadas (telemetría / sync)             │
                 └────────────────────────┬─────────────────────────────┘
                                          │ HTTPS
                                          ▼
                                  ┌──────────────┐
                                  │  Cloud API   │
                                  │ (FastAPI/…)  │
                                  └──────────────┘
```

Los dos hilos de inferencia comparten un **único contexto CUDA** (`app/inference/cuda_runtime.py`) y un único `trt.Runtime`, ahorrando ~150 MB en la Nano 2 GB. Cada modelo conserva su propio `cuda.Stream` para que las dos GPUs lógicas se solapen.

---

## Ejecución

> Antes de cualquier comando: `source install/activate-<env-name>.sh`.

### Modo normal (con login QR)

```bash
python main.py --mode visual
```

1. La aplicación pide la **placa del bus** la primera vez (aprovisionamiento).
2. Abre una ventana esperando el **QR** del conductor.
3. Tras el login, lanza los hilos de carretera y conductor.
4. Pulsar `q` en cualquier ventana para salir.

### Modo simulación (sin validar QR, video de prueba)

```bash
python main.py --mode visual --no-qr-validation \
               --road-source video --road-video ./samples/videos/project_video.mp4 \
               --driver-source webcam --driver-device 0
```

> En este modo **las alertas no se persisten** hasta que se escanea un QR válido (un escaneo periódico se hace cada 5 s usando la cámara del conductor).

### Modo headless (sin pantalla)

```bash
python main.py --mode terminal --no-qr-validation
```

### Argumentos completos

| Flag                  | Default                                                    | Descripción                          |
|-----------------------|------------------------------------------------------------|--------------------------------------|
| `--mode`              | `visual`                                                   | `visual` o `terminal`                |
| `--no-qr-validation`  | _off_                                                      | No exige login QR                    |
| `--road-engine`       | `./models/road/build_320/tiny_320.engine`                  | Engine carretera                     |
| `--road-plugin`       | `./models/road/build_320/libmyplugins.so`                  | Plugin carretera                     |
| `--road-source`       | `video`                                                    | `video` o `webcam`                   |
| `--road-video`        | `./samples/videos/project_video.mp4`                       | Ruta del video                       |
| `--road-device`       | `1`                                                        | `/dev/videoN` carretera              |
| `--driver-engine`     | `./models/driver_monitoring/build_.../...best.engine`      | Engine conductor                     |
| `--driver-plugin`     | `./models/driver_monitoring/build_.../libmyplugins.so`     | Plugin conductor                     |
| `--driver-source`     | `webcam`                                                   | `video` o `webcam`                   |
| `--driver-video`      | `./samples/videos/driver_video.mp4`                        | Ruta del video                       |
| `--driver-device`     | `0`                                                        | `/dev/videoN` conductor              |

### Servicio systemd (opcional)

Para que arranque solo en cada bus, crear `/etc/systemd/system/movaiti.service`:

```ini
[Unit]
Description=Movaiti Bus Monitoring
After=network.target

[Service]
Type=simple
User=jetson
WorkingDirectory=/home/jetson/Movaiti/Jetson_bus_monitoring_backend_integrated
ExecStart=/bin/bash -lc 'source install/activate-movaiti_venv.sh && python main.py --mode terminal'
Restart=on-failure
RestartSec=10

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl enable --now movaiti.service
journalctl -u movaiti.service -f
```

---

## Configuración

Todos los umbrales viven en `config.py`. Los más relevantes:

```python
ROAD_MONITORING = {
    "CONF_THRESH": 0.4,
    "TARGET_CLASSES": ["car", "truck", "bus", "motorcycle", "person"],
    "DANGER_ZONE_Y_RATIO": 0.71,        # debajo de esta línea = zona de peligro
    "PRECAUTION_ZONE_Y_RATIO": 0.65,
    "LANE_PROCESS_EVERY_N_FRAMES": 3,   # Hough es caro: lo corremos 1 de cada N
}

DRIVER_MONITORING = {
    "CONF_THRESH": 0.10,
    "TARGET_CLASSES": ["DangerousDriving", "Distracted", "Drinking",
                       "SafeDriving", "SleepyDriving", "Yawn"],
    "DANGER_ALERT_WINDOW_S": 3.0,
    "DANGER_ALERT_MIN_COUNT": 8,        # 8 detecciones en 3 s → alerta CRITICAL
    "YAWN_ALERT_MIN_COUNT": 40,         # 40 bostezos en 60 s → alerta de fatiga
    "QR_FRAME_PUBLISH_HZ": 1,           # solo enviamos 1 frame/s al QR scanner
}

VIDEO_SAVING = {
    "PRE_ALERT_BUFFER_S": 5,
    "POST_ALERT_DURATION_S": 5,
    "CLIP_FPS": 15,
}

SYSTEM_CONFIG = {
    "TELEMETRY_GATHER_INTERVAL": 300,   # cada 5 min
    "DATA_SYNC_INTERVAL": 60,           # cada 1 min
    "CLEANUP_INTERVAL": 3600,           # limpieza diaria de clips ya sincronizados
}
```

### Flujo de datos

```
Frame  ─►  TensorRTModel.infer()  ─►  AlertSystem  ─►  alerts_queue
                                                            │
                          ┌─────────────────────────────────┘
                          ▼
              create_local_event() (SQLite)  ─► trigger_visual/audio_alert()
                          │
                          ▼
              PairedVideoRecorder (5 s pre + 5 s post)
                          │
                          ▼ (callback)
              update_event_with_media_paths() (rutas de los .mp4)
                          │
                          ▼ (cada 60 s)
              send_events_to_cloud() ──► Cloud API
```

---

## Re-entrenar y reconvertir los modelos

> Sección avanzada. Solo necesaria si quieres modificar las clases o reentrenar con nuevos datos. Para correr el sistema con los `.engine` ya generados, basta con la [instalación rápida](#instalación-rápida-nueva-jetson).

### A. Entrenar YOLOv7 (fuera de la Jetson)

Hazlo en una máquina con GPU dedicada y PyTorch ≥ 1.7. La Nano 2 GB **no** tiene RAM suficiente para entrenar.

```bash
cd yolov7
pip install -r requirements.txt
wget https://github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7-tiny.pt

python train.py \
  --workers 8 --device 0 --batch-size 32 \
  --img 320 320 \
  --data data/driver_monitoring.yaml \
  --cfg cfg/training/yolov7-tiny.yaml \
  --weights yolov7-tiny.pt \
  --hyp data/hyp.scratch.tiny.yaml \
  --name yolov7-driver_monitoring_tiny_320 \
  --epochs 200
```

Estructura de dataset (Darknet):

```
my_dataset/
├── images/{train,val}/*.jpg
└── labels/{train,val}/*.txt   # class cx cy w h (todo normalizado [0,1])
```

YAML del dataset:

```yaml
train: /abs/path/my_dataset/images/train
val:   /abs/path/my_dataset/images/val
nc: 6
names: [DangerousDriving, Distracted, Drinking, SafeDriving, SleepyDriving, Yawn]
```

> El **orden de las clases debe coincidir EXACTAMENTE** con `config.DRIVER_MONITORING["TARGET_CLASSES"]` del backend. Si lo cambias, ajusta `config.py`.

Importante:

- `--img 320 320` para que coincida con `kInputH/kInputW` del paso TensorRT.
- Editar `cfg/training/yolov7-tiny.yaml` y poner `nc: 6` (o el número correcto).

Resultado: `runs/train/yolov7-driver_monitoring_tiny_320/weights/best.pt`.

> El modelo de **carretera no se reentrena**: se usa el `yolov7-tiny.pt` oficial de COCO (80 clases). El backend filtra por `["car", "truck", "bus", "motorcycle", "person"]` en runtime.

### B. Convertir a TensorRT (en la Jetson)

Dos pasos: `.pt → .wts` (PyTorch) y `.wts → .engine` (C++/CUDA en la Jetson). El `.engine` es específico al hardware (compute capability 5.3 para la Nano).

**B.1. Generar el `.wts`** en la máquina de entrenamiento:

```bash
cp tensorrtx/yolov7/gen_wts.py yolov7/
cd yolov7
python gen_wts.py -w runs/train/yolov7-driver_monitoring_tiny_320/weights/best.pt \
                  -o yolov7-driver_monitoring_tiny_320_best.wts
```

Copia el `.wts` a la Jetson.

**B.2. Configurar `tensorrtx/yolov7/include/config.h`**:

| Modelo                     | `kNumClass` | `kInputH` | `kInputW` |
|----------------------------|-------------|-----------|-----------|
| Driver monitoring (custom) | `6`         | `320`     | `320`     |
| Road / COCO (yolov7-tiny)  | `80`        | `320`     | `320`     |

Mantener `#define USE_FP16` (la opción correcta para la Nano).

**B.3. Compilar y serializar** en la Jetson:

```bash
cd tensorrtx/yolov7
mkdir build_driver_monitoring && cd build_driver_monitoring
cp /ruta/a/yolov7-driver_monitoring_tiny_320_best.wts .
cmake ..
make -j2     # ⚠ con -j4 la Nano 2 GB se queda sin RAM

# Serializa el .wts en un .engine optimizado (5–15 min en la Nano)
sudo ./yolov7 -s yolov7-driver_monitoring_tiny_320_best.wts \
              driver_monitoring_tiny_320_best.engine t
# 't' = yolov7-tiny  | 'v7' = yolov7  | 'x','w6','e6','d6','e6e' = variantes
```

Genera dos artefactos: `*.engine` y `libmyplugins.so`. Repetir el proceso para el modelo de carretera (con `kNumClass=80`).

**B.4. Copiar artefactos al backend**:

```
Jetson_bus_monitoring_backend_integrated/models/
├── road/build_320/
│   ├── tiny_320.engine
│   └── libmyplugins.so
└── driver_monitoring/build_driver_monitoring_tiny_320/
    ├── driver_monitoring_tiny_320_best.engine
    └── libmyplugins.so
```

Las rutas son **importantes**: `main.py` las espera por defecto. Se pueden sobrescribir con `--road-engine`, `--driver-engine`, `--road-plugin`, `--driver-plugin`.

---

## Solución de problemas

| Síntoma | Causa probable | Solución |
|---------|----------------|----------|
| `Illegal instruction (core dumped)` al `import numpy` | Tegra X1 (Nano) no soporta SIMD que usan los wheels de numpy ≥1.19 | Usar el activador del instalador (exporta `OPENBLAS_CORETYPE=ARMV8`). |
| `import cv2` devuelve **3.2.0** | El cv2 viejo de Ubuntu 18.04 (`/usr/lib/python3/dist-packages`) gana sobre el de JetPack | Usar el activador del instalador (antepone `/usr/lib/python3.6/dist-packages` al `PYTHONPATH`). |
| `pyzbar.zbar_library.NotFoundError` | Falta `libzbar0` | `sudo apt-get install libzbar0` (o re-correr `setup.sh` sin `--skip-apt`). |
| `ImportError: libcudart.so.10.2: cannot open` | El activador no está cargado | `source install/activate-<env-name>.sh`. |
| `OSError: ... libmyplugins.so` | El plugin no está en la ruta esperada | Pasar `--road-plugin` / `--driver-plugin` con la ruta absoluta. |
| `Cuda Runtime (invalid argument)` al salir | Orden de liberación de contextos CUDA en `atexit` | Inocuo; aparece después de `TODO OK`. |
| FPS muy bajo en carretera al inicio | Primera inferencia siempre es lenta (warmup) | A partir del segundo frame se estabiliza (~15-20 ms/frame en FP16 320). El sistema hace warmup al arranque. |
| `No se pudo abrir la cámara` | Conflicto entre QR scanner y `driver_thread` por `/dev/video0` | El login QR libera la cámara antes de iniciar los hilos. Si falla: `sudo usermod -aG video $USER`. |
| BD bloqueada (`database is locked`) | Múltiples hilos sin `check_same_thread=False` | Ya está corregido en `app/config/edge_database.py`. Si persiste, borrar `edge_data.db-journal`. |
| Disco lleno por clips | Limpieza no corre | `_task_cleanup_data` solo borra eventos ya sincronizados con la nube y >7 días. Forzar manualmente o aumentar `CLEANUP_INTERVAL`. |
| `verify.py --load-engines` segfaulta al final | Liberación tardía de TRT vs contexto CUDA | Resuelto en la versión actual de `verify.py` (libera engines/runtime antes del `detach()`). Si vuelve a aparecer, reinstala desde `setup.sh`. |

### Verificación rápida

```bash
source install/activate-<env-name>.sh
python install/verify.py                  # imports + CUDA
python install/verify.py --load-engines   # también deserializa los .engine reales
```

Salida esperada (todos `[OK]`):

```
== Dependencias Python ==
  [OK]   numpy          1.19.5
  [OK]   cv2            4.1.1
  [OK]   tensorrt       8.2.1.8
  [OK]   pycuda         2020.1
  ...
== Carga de engines TensorRT ==
  [OK]   road: engine cargado (1-batch)
  [OK]   driver: engine cargado (1-batch)
== Resumen ==
  [OK]   Entorno verificado.
```

---

## Licencia

- `yolov7/` y `tensorrtx/` mantienen sus licencias originales (GPL-3.0 y MIT respectivamente).
- El código bajo `Jetson_bus_monitoring_backend_integrated/` es propiedad de **Movaiti**.

---

## Créditos

- [WongKinYiu/yolov7](https://github.com/WongKinYiu/yolov7) — modelo YOLOv7.
- [wang-xinyu/tensorrtx](https://github.com/wang-xinyu/tensorrtx) — conversión a TensorRT.
