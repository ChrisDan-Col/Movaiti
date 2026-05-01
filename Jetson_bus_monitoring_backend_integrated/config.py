import numpy as np

# ==============================================================================
# 1. Configuración General del Sistema
# ==============================================================================
SYSTEM_CONFIG = {
    # Intervalos para tareas programadas en segundos
    "QR_SCAN_INTERVAL": 5,
    "TELEMETRY_GATHER_INTERVAL": 300,  # 5 minutos
    "DATA_SYNC_INTERVAL": 60,          # 1 minuto
    "MEDIA_SYNC_INTERVAL": 120,        # 2 minutos
    "CLEANUP_INTERVAL": 3600,          # 1 hora
    # URL del backend en la nube
    "CLOUD_API_BASE_URL": "http://127.0.0.1:8000/api/v1", # Cambiar a la IP/dominio real
    "CLOUD_API_AUTH_TOKEN": "your_secret_token_here" # Cambiar por un token seguro
}


# ==============================================================================
# 2. Configuración del Monitoreo de Carretera (Road Monitoring)
# ==============================================================================
ROAD_MONITORING = {
    # --- Configuración del Modelo ---
    "CONF_THRESH": 0.4,
    "IOU_THRESHOLD": 0.45,
    "TARGET_CLASSES": ["car", "truck", "bus", "motorcycle", "person"],

    # --- Optimización ---
    # El detector de carril (Canny+Hough) sólo se ejecuta cada N frames; los
    # frames intermedios reutilizan el polígono cacheado. Mayor N = más FPS,
    # menor reactividad ante curvas bruscas. 1 = comportamiento original.
    "LANE_PROCESS_EVERY_N_FRAMES": 3,

    # --- Detección de Carril ---
    "LANE_ALPHA": 0.4,
    "LANE_ROI_VERTICES_RATIOS": np.array([[
        (0.0, 1.0),
        (0.40, 0.62),
        (0.60, 0.62),
        (1.0, 1.0)
    ]], np.float32),
    
    # --- Alertas de Proximidad (como ratio del alto del frame) ---
    "DANGER_ZONE_Y_RATIO": 0.71,
    "PRECAUTION_ZONE_Y_RATIO": 0.65,

    # --- Video ---
    "STANDARD_FRAME_SIZE": (960, 540) # (ancho, alto)
}


# ==============================================================================
# 3. Configuración del Monitoreo de Conductor (Driver Monitoring)
# ==============================================================================
DRIVER_MONITORING = {
    # --- Configuración del Modelo ---
    "CONF_THRESH": 0.10,
    "IOU_THRESHOLD": 0.45,
    "TARGET_CLASSES": ["DangerousDriving", "Distracted", "Drinking", "SafeDriving", "SleepyDriving", "Yawn"],

    # --- Optimización ---
    # Cada cuánto el hilo de conductor publica un frame para el escáner QR
    # de fondo. 1 Hz es suficiente y reduce contención sobre la cola.
    "QR_FRAME_PUBLISH_HZ": 1,

    # --- Parámetros de Alertas ---
    "DANGER_ALERT_WINDOW_S": 3.0,
    "DANGER_ALERT_MIN_COUNT": 8,
    "CAUTION_ALERT_WINDOW_S": 5.0,
    "CAUTION_ALERT_MIN_COUNT": 8,
    "YAWN_ALERT_WINDOW_S": 60.0,
    "YAWN_ALERT_MIN_COUNT": 40,
    "YAWN_RESET_TIME_S": 360.0,

    # --- Colores Fijos para Visualización ---
    "FIXED_CLASS_COLORS": {
        "DangerousDriving": (0, 0, 255),    # Rojo
        "Distracted": (0, 165, 255),      # Naranja
        "Drinking": (0, 255, 255),        # Amarillo
        "SafeDriving": (0, 255, 0),       # Verde
        "SleepyDriving": (255, 0, 0),     # Azul
        "Yawn": (255, 0, 255)             # Magenta
    }
}


# ==============================================================================
# 4. Configuración de Grabación de Clips de Alerta
# ==============================================================================
VIDEO_SAVING = {
    "ENABLE": True,
    "SAVE_PATH": "./recordings",
    "PRE_ALERT_BUFFER_S": 5,
    "POST_ALERT_DURATION_S": 5,
    "CLIP_FPS": 15,
    "VIDEO_CODEC": "mp4v"
}


# ==============================================================================
# 5. Lista de Categorías COCO
# ==============================================================================
COCO_CATEGORIES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
]