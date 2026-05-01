import time
import logging
import threading
from datetime import datetime

# _INTEGRATION_: Importaciones necesarias para las tareas operativas
from app.config.edge_database import EdgeSessionLocal
from app.data_ingestion.qr_scanner import scan_qr_code
from app.data_ingestion.video_capture import VideoCapture
from app.identification.driver_identity import identify_and_manage_session
from app.sync.cloud_sync import send_unsynced_telemetry_to_cloud, send_events_to_cloud
from app.monitoring.device_telemetry import gather_system_metrics
from app.local_db.crud_edge import create_local_telemetry, get_jetson_config_local
from config import SYSTEM_CONFIG

logger = logging.getLogger(__name__)

def run_operational_tasks(qr_camera_index: int, stop_event: threading.Event):
    """
    Ejecuta tareas operativas de fondo en un bucle: escaneo de QR, sincronización
    de datos y recolección de telemetría. Diseñado para correr en un hilo separado.

    Args:
        qr_camera_index (int): Índice de la cámara a usar para el escaneo de QR.
        stop_event (threading.Event): Evento para señalizar la detención del hilo.
    """
    logger.info("Hilo de tareas operativas iniciado.")

    # Timers para controlar la frecuencia de cada tarea
    last_qr_scan_time = 0
    last_telemetry_sync_time = 0
    last_event_sync_time = 0

    # Inicializa la cámara para el escaneo de QR. Se usa la misma que la del conductor
    # para no requerir una tercera cámara.
    qr_camera = VideoCapture(camera_index=qr_camera_index, width=640, height=480, fps=15)
    if not qr_camera.initialize_camera():
        logger.error(f"No se pudo inicializar la cámara QR en el índice {qr_camera_index}. El hilo de tareas operativas se detendrá.")
        return

    # El bucle se ejecuta mientras el evento de parada no esté activado
    while not stop_event.is_set():
        current_time = time.time()
        db_session = None

        try:
            # Crea una sesión de BD para este ciclo de tareas
            db_session = EdgeSessionLocal()

            # --- Tarea 1: Escaneo de QR para gestión de sesión de conductor ---
            if current_time - last_qr_scan_time >= SYSTEM_CONFIG["QR_SCAN_INTERVAL_S"]:
                last_qr_scan_time = current_time
                logger.debug("Intentando escanear QR...")
                frame = qr_camera.read_frame()
                if frame is not None:
                    qr_data = scan_qr_code(frame)
                    if qr_data:
                        logger.info(f"QR detectado: {qr_data}. Gestionando sesión...")
                        identify_and_manage_session(qr_data)
            
            # --- Tarea 2: Recopilación y Sincronización de Telemetría del Dispositivo ---
            if current_time - last_telemetry_sync_time >= SYSTEM_CONFIG["TELEMETRY_SYNC_INTERVAL_S"]:
                last_telemetry_sync_time = current_time
                logger.info("Iniciando ciclo de recolección y sincronización de telemetría...")
                config = get_jetson_config_local(db_session)
                if config and config.id_hardware_jetson:
                    metrics = gather_system_metrics()
                    telemetry_data = {
                        'id_hardware_jetson': config.id_hardware_jetson,
                        'timestamp_telemetry': datetime.fromisoformat(metrics['timestamp']),
                        'ram_usage_gb': metrics.get('ram_used_gb'),
                        'cpu_usage_percent': metrics.get('cpu_usage_percent'),
                        'disk_usage_gb': metrics.get('disk_used_gb'),
                        'disk_usage_percent': metrics.get('disk_percent'),
                        'temperatura_celsius': metrics.get('temperature_celsius'),
                    }
                    create_local_telemetry(db_session, telemetry_data)
                    send_unsynced_telemetry_to_cloud(db_session)
            
            # --- Tarea 3: Sincronización de Eventos de IA con la Nube ---
            if current_time - last_event_sync_time >= SYSTEM_CONFIG["EVENT_SYNC_INTERVAL_S"]:
                last_event_sync_time = current_time
                logger.info("Iniciando ciclo de sincronización de eventos de IA...")
                send_events_to_cloud(db_session)

        except Exception as e:
            logger.error(f"Error en el hilo de tareas operativas: {e}", exc_info=True)
        finally:
            if db_session:
                db_session.close()

        # Pausa no bloqueante: espera 1 segundo o hasta que se active el evento de parada
        stop_event.wait(1)

    # Libera la cámara al salir del bucle
    qr_camera.release_camera()
    logger.info("Hilo de tareas operativas finalizado y cámara liberada.")