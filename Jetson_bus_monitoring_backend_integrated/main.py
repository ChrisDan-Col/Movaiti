import argparse
import ctypes
import os
import sys
import threading
import time
import uuid
from queue import Queue, Empty
from datetime import datetime
from typing import Dict, Any, Optional

import cv2

# Importaciones de la lógica de negocio y base de datos
from app.config.edge_database import Base, edge_engine as engine, EdgeSessionLocal
from app.local_db.crud_edge import (
    get_jetson_config_local,
    create_local_event,
    get_active_asignacion_for_bus,
    update_event_with_media_paths,
    cleanup_event_files,
    get_synced_events_for_cleanup,
    create_local_telemetry,
    get_synced_telemetry_for_cleanup,
    cleanup_telemetry_records
)
from app.models.edge_database_models import ConfiguracionJetsonLocal
from app.identification.driver_identity import identify_and_manage_session
from app.sync.cloud_sync import (
    pull_bus_data_by_placa,
    pull_assigned_drivers_for_bus,
    send_events_to_cloud,
    send_unsynced_telemetry_to_cloud
)
from app.data_ingestion.qr_scanner import scan_qr_code
from app.monitoring.device_telemetry import gather_system_metrics
from app.alerts.local_alerts import trigger_audio_alert, trigger_visual_alert, store_local_alert

# Importaciones del sistema de monitoreo en tiempo real
import config
from app.inference import cuda_runtime
from app.inference.trt_model import TensorRTModel
from app.monitoring import road_monitoring, driver_monitoring
from app.utils.logger import TerminalLogger
from app.utils.recorder import PairedVideoRecorder


# Diccionario global que mantiene el estado del sistema en tiempo real.
SYSTEM_STATUS: Dict[str, Any] = {
    "jetson_id": f"jetson-{str(uuid.uuid4())[:8]}",
    "status": "STOPPED",
    "monitoring_start_time": None,
    "monitoring_duration_s": 0,
    "road_thread_active": False,
    "driver_thread_active": False,
    "current_driver": None,
    "last_sync_status": "N/A"
}

class IntegratedMonitoringSystem:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.logger = TerminalLogger()
        self.alerts_queue: Queue = Queue()
        self.driver_frame_queue: Queue = Queue(maxsize=1)
        self.is_running = False

        self.road_model: Optional[TensorRTModel] = None
        self.driver_model: Optional[TensorRTModel] = None
        self.paired_recorder: Optional[PairedVideoRecorder] = None
        
        self.road_thread: Optional[threading.Thread] = None
        self.driver_thread: Optional[threading.Thread] = None
        self.alert_consumer_thread: Optional[threading.Thread] = None
        self.scheduled_tasks_thread: Optional[threading.Thread] = None

    def _initialize_database(self):
        self.logger.info("Sistema", "Verificando/Creando tablas de la base de datos local...")
        Base.metadata.create_all(engine)
        self.logger.info("Sistema", "Tablas de base de datos listas.")

    def _run_provisioning(self) -> bool:
        db_session = EdgeSessionLocal()
        try:
            config_db = get_jetson_config_local(db_session)
            if config_db and config_db.id_bus_asignado:
                self.logger.info("Sistema", f"Jetson ya aprovisionada y asignada al bus ID: {config_db.id_bus_asignado}")
                SYSTEM_STATUS["jetson_id"] = config_db.id_hardware_jetson
                return True

            self.logger.info("Sistema", "Iniciando proceso de aprovisionamiento de la Jetson...")
            hardware_id = f"jetson-{uuid.uuid4().hex[:12]}"
            if not config_db:
                config_db = ConfiguracionJetsonLocal(id_hardware_jetson=hardware_id)
                db_session.add(config_db)
            else:
                config_db.id_hardware_jetson = hardware_id
            
            db_session.commit()
            SYSTEM_STATUS["jetson_id"] = hardware_id
            self.logger.info("Sistema", f"ID de hardware de Jetson generado: {hardware_id}")

            bus_placa = input("Por favor, ingrese la PLACA del bus a asignar: ").strip().upper()
            bus_local = pull_bus_data_by_placa(db_session, bus_placa)

            if bus_local:
                config_db.id_bus_asignado = bus_local.id
                db_session.commit()
                self.logger.info("Sistema", f"Jetson asignada exitosamente al bus '{bus_local.placa}'")
                pull_assigned_drivers_for_bus(db_session, bus_local.id)
                return True
            else:
                self.logger.alert("Sistema", "ERROR", f"No se pudo encontrar el bus con placa '{bus_placa}'. Aprovisionamiento fallido.")
                return False
        finally:
            db_session.close()

    ### <<< CAMBIO CLAVE: Lógica de la ventana de login corregida y robustecida >>>
    def _wait_for_driver_login(self) -> bool:
        self.logger.info("Sistema", "Esperando inicio de sesión del conductor vía QR...")
        cap = cv2.VideoCapture(self.args.driver_device)
        if not cap.isOpened():
            self.logger.alert("Sistema", "ERROR", f"No se pudo abrir la cámara {self.args.driver_device} para el login QR.")
            return False

        db_session = EdgeSessionLocal()
        try:
            jetson_config = get_jetson_config_local(db_session)
            bus_id = jetson_config.id_bus_asignado if jetson_config else None
        finally:
            db_session.close()

        if not bus_id:
            self.logger.alert("Sistema", "ERROR", "No se puede iniciar el login QR porque la Jetson no está aprovisionada.")
            cap.release()
            return False

        window_name = "Inicio de Sesion - Escanee su codigo QR (presione 'q' para salir)"
        font = cv2.FONT_HERSHEY_SIMPLEX
        
        main_thread = threading.currentThread()
        setattr(main_thread, 'is_running', True)
        
        login_successful = False
        try:
            while getattr(main_thread, 'is_running', True):
                ret, frame = cap.read()
                if not ret:
                    self.logger.alert("Sistema", "WARNING", "No se pudo leer el frame de la cámara para QR.")
                    time.sleep(1)
                    continue

                qr_data = scan_qr_code(frame)
                if qr_data:
                    self.logger.info("QR", f"Código QR detectado: {qr_data}")
                    _, _, resultado = identify_and_manage_session(qr_data, bus_id)
                    
                    if resultado.get('status') == 'session_started':
                        self.logger.info("Sistema", f"Inicio de sesión exitoso: {resultado.get('message')}")
                        trigger_audio_alert("Inicio de sesión exitoso")
                        login_successful = True # Marcar como exitoso y salir del bucle
                        break
                    else:
                        self.logger.alert("Sistema", "WARNING", f"Intento de login fallido: {resultado.get('message')}")
                        time.sleep(3) 

                if self.args.mode == 'visual':
                    cv2.putText(frame, "Escanee su codigo QR para iniciar", (50, 50), font, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
                    cv2.imshow(window_name, frame)
                    
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        self.logger.info("Sistema", "Login cancelado por el usuario.")
                        setattr(main_thread, 'is_running', False)
                        break
                else:
                    time.sleep(0.1)
        finally:
            # Asegurarse de que la cámara y las ventanas se cierren siempre
            cap.release()
            if self.args.mode == 'visual':
                cv2.destroyAllWindows()
        
        return login_successful

    def start_system(self):
        if self.is_running:
            return
        self._initialize_database()
        if not self._run_provisioning():
            return
        
        if not self.args.no_qr_validation:
            if not self._wait_for_driver_login():
                self.logger.info("Sistema", "El inicio de sesión fue cancelado o falló. El sistema no se iniciará.")
                return
        else:
            self.logger.alert("Sistema", "WARNING", "Iniciando en modo de simulación sin validación QR.")
            self.logger.alert("Sistema", "WARNING", "Las alertas de IA no se guardarán hasta que un conductor inicie sesión.")
        
        self.logger.info("Sistema", f"ID de Sesión: {SYSTEM_STATUS['jetson_id']}")
        session_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        recordings_path = os.path.join(config.VIDEO_SAVING["SAVE_PATH"], f"session_{session_timestamp}")
        os.makedirs(recordings_path, exist_ok=True)
        self.logger.info("Sistema", f"Las grabaciones se guardarán en: {recordings_path}")
        
        # Inicialización CUDA/TensorRT centralizada: un solo contexto y un
        # solo runtime compartidos por ambos modelos.
        cuda_runtime.init()
        try:
            ctypes.CDLL(self.args.road_plugin)
            ctypes.CDLL(self.args.driver_plugin)
        except OSError as e:
            self.logger.alert("Sistema", "ERROR", f"Cargando un plugin de TensorRT: {e}")
            sys.exit(1)

        self.logger.info("Sistema", "Cargando engines TensorRT (esto tarda ~3 min en la Jetson Nano 2GB)...")
        self.road_model = TensorRTModel(
            self.args.road_engine,
            [config.COCO_CATEGORIES.index(name) for name in config.ROAD_MONITORING["TARGET_CLASSES"]],
        )
        self.driver_model = TensorRTModel(
            self.args.driver_engine,
            [config.DRIVER_MONITORING["TARGET_CLASSES"].index(name) for name in config.DRIVER_MONITORING["TARGET_CLASSES"]],
        )

        # Warmup: amortizar la latencia inicial de TensorRT antes de que los
        # hilos empiecen a procesar frames reales (evita el spike de ~1.5 s).
        self.logger.info("Sistema", "Warmup de modelos...")
        self.road_model.warmup(iterations=2)
        self.driver_model.warmup(iterations=2)
        self.logger.info("Sistema", "Modelos listos.")

        self.paired_recorder = PairedVideoRecorder(
            buffer_seconds=config.VIDEO_SAVING["PRE_ALERT_BUFFER_S"], road_fps=config.VIDEO_SAVING["CLIP_FPS"],
            driver_fps=config.VIDEO_SAVING["CLIP_FPS"], session_path=recordings_path, completion_callback=self._on_recording_saved
        )

        self.is_running = True
        self.road_thread = threading.Thread(target=road_monitoring.run_road_monitoring, args=(self.road_model, self.args.road_source, self.args.road_video, self.args.road_device, self.args.mode, self.alerts_queue, self.paired_recorder), daemon=True)
        self.driver_thread = threading.Thread(target=driver_monitoring.run_driver_monitoring, args=(self.driver_model, self.args.driver_source, self.args.driver_video, self.args.driver_device, self.args.mode, self.alerts_queue, self.paired_recorder, self.driver_frame_queue), daemon=True)
        self.alert_consumer_thread = threading.Thread(target=self._alert_consumer, daemon=True)
        self.scheduled_tasks_thread = threading.Thread(target=self._scheduled_tasks_loop, daemon=True)

        self.road_thread.start()
        self.driver_thread.start()
        self.alert_consumer_thread.start()
        self.scheduled_tasks_thread.start()

        self._update_status("RUNNING")
        self.logger.info("Sistema", "Sistema integrado iniciado. Hilos en ejecución.")

    def stop_system(self):
        if not self.is_running: return
        self.logger.info("Sistema", "Solicitud de finalización recibida. Cerrando...")
        self.is_running = False
        if self.scheduled_tasks_thread: self.scheduled_tasks_thread.join(timeout=2)
        if self.alert_consumer_thread: self.alert_consumer_thread.join(timeout=2)
        if self.road_thread: self.road_thread.join(timeout=2)
        if self.driver_thread: self.driver_thread.join(timeout=2)
        if self.paired_recorder: self.paired_recorder.release()
        if self.road_model: self.road_model.destroy()
        if self.driver_model: self.driver_model.destroy()
        cuda_runtime.shutdown()
        self._update_status("STOPPED")
        self.logger.info("Sistema", "Recursos liberados. Aplicación finalizada.")

    def _on_recording_saved(self, road_path: str, driver_path: str, event_id: uuid.UUID):
        self.logger.info("Sistema", f"Clip de alerta guardado para evento {event_id}")
        db = EdgeSessionLocal()
        try:
            update_event_with_media_paths(db, event_id, road_path, driver_path)
        except Exception as e:
            self.logger.alert("Sistema", "ERROR", f"No se pudo actualizar el evento {event_id} con las rutas del video: {e}")
        finally: db.close()

    def _alert_consumer(self):
        while self.is_running:
            try:
                alert_data = self.alerts_queue.get(timeout=1)
                db = EdgeSessionLocal()
                try:
                    config_db = get_jetson_config_local(db)
                    if not config_db or not config_db.id_bus_asignado: continue
                    active_session = get_active_asignacion_for_bus(db, config_db.id_bus_asignado)
                    if not active_session:
                        self.logger.alert("Alerta", "WARNING", "Alerta recibida pero no hay sesión de conductor activa. Descartando.")
                        continue
                    event_payload = {
                        "id": alert_data.get("event_id"), "id_bus": active_session.id_bus, "id_conductor": active_session.id_conductor,
                        "id_sesion_conduccion": active_session.id_sesion_conduccion, "timestamp_evento": datetime.now(),
                        "tipo_evento": alert_data.get("type", "Indefinido"), "subtipo_evento": alert_data.get("subtype"),
                        "severidad": alert_data.get("level", "Baja"), "metadatos_ia_json": {"message": alert_data.get("message")},
                        "alerta_disparada": True
                    }
                    created_event = create_local_event(db, event_payload)
                    self.logger.info("Alerta", f"Evento '{created_event.tipo_evento}' registrado en la BD local con ID: {created_event.id}")
                    trigger_visual_alert(f"ALERTA: {created_event.tipo_evento}")
                    trigger_audio_alert(created_event.tipo_evento)
                    alert_payload = {
                        "id_evento": created_event.id, "id_conductor": active_session.id_conductor, "id_bus": active_session.id_bus,
                        "id_sesion_conduccion": active_session.id_sesion_conduccion, "tipo_alerta": created_event.tipo_evento,
                        "descripcion": alert_data.get("message")
                    }
                    store_local_alert(alert_payload)
                finally: db.close()
            except Empty: continue
            except Exception as e: self.logger.alert("Sistema", "ERROR", f"Error crítico en el consumidor de alertas: {e}")

    def _scheduled_tasks_loop(self):
        last_times = {"qr_scan": 0, "telemetry": 0, "event_sync": 0, "media_sync": 0, "cleanup": 0}
        intervals = config.SYSTEM_CONFIG
        while self.is_running:
            now = time.time()
            db = EdgeSessionLocal()
            try:
                if self.args.no_qr_validation and now - last_times["qr_scan"] > intervals["QR_SCAN_INTERVAL"]:
                    self._task_scan_qr(db)
                    last_times["qr_scan"] = now
                if now - last_times["telemetry"] > intervals["TELEMETRY_GATHER_INTERVAL"]:
                    self._task_gather_telemetry(db)
                    last_times["telemetry"] = now
                if now - last_times["event_sync"] > intervals["DATA_SYNC_INTERVAL"]:
                    self._task_sync_data(db)
                    last_times["event_sync"] = now
                if now - last_times["media_sync"] > intervals["MEDIA_SYNC_INTERVAL"]:
                    self._task_sync_media(db)
                    last_times["media_sync"] = now
                if now - last_times["cleanup"] > intervals["CLEANUP_INTERVAL"]:
                    self._task_cleanup_data(db)
                    last_times["cleanup"] = now
            except Exception as e: self.logger.alert("Sistema", "ERROR", f"Error en el bucle de tareas programadas: {e}")
            finally: db.close()
            time.sleep(1)

    def _task_scan_qr(self, db):
        try:
            frame = self.driver_frame_queue.get_nowait()
            if frame is not None:
                qr_data = scan_qr_code(frame)
                if qr_data:
                    self.logger.info("QR", f"Código QR detectado en modo simulación: {qr_data}")
                    jetson_config = get_jetson_config_local(db)
                    if jetson_config and jetson_config.id_bus_asignado:
                        identify_and_manage_session(qr_data, jetson_config.id_bus_asignado)
        except Empty: pass

    def _task_gather_telemetry(self, db):
        self.logger.info("Telemetría", "Recopilando métricas del sistema...")
        metrics = gather_system_metrics()
        try:
            timestamp = datetime.fromisoformat(metrics['timestamp'])
        except AttributeError:
            iso_str = metrics['timestamp'].split('.')[0]
            timestamp = datetime.strptime(iso_str, '%Y-%m-%dT%H:%M:%S')
        metrics['id_hardware_jetson'] = SYSTEM_STATUS["jetson_id"]
        create_local_telemetry(db, {
            'id_hardware_jetson': metrics.get('id_hardware_jetson'), 'timestamp_telemetry': timestamp, 'ram_usage_gb': metrics.get('ram_used_gb'),
            'cpu_usage_percent': metrics.get('cpu_usage_percent'), 'disk_usage_gb': metrics.get('disk_used_gb'),
            'disk_usage_percent': metrics.get('disk_percent'), 'temperatura_celsius': metrics.get('temperature_celsius'),
        })
        self.logger.info("Telemetría", "Métricas guardadas localmente.")
        
    def _task_sync_data(self, db):
        events_ok = send_events_to_cloud(db)
        telemetry_ok = send_unsynced_telemetry_to_cloud(db)
        status = f"OK @ {datetime.now().strftime('%H:%M:%S')}" if events_ok and telemetry_ok else f"FAIL @ {datetime.now().strftime('%H:%M:%S')}"
        SYSTEM_STATUS["last_sync_status"] = status
        
    def _task_sync_media(self, db): pass
        
    def _task_cleanup_data(self, db):
        events_to_clean = get_synced_events_for_cleanup(db, days_old=7)
        for event in events_to_clean: cleanup_event_files(db, event)
        telemetry_to_clean = get_synced_telemetry_for_cleanup(db, days_old=30)
        if telemetry_to_clean: cleanup_telemetry_records(db, telemetry_to_clean)
            
    def _update_status(self, new_status: str):
        SYSTEM_STATUS["status"] = new_status
        if new_status == "RUNNING":
            SYSTEM_STATUS["monitoring_start_time"] = datetime.now().isoformat()

    def run_main_loop(self):
        main_thread = threading.currentThread()
        setattr(main_thread, 'is_running', True)
        try:
            while getattr(main_thread, 'is_running', True):
                SYSTEM_STATUS["road_thread_active"] = self.road_thread is not None and self.road_thread.is_alive()
                SYSTEM_STATUS["driver_thread_active"] = self.driver_thread is not None and self.driver_thread.is_alive()
                time.sleep(2)
        except KeyboardInterrupt:
            self.logger.info("Sistema", "\nCerrando por KeyboardInterrupt...")
            setattr(main_thread, 'is_running', False)
        finally:
            if self.is_running:
                self.stop_system()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Sistema Integrado de Asistencia y Monitoreo al Conductor.")
    parser.add_argument('--no-qr-validation', action='store_true', help="Inicia el monitoreo de IA inmediatamente sin esperar la validación QR del conductor.")
    parser.add_argument('--mode', type=str, choices=['visual', 'terminal'], default='visual')
    parser.add_argument('--road-engine', type=str, default="./models/road/build_320/tiny_320.engine")
    parser.add_argument('--road-plugin', type=str, default="./models/road/build_320/libmyplugins.so")
    parser.add_argument('--road-source', type=str, choices=['webcam', 'video'], default='video')
    parser.add_argument('--road-video', type=str, default="./samples/videos/project_video.mp4")
    parser.add_argument('--road-device', type=int, default=1)
    parser.add_argument('--driver-engine', type=str, default="./models/driver_monitoring/build_driver_monitoring_tiny_320/driver_monitoring_tiny_320_best.engine")
    parser.add_argument('--driver-plugin', type=str, default="./models/driver_monitoring/build_driver_monitoring_tiny_320/libmyplugins.so")
    parser.add_argument('--driver-source', type=str, choices=['webcam', 'video'], default='webcam')
    ### <<< CORRECCIÓN: Se corrige el error de tipeo de 'add_agument' a 'add_argument' >>>
    parser.add_argument('--driver-video', type=str, default="./samples/videos/driver_video.mp4")
    parser.add_argument('--driver-device', type=int, default=0)
    args = parser.parse_args()
    
    system = IntegratedMonitoringSystem(args)
    system.start_system()
    system.run_main_loop()
