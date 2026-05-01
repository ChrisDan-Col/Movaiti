import cv2
import numpy as np
import time
import uuid
import threading
from queue import Queue, Full ### <<< CAMBIO AQUÍ: Se importa la excepción 'Full' directamente >>>
from typing import List, Dict, Any

import config
from app.utils.drawing import plot_one_box

class AlertSystem:
    def __init__(self):
        self.danger_detections: List[float] = []
        self.caution_detections: List[float] = []
        self.yawn_count: int = 0
        self.last_yawn_time: float = 0.0
        self.alert_danger_active: bool = False
        self.alert_caution_active: bool = False
        self.alert_yawn_active: bool = False
    def update(self, detected_class_name: str) -> List[Dict[str, str]]:
        current_time = time.time()
        alerts_triggered: List[Dict[str, str]] = []
        if detected_class_name in ["DangerousDriving", "Distracted", "SleepyDriving"]:
            self.danger_detections.append(current_time)
        self.danger_detections = [t for t in self.danger_detections if current_time - t <= config.DRIVER_MONITORING["DANGER_ALERT_WINDOW_S"]]
        if len(self.danger_detections) >= config.DRIVER_MONITORING["DANGER_ALERT_MIN_COUNT"]:
            if not self.alert_danger_active:
                alerts_triggered.append({"level": "CRITICAL", "type": "Comportamiento Peligroso", "reason": detected_class_name})
                self.alert_danger_active = True
        else:
            self.alert_danger_active = False
        if detected_class_name == "Drinking":
            self.caution_detections.append(current_time)
        self.caution_detections = [t for t in self.caution_detections if current_time - t <= config.DRIVER_MONITORING["CAUTION_ALERT_WINDOW_S"]]
        if len(self.caution_detections) >= config.DRIVER_MONITORING["CAUTION_ALERT_MIN_COUNT"]:
            if not self.alert_caution_active:
                alerts_triggered.append({"level": "HIGH", "type": "Comportamiento de Riesgo", "reason": "Drinking"})
                self.alert_caution_active = True
        else:
            self.alert_caution_active = False
        if detected_class_name == "Yawn":
            if self.yawn_count == 0 or (current_time - self.last_yawn_time > config.DRIVER_MONITORING["YAWN_RESET_TIME_S"]):
                self.yawn_count = 1
            else:
                self.yawn_count += 1
            self.last_yawn_time = current_time
            if self.yawn_count >= config.DRIVER_MONITORING["YAWN_ALERT_MIN_COUNT"]:
                if not self.alert_yawn_active:
                    alerts_triggered.append({"level": "MEDIUM", "type": "Fatiga", "reason": f"{self.yawn_count} bostezos detectados"})
                    self.alert_yawn_active = True
        if current_time - self.last_yawn_time > config.DRIVER_MONITORING["YAWN_RESET_TIME_S"] and self.yawn_count > 0:
            self.yawn_count = 0
            self.alert_yawn_active = False
        elif self.yawn_count < config.DRIVER_MONITORING["YAWN_ALERT_MIN_COUNT"]:
            self.alert_yawn_active = False
        return alerts_triggered

def run_driver_monitoring(
    model: 'TensorRTModel',
    source_type: str,
    source_path: str,
    device_id: int,
    mode: str,
    alert_queue: Queue,
    recorder: 'PairedVideoRecorder',
    frame_queue: Queue
) -> None:
    alert_system = AlertSystem()
    categories = config.DRIVER_MONITORING["TARGET_CLASSES"]
    fixed_colors = config.DRIVER_MONITORING["FIXED_CLASS_COLORS"]

    cap = cv2.VideoCapture(device_id if source_type == 'webcam' else source_path)
    if not cap.isOpened():
        print(f"ERROR: No se pudo abrir la fuente de video de conductor: {source_path or device_id}")
        return

    # Limitar el buffer interno de OpenCV para que cap.read() devuelva siempre
    # el frame más reciente y no acumule latencia.
    if source_type == 'webcam':
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    main_thread = next((t for t in threading.enumerate() if t.name == 'MainThread'), None)

    # Frecuencia de publicación de frames para el QR scanner: una vez por
    # segundo es suficiente, no necesitamos enviar uno por frame.
    qr_publish_period = 1.0 / max(1, config.DRIVER_MONITORING.get("QR_FRAME_PUBLISH_HZ", 1))
    last_qr_publish_time = 0.0

    while getattr(main_thread, "is_running", True):
        ret, frame = cap.read()
        if not ret:
            if source_type == 'video':
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            break

        # Publicar frame para el QR scanner sólo cada `qr_publish_period`s.
        # Reducimos copias y contención sobre la cola.
        now = time.time()
        if now - last_qr_publish_time >= qr_publish_period:
            try:
                while not frame_queue.empty():
                    frame_queue.get_nowait()
                # Copiamos sólo cuando publicamos: el frame se modifica
                # in-place más abajo (plot_one_box) y el consumidor del QR
                # puede leerlo en paralelo.
                frame_queue.put_nowait(frame.copy())
                last_qr_publish_time = now
            except Full:
                pass

        boxes, scores, class_ids, _ = model.infer(
            frame, config.DRIVER_MONITORING["CONF_THRESH"], 
            config.DRIVER_MONITORING["IOU_THRESHOLD"], select_top_n=1
        )
        
        detected_class_name = "SafeDriving"
        if len(class_ids) > 0:
            detected_class_name = categories[class_ids[0]]

        triggered_alerts = alert_system.update(detected_class_name)

        for i in range(len(boxes)):
            label = f"{categories[class_ids[i]]}:{scores[i]:.2f}"
            plot_one_box(boxes[i], frame, label=label, fixed_colors=fixed_colors)
        
        if alert_system.alert_danger_active:
            cv2.putText(frame, "ALERTA DE PELIGRO", (10, 60), cv2.FONT_HERSHEY_DUPLEX, 1, (0, 0, 255), 3)

        recorder.add_frame('driver', frame)

        if triggered_alerts:
            event_id = uuid.uuid4()
            if any(a.get('level') == "CRITICAL" for a in triggered_alerts):
                recorder.trigger_recording(config.VIDEO_SAVING["POST_ALERT_DURATION_S"], "DRIVER_DANGER", event_id)
            for alert in triggered_alerts:
                alert_details = {
                    "event_id": event_id, "type": alert["type"], "subtype": detected_class_name,
                    "level": alert["level"], "message": f"Detección de comportamiento: {alert['reason']}"
                }
                alert_queue.put(alert_details)

        if mode == 'visual':
            cv2.imshow("Monitoreo de Conductor", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                if main_thread: setattr(main_thread, 'is_running', False)
                break
    
    cap.release()
    if mode == 'visual':
        cv2.destroyAllWindows()
    print("Monitoreo de Conductor finalizado.")
