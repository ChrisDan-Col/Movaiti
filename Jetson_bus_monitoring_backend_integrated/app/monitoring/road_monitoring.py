import cv2
import numpy as np
import time
import uuid
import threading
from queue import Queue
from typing import List, Dict, Any, Tuple, Optional

import config
from app.utils.drawing import plot_one_box


class LaneProcessor:
    """
    Detector de carril con EMA en las líneas izquierda/derecha.

    Diseño optimizado: la detección Canny+Hough sólo se ejecuta cuando
    `update_from_frame()` se llama; el resto del tiempo se reutiliza el
    estado cacheado (`get_lane_poly`, `draw_overlay`) que es muy barato.
    Esto permite al hilo de carretera reducir el coste de CPU sin perder
    fidelidad visual ni precisión en `proximity_analysis`.
    """

    def __init__(self) -> None:
        self.left_line_avg: Optional[np.ndarray] = None
        self.right_line_avg: Optional[np.ndarray] = None
        self.lane_top_y_limit: Optional[int] = None
        self._cached_poly: np.ndarray = np.array([])

    def update_from_frame(self, image: np.ndarray) -> np.ndarray:
        """Recalcula líneas y polígono desde la imagen y devuelve el polígono."""
        height, width = image.shape[:2]
        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred_image = cv2.GaussianBlur(gray_image, (5, 5), 0)
        canny_image = cv2.Canny(blurred_image, 50, 150)
        roi_vertices_ratios = config.ROAD_MONITORING["LANE_ROI_VERTICES_RATIOS"]
        roi_vertices = np.array(
            [[(int(width * p[0]), int(height * p[1])) for p in roi_vertices_ratios[0]]],
            np.int32,
        )
        self.lane_top_y_limit = int(height * np.min([p[1] for p in roi_vertices_ratios[0]]))
        masked_canny = self._region_of_interest(canny_image, roi_vertices)
        lines = cv2.HoughLinesP(
            masked_canny,
            rho=2,
            theta=np.pi / 180,
            threshold=50,
            lines=np.array([]),
            minLineLength=40,
            maxLineGap=100,
        )
        self._update_lines(image, lines, self.lane_top_y_limit)
        self._cached_poly = self._compute_poly()
        return self._cached_poly

    def get_lane_poly(self) -> np.ndarray:
        """Devuelve el polígono cacheado (puede estar vacío al arrancar)."""
        return self._cached_poly

    def draw_overlay(self, frame_dst: np.ndarray) -> None:
        """
        Dibuja líneas y polígono semitransparente sobre `frame_dst` in-place.
        Operación barata: 2 cv2.line + 1 cv2.fillPoly + cv2.addWeighted.
        """
        if self.left_line_avg is not None:
            ll = self.left_line_avg.astype(int)
            cv2.line(frame_dst, (ll[0], ll[1]), (ll[2], ll[3]), (0, 255, 0), 3)
        if self.right_line_avg is not None:
            rl = self.right_line_avg.astype(int)
            cv2.line(frame_dst, (rl[0], rl[1]), (rl[2], rl[3]), (0, 255, 0), 3)
        if self._cached_poly.size > 0:
            overlay = frame_dst.copy()
            cv2.fillPoly(overlay, [self._cached_poly], (0, 255, 255))
            cv2.addWeighted(overlay, 0.2, frame_dst, 0.8, 0, frame_dst)

    # --- internos ---
    def _region_of_interest(self, img: np.ndarray, vertices: np.ndarray) -> np.ndarray:
        mask = np.zeros_like(img)
        cv2.fillPoly(mask, vertices, 255)
        return cv2.bitwise_and(img, mask)

    def _update_lines(self, img: np.ndarray, lines: Optional[np.ndarray], lane_top_y_limit: int) -> None:
        left_fit, right_fit = [], []
        if lines is not None:
            for line in lines:
                for x1, y1, x2, y2 in line:
                    if x1 == x2:
                        continue
                    params = np.polyfit((x1, x2), (y1, y2), 1)
                    if params[0] < -0.5:
                        left_fit.append(params)
                    elif params[0] > 0.5:
                        right_fit.append(params)

        def make_coords(image, line_params, top_y_limit):
            slope, intercept = line_params
            y1, y2 = image.shape[0], top_y_limit
            x1, x2 = int((y1 - intercept) / slope), int((y2 - intercept) / slope)
            return np.array([np.clip(x1, 0, image.shape[1]), y1, np.clip(x2, 0, image.shape[1]), y2])

        lane_alpha = config.ROAD_MONITORING["LANE_ALPHA"]
        if len(left_fit) > 0:
            current_left = make_coords(img, np.average(left_fit, axis=0), lane_top_y_limit)
            self.left_line_avg = (
                lane_alpha * current_left + (1 - lane_alpha) * self.left_line_avg
                if self.left_line_avg is not None else current_left
            )
        if len(right_fit) > 0:
            current_right = make_coords(img, np.average(right_fit, axis=0), lane_top_y_limit)
            self.right_line_avg = (
                lane_alpha * current_right + (1 - lane_alpha) * self.right_line_avg
                if self.right_line_avg is not None else current_right
            )

    def _compute_poly(self) -> np.ndarray:
        if self.left_line_avg is None or self.right_line_avg is None:
            return np.array([])
        ll = self.left_line_avg.astype(int)
        rl = self.right_line_avg.astype(int)
        return np.array(
            [(ll[0], ll[1]), (ll[2], ll[3]), (rl[2], rl[3]), (rl[0], rl[1])],
            np.int32,
        )


def proximity_analysis(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    lane_poly: np.ndarray,
    frame_height: int,
) -> List[Dict[str, Any]]:
    alerts = []
    danger_y = frame_height * config.ROAD_MONITORING["DANGER_ZONE_Y_RATIO"]
    precaution_y = frame_height * config.ROAD_MONITORING["PRECAUTION_ZONE_Y_RATIO"]
    for i in range(len(boxes)):
        box = boxes[i]
        bottom_center_x, bottom_y = int((box[0] + box[2]) / 2), int(box[3])
        alert_level, color = None, (0, 255, 0)
        if lane_poly.size > 0 and cv2.pointPolygonTest(lane_poly, (bottom_center_x, bottom_y), False) >= 0:
            if bottom_y > danger_y:
                alert_level, color = "DANGER", (0, 0, 255)
            elif bottom_y > precaution_y:
                alert_level, color = "PRECAUTION", (0, 255, 255)
        label = f"{config.COCO_CATEGORIES[class_ids[i]]}:{scores[i]:.2f}"
        if alert_level:
            label += f" - {alert_level}"
        alerts.append({
            'box': box, 'label': label, 'color': color,
            'alert': alert_level, 'class_name': config.COCO_CATEGORIES[class_ids[i]],
        })
    return alerts


def draw_visual_output(
    frame: np.ndarray,
    alerts: List[Dict],
    lane_processor: LaneProcessor,
    fps: float,
    infer_fps: float,
) -> np.ndarray:
    """Dibuja líneas de zona, overlay del carril, cajas y FPS sobre `frame`."""
    height, width, _ = frame.shape

    # Carril (líneas + polígono semitransparente) usando estado cacheado.
    lane_processor.draw_overlay(frame)

    danger_y = int(height * config.ROAD_MONITORING["DANGER_ZONE_Y_RATIO"])
    precaution_y = int(height * config.ROAD_MONITORING["PRECAUTION_ZONE_Y_RATIO"])
    cv2.line(frame, (0, precaution_y), (width, precaution_y), (255, 255, 0), 1, cv2.LINE_AA)
    cv2.line(frame, (0, danger_y), (width, danger_y), (255, 0, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, 'Zona de Precaucion', (10, precaution_y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    cv2.putText(frame, 'Zona de Peligro', (10, danger_y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)
    for alert in alerts:
        plot_one_box(alert['box'], frame, color=alert['color'], label=alert['label'])
    cv2.putText(frame, f"Infer: {infer_fps:.2f} FPS", (width - 200, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 245), 2)
    cv2.putText(frame, f"Total: {fps:.2f} FPS", (width - 200, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 245, 20), 2)
    return frame


def run_road_monitoring(
    model: 'TensorRTModel',
    source_type: str,
    source_path: str,
    device_id: int,
    mode: str,
    alert_queue: Queue,
    recorder: 'PairedVideoRecorder',
) -> None:
    """
    Hilo de monitoreo de carretera.

    Optimizaciones aplicadas:
    - LaneProcessor sólo recalcula Canny+Hough cada
      `LANE_PROCESS_EVERY_N_FRAMES`; los frames intermedios reutilizan el
      estado cacheado (líneas + polígono) sin coste apreciable.
    - Frame skipping en cámaras: `CAP_PROP_BUFFERSIZE=1` para servir siempre
      el frame más reciente.
    - El recorder recibe la referencia del frame; no se hacen copias extra.
    """
    lane_processor = LaneProcessor()
    cap = cv2.VideoCapture(device_id if source_type == 'webcam' else source_path)
    if not cap.isOpened():
        print(f"ERROR: No se pudo abrir la fuente de video de carretera: {source_path or device_id}")
        return

    if source_type == 'webcam':
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    lane_every_n: int = max(1, config.ROAD_MONITORING.get("LANE_PROCESS_EVERY_N_FRAMES", 3))
    frame_idx = 0

    prev_frame_time = time.time()
    main_thread = next((t for t in threading.enumerate() if t.name == 'MainThread'), None)

    while getattr(main_thread, "is_running", True):
        ret, frame = cap.read()
        if not ret:
            if source_type == 'video':
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            break

        if source_type == 'video':
            frame = cv2.resize(frame, config.ROAD_MONITORING["STANDARD_FRAME_SIZE"])

        # Inferencia (siempre cada frame).
        boxes, scores, class_ids, infer_time = model.infer(
            frame,
            config.ROAD_MONITORING["CONF_THRESH"],
            config.ROAD_MONITORING["IOU_THRESHOLD"],
        )

        # Recalcular el carril sólo cada N frames.
        if frame_idx % lane_every_n == 0:
            lane_processor.update_from_frame(frame)
        frame_idx += 1

        lane_poly = lane_processor.get_lane_poly()
        alerts = proximity_analysis(boxes, scores, class_ids, lane_poly, frame.shape[0])

        total_time = time.time() - prev_frame_time
        prev_frame_time = time.time()

        output_frame = draw_visual_output(
            frame,
            alerts,
            lane_processor,
            1 / total_time if total_time > 0 else 0,
            1 / infer_time if infer_time > 0 else 0,
        )
        recorder.add_frame('road', output_frame)

        if any(a.get('alert') == "DANGER" for a in alerts):
            event_id = uuid.uuid4()
            recorder.trigger_recording(config.VIDEO_SAVING["POST_ALERT_DURATION_S"], "ROAD_DANGER", event_id)
            for alert in alerts:
                if alert.get('alert') == "DANGER":
                    alert_details = {
                        "event_id": event_id, "type": "Proximidad", "subtype": "Vehiculo en carril",
                        "level": "CRITICAL",
                        "message": f"Vehículo ({alert['class_name']}) detectado en zona de peligro.",
                    }
                    alert_queue.put(alert_details)
                    break

        if mode == 'visual':
            cv2.imshow("Monitoreo de Carretera", output_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                if main_thread:
                    setattr(main_thread, 'is_running', False)
                break

    cap.release()
    if mode == 'visual':
        cv2.destroyAllWindows()
    print("Monitoreo de Carretera finalizado.")
