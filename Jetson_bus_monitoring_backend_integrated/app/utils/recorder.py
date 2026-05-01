import cv2
import threading
import queue
from collections import deque
from datetime import datetime
import os
from typing import Optional, Callable, Tuple, Any, Deque, Dict
import numpy as np
import uuid


class PairedVideoRecorder:
    """
    Gestiona la grabación sincronizada de dos flujos de video.

    Mantiene un búfer pre-alerta (`deque`) por stream con los últimos
    `buffer_seconds` de frames. Cuando se dispara una alerta, esos frames se
    despachan al hilo escritor junto con `post_alert_seconds` adicionales,
    todo en archivos `.mp4` separados (road / driver).

    Optimización clave frente a la versión previa:
    - Una **única copia por frame** entrando al recorder. El array que se
      guarda en el deque se reutiliza tal cual al encolarlo para la
      escritura — el productor del frame se compromete a no modificarlo
      después de llamar a `add_frame()`.
    - Búfer y FPS configurables vía `config.VIDEO_SAVING`.
    """

    def __init__(self,
                 buffer_seconds: int,
                 road_fps: int,
                 driver_fps: int,
                 session_path: str,
                 fourcc: str = 'mp4v',
                 completion_callback: Optional[Callable[[str, str, uuid.UUID], None]] = None):
        self.road_buffer: Deque[np.ndarray] = deque(maxlen=int(buffer_seconds * road_fps))
        self.driver_buffer: Deque[np.ndarray] = deque(maxlen=int(buffer_seconds * driver_fps))

        self.session_path = session_path
        self.road_fps = max(road_fps, 1)
        self.driver_fps = max(driver_fps, 1)
        self.fourcc = cv2.VideoWriter_fourcc(*fourcc)
        self.completion_callback = completion_callback

        self._lock = threading.Lock()
        self.is_recording = False
        self.frames_to_capture_config = {'road': 0, 'driver': 0}
        self.current_event_id: Optional[uuid.UUID] = None

        self.write_queue: queue.Queue = queue.Queue()
        self.is_running = True
        self.writer_thread = threading.Thread(target=self._frame_writer, daemon=True)
        self.writer_thread.start()

    def add_frame(self, stream_type: str, frame: np.ndarray) -> None:
        """
        Añade un frame al búfer del stream correspondiente.

        ⚠ Convención: el productor NO debe modificar `frame` después de
        llamar a este método. Si lo necesita modificar, debe pasar una copia.
        Así evitamos `frame.copy()` aquí dentro.
        """
        if not self.is_running:
            return

        if stream_type == 'road':
            self.road_buffer.append(frame)
        elif stream_type == 'driver':
            self.driver_buffer.append(frame)
        else:
            return

        with self._lock:
            if self.is_recording and self.frames_to_capture_config[stream_type] > 0:
                # Ya está en el deque y el productor no lo va a tocar; podemos
                # pasarlo por referencia al hilo escritor.
                self.write_queue.put((stream_type, frame))
                self.frames_to_capture_config[stream_type] -= 1

                if self.frames_to_capture_config['road'] <= 0 and self.frames_to_capture_config['driver'] <= 0:
                    self.stop_recording()

    def trigger_recording(self, post_alert_seconds: int, trigger_reason: str, event_id: uuid.UUID) -> None:
        """Activa la grabación de ambos streams y la asocia a un evento."""
        with self._lock:
            if self.is_recording:
                self.frames_to_capture_config['road'] += int(post_alert_seconds * self.road_fps)
                self.frames_to_capture_config['driver'] += int(post_alert_seconds * self.driver_fps)
                print(f"Grabación extendida para evento {self.current_event_id}.")
                return

            self.is_recording = True
            self.current_event_id = event_id
            self.frames_to_capture_config['road'] = int(post_alert_seconds * self.road_fps)
            self.frames_to_capture_config['driver'] = int(post_alert_seconds * self.driver_fps)

            job_details = {
                'type': 'start',
                'event_id': event_id,
                'timestamp': datetime.now().strftime("%H%M%S"),
                'trigger': trigger_reason,
                'road_buffer': list(self.road_buffer),
                'driver_buffer': list(self.driver_buffer),
            }
            self.write_queue.put(job_details)
            print(f"Grabación disparada para evento {event_id}.")

    def stop_recording(self) -> None:
        """Señaliza al hilo escritor que cierre los archivos."""
        if not self.is_recording:
            return
        self.is_recording = False
        self.write_queue.put({'type': 'stop', 'event_id': self.current_event_id})

    def _frame_writer(self) -> None:
        """Hilo escritor: consume `write_queue` y escribe los .mp4."""
        writers: Dict[str, Optional[cv2.VideoWriter]] = {'road': None, 'driver': None}
        paths: Dict[str, str] = {'road': "", 'driver': ""}
        active_event_id: Optional[uuid.UUID] = None

        while self.is_running:
            try:
                item = self.write_queue.get(timeout=1)

                if isinstance(item, dict) and 'type' in item:
                    if item['type'] == 'start':
                        active_event_id = item['event_id']
                        ts, trigger = item['timestamp'], item['trigger']

                        if item['road_buffer']:
                            h, w, _ = item['road_buffer'][0].shape
                            paths['road'] = os.path.join(
                                self.session_path,
                                f"{ts}_ROAD_{trigger}_{str(active_event_id)[:8]}.mp4",
                            )
                            writers['road'] = cv2.VideoWriter(paths['road'], self.fourcc, self.road_fps, (w, h))
                            for frame in item['road_buffer']:
                                writers['road'].write(frame)

                        if item['driver_buffer']:
                            h, w, _ = item['driver_buffer'][0].shape
                            paths['driver'] = os.path.join(
                                self.session_path,
                                f"{ts}_DRIVER_{trigger}_{str(active_event_id)[:8]}.mp4",
                            )
                            writers['driver'] = cv2.VideoWriter(paths['driver'], self.fourcc, self.driver_fps, (w, h))
                            for frame in item['driver_buffer']:
                                writers['driver'].write(frame)

                    elif item['type'] == 'stop':
                        if writers['road']:
                            writers['road'].release()
                        if writers['driver']:
                            writers['driver'].release()

                        if self.completion_callback and active_event_id:
                            self.completion_callback(paths['road'], paths['driver'], active_event_id)

                        writers = {'road': None, 'driver': None}
                        paths = {'road': "", 'driver': ""}
                        active_event_id = None

                elif isinstance(item, tuple):
                    stream_type, frame = item
                    if writers[stream_type]:
                        writers[stream_type].write(frame)

            except queue.Empty:
                continue

        if writers['road']:
            writers['road'].release()
        if writers['driver']:
            writers['driver'].release()

    def release(self) -> None:
        """Libera recursos y espera a que el hilo escritor termine."""
        if self.is_running:
            self.is_running = False
            self.writer_thread.join(timeout=2)
