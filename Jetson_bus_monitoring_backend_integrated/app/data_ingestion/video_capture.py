import cv2
import logging
import numpy as np
from typing import Optional

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)

class VideoCapture:
    def __init__(self, camera_index: int = 0, width: int = 640, height: int = 480, fps: int = 30):
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.fps = fps
        self.cap: Optional[cv2.VideoCapture] = None

    def initialize_camera(self) -> bool:
        logger.info(f"Intentando abrir cámara con índice: {self.camera_index}")
        self.cap = cv2.VideoCapture(self.camera_index)
        
        if self.cap and self.cap.isOpened():
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self.cap.set(cv2.CAP_PROP_FPS, self.fps)
            
            ### <<< CAMBIO AQUÍ: Log más seguro >>>
            actual_width = self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)
            actual_height = self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            actual_fps = self.cap.get(cv2.CAP_PROP_FPS)
            logger.info(f"Cámara {self.camera_index} inicializada. Resolución: {actual_width}x{actual_height} @ {actual_fps} FPS.")
            return True
        else:
            logger.error(f"Error: No se pudo abrir la cámara {self.camera_index}.")
            self.cap = None
            return False

    def read_frame(self) -> Optional[np.ndarray]:
        if self.cap is None or not self.cap.isOpened():
            return None
        ret, frame = self.cap.read()
        if not ret:
            return None
        return frame

    def release_camera(self):
        if self.cap is not None and self.cap.isOpened():
            self.cap.release()
            logger.info(f"Cámara {self.camera_index} liberada.")
        self.cap = None
