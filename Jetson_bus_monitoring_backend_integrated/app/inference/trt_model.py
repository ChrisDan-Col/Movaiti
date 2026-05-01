import cv2
import numpy as np
import time
import tensorrt as trt
import pycuda.driver as cuda
from typing import List, Tuple, Optional, Any

from app.inference import cuda_runtime


class TensorRTModel:
    """
    Wrapper de inferencia para modelos TensorRT, seguro para multihilo.

    Usa un contexto CUDA compartido (ver `cuda_runtime.py`), de modo que dos
    instancias —una para conductor y otra para carretera— no dupliquen el
    contexto en GPU. Cada instancia mantiene su propio `cuda.Stream`, lo que
    permite que las dos inferencias se solapen.
    """

    def __init__(self, engine_file_path: str, target_class_ids: List[int]):
        """
        Inicializa el motor de TensorRT bajo el contexto compartido.

        :param engine_file_path: Ruta al archivo .engine del modelo.
        :param target_class_ids: IDs de las clases de interés para post-proceso.
        """
        self.target_class_ids = target_class_ids

        cuda_runtime.init()
        self.ctx: cuda.Context = cuda_runtime.get_context()
        runtime: trt.Runtime = cuda_runtime.get_runtime()

        self.ctx.push()
        try:
            with open(engine_file_path, "rb") as f:
                engine = runtime.deserialize_cuda_engine(f.read())

            context = engine.create_execution_context()
            stream = cuda.Stream()

            host_inputs, cuda_inputs, host_outputs, cuda_outputs, bindings = [], [], [], [], []
            for binding in engine:
                size = trt.volume(engine.get_binding_shape(binding)) * engine.max_batch_size
                dtype = trt.nptype(engine.get_binding_dtype(binding))
                host_mem = cuda.pagelocked_empty(size, dtype)
                cuda_mem = cuda.mem_alloc(host_mem.nbytes)
                bindings.append(int(cuda_mem))

                if engine.binding_is_input(binding):
                    self.input_w: int = engine.get_binding_shape(binding)[-1]
                    self.input_h: int = engine.get_binding_shape(binding)[-2]
                    host_inputs.append(host_mem)
                    cuda_inputs.append(cuda_mem)
                else:
                    host_outputs.append(host_mem)
                    cuda_outputs.append(cuda_mem)
        finally:
            self.ctx.pop()

        self.stream: cuda.Stream = stream
        self.context: trt.IExecutionContext = context
        self.engine: trt.ICudaEngine = engine
        self.host_inputs: List[Any] = host_inputs
        self.cuda_inputs: List[Any] = cuda_inputs
        self.host_outputs: List[Any] = host_outputs
        self.cuda_outputs: List[Any] = cuda_outputs
        self.bindings: List[int] = bindings
        self.batch_size: int = engine.max_batch_size

    def warmup(self, iterations: int = 2) -> None:
        """
        Ejecuta inferencias en caliente con un tensor sintético para evitar
        que la primera llamada real pague la latencia de las optimizaciones
        diferidas de TensorRT (hasta ~1.5 s en la Nano).
        """
        dummy = np.zeros((self.input_h, self.input_w, 3), dtype=np.uint8)
        for _ in range(max(1, iterations)):
            self.infer(dummy, conf_thresh=0.99, nms_thresh=0.45)

    def infer(
        self,
        image: np.ndarray,
        conf_thresh: float,
        nms_thresh: float,
        select_top_n: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """
        Ejecuta la inferencia en una sola imagen de manera segura para hilos.

        :return: (boxes, scores, class_ids, infer_time_seconds)
        """
        self.ctx.push()

        input_image, _, origin_h, origin_w = self._preprocess_image(image)
        np.copyto(self.host_inputs[0], input_image.ravel())

        start_time = time.time()
        cuda.memcpy_htod_async(self.cuda_inputs[0], self.host_inputs[0], self.stream)
        self.context.execute_async(batch_size=self.batch_size, bindings=self.bindings, stream_handle=self.stream.handle)
        cuda.memcpy_dtoh_async(self.host_outputs[0], self.cuda_outputs[0], self.stream)
        self.stream.synchronize()
        infer_time = time.time() - start_time

        self.ctx.pop()

        output = self.host_outputs[0]
        result_boxes, result_scores, result_classid = self._post_process(
            output, origin_h, origin_w, conf_thresh, nms_thresh, select_top_n
        )
        return result_boxes, result_scores, result_classid, infer_time

    def destroy(self) -> None:
        """
        Libera el `IExecutionContext` y el stream propios. NO destruye el
        contexto CUDA compartido — eso lo hace `cuda_runtime.shutdown()`
        al finalizar el proceso.
        """
        try:
            self.ctx.push()
            try:
                # Liberar el execution context de TensorRT.
                del self.context
            finally:
                self.ctx.pop()
        except Exception as e:
            print(f"Error liberando recursos del modelo TensorRT: {e}")

    def _preprocess_image(self, raw_bgr_image: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int, int]:
        """Prepara la imagen para la inferencia (redimensionado, padding, normalización)."""
        h, w, _ = raw_bgr_image.shape
        image = cv2.cvtColor(raw_bgr_image, cv2.COLOR_BGR2RGB)
        r_w, r_h = self.input_w / w, self.input_h / h
        if r_h > r_w:
            tw, th = self.input_w, int(r_w * h)
            tx1, tx2 = 0, 0
            ty1, ty2 = int((self.input_h - th) / 2), self.input_h - th - int((self.input_h - th) / 2)
        else:
            tw, th = int(r_h * w), self.input_h
            tx1, tx2 = int((self.input_w - tw) / 2), self.input_w - tw - int((self.input_w - tw) / 2)
            ty1, ty2 = 0, 0
        image = cv2.resize(image, (tw, th))
        image = cv2.copyMakeBorder(image, ty1, ty2, tx1, tx2, cv2.BORDER_CONSTANT, value=(128, 128, 128))
        image = image.astype(np.float32) / 255.0
        image = np.transpose(image, [2, 0, 1])
        image = np.expand_dims(image, axis=0)
        return np.ascontiguousarray(image), raw_bgr_image, h, w

    def _post_process(self, output: np.ndarray, origin_h: int, origin_w: int, conf_thresh: float, nms_thresh: float, select_top_n: Optional[int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Aplica post-procesado a la salida del modelo (filtrado, NMS)."""
        num = int(output[0])
        pred = np.reshape(output[1:], (-1, 6))[:num, :]

        target_class_mask = np.isin(pred[:, 5].astype(int), self.target_class_ids)
        pred = pred[target_class_mask]

        if not len(pred):
            return np.array([]), np.array([]), np.array([])

        boxes = self._non_max_suppression(pred, origin_h, origin_w, conf_thresh, nms_thresh)

        if select_top_n is not None and len(boxes) > select_top_n:
            best_idx = np.argmax(boxes[:, 4])
            boxes = np.expand_dims(boxes[best_idx], axis=0)

        result_boxes = boxes[:, :4] if len(boxes) else np.array([])
        result_scores = boxes[:, 4] if len(boxes) else np.array([])
        result_classid = boxes[:, 5].astype(int) if len(boxes) else np.array([])

        return result_boxes, result_scores, result_classid

    def _non_max_suppression(self, prediction: np.ndarray, origin_h: int, origin_w: int, conf_thres: float, nms_thres: float) -> np.ndarray:
        """Realiza la Supresión de No Máximos para eliminar cajas redundantes."""
        boxes = prediction[prediction[:, 4] >= conf_thres]
        if not len(boxes):
            return np.array([])
        boxes[:, :4] = self._xywh2xyxy(origin_h, origin_w, boxes[:, :4])
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, origin_w - 1)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, origin_h - 1)

        boxes = sorted(boxes, key=lambda x: x[4], reverse=True)

        keep_boxes = []
        while boxes:
            large_overlap = self._bbox_iou(np.expand_dims(boxes[0][:4], 0), np.array([b[:4] for b in boxes])) > nms_thres
            label_match = boxes[0][-1] == np.array([b[-1] for b in boxes])
            invalid = large_overlap & label_match

            keep_boxes.append(boxes[0])
            boxes = [boxes[i] for i, val in enumerate(invalid) if not val]

        return np.stack(keep_boxes, 0) if len(keep_boxes) else np.array([])

    def _xywh2xyxy(self, origin_h: int, origin_w: int, x: np.ndarray) -> np.ndarray:
        """Convierte coordenadas (cx, cy, w, h) → (x1, y1, x2, y2)."""
        y = np.zeros_like(x)
        r_w, r_h = self.input_w / origin_w, self.input_h / origin_h
        if r_h > r_w:
            y[:, 0] = x[:, 0] - x[:, 2] / 2
            y[:, 2] = x[:, 0] + x[:, 2] / 2
            y[:, 1] = x[:, 1] - x[:, 3] / 2 - (self.input_h - r_w * origin_h) / 2
            y[:, 3] = x[:, 1] + x[:, 3] / 2 - (self.input_h - r_w * origin_h) / 2
            y /= r_w
        else:
            y[:, 0] = x[:, 0] - x[:, 2] / 2 - (self.input_w - r_h * origin_w) / 2
            y[:, 2] = x[:, 0] + x[:, 2] / 2 - (self.input_w - r_h * origin_w) / 2
            y[:, 1] = x[:, 1] - x[:, 3] / 2
            y[:, 3] = x[:, 1] + x[:, 3] / 2
            y /= r_h
        return y

    def _bbox_iou(self, box1: np.ndarray, box2: np.ndarray) -> np.ndarray:
        """Calcula el IoU entre dos conjuntos de cajas."""
        b1_x1, b1_y1, b1_x2, b1_y2 = box1[:, 0], box1[:, 1], box1[:, 2], box1[:, 3]
        b2_x1, b2_y1, b2_x2, b2_y2 = box2[:, 0], box2[:, 1], box2[:, 2], box2[:, 3]

        inter_rect_x1, inter_rect_y1 = np.maximum(b1_x1, b2_x1), np.maximum(b1_y1, b2_y1)
        inter_rect_x2, inter_rect_y2 = np.minimum(b1_x2, b2_x2), np.minimum(b1_y2, b2_y2)

        inter_area = np.maximum(0, inter_rect_x2 - inter_rect_x1) * np.maximum(0, inter_rect_y2 - inter_rect_y1)

        b1_area = (b1_x2 - b1_x1) * (b1_y2 - b1_y1)
        b2_area = (b2_x2 - b2_x1) * (b2_y2 - b2_y1)

        iou = inter_area / (b1_area + b2_area - inter_area + 1e-16)
        return iou
