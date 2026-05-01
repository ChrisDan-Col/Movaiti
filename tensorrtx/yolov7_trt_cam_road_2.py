import ctypes
import os
import shutil
import random
import sys
import threading
import time
import cv2
import numpy as np
import pycuda.autoinit
import pycuda.driver as cuda
import tensorrt as trt
from collections import deque 
from queue import Queue # ¡Importación corregida!

# --- Configuración de Parámetros ---
CONF_THRESH = 0.25 
IOU_THRESHOLD = 0.45 

# Definir las clases de COCO que te interesan para vehículos y personas
TARGET_CLASS_NAMES = ["car", "truck", "bus", "motorcycle", "bicycle", "person"]
TARGET_CLASS_IDS = [] 

# --- Configuración para Alerta de Colisión ---
VEHICLE_CLASSES_FOR_COLLISION = ["car", "truck", "bus", "motorcycle"]
COLLISION_HEIGHT_THRESHOLD = 300 

# --- Optimización: Cachear colores para las cajas ---
CLASS_COLORS = {}

def plot_one_box(x, img, color=None, label=None, line_thickness=None):
    tl = (
        line_thickness or round(0.0007 * (img.shape[0] + img.shape[1]) / 2) + 1
    )
    tl = max(1, tl) 

    if label and ":" in label:
        class_name = label.split(":")[0]
        if class_name in CLASS_COLORS:
            color_to_use = CLASS_COLORS[class_name]
        else:
            color_to_use = [random.randint(0, 255) for _ in range(3)]
            CLASS_COLORS[class_name] = color_to_use
    else:
        color_to_use = color or [random.randint(0, 255) for _ in range(3)]

    c1, c2 = (int(x[0]), int(x[1])), (int(x[2]), int(x[3]))
    cv2.rectangle(img, c1, c2, color_to_use, thickness=tl, lineType=cv2.LINE_AA)
    if label:
        tf = max(tl - 1, 1)
        t_size = cv2.getTextSize(label, 0, fontScale=tl / 3, thickness=tf)[0]
        c2 = c1[0] + t_size[0], c1[1] - t_size[1] - 3
        cv2.rectangle(img, c1, c2, color_to_use, -1, cv2.LINE_AA)
        cv2.putText(
            img,
            label,
            (c1[0], c1[1] - 2),
            0,
            tl / 3,
            [225, 255, 255],
            thickness=tf,
            lineType=cv2.LINE_AA,
        )


class YoLov7TRT(object):
    def __init__(self, engine_file_path):
        self.ctx = cuda.Device(0).make_context()
        self.ctx.push()
        stream = cuda.Stream()
        TRT_LOGGER = trt.Logger(trt.Logger.INFO)
        runtime = trt.Runtime(TRT_LOGGER)

        with open(engine_file_path, "rb") as f:
            engine = runtime.deserialize_cuda_engine(f.read())
        context = engine.create_execution_context()

        host_inputs = []
        cuda_inputs = []
        host_outputs = []
        cuda_outputs = []
        bindings = []

        for binding in engine:
            print("binding:", binding, engine.get_binding_shape(binding))
            size = trt.volume(engine.get_binding_shape(binding)) * engine.max_batch_size
            dtype = trt.nptype(engine.get_binding_dtype(binding))
            host_mem = cuda.pagelocked_empty(size, dtype)
            cuda_mem = cuda.mem_alloc(host_mem.nbytes)
            bindings.append(int(cuda_mem))
            if engine.binding_is_input(binding):
                self.input_w = engine.get_binding_shape(binding)[-1]
                self.input_h = engine.get_binding_shape(binding)[-2]
                print(f"DEBUG: Engine input dimensions: W={self.input_w}, H={self.input_h}")
                host_inputs.append(host_mem)
                cuda_inputs.append(cuda_mem)
            else:
                host_outputs.append(host_mem)
                cuda_outputs.append(cuda_mem)
        
        self.ctx.pop()

        self.stream = stream
        self.context = context
        self.engine = engine
        self.host_inputs = host_inputs
        self.cuda_inputs = cuda_inputs
        self.host_outputs = host_outputs
        self.cuda_outputs = cuda_outputs
        self.bindings = bindings
        self.batch_size = engine.max_batch_size

    def infer(self, image):
        self.ctx.push() 

        input_image, image_raw, origin_h, origin_w = self.preprocess_image(image)
        self.host_inputs[0][:] = input_image.flatten()

        start = time.time()
        cuda.memcpy_htod_async(self.cuda_inputs[0], self.host_inputs[0], self.stream)
        self.context.execute_async(
            batch_size=self.batch_size, bindings=self.bindings, stream_handle=self.stream.handle
        )
        cuda.memcpy_dtoh_async(self.host_outputs[0], self.cuda_outputs[0], self.stream)
        self.stream.synchronize()
        end = time.time()

        self.ctx.pop()

        output = self.host_outputs[0]
        # print(f"DEBUG: Raw detections from TensorRT: {int(output[0])} boxes detected.") # Uncomment for debugging

        result_boxes, result_scores, result_classid, filtered_obj_count = self.post_process(
            output, origin_h, origin_w
        )

        return image_raw, result_boxes, result_scores, result_classid, end - start, filtered_obj_count

    def destroy(self):
        pass 

    def preprocess_image(self, raw_bgr_image):
        image_raw = raw_bgr_image
        h, w, c = image_raw.shape
        
        image = cv2.cvtColor(image_raw, cv2.COLOR_BGR2RGB) 
        
        r_w = self.input_w / w
        r_h = self.input_h / h
        
        if r_h > r_w:
            tw = self.input_w
            th = int(r_w * h)
            tx1 = tx2 = 0
            ty1 = int((self.input_h - th) / 2)
            ty2 = self.input_h - th - ty1
        else:
            tw = int(r_h * w)
            th = self.input_h
            tx1 = int((self.input_w - tw) / 2)
            tx2 = self.input_w - tw - tx1
            ty1 = ty2 = 0
            
        image = cv2.resize(image, (tw, th), interpolation=cv2.INTER_AREA)
        
        image = cv2.copyMakeBorder(
            image, ty1, ty2, tx1, tx2, cv2.BORDER_CONSTANT, value=(128, 128, 128)
        )
        
        image = image.astype(np.float32) * (1.0 / 255.0)

        image = np.transpose(image, [2, 0, 1])
        image = np.expand_dims(image, axis=0)
        image = np.ascontiguousarray(image)
        return image, image_raw, h, w

    def xywh2xyxy(self, origin_h, origin_w, x):
        y = np.zeros_like(x, dtype=np.float32) 
        r_w = self.input_w / origin_w
        r_h = self.input_h / origin_h
        
        if r_h > r_w:
            scale_factor = r_w
            pad_vertical_model = (self.input_h - r_w * origin_h) / 2
            
            y[:, 0] = x[:, 0] - x[:, 2] / 2
            y[:, 2] = x[:, 0] + x[:, 2] / 2
            y[:, 1] = x[:, 1] - x[:, 3] / 2 - pad_vertical_model
            y[:, 3] = x[:, 1] + x[:, 3] / 2 - pad_vertical_model
            
            y /= scale_factor
            
        else:
            scale_factor = r_h
            pad_horizontal_model = (self.input_w - r_h * origin_w) / 2
            
            y[:, 0] = x[:, 0] - x[:, 2] / 2 - pad_horizontal_model
            y[:, 2] = x[:, 0] + x[:, 2] / 2 - pad_horizontal_model
            y[:, 1] = x[:, 1] - x[:, 3] / 2
            y[:, 3] = x[:, 1] + x[:, 3] / 2
            
            y /= scale_factor

        return y

    def post_process(self, output, origin_h, origin_w):
        num = int(output[0])
        pred = np.reshape(output[1:], (-1, 6))[:num, :]
        
        class_ids = pred[:, 5].astype(int)
        
        target_class_mask = np.isin(class_ids, TARGET_CLASS_IDS)
        pred = pred[target_class_mask]

        boxes = self.non_max_suppression(
            pred, origin_h, origin_w, conf_thres=CONF_THRESH, nms_thres=IOU_THRESHOLD
        )
        result_boxes = boxes[:, :4] if len(boxes) else np.array([])
        result_scores = boxes[:, 4] if len(boxes) else np.array([])
        result_classid = boxes[:, 5] if len(boxes) else np.array([])
        
        return result_boxes, result_scores, result_classid, len(result_classid)


    def bbox_iou(self, box1, box2, x1y1x2y2=True):
        if not x1y1x2y2:
            b1_x1, b1_x2 = box1[:, 0] - box1[:, 2] / 2, box1[:, 0] + box1[:, 2] / 2
            b1_y1, b1_y2 = box1[:, 1] - box1[:, 3] / 2, box1[:, 1] + box1[:, 3] / 2
            b2_x1, b2_x2 = box2[:, 0] - box2[:, 2] / 2, box2[:, 0] + box2[:, 2] / 2
            b2_y1, b2_y2 = box2[:, 1] - box2[:, 3] / 2, box2[:, 1] + b2[:, 3] / 2
        else:
            b1_x1, b1_y1, b1_x2, b1_y2 = box1[:, 0], box1[:, 1], box1[:, 2], box1[:, 3]
            b2_x1, b2_y1, b2_x2, b2_y2 = box2[:, 0], b2[:, 1], b2[:, 2], b2[:, 3]

        inter_rect_x1 = np.maximum(b1_x1, b2_x1)
        inter_rect_y1 = np.maximum(b1_y1, b2_y1)
        inter_rect_x2 = np.minimum(b1_x2, b2_x2)
        inter_rect_y2 = np.minimum(b1_y2, b2_y2)
        inter_area = np.clip(inter_rect_x2 - inter_rect_x1 + 1, 0, None) * np.clip(
            inter_rect_y2 - inter_rect_y1 + 1, 0, None
        )
        b1_area = (b1_x2 - b1_x1 + 1) * (b1_y2 - b1_y1 + 1)
        b2_area = (b2_x2 - b2_x1 + 1) * (b2_y2 - b2_y1 + 1)
        iou = inter_area / (b1_area + b2_area - inter_area + 1e-16)
        return iou

    def non_max_suppression(
        self, prediction, origin_h, origin_w, conf_thres=0.5, nms_thres=0.4
    ):
        boxes = prediction[prediction[:, 4] >= conf_thres]
        boxes[:, :4] = self.xywh2xyxy(origin_h, origin_w, boxes[:, :4])
        boxes[:, 0] = np.clip(boxes[:, 0], 0, origin_w - 1)
        boxes[:, 2] = np.clip(boxes[:, 2], 0, origin_w - 1)
        boxes[:, 1] = np.clip(boxes[:, 1], 0, origin_h - 1)
        boxes[:, 3] = np.clip(boxes[:, 3], 0, origin_h - 1)
        confs = boxes[:, 4]
        boxes = boxes[np.argsort(-confs)]
        
        keep_boxes = []
        while boxes.shape[0]:
            large_overlap = (
                self.bbox_iou(np.expand_dims(boxes[0, :4], 0), boxes[:, :4]) > nms_thres
            )
            label_match = boxes[0, -1] == boxes[:, -1]
            invalid = large_overlap & label_match
            keep_boxes.append(boxes[0]) 
            boxes = boxes[~invalid]
        boxes = np.stack(keep_boxes, 0) if len(keep_boxes) else np.array([])
        return boxes


### NUEVAS CLASES/FUNCIONES PARA CARRIL Y COLISIÓN ###

class LaneDetector:
    def __init__(self, mtx, dist):
        self.mtx = mtx 
        self.dist = dist 
        
        # Puntos de origen para la transformación de perspectiva (Bird's Eye View)
        # ESTO ES CRÍTICO. AJÚSTALOS MANUALMENTE PARA TU CÁMARA Y ESCENA.
        # Estos son valores de ejemplo para una imagen de 1280x720, adaptados a 640x480.
        # Necesitarás probar y ajustar visualmente.
        # Los valores se han escalado a la resolución de entrada de la webcam (640x480)
        # Asumiendo que 1280x720 es el tamaño 'estándar' de los ejemplos de GitHub.
        
        # Si tu cámara es 640x480, ajusta estos puntos para tu resolución real.
        # src_points: [bottom_left, bottom_right, top_right, top_left]
        self.src_points = np.float32([
            [0, 480],    # Bottom-left of image
            [640, 480],  # Bottom-right of image
            [400, 300],  # Top-right, roughly where lane disappears
            [240, 300]   # Top-left, roughly where lane disappears
        ])
        
        # Puntos de destino para la vista de pájaro (se mapean a un rectángulo)
        # Esto define el tamaño del rectángulo en la vista de pájaro.
        # Mantener una proporción para un carril más o menos recto en la vista de pájaro.
        self.img_size = (640, 480) # Resolución de la imagen de entrada de la webcam
        self.dst_points = np.float32([
            [100, 480], # Bottom-left
            [540, 480], # Bottom-right
            [540, 0],   # Top-right
            [100, 0]    # Top-left
        ])
        
        self.M = cv2.getPerspectiveTransform(self.src_points, self.dst_points)
        self.Minv = cv2.getPerspectiveTransform(self.dst_points, self.src_points) # Inversa para dibujar de vuelta

        self.left_fit = None
        self.right_fit = None
        self.left_fits = deque(maxlen=10) # Historial para suavizado
        self.right_fits = deque(maxlen=10)

    def process_frame(self, frame):
        if frame is None:
            return None, None, None

        # 1. Undistort
        # Asegúrate de que mtx y dist son correctos para tu cámara.
        undistorted = cv2.undistort(frame, self.mtx, self.dist, None, self.mtx)

        # 2. Convertir a HLS para umbralizado de color
        hls = cv2.cvtColor(undistorted, cv2.COLOR_BGR2HLS)
        
        # 3. Umbralizado de color (White and Yellow lines)
        # Ajusta estos umbrales para tu iluminación y condiciones.
        lower_yellow = np.array([15, 100, 100]) # H, L, S
        upper_yellow = np.array([45, 255, 255])
        yellow_mask = cv2.inRange(hls, lower_yellow, upper_yellow)

        lower_white = np.array([0, 200, 0])
        upper_white = np.array([255, 255, 255])
        white_mask = cv2.inRange(hls, lower_white, upper_white)

        combined_color_mask = cv2.bitwise_or(yellow_mask, white_mask)
        
        # 4. Aplicar Sobel X (detección de bordes)
        gray = cv2.cvtColor(undistorted, cv2.COLOR_BGR2GRAY)
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3) 
        abs_sobelx = np.absolute(sobelx) 
        scaled_sobel = np.uint8(255*abs_sobelx/np.max(abs_sobelx))

        sobel_thresh_min = 20
        sobel_thresh_max = 100
        sxbinary = np.zeros_like(scaled_sobel, dtype=np.uint8) # Asegurar dtype uint8
        sxbinary[(scaled_sobel >= sobel_thresh_min) & (scaled_sobel <= sobel_thresh_max)] = 255
        
        # Combinar máscaras (color y Sobel)
        combined_binary = cv2.bitwise_or(combined_color_mask, sxbinary)

        # 5. Transformación de Perspectiva (Bird's Eye View)
        warped = cv2.warpPerspective(combined_binary, self.M, self.img_size, flags=cv2.INTER_LINEAR)

        # 6. Detección de píxeles de carril y ajuste de polinomios
        # Esta es la parte más "heurística" del repo original y requiere refinamiento.
        # Adaptado de la lógica de "sliding windows" y "fit_polynomial"
        
        histogram = np.sum(warped[warped.shape[0]//2:,:], axis=0) # Histograma de la mitad inferior
        midpoint = np.int(histogram.shape[0]//2)
        leftx_base = np.argmax(histogram[:midpoint])
        rightx_base = np.argmax(histogram[midpoint:]) + midpoint

        # Find all nonzero pixels in the warped image
        nonzero = warped.nonzero()
        nonzeroy = np.array(nonzero[0])
        nonzerox = np.array(nonzero[1])

        # Si ya tenemos un ajuste previo, buscar en un margen alrededor de la línea.
        # De lo contrario, hacer una búsqueda más amplia (sliding windows inicial).
        margin = 100 # Ancho de la ventana de búsqueda
        minpix = 50 # Número mínimo de píxeles para re-centrar la ventana

        if self.left_fit is not None and self.right_fit is not None:
            left_lane_inds = ((nonzerox > (self.left_fit[0]*(nonzeroy**2) + self.left_fit[1]*nonzeroy + self.left_fit[2] - margin)) & 
                              (nonzerox < (self.left_fit[0]*(nonzeroy**2) + self.left_fit[1]*nonzeroy + self.left_fit[2] + margin)))
            right_lane_inds = ((nonzerox > (self.right_fit[0]*(nonzeroy**2) + self.right_fit[1]*nonzeroy + self.right_fit[2] - margin)) & 
                               (nonzerox < (self.right_fit[0]*(nonzeroy**2) + self.right_fit[1]*nonzeroy + self.right_fit[2] + margin)))
        else: # Primera búsqueda o si se perdió la línea
            # Simplificación: Usa un enfoque de ventanas deslizantes completo para encontrar los píxeles
            # En un entorno real, esto sería más robusto con múltiples ventanas.
            # Aquí, solo establecemos las bases si no hay un ajuste previo.
            left_lane_inds = ((nonzerox > (leftx_base - margin)) & (nonzerox < (leftx_base + margin)))
            right_lane_inds = ((nonzerox > (rightx_base - margin)) & (nonzerox < (rightx_base + margin)))


        leftx = nonzerox[left_lane_inds]
        lefty = nonzeroy[left_lane_inds] 
        rightx = nonzerox[right_lane_inds]
        righty = nonzeroy[right_lane_inds]

        current_left_fit = None
        current_right_fit = None

        if len(leftx) > minpix: 
            current_left_fit = np.polyfit(lefty, leftx, 2)
        if len(rightx) > minpix:
            current_right_fit = np.polyfit(righty, rightx, 2)

        # Suavizar las detecciones de carril y actualizar fits
        if current_left_fit is not None:
            self.left_fits.append(current_left_fit)
            self.left_fit = np.mean(self.left_fits, axis=0)
        else: # Si no se detecta, usa el último conocido
            if len(self.left_fits) > 0:
                self.left_fit = np.mean(self.left_fits, axis=0)

        if current_right_fit is not None:
            self.right_fits.append(current_right_fit)
            self.right_fit = np.mean(self.right_fits, axis=0)
        else: # Si no se detecta, usa el último conocido
            if len(self.right_fits) > 0:
                self.right_fit = np.mean(self.right_fits, axis=0)
        
        # Si no hay ningún fit (primeros frames o detección fallida), las líneas serán None
        if self.left_fit is None or self.right_fit is None:
            return undistorted, None, None # Devuelve solo el frame sin distorsionar y sin líneas


        # 7. Dibujar el área del carril de vuelta a la imagen original
        ploty = np.linspace(0, warped.shape[0] - 1, warped.shape[0])
        left_fitx = self.left_fit[0]*ploty**2 + self.left_fit[1]*ploty + self.left_fit[2]
        right_fitx = self.right_fit[0]*ploty**2 + self.right_fit[1]*ploty + self.right_fit[2]

        # Crear un nuevo fondo de imagen para el carril
        warp_zero = np.zeros_like(warped).astype(np.uint8)
        color_warp = np.dstack((warp_zero, warp_zero, warp_zero))

        # Reformatar puntos para cv2.fillPoly
        pts_left = np.array([np.transpose(np.vstack([left_fitx, ploty]))])
        pts_right = np.array([np.flipud(np.transpose(np.vstack([right_fitx, ploty])))])
        pts = np.hstack((pts_left, pts_right))
        
        # Dibujar el polígono del carril en la vista de pájaro
        cv2.fillPoly(color_warp, np.int_([pts]), (0, 255, 0)) # Color verde para el carril

        # Transformar de vuelta a la perspectiva original
        new_unwarped = cv2.warpPerspective(color_warp, self.Minv, (frame.shape[1], frame.shape[0]))
        
        # Combinar el carril dibujado con el frame original
        final_frame_with_lane = cv2.addWeighted(undistorted, 1, new_unwarped, 0.3, 0)

        # Devolver los puntos de las líneas para la detección de colisiones (en la vista original)
        # Convertir los puntos de línea de vuelta a la perspectiva original
        lane_points_original_left = np.array([np.transpose(np.vstack([left_fitx, ploty]))], dtype=np.float32)
        lane_points_original_right = np.array([np.transpose(np.vstack([right_fitx, ploty]))], dtype=np.float32)

        lane_points_original_left_unwarped = cv2.perspectiveTransform(lane_points_original_left, self.Minv).reshape(-1, 2)
        lane_points_original_right_unwarped = cv2.perspectiveTransform(lane_points_original_right, self.Minv).reshape(-1, 2)

        return final_frame_with_lane, lane_points_original_left_unwarped, lane_points_original_right_unwarped

class LaneDetectionThread(threading.Thread):
    def __init__(self, frame_queue, lane_result_queue, mtx, dist):
        threading.Thread.__init__(self)
        self.frame_queue = frame_queue
        self.lane_result_queue = lane_result_queue
        self.lane_detector = LaneDetector(mtx, dist)
        self.running = True

    def run(self):
        while self.running:
            try:
                # Intenta obtener un frame sin bloquear indefinidamente
                frame_id, frame = self.frame_queue.get(timeout=1.0) 
                
                start_lane_proc = time.time() # DEBUG
                frame_with_lane, left_lane_pts, right_lane_pts = self.lane_detector.process_frame(frame)
                end_lane_proc = time.time() # DEBUG
                # print(f"DEBUG: Lane detection processing time: {(end_lane_proc - start_lane_proc) * 1000:.2f} ms") # DEBUG

                self.lane_result_queue.put((frame_id, frame_with_lane, left_lane_pts, right_lane_pts))
            except Exception as e:
                # Si la cola está vacía por un tiempo o hay otro error, simplemente espera o continúa
                # print(f"DEBUG: LaneDetectionThread - No frame in queue or error: {e}") # DEBUG
                time.sleep(0.005) # Pequeña pausa para no consumir CPU en bucle vacío

    def stop(self):
        self.running = False


class inferThread(threading.Thread):
    def __init__(self, yolov7_wrapper, source_type="video", device_index=0, video_path=None, 
                 lane_frame_queue=None, lane_result_queue=None, vehicle_classes_for_collision_ids=None):
        threading.Thread.__init__(self)
        self.yolov7_wrapper = yolov7_wrapper
        self.source_type = source_type
        
        self.lane_frame_queue = lane_frame_queue
        self.lane_result_queue = lane_result_queue
        self.vehicle_classes_for_collision_ids = vehicle_classes_for_collision_ids or []

        if self.source_type == "video":
            if video_path is None:
                raise ValueError("Video path must be provided for 'video' source type.")
            self.cap = cv2.VideoCapture(video_path)
            if not self.cap.isOpened():
                print(f"ERROR: No se pudo abrir el archivo de video: {video_path}")
                print("Por favor, asegúrate de que el archivo de video existe y OpenCV puede leerlo.")
                sys.exit(1)
            print(f"DEBUG: Archivo de video '{video_path}' abierto exitosamente.")
        elif self.source_type == "webcam":
            self.cap = cv2.VideoCapture(device_index)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            
            if not self.cap.isOpened():
                print(f"ERROR: No se pudo abrir la webcam con el índice: {device_index}")
                print("Por favor, verifica si la webcam está conectada y reconocida por el sistema ('ls /dev/video*').")
                print("Si el error persiste, puede que sea un problema de drivers o GStreamer. Intenta:\n"
                      "  1. Reiniciar la Jetson Nano.\n"
                      "  2. Probar con otra webcam USB.\n"
                      "  3. Asegurarte de que tu Jetson tiene la última versión de JetPack y todos los plugins GStreamer instalados y funcionales.")
                sys.exit(1)
            print(f"DEBUG: Webcam abierta. Resolución solicitada: 640x480. Resolución actual: {int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
        else:
            raise ValueError("Invalid source_type. Choose 'video' or 'webcam'.")

    def run(self):
        prev_frame_time = 0
        new_frame_time = 0
        total_filtered_objects = 0
        frame_id_counter = 0

        # Historial de resultados de lane detection (para combinar con YOLO)
        current_lane_frame = None
        current_left_lane_pts = None
        current_right_lane_pts = None
        last_lane_frame_id = -1 

        while True:
            ret, frame = self.cap.read()

            if not ret:
                print("DEBUG: Fin de la transmisión de video o error al leer el frame.")
                break
            
            frame_id_counter += 1

            # Pone el frame original en la cola para detección de carriles
            if self.lane_frame_queue:
                # Opcional: Limpiar la cola para que el lane detector siempre trabaje con el frame más reciente.
                # CUIDADO: Esto puede hacer que el lane detector pierda frames si es más lento que la cámara.
                # Para colas pequeñas como maxsize=2, no es estrictamente necesario vaciar
                # si el productor (captura) es más rápido que el consumidor (lane detector).
                # Pero asegura que el lane detector procesa el frame más nuevo.
                # while not self.lane_frame_queue.empty(): # Descomentar si quieres forzar solo el frame más nuevo
                #    try: self.lane_frame_queue.get_nowait()
                #    except Empty: pass
                self.lane_frame_queue.put((frame_id_counter, frame.copy())) 

            # Realiza la inferencia YOLO
            image_raw_yolo, result_boxes, result_scores, result_classid, use_time, filtered_obj_count = \
                self.yolov7_wrapper.infer(frame)
            
            # --- INTEGRACIÓN DE CARRIL Y COLISIÓN ---
            # Recupera el último resultado de detección de carriles disponible
            while not self.lane_result_queue.empty():
                try:
                    lane_id, lane_frame_overlay, left_pts, right_pts = self.lane_result_queue.get_nowait()
                    if lane_id >= last_lane_frame_id: # Solo toma el más reciente
                        current_lane_frame = lane_frame_overlay
                        current_left_lane_pts = left_pts
                        current_right_lane_pts = right_pts
                        last_lane_frame_id = lane_id
                except Exception as e: # Catch Empty exception if using get_nowait
                    # print(f"DEBUG: Error al obtener de lane_result_queue: {e}") # DEBUG
                    pass

            display_frame = image_raw_yolo.copy() 

            # Dibujar carril si está disponible
            if current_lane_frame is not None:
                display_frame = cv2.addWeighted(display_frame, 1, current_lane_frame, 0.5, 0)
            
            collision_alert_active = False

            # Comprobar colisión para cada vehículo detectado
            for i in range(len(result_boxes)):
                box = result_boxes[i]
                class_id = int(result_classid[i])
                label_name = categories[class_id]
                score = result_scores[i]

                is_vehicle = class_id in self.vehicle_classes_for_collision_ids

                # Dibujar caja YOLO
                plot_one_box(
                    box,
                    display_frame,
                    label=f"{label_name}:{score:.2f}",
                )

                # Si es un vehículo y tenemos líneas de carril
                if is_vehicle and current_left_lane_pts is not None and current_right_lane_pts is not None:
                    # Heurística para comprobar si el vehículo está dentro del carril y es cercano
                    x1, y1, x2, y2 = box.astype(int)
                    
                    # Calcular el centro inferior de la caja del vehículo
                    vehicle_bottom_center_x = (x1 + x2) // 2
                    
                    # A Bbox's bottom center x should be within the lane lines x range at its y2 coordinate.
                    # Given lane_points_original_left_unwarped and _right_unwarped are lists of (x,y) points
                    # (ordered from top to bottom or bottom to top), we can find the x-range at y2.
                    
                    # Find the interpolated x-coordinates of the left and right lane lines at the vehicle's y2.
                    # This requires a proper interpolation. A simpler (less accurate) check is:
                    # Get the x-range of the lane at the bottom of the image (or an average lower section)
                    # and check if the vehicle's center x falls within that.

                    # Para mayor robustez, vamos a interpolar.
                    # La función interp de numpy requiere que los 'x' estén ordenados.
                    # ploty es el 'y' de las líneas, left_fitx/right_fitx son los 'x' correspondientes.
                    # Necesitamos los puntos de las líneas en la imagen original (current_left_lane_pts, current_right_lane_pts)
                    
                    # Filtra los puntos de carril que están en el rango de altura del vehículo
                    left_points_at_vehicle_height = current_left_lane_pts[(current_left_lane_pts[:, 1] >= y1) & (current_left_lane_pts[:, 1] <= y2)]
                    right_points_at_vehicle_height = current_right_lane_pts[(current_right_lane_pts[:, 1] >= y1) & (current_right_lane_pts[:, 1] <= y2)]
                    
                    if len(left_points_at_vehicle_height) > 0 and len(right_points_at_vehicle_height) > 0:
                        # Promedio de las x en la altura del vehículo para determinar el ancho del carril
                        lane_x_left_avg = np.mean(left_points_at_vehicle_height[:, 0])
                        lane_x_right_avg = np.mean(right_points_at_vehicle_height[:, 0])

                        # Asegurarse de que left_x es siempre menor que right_x
                        if lane_x_left_avg > lane_x_right_avg:
                            lane_x_left_avg, lane_x_right_avg = lane_x_right_avg, lane_x_left_avg
                        
                        # Comprobar si el centro inferior del vehículo está entre las líneas promedio
                        is_in_lane = (vehicle_bottom_center_x > lane_x_left_avg and 
                                      vehicle_bottom_center_x < lane_x_right_avg)
                    else:
                        is_in_lane = False # No hay puntos de carril en la altura del vehículo

                    # Comprobar proximidad basada en la altura de la caja del vehículo
                    vehicle_height = y2 - y1
                    is_close = vehicle_height > COLLISION_HEIGHT_THRESHOLD
                    
                    if is_in_lane and is_close:
                        collision_alert_active = True
                        # Dibujar alerta en rojo sobre el vehículo
                        cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 0, 255), 5) # Rojo más grueso
                        cv2.putText(display_frame, "COLLISION ALERT!", (x1, y1 - 10), 
                                    font, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
            
            # Mostrar alerta general si alguna colisión está activa
            if collision_alert_active:
                cv2.putText(display_frame, "WARNING: Possible Collision!", (50, 150), 
                            font, 1.2, (0, 0, 255), 3, cv2.LINE_AA)

            new_frame_time = time.time()
            overall_fps = 1 / (new_frame_time - prev_frame_time)
            prev_frame_time = new_frame_time
            
            infer_fps = 1 / use_time
            
            font = cv2.FONT_HERSHEY_DUPLEX
            
            cv2.putText(display_frame, "YOLOv7-Tiny TRT", (10, 50), font, 1, (245, 20, 20), 2, cv2.LINE_AA)
            cv2.putText(display_frame, f"Infer: {infer_fps:.2f} FPS", (display_frame.shape[1] - 270, 50), font, 1, (20, 20, 245), 2, cv2.LINE_AA)
            cv2.putText(display_frame, f"Overall: {overall_fps:.2f} FPS", (display_frame.shape[1] - 270, 100), font, 1, (20, 245, 20), 2, cv2.LINE_AA)
            cv2.putText(display_frame, f"Objs: {filtered_obj_count}", (10, display_frame.shape[0] - 20), font, 1, (255, 255, 0), 2, cv2.LINE_AA)

            cv2.imshow("Recognition result", display_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        
        self.cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    # --- RUTAS DE MODELO DE DETECCIÓN DE VEHÍCULOS (COCO) ---
    PLUGIN_LIBRARY = "/home/christian/Desktop/tensorrtx/yolov7/build_320/libmyplugins.so"
    engine_file_path = "/home/christian/Desktop/tensorrtx/yolov7/build_320/yolov7-tiny_320.engine"

    if len(sys.argv) > 1:
        engine_file_path = sys.argv[1]
    if len(sys.argv) > 2:
        PLUGIN_LIBRARY = sys.argv[2]

    try:
        ctypes.CDLL(PLUGIN_LIBRARY)
    except OSError as e:
        print(f"ERROR: Error al cargar el plugin de TensorRT: {e}")
        print("Asegúrate de que la ruta del plugin sea correcta y que esté construido para la arquitectura de tu Jetson.")
        sys.exit(1)

    categories = [
        "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
        "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
        "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
        "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
        "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
        "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
        "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
        "chair", "couch", "potted plant", "bed", "toilet", "tv", "laptop", # 'dining table' omitted as it may not be in this tiny model's output
        "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
        "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
    ]
    # Revisa si 'dining table' está en tu modelo tiny. A veces los modelos Tiny tienen menos clases.
    # Si causa error, comenta o elimina 'dining table' de la lista categories o ajústala a tu modelo.
    if 'dining table' not in categories:
        print("WARNING: 'dining table' class is not in standard COCO list or may be missing from tiny model's output classes. Adjusted categories.")
        # categories.pop(categories.index('dining table')) # Esto es una forma, mejor ajustar manualmente si se sabe.


    TARGET_CLASS_IDS = [categories.index(name) for name in TARGET_CLASS_NAMES if name in categories]
    VEHICLE_CLASS_IDS_FOR_COLLISION = [categories.index(name) for name in VEHICLE_CLASSES_FOR_COLLISION if name in categories]
    
    print(f"DEBUG: Target Class Names for YOLO: {TARGET_CLASS_NAMES}")
    print(f"DEBUG: Target Class IDs for YOLO: {TARGET_CLASS_IDS}")
    print(f"DEBUG: Vehicle Class IDs for Collision: {VEHICLE_CLASS_IDS_FOR_COLLISION}")

    if os.path.exists("output/"):
        shutil.rmtree("output/")
    os.makedirs("output/")

    # --- CALIBRACIÓN DE CÁMARA (PLACEHOLDER) ---
    # ESTO ES CRÍTICO. DEBES REEMPLAZAR ESTOS VALORES
    # CON LA MATRIZ DE CÁMARA Y COEFICIENTES DE DISTORSIÓN DE TU CÁMARA.
    # Si no tienes estos, tendrás que calibrar tu cámara primero (buscar "opencv camera calibration python").
    # Estos son valores de ejemplo y causarán resultados incorrectos sin calibración real.
    # Estos valores pueden ser para una cámara de 1280x720, pero tu cámara es 640x480.
    # Si los obtuviste para 1280x720, deberías escalarlos para 640x480 o recalibrar.
    # Una forma simple de escalar una matriz de cámara (aproximada):
    # fx = fx_orig * (new_width / old_width)
    # fy = fy_orig * (new_height / old_height)
    # cx = cx_orig * (new_width / old_width)
    # cy = cy_orig * (new_height / old_height)
    # Los coeficientes de distorsión 'dist' no se escalan.
    
    # Valores de ejemplo (probablemente de una calibración para una resolución más alta)
    # Asumimos que tu cámara está en 640x480, así que los puntos src/dst del LaneDetector
    # también se ajustaron a 640x480.
    mtx = np.array([[600.0, 0.0, 320.0],
                    [0.0, 600.0, 240.0],
                    [0.0, 0.0, 1.0]], dtype=np.float32) # EJEMPLO DE MATRIZ PARA 640x480 (ajústala!)
    dist = np.array([[-0.2, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32) # EJEMPLO DE COEFICIENTES (ajústala!)

    yolov7_wrapper = None 
    lane_frame_queue = None
    lane_result_queue = None
    lane_detection_thread = None

    try:
        yolov7_wrapper = YoLov7TRT(engine_file_path)
        print("DEBUG: Batch size is", yolov7_wrapper.batch_size)

        # Inicializar colas para comunicación entre hilos
        lane_frame_queue = Queue(maxsize=2) 
        lane_result_queue = Queue(maxsize=2) 
        
        # Iniciar el hilo de detección de carriles
        lane_detection_thread = LaneDetectionThread(lane_frame_queue, lane_result_queue, mtx, dist)
        lane_detection_thread.start()
        print("DEBUG: Hilo de detección de carriles iniciado.")

        # --- SELECCIÓN DE FUENTE DE ENTRADA ---
        # Descomenta SOLO la opción que quieras usar y ajusta sus parámetros.

        # Opción 1: Usar un video local (project_video_2.mp4 es 1920x1080)
        # Es posible que necesites ajustar los src_points y dst_points en LaneDetector para esta resolución de video.
        thread1 = inferThread(yolov7_wrapper, source_type="video", 
                              video_path="/home/christian/Desktop/yolo_monitoring/inference/videos/project_video_2.mp4",
                              lane_frame_queue=lane_frame_queue,
                              lane_result_queue=lane_result_queue,
                              vehicle_classes_for_collision_ids=VEHICLE_CLASS_IDS_FOR_COLLISION)

        # Opción 2: Usar una webcam USB (640x480)
        # thread1 = inferThread(yolov7_wrapper, source_type="webcam", device_index=0,
        #                       lane_frame_queue=lane_frame_queue,
        #                       lane_result_queue=lane_result_queue,
        #                       vehicle_classes_for_collision_ids=VEHICLE_CLASS_IDS_FOR_COLLISION)


        thread1.start()
        thread1.join()

    except Exception as e:
        print(f"ERROR: Se produjo un error en la aplicación: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Asegurarse de detener el hilo de detección de carriles
        if lane_detection_thread:
            lane_detection_thread.stop()
            lane_detection_thread.join() 
            print("DEBUG: Hilo de detección de carriles detenido.")
        if yolov7_wrapper:
            yolov7_wrapper.destroy()
        print("DEBUG: Aplicación finalizada.")
