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

# --- Configuración de Parámetros ---
# AJUSTE: Aumentamos CONF_THRESH para filtrar detecciones débiles/ruidosas.
CONF_THRESH = 0.35 # Prueba con 0.35, 0.40, 0.45, 0.50
# AJUSTE: Disminuimos IOU_THRESHOLD para hacer NMS más agresivo.
IOU_THRESHOLD = 0.40 # Prueba con 0.40, 0.35, 0.30


# --- CLASES PERSONALIZADAS PARA DETECCIÓN DE CONDUCCIÓN ---
categories = ["DangerousDriving", "Distracted", "Drinking", "SafeDriving", "SleepyDriving", "Yawn"]
TARGET_CLASS_NAMES = ["DangerousDriving", "Distracted", "Drinking", "SafeDriving", "SleepyDriving", "Yawn"]
TARGET_CLASS_IDS = []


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
                print(f"DEBUG: Engine input dimensions: W={self.input_w}, H={self.input_h}") # DEBUG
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
        # DEBUG: Imprime el número total de detecciones crudas antes de post-procesamiento
        print(f"DEBUG: Raw detections from TensorRT: {int(output[0])} boxes detected.")
        # DEBUG: Imprime las 10 primeras detecciones crudas para inspección (opcional, puede ser muy verboso)
        # Uncomment if you need more detailed raw output
        # print("DEBUG: First 10 raw detections (conf, class_id):")
        # for i in range(1, min(int(output[0])*6 + 1, len(output)), 6):
        #    if (i+5) <= len(output):
        #        print(f"  Box { (i-1)//6 }: [cx, cy, w, h]: [{output[i+0]:.2f}, {output[i+1]:.2f}, {output[i+2]:.2f}, {output[i+3]:.2f}], Conf: {output[i+4]:.2f}, Class: {int(output[i+5])}")
        #    if (i-1)//6 >= 9: break # Print only 10 boxes

        result_boxes, result_scores, result_classid, filtered_obj_count = self.post_process(
            output, origin_h, origin_w
        )

        # DEBUG: Imprime los resultados finales después del post-procesamiento y filtrado
        if filtered_obj_count > 0:
            print(f"DEBUG: Final detections ({filtered_obj_count} objects):")
            for j in range(len(result_boxes)):
                box = result_boxes[j]
                label_name = categories[int(result_classid[j])]
                score = result_scores[j]
                print(f"  - {label_name}: {score:.2f} at [{int(box[0])},{int(box[1])},{int(box[2])},{int(box[3])}]")
        else:
            print("DEBUG: No objects detected after filtering and NMS.")


        for j in range(len(result_boxes)):
            box = result_boxes[j]
            plot_one_box(
                box,
                image_raw,
                label="{}:{:.2f}".format(
                    categories[int(result_classid[j])], result_scores[j]
                ),
            )
        return image_raw, end - start, filtered_obj_count

    def destroy(self):
        pass 

    def preprocess_image(self, raw_bgr_image):
        image_raw = raw_bgr_image
        h, w, c = image_raw.shape
        
        # print(f"DEBUG: Original image resolution: {w}x{h}") # Uncomment for debugging

        image = cv2.cvtColor(image_raw, cv2.COLOR_BGR2RGB) 
        
        r_w = self.input_w / w
        r_h = self.input_h / h
        
        # print(f"DEBUG: Scaling factors r_w={r_w:.4f}, r_h={r_h:.4f}") # Uncomment for debugging

        if r_h > r_w:
            tw = self.input_w
            th = int(r_w * h)
            tx1 = tx2 = 0
            ty1 = int((self.input_h - th) / 2)
            ty2 = self.input_h - th - ty1
            # print(f"DEBUG: Resized to {tw}x{th}, padded with ({ty1},{ty2},{tx1},{tx2})") # Uncomment for debugging
        else:
            tw = int(r_h * w)
            th = self.input_h
            tx1 = int((self.input_w - tw) / 2)
            tx2 = self.input_w - tw - tx1
            ty1 = ty2 = 0
            # print(f"DEBUG: Resized to {tw}x{th}, padded with ({ty1},{ty2},{tx1},{tx2})") # Uncomment for debugging
            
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
        
        # print(f"DEBUG xywh2xyxy: r_w={r_w:.4f}, r_h={r_h:.4f}") # Uncomment for debugging

        if r_h > r_w:
            scale_factor = r_w
            pad_vertical_model = (self.input_h - r_w * origin_h) / 2
            
            y[:, 0] = x[:, 0] - x[:, 2] / 2
            y[:, 2] = x[:, 0] + x[:, 2] / 2
            y[:, 1] = x[:, 1] - x[:, 3] / 2 - pad_vertical_model
            y[:, 3] = x[:, 1] + x[:, 3] / 2 - pad_vertical_model
            
            y /= scale_factor
            
            # print(f"DEBUG xywh2xyxy: r_h > r_w, scale={scale_factor:.4f}, pad_v_model={pad_vertical_model:.2f}") # Uncomment for debugging

        else:
            scale_factor = r_h
            pad_horizontal_model = (self.input_w - r_h * origin_w) / 2
            
            y[:, 0] = x[:, 0] - x[:, 2] / 2 - pad_horizontal_model
            y[:, 2] = x[:, 0] + x[:, 2] / 2 - pad_horizontal_model
            y[:, 1] = x[:, 1] - x[:, 3] / 2
            y[:, 3] = x[:, 1] + x[:, 3] / 2
            
            y /= scale_factor

            # print(f"DEBUG xywh2xyxy: r_h <= r_w, scale={scale_factor:.4f}, pad_h_model={pad_horizontal_model:.2f}") # Uncomment for debugging

        return y

    def post_process(self, output, origin_h, origin_w):
        num = int(output[0])
        pred = np.reshape(output[1:], (-1, 6))[:num, :]
        
        # print(f"DEBUG post_process: Predictions after reshape: {pred.shape[0]}") # Uncomment for debugging
        
        class_ids = pred[:, 5].astype(int)
        
        target_class_mask = np.isin(class_ids, TARGET_CLASS_IDS)
        pred = pred[target_class_mask]

        # print(f"DEBUG post_process: Predictions after class filter: {pred.shape[0]}") # Uncomment for debugging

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
            b2_x1, b2_y1, b2_x2, b2_y2 = box2[:, 0], box2[:, 1], box2[:, 2], box2[:, 3]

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
        
        # print(f"DEBUG NMS: Boxes after confidence threshold ({conf_thres}): {boxes.shape[0]}") # Uncomment for debugging

        boxes[:, :4] = self.xywh2xyxy(origin_h, origin_w, boxes[:, :4])
        
        # Uncomment for very detailed box coordinate debugging
        # if boxes.shape[0] > 0:
        #    print(f"DEBUG NMS: Box coordinates range after scaling: X[{np.min(boxes[:,0]):.2f}-{np.max(boxes[:,2]):.2f}], Y[{np.min(boxes[:,1]):.2f}-{np.max(boxes[:,3]):.2f}]")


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
        
        # print(f"DEBUG NMS: Final boxes after NMS ({nms_thres}): {len(keep_boxes)}") # Uncomment for debugging
        
        boxes = np.stack(keep_boxes, 0) if len(keep_boxes) else np.array([])
        return boxes


class inferThread(threading.Thread):
    def __init__(self, yolov7_wrapper, source_type="video", device_index=0, video_path=None):
        threading.Thread.__init__(self)
        self.yolov7_wrapper = yolov7_wrapper
        self.source_type = source_type
        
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

        while True:
            ret, frame = self.cap.read()

            if not ret:
                print("DEBUG: Fin de la transmisión de video o error al leer el frame.")
                break
            
            result_frame, use_time, filtered_obj_count = self.yolov7_wrapper.infer(frame)

            total_filtered_objects += filtered_obj_count
            
            new_frame_time = time.time()
            overall_fps = 1 / (new_frame_time - prev_frame_time)
            prev_frame_time = new_frame_time
            
            infer_fps = 1 / use_time
            
            font = cv2.FONT_HERSHEY_DUPLEX
            
            cv2.putText(result_frame, "YOLOv7-Driving-Monitor TRT", (10, 50), font, 1, (245, 20, 20), 2, cv2.LINE_AA)
            cv2.putText(result_frame, f"Infer: {infer_fps:.2f} FPS", (result_frame.shape[1] - 270, 50), font, 1, (20, 20, 245), 2, cv2.LINE_AA)
            cv2.putText(result_frame, f"Overall: {overall_fps:.2f} FPS", (result_frame.shape[1] - 270, 100), font, 1, (20, 245, 20), 2, cv2.LINE_AA)
            cv2.putText(result_frame, f"Objs: {filtered_obj_count}", (10, result_frame.shape[0] - 20), font, 1, (255, 255, 0), 2, cv2.LINE_AA)

            cv2.imshow("Recognition result", result_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        
        self.cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    # --- RUTAS DE MODELO PERSONALIZADO ---
    PLUGIN_LIBRARY = "/home/christian/Desktop/tensorrtx/yolov7/build_driver_monitoring/libmyplugins.so"
    engine_file_path = "/home/christian/Desktop/tensorrtx/yolov7/build_driver_monitoring/yolov7_driving_monitoring_best.engine"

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

    categories = ["DangerousDriving", "Distracted", "Drinking", "SafeDriving", "SleepyDriving", "Yawn"]
    TARGET_CLASS_NAMES = ["DangerousDriving", "Distracted", "Drinking", "SafeDriving", "SleepyDriving", "Yawn"]
    TARGET_CLASS_IDS = [categories.index(name) for name in TARGET_CLASS_NAMES if name in categories]
    print(f"DEBUG: Target Class Names: {TARGET_CLASS_NAMES}")
    print(f"DEBUG: Target Class IDs: {TARGET_CLASS_IDS}")

    if os.path.exists("output/"):
        shutil.rmtree("output/")
    os.makedirs("output/")

    yolov7_wrapper = None 
    try:
        yolov7_wrapper = YoLov7TRT(engine_file_path)
        print("DEBUG: Batch size is", yolov7_wrapper.batch_size)

        # --- SELECCIÓN DE FUENTE DE ENTRADA ---
        # Descomenta SOLO la opción que quieras usar y ajusta sus parámetros.

        # Opción 1: Usar un video local
        # thread1 = inferThread(yolov7_wrapper, source_type="video", video_path="/home/christian/Desktop/yolo_monitoring/inference/videos/your_driving_video.mp4")

        # Opción 2: Usar una webcam USB
        thread1 = inferThread(yolov7_wrapper, source_type="webcam", device_index=0)


        thread1.start()
        thread1.join()

    except Exception as e:
        print(f"ERROR: Se produjo un error en la aplicación: {e}")
        import traceback
        traceback.print_exc()
    finally:
        if yolov7_wrapper:
            yolov7_wrapper.destroy()
        print("DEBUG: Aplicación finalizada.")
