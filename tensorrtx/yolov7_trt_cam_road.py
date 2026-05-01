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
CONF_THRESH = 0.25  # Umbral de confianza
IOU_THRESHOLD = 0.45 # Umbral de IoU para NMS

# Definir las clases que te interesan y sus IDs de COCO.
TARGET_CLASS_NAMES = ["car", "truck", "bus", "motorcycle", "bicycle", "person"]
TARGET_CLASS_IDS = []  # Se llenará dinámicamente al cargar las categorías

# --- Optimización: Cachear colores para las cajas ---
CLASS_COLORS = {}

def plot_one_box(x, img, color=None, label=None, line_thickness=None):
    """
    description: Plots one bounding box on image img,
                 this function comes from YoLov7 project.
    param:
        x:       a box likes [x1,y1,x2,y2]
        img:     a opencv image object
        color:   color to draw rectangle, such as (0,255,0)
        label:   str
        line_thickness: int
    return:
        no return
    """
    tl = (
        line_thickness or round(0.0007 * (img.shape[0] + img.shape[1]) / 2) + 1
    )
    tl = max(1, tl) # Aseguramos que el grosor de línea mínimo sea 1 píxel.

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
    """
    description: A YOLOv7 class that warps TensorRT ops, preprocess and postprocess ops.
    """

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

        result_boxes, result_scores, result_classid, filtered_obj_count = self.post_process(
            output, origin_h, origin_w
        )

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
            pad_val = (self.input_h - r_w * origin_h) / 2
            y[:, 0] = x[:, 0] - x[:, 2] / 2
            y[:, 2] = x[:, 0] + x[:, 2] / 2
            y[:, 1] = x[:, 1] - x[:, 3] / 2 - pad_val
            y[:, 3] = x[:, 1] + x[:, 3] / 2 - pad_val
            y /= scale_factor
        else:
            scale_factor = r_h
            pad_val = (self.input_w - r_h * origin_w) / 2
            y[:, 0] = x[:, 0] - x[:, 2] / 2 - pad_val
            y[:, 2] = x[:, 0] + x[:, 2] / 2 - pad_val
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
            b2_y1, b2_y2 = box2[:, 1] - box2[:, 3] / 2, box2[:, 1] + box2[:, 3] / 2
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
                print(f"Error opening video file: {video_path}")
                print("Please ensure the video file exists and OpenCV can read it.")
                sys.exit(1)
        elif self.source_type == "webcam":
            # Para webcam USB, el índice 0 suele ser la primera cámara.
            # Puedes probar con 1, 2, etc., si tienes múltiples cámaras.
            self.cap = cv2.VideoCapture(device_index)
            # Intentar establecer una resolución para la webcam.
            # Esto puede ayudar al rendimiento si la cámara puede entregar a una resolución más baja.
            # Sin embargo, la cámara puede no soportar estas resoluciones exactas.
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)  # O 320, o 1280
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480) # O 240, o 720
            # Algunas cámaras USB en Jetson se benefician de un backend específico
            # Aunque CAP_V4L2 es el valor predeterminado, se puede especificar si hay problemas.
            # self.cap = cv2.VideoCapture(device_index, cv2.CAP_V4L2)

            if not self.cap.isOpened():
                print(f"Error opening webcam with device index: {device_index}")
                print("Please check if the webcam is connected and recognized by the system (e.g., 'ls /dev/video*').")
                sys.exit(1)
            print(f"Webcam opened. Resolution: {self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)}x{self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)}")
        else:
            raise ValueError("Invalid source_type. Choose 'video' or 'webcam'.")

    def run(self):
        prev_frame_time = 0
        new_frame_time = 0
        total_filtered_objects = 0 

        while True:
            ret, frame = self.cap.read()

            if not ret:
                print("End of stream or error reading frame.")
                break
            
            # Perform inference and get filtered object count
            result_frame, use_time, filtered_obj_count = self.yolov7_wrapper.infer(frame)

            total_filtered_objects += filtered_obj_count
            
            new_frame_time = time.time()
            overall_fps = 1 / (new_frame_time - prev_frame_time)
            prev_frame_time = new_frame_time
            
            # Inference FPS:
            infer_fps = 1 / use_time
            
            # Display Information on Frame
            font = cv2.FONT_HERSHEY_DUPLEX
            
            cv2.putText(result_frame, "YOLOv7-tiny TRT", (10, 50), font, 1, (245, 20, 20), 2, cv2.LINE_AA)
            cv2.putText(result_frame, f"Infer: {infer_fps:.2f} FPS", (result_frame.shape[1] - 270, 50), font, 1, (20, 20, 245), 2, cv2.LINE_AA)
            cv2.putText(result_frame, f"Overall: {overall_fps:.2f} FPS", (result_frame.shape[1] - 270, 100), font, 1, (20, 245, 20), 2, cv2.LINE_AA)
            cv2.putText(result_frame, f"Objs: {filtered_obj_count}", (10, result_frame.shape[0] - 20), font, 1, (255, 255, 0), 2, cv2.LINE_AA)

            cv2.imshow("Recognition result", result_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        
        self.cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    # --- RUTAS DE MODELO ACTUALIZADAS PARA 320x320 ---
    # ASEGÚRATE de que estos archivos existan en estas rutas
    PLUGIN_LIBRARY = "/home/christian/Desktop/tensorrtx/yolov7/build_320/libmyplugins.so"
    engine_file_path = "/home/christian/Desktop/tensorrtx/yolov7/build_320/yolov7-tiny_320.engine"

    if len(sys.argv) > 1:
        engine_file_path = sys.argv[1]
    if len(sys.argv) > 2:
        PLUGIN_LIBRARY = sys.argv[2]

    try:
        ctypes.CDLL(PLUGIN_LIBRARY)
    except OSError as e:
        print(f"Error loading TensorRT plugin: {e}")
        print("Ensure the plugin library path is correct and it's built for your Jetson's architecture.")
        sys.exit(1)

    categories = [
        "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
        "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
        "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
        "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
        "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
        "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
        "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
        "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop",
        "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
        "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
    ]

    TARGET_CLASS_IDS = [categories.index(name) for name in TARGET_CLASS_NAMES if name in categories]
    print(f"Target Class Names: {TARGET_CLASS_NAMES}")
    print(f"Target Class IDs: {TARGET_CLASS_IDS}")

    if os.path.exists("output/"):
        shutil.rmtree("output/")
    os.makedirs("output/")

    yolov7_wrapper = None 
    try:
        yolov7_wrapper = YoLov7TRT(engine_file_path)
        print("Batch size is", yolov7_wrapper.batch_size)

        # --- SELECCIÓN DE FUENTE DE ENTRADA ---
        # Opción 1: Usar un video local
        # Cambia 'source_type' a "video" y especifica 'video_path'
        thread1 = inferThread(yolov7_wrapper, source_type="video", video_path="/home/christian/Desktop/yolo_monitoring/inference/videos/project_video_2.mp4")

        # Opción 2: Usar una webcam USB
        # Cambia 'source_type' a "webcam" y especifica el 'device_index' (0 para la primera, 1 para la segunda, etc.)
        # thread1 = inferThread(yolov7_wrapper, source_type="webcam", device_index=0)


        thread1.start()
        thread1.join()

    except Exception as e:
        print(f"An error occurred: {e}")
        import traceback
        traceback.print_exc()
    finally:
        if yolov7_wrapper:
            yolov7_wrapper.destroy()
        print("Application finished.")
