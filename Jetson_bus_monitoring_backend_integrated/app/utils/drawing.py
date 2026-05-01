import cv2
import random
import numpy as np
from typing import List, Tuple, Optional, Dict

def plot_one_box(
    x: List[int],
    img: np.ndarray,
    color: Optional[List[int]] = None,
    label: Optional[str] = None,
    line_thickness: Optional[int] = None,
    fixed_colors: Optional[Dict[str, Tuple[int, int, int]]] = None
) -> None:
    """
    Dibuja una única caja delimitadora con su etiqueta en una imagen.

    Modifica la imagen de entrada (img) in-place.

    :param x: Coordenadas de la caja en formato [x1, y1, x2, y2].
    :type x: List[int]
    :param img: La imagen sobre la que se dibujará la caja (formato BGR de OpenCV).
    :type img: np.ndarray
    :param color: Color de la caja en formato BGR. Si es None, se elige uno aleatorio.
    :type color: Optional[List[int]]
    :param label: Texto de la etiqueta a mostrar sobre la caja.
    :type label: Optional[str]
    :param line_thickness: Grosor de las líneas de la caja. Si es None, se calcula automáticamente.
    :type line_thickness: Optional[int]
    :param fixed_colors: Diccionario que mapea nombres de clase a colores fijos BGR.
    :type fixed_colors: Optional[Dict[str, Tuple[int, int, int]]]
    """
    # Calcula el grosor de la línea basado en el tamaño de la imagen
    tl = line_thickness or round(0.001 * (img.shape[0] + img.shape[1]) / 2) + 1
    c1, c2 = (int(x[0]), int(x[1])), (int(x[2]), int(x[3]))

    # Determina el color de la caja
    final_color = color
    if final_color is None:
        if label and fixed_colors:
            class_name = label.split(':')[0]
            # Usa el color fijo si existe, si no, uno aleatorio
            final_color = fixed_colors.get(class_name, [random.randint(0, 255) for _ in range(3)])
        else:
            final_color = [random.randint(0, 255) for _ in range(3)]

    # Dibuja el rectángulo principal
    cv2.rectangle(img, c1, c2, final_color, thickness=tl, lineType=cv2.LINE_AA)
    
    # Dibuja la etiqueta si existe
    if label:
        tf = max(tl - 1, 1)  # Grosor de la fuente
        # Calcula el tamaño del texto
        t_size = cv2.getTextSize(label, 0, fontScale=tl / 3, thickness=tf)[0]
        # Define el rectángulo para el fondo de la etiqueta
        c2_label = c1[0] + t_size[0], c1[1] - t_size[1] - 3
        # Dibuja el fondo de la etiqueta
        cv2.rectangle(img, c1, c2_label, final_color, -1, cv2.LINE_AA)
        # Escribe el texto de la etiqueta
        cv2.putText(img, label, (c1[0], c1[1] - 2), 0, tl / 3, [225, 255, 255], thickness=tf, lineType=cv2.LINE_AA)
