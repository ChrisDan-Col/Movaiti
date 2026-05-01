import threading
import sys
from datetime import datetime
from typing import Dict

class TerminalLogger:
    """
    Una clase para gestionar impresiones en la terminal de forma segura para hilos.
    
    Utiliza un bloqueo (lock) para evitar que los mensajes de diferentes hilos
    se mezclen en la salida estándar. Proporciona métodos para diferentes
    niveles de log (info, detection, alert) con formato de color.
    """
    def __init__(self) -> None:
        """
        Inicializa el logger y el bloqueo para la concurrencia.
        """
        self._lock = threading.Lock()
        self.colors: Dict[str, str] = {
            "HEADER": '\033[95m',
            "BLUE": '\033[94m',
            "CYAN": '\033[96m',
            "GREEN": '\033[92m',
            "WARNING": '\033[93m',
            "FAIL": '\033[91m',
            "ENDC": '\033[0m',
            "BOLD": '\033[1m',
            "UNDERLINE": '\033[4m'
        }

    def _log(self, message: str) -> None:
        """
        Método base privado para imprimir mensajes de forma segura.

        :param message: El mensaje completo y formateado a imprimir.
        :type message: str
        """
        with self._lock:
            timestamp = datetime.now().strftime('%H:%M:%S')
            sys.stdout.write(f"[{timestamp}] {message}\n")
            sys.stdout.flush()

    def info(self, system: str, message: str) -> None:
        """
        Imprime un mensaje de información general.

        :param system: El nombre del subsistema que origina el mensaje (e.g., 'Carretera', 'Conductor').
        :type system: str
        :param message: El contenido del mensaje.
        :type message: str
        """
        color = self.colors["CYAN"] if system == "Carretera" else self.colors["BLUE"]
        self._log(f"{color}[{system.upper()}] INFO: {message}{self.colors['ENDC']}")

    def detection(self, system: str, detections: Dict[str, int]) -> None:
        """
        Imprime un resumen de las detecciones en un frame. No imprime nada si no hay detecciones.

        :param system: El nombre del subsistema.
        :type system: str
        :param detections: Un diccionario con el nombre de la clase y su conteo.
        :type detections: Dict[str, int]
        """
        if not detections:
            return
            
        color = self.colors["CYAN"] if system == "Carretera" else self.colors["BLUE"]
        detection_str = ", ".join([f"{name}: {count}" for name, count in detections.items()])
        self._log(f"{color}[{system.upper()}] Detección: {detection_str}{self.colors['ENDC']}")

    def alert(self, system: str, level: str, message: str) -> None:
        """
        Imprime una alerta de alta prioridad con formato especial.

        :param system: El nombre del subsistema.
        :type system: str
        :param level: El nivel de la alerta (e.g., 'DANGER', 'WARNING').
        :type level: str
        :param message: El mensaje de la alerta.
        :type message: str
        """
        level_upper = level.upper()
        if level_upper == "DANGER":
            color = self.colors["FAIL"]
        elif level_upper == "WARNING" or level_upper == "PRECAUCION":
            color = self.colors["WARNING"]
        else:
            color = self.colors["GREEN"]
            
        system_color = self.colors["CYAN"] if system == "Carretera" else self.colors["BLUE"]
        
        self._log(f"{system_color}[{system.upper()}]{self.colors['ENDC']} {color}{self.colors['BOLD']}🚨 ALERTA [{level_upper}]: {message}{self.colors['ENDC']}")
