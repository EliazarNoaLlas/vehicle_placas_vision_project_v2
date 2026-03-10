"""
Módulo de utilidades para dibujar visualizaciones
"""

import cv2
import numpy as np
from typing import Tuple, Optional


class Colors:
    """Paleta de colores para visualización"""
    RED = (0, 0, 255)
    GREEN = (0, 255, 0)
    BLUE = (255, 0, 0)
    YELLOW = (0, 255, 255)
    CYAN = (255, 255, 0)
    MAGENTA = (255, 0, 255)
    WHITE = (255, 255, 255)
    BLACK = (0, 0, 0)
    ORANGE = (0, 165, 255)
    PURPLE = (128, 0, 128)
    LIME = (0, 255, 128)


def draw_bbox(frame: np.ndarray,
              bbox: Tuple[int, int, int, int],
              label: str = "",
              color: Tuple[int, int, int] = Colors.GREEN,
              thickness: int = 2) -> np.ndarray:
    """
    Dibuja un bounding box con etiqueta

    Args:
        frame: Frame donde dibujar
        bbox: (x1, y1, x2, y2)
        label: Texto de etiqueta
        color: Color del box (BGR)
        thickness: Grosor de línea

    Returns:
        Frame con el box dibujado
    """
    x1, y1, x2, y2 = map(int, bbox)

    # Dibujar rectángulo
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

    # Dibujar etiqueta si existe
    if label:
        # Calcular tamaño del texto
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        font_thickness = 1
        (text_width, text_height), baseline = cv2.getTextSize(
            label, font, font_scale, font_thickness
        )

        # Fondo para el texto
        cv2.rectangle(
            frame,
            (x1, y1 - text_height - baseline - 5),
            (x1 + text_width + 5, y1),
            color,
            -1
        )

        # Texto
        cv2.putText(
            frame,
            label,
            (x1 + 2, y1 - 5),
            font,
            font_scale,
            (255, 255, 255),
            font_thickness
        )

    return frame


def draw_tracking_trail(frame: np.ndarray,
                        points: list,
                        color: Tuple[int, int, int] = Colors.CYAN,
                        thickness: int = 2) -> np.ndarray:
    """
    Dibuja la trayectoria de un vehículo

    Args:
        frame: Frame donde dibujar
        points: Lista de puntos (x, y)
        color: Color de la línea
        thickness: Grosor

    Returns:
        Frame con trayectoria
    """
    if len(points) < 2:
        return frame

    # Dibujar líneas entre puntos consecutivos
    for i in range(1, len(points)):
        pt1 = tuple(map(int, points[i - 1]))
        pt2 = tuple(map(int, points[i]))
        cv2.line(frame, pt1, pt2, color, thickness)

    return frame


def draw_info_panel(frame: np.ndarray,
                    info_dict: dict,
                    position: str = "top-left") -> np.ndarray:
    """
    Dibuja un panel de información en el frame

    Args:
        frame: Frame donde dibujar
        info_dict: Diccionario con información a mostrar
        position: Posición del panel ("top-left", "top-right", etc.)

    Returns:
        Frame con panel de información
    """
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    thickness = 2
    line_height = 25

    # Calcular posición inicial
    if position == "top-left":
        x, y = 10, 30
    elif position == "top-right":
        x, y = w - 300, 30
    elif position == "bottom-left":
        x, y = 10, h - len(info_dict) * line_height - 10
    else:  # bottom-right
        x, y = w - 300, h - len(info_dict) * line_height - 10

    # Fondo semitransparente
    overlay = frame.copy()
    cv2.rectangle(
        overlay,
        (x - 5, y - 25),
        (x + 285, y + len(info_dict) * line_height),
        (0, 0, 0),
        -1
    )
    frame = cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)

    # Dibujar información
    for i, (key, value) in enumerate(info_dict.items()):
        text = f"{key}: {value}"
        cv2.putText(
            frame,
            text,
            (x, y + i * line_height),
            font,
            font_scale,
            Colors.WHITE,
            thickness
        )

    return frame


def draw_speed_bar(frame: np.ndarray,
                   speed: float,
                   max_speed: float = 120.0,
                   position: Tuple[int, int] = (10, 100)) -> np.ndarray:
    """
    Dibuja una barra de velocidad

    Args:
        frame: Frame donde dibujar
        speed: Velocidad actual
        max_speed: Velocidad máxima para la escala
        position: Posición (x, y)

    Returns:
        Frame con barra
    """
    x, y = position
    bar_width = 200
    bar_height = 20

    # Fondo de la barra
    cv2.rectangle(frame, (x, y), (x + bar_width, y + bar_height), Colors.BLACK, -1)
    cv2.rectangle(frame, (x, y), (x + bar_width, y + bar_height), Colors.WHITE, 2)

    # Barra de velocidad
    speed_ratio = min(speed / max_speed, 1.0)
    filled_width = int(bar_width * speed_ratio)

    # Color según velocidad
    if speed < 40:
        color = Colors.GREEN
    elif speed < 80:
        color = Colors.YELLOW
    else:
        color = Colors.RED

    cv2.rectangle(frame, (x, y), (x + filled_width, y + bar_height), color, -1)

    # Texto de velocidad
    text = f"{speed:.1f} km/h"
    cv2.putText(
        frame,
        text,
        (x + bar_width + 10, y + 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        Colors.WHITE,
        2
    )

    return frame


def put_text_with_background(frame: np.ndarray,
                             text: str,
                             position: Tuple[int, int],
                             font_scale: float = 0.6,
                             color: Tuple[int, int, int] = Colors.WHITE,
                             bg_color: Tuple[int, int, int] = Colors.BLACK) -> np.ndarray:
    """
    Dibuja texto con fondo

    Args:
        frame: Frame donde dibujar
        text: Texto a dibujar
        position: Posición (x, y)
        font_scale: Escala de fuente
        color: Color del texto
        bg_color: Color del fondo

    Returns:
        Frame con texto
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 2

    # Obtener tamaño del texto
    (text_width, text_height), baseline = cv2.getTextSize(
        text, font, font_scale, thickness
    )

    x, y = position

    # Dibujar fondo
    cv2.rectangle(
        frame,
        (x - 5, y - text_height - 5),
        (x + text_width + 5, y + baseline + 5),
        bg_color,
        -1
    )

    # Dibujar texto
    cv2.putText(frame, text, (x, y), font, font_scale, color, thickness)

    return frame