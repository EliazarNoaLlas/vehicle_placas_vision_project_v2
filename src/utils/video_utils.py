"""
Módulo de utilidades para procesamiento de video
Autor: Sistema de Análisis Vehicular
"""

import cv2
import numpy as np
from typing import Tuple, Optional
from pathlib import Path


class VideoProcessor:
    """Clase para manejar operaciones de video"""

    def __init__(self, video_path: str):
        """
        Inicializa el procesador de video

        Args:
            video_path: Ruta al archivo de video
        """
        self.video_path = Path(video_path)
        if not self.video_path.exists():
            raise FileNotFoundError(f"Video no encontrado: {video_path}")

        self.cap = cv2.VideoCapture(str(video_path))
        if not self.cap.isOpened():
            raise IOError(f"No se puede abrir el video: {video_path}")

        # Propiedades del video
        self.fps = int(self.cap.get(cv2.CAP_PROP_FPS))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.duration = self.total_frames / self.fps if self.fps > 0 else 0

        print(f"✅ Video cargado: {self.video_path.name}")
        print(f"   📐 Resolución: {self.width}x{self.height}")
        print(f"   🎬 FPS: {self.fps}")
        print(f"   ⏱️  Duración: {self.duration:.2f}s ({self.total_frames} frames)")

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Lee el siguiente frame del video

        Returns:
            (success, frame): Tupla con estado y frame
        """
        return self.cap.read()

    def get_current_frame_number(self) -> int:
        """Obtiene el número del frame actual"""
        return int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))

    def get_current_time(self) -> float:
        """Obtiene el tiempo actual en segundos"""
        return self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0

    def release(self):
        """Libera los recursos del video"""
        if self.cap:
            self.cap.release()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()


class VideoWriter:
    """Clase para guardar videos procesados"""

    def __init__(self, output_path: str, fps: int, width: int, height: int):
        """
        Inicializa el escritor de video

        Args:
            output_path: Ruta de salida
            fps: Frames por segundo
            width: Ancho del frame
            height: Alto del frame
        """
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        # Codec de video (MP4V para compatibilidad)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.writer = cv2.VideoWriter(
            str(output_path), fourcc, fps, (width, height)
        )

        if not self.writer.isOpened():
            raise IOError(f"No se puede crear el video: {output_path}")

        print(f"📹 Video de salida creado: {self.output_path.name}")

    def write(self, frame: np.ndarray):
        """Escribe un frame al video"""
        self.writer.write(frame)

    def release(self):
        """Libera recursos"""
        if self.writer:
            self.writer.release()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()


def resize_frame(frame: np.ndarray, width: int = None, height: int = None) -> np.ndarray:
    """
    Redimensiona un frame manteniendo la relación de aspecto

    Args:
        frame: Frame a redimensionar
        width: Ancho objetivo (opcional)
        height: Alto objetivo (opcional)

    Returns:
        Frame redimensionado
    """
    if width is None and height is None:
        return frame

    h, w = frame.shape[:2]

    if width is None:
        ratio = height / h
        width = int(w * ratio)
    elif height is None:
        ratio = width / w
        height = int(h * ratio)

    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)


def save_frame(frame: np.ndarray, output_path: str):
    """
    Guarda un frame como imagen

    Args:
        frame: Frame a guardar
        output_path: Ruta de salida
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), frame)