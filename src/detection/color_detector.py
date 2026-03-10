"""
Módulo de detección de color de vehiculos usando espacio HSV
"""

import cv2
import numpy as np
from typing import Tuple, Dict
from collections import Counter


class ColorDetector:
    """Detector de color de vehiculos basado en HSV"""

    # Definición de rangos de color en HSV - Paleta extendida y precisa
    COLOR_RANGES = {
        # Rojo y variaciones
        'rojo': [
            (np.array([0, 70, 50]), np.array([10, 255, 255])),
            (np.array([170, 70, 50]), np.array([180, 255, 255]))
        ],
        'rojo_oscuro': [
            (np.array([0, 100, 30]), np.array([10, 255, 100])),
            (np.array([170, 100, 30]), np.array([180, 255, 100]))
        ],
        'rojo_claro': [
            (np.array([0, 50, 150]), np.array([10, 255, 255])),
            (np.array([170, 50, 150]), np.array([180, 255, 255]))
        ],
        
        # Azul y variaciones
        'azul': [
            (np.array([100, 50, 50]), np.array([130, 255, 255]))
        ],
        'azul_oscuro': [
            (np.array([100, 100, 30]), np.array([130, 255, 100]))
        ],
        'azul_claro': [
            (np.array([100, 30, 150]), np.array([130, 255, 255]))
        ],
        'azul_marino': [
            (np.array([105, 80, 40]), np.array([125, 255, 120]))
        ],
        'cian': [
            (np.array([85, 50, 50]), np.array([95, 255, 255]))
        ],
        
        # Verde y variaciones
        'verde': [
            (np.array([40, 40, 40]), np.array([80, 255, 255]))
        ],
        'verde_oscuro': [
            (np.array([40, 80, 30]), np.array([80, 255, 100]))
        ],
        'verde_claro': [
            (np.array([40, 30, 150]), np.array([80, 255, 255]))
        ],
        'verde_lima': [
            (np.array([50, 50, 100]), np.array([70, 255, 255]))
        ],
        'verde_esmeralda': [
            (np.array([60, 60, 80]), np.array([80, 255, 200]))
        ],
        
        # Amarillo y variaciones
        'amarillo': [
            (np.array([20, 100, 100]), np.array([30, 255, 255]))
        ],
        'amarillo_oro': [
            (np.array([15, 80, 120]), np.array([25, 255, 255]))
        ],
        'amarillo_claro': [
            (np.array([20, 50, 200]), np.array([30, 255, 255]))
        ],
        'dorado': [
            (np.array([18, 70, 150]), np.array([28, 255, 255]))
        ],
        
        # Naranja y variaciones
        'naranja': [
            (np.array([10, 100, 100]), np.array([20, 255, 255]))
        ],
        'naranja_oscuro': [
            (np.array([5, 120, 80]), np.array([15, 255, 200]))
        ],
        'naranja_claro': [
            (np.array([10, 80, 180]), np.array([20, 255, 255]))
        ],
        'coral': [
            (np.array([8, 60, 150]), np.array([18, 255, 255]))
        ],
        
        # Púrpura y variaciones
        'púrpura': [
            (np.array([130, 50, 50]), np.array([160, 255, 255]))
        ],
        'morado': [
            (np.array([140, 80, 60]), np.array([160, 255, 200]))
        ],
        'violeta': [
            (np.array([135, 60, 100]), np.array([155, 255, 255]))
        ],
        'magenta': [
            (np.array([150, 50, 80]), np.array([170, 255, 255]))
        ],
        
        # Rosa y variaciones
        'rosa': [
            (np.array([160, 30, 150]), np.array([180, 255, 255])),
            (np.array([0, 30, 150]), np.array([10, 255, 255]))
        ],
        'rosa_claro': [
            (np.array([160, 20, 200]), np.array([180, 255, 255])),
            (np.array([0, 20, 200]), np.array([10, 255, 255]))
        ],
        'fucsia': [
            (np.array([150, 70, 100]), np.array([170, 255, 255]))
        ],
        
        # Marrón y variaciones
        'marrón': [
            (np.array([10, 100, 30]), np.array([20, 255, 120])),
            (np.array([20, 100, 30]), np.array([30, 255, 120]))
        ],
        'marrón_claro': [
            (np.array([15, 60, 80]), np.array([25, 255, 200]))
        ],
        'marrón_oscuro': [
            (np.array([10, 120, 20]), np.array([20, 255, 80]))
        ],
        'beige': [
            (np.array([15, 30, 180]), np.array([25, 255, 255]))
        ],
        'café': [
            (np.array([12, 80, 40]), np.array([22, 255, 150]))
        ],
        
        # Colores neutros
        'blanco': [
            (np.array([0, 0, 200]), np.array([180, 30, 255]))
        ],
        'negro': [
            (np.array([0, 0, 0]), np.array([180, 255, 50]))
        ],
        'gris': [
            (np.array([0, 0, 50]), np.array([180, 30, 200]))
        ],
        'gris_oscuro': [
            (np.array([0, 0, 30]), np.array([180, 30, 120]))
        ],
        'gris_claro': [
            (np.array([0, 0, 150]), np.array([180, 30, 240]))
        ],
        'plateado': [
            (np.array([0, 0, 180]), np.array([180, 40, 240]))
        ],
        'gris_metalico': [
            (np.array([0, 0, 100]), np.array([180, 50, 200]))
        ],
        
        # Colores especiales
        'turquesa': [
            (np.array([75, 50, 80]), np.array([85, 255, 255]))
        ],
        'aqua': [
            (np.array([80, 40, 120]), np.array([90, 255, 255]))
        ],
        'lila': [
            (np.array([120, 30, 150]), np.array([140, 255, 255]))
        ],
        'ocre': [
            (np.array([25, 60, 100]), np.array([35, 255, 200]))
        ],
        'bronce': [
            (np.array([22, 80, 80]), np.array([32, 255, 200]))
        ],
        'cobre': [
            (np.array([8, 100, 60]), np.array([18, 255, 180]))
        ]
    }

    def __init__(self, sample_region: str = 'center'):
        """
        Inicializa el detector de color

        Args:
            sample_region: Región de muestreo ('center', 'top', 'full')
        """
        self.sample_region = sample_region

    def detect_color(self,
                     frame: np.ndarray,
                     bbox: Tuple[int, int, int, int]) -> str:
        """
        Detecta el color principal del vehículo

        Args:
            frame: Frame BGR
            bbox: Bounding box del vehículo (x1, y1, x2, y2)

        Returns:
            Nombre del color detectado
        """
        x1, y1, x2, y2 = bbox

        # Recortar región del vehículo
        vehicle_roi = frame[y1:y2, x1:x2]

        if vehicle_roi.size == 0:
            return 'desconocido'

        # Seleccionar región de muestreo
        if self.sample_region == 'center':
            h, w = vehicle_roi.shape[:2]
            y_start = int(h * 0.3)
            y_end = int(h * 0.7)
            x_start = int(w * 0.3)
            x_end = int(w * 0.7)
            sample = vehicle_roi[y_start:y_end, x_start:x_end]
        elif self.sample_region == 'top':
            h = vehicle_roi.shape[0]
            sample = vehicle_roi[0:int(h * 0.5), :]
        else:  # full
            sample = vehicle_roi

        if sample.size == 0:
            return 'desconocido'

        # Convertir a HSV
        hsv = cv2.cvtColor(sample, cv2.COLOR_BGR2HSV)

        # Aplicar filtro para reducir ruido
        hsv = cv2.medianBlur(hsv, 5)

        # Calcular porcentaje de cada color
        color_percentages = {}

        for color_name, ranges in self.COLOR_RANGES.items():
            mask = np.zeros(hsv.shape[:2], dtype=np.uint8)

            # Aplicar todos los rangos para el color
            for lower, upper in ranges:
                mask |= cv2.inRange(hsv, lower, upper)

            # Calcular porcentaje
            percentage = np.sum(mask > 0) / mask.size
            color_percentages[color_name] = percentage

        # Obtener color dominante
        dominant_color = max(color_percentages, key=color_percentages.get)
        max_percentage = color_percentages[dominant_color]

        # Umbral más bajo para permitir más detecciones (5% en lugar de 15%)
        if max_percentage < 0.05:
            # Si no se detecta color con confianza, usar método secundario
            return self._detect_color_secondary(hsv)

        return dominant_color

    def _detect_color_secondary(self, hsv: np.ndarray) -> str:
        """
        Método secundario de detección de color usando análisis de histograma
        
        Args:
            hsv: Imagen en espacio HSV
            
        Returns:
            Color detectado
        """
        # Calcular histograma de H (matiz)
        hist_h = cv2.calcHist([hsv], [0], None, [180], [0, 180])
        
        # Encontrar el pico más prominente
        peak_h = np.argmax(hist_h)
        
        # Mapear valor H a color aproximado
        if peak_h < 10 or peak_h > 170:
            return 'rojo'
        elif 10 <= peak_h < 25:
            return 'naranja'
        elif 25 <= peak_h < 35:
            return 'amarillo'
        elif 35 <= peak_h < 85:
            return 'verde'
        elif 85 <= peak_h < 95:
            return 'cian'
        elif 95 <= peak_h < 135:
            return 'azul'
        elif 135 <= peak_h < 155:
            return 'púrpura'
        elif 155 <= peak_h < 170:
            return 'rosa'
        else:
            return 'desconocido'

    def get_color_histogram(self,
                            frame: np.ndarray,
                            bbox: Tuple[int, int, int, int]) -> Dict[str, float]:
        """
        Obtiene histograma de colores del vehículo

        Args:
            frame: Frame BGR
            bbox: Bounding box del vehículo

        Returns:
            Diccionario con porcentajes de cada color
        """
        x1, y1, x2, y2 = bbox
        vehicle_roi = frame[y1:y2, x1:x2]

        if vehicle_roi.size == 0:
            return {}

        hsv = cv2.cvtColor(vehicle_roi, cv2.COLOR_BGR2HSV)

        color_percentages = {}

        for color_name, ranges in self.COLOR_RANGES.items():
            mask = np.zeros(hsv.shape[:2], dtype=np.uint8)

            for lower, upper in ranges:
                mask |= cv2.inRange(hsv, lower, upper)

            percentage = np.sum(mask > 0) / mask.size * 100
            color_percentages[color_name] = round(percentage, 2)

        # Ordenar por porcentaje
        return dict(sorted(color_percentages.items(),
                           key=lambda x: x[1],
                           reverse=True))

    def detect_color_kmeans(self,
                            frame: np.ndarray,
                            bbox: Tuple[int, int, int, int],
                            k: int = 3) -> str:
        """
        Detecta color usando K-Means clustering (método alternativo)

        Args:
            frame: Frame BGR
            bbox: Bounding box del vehículo
            k: Número de clusters

        Returns:
            Color dominante
        """
        x1, y1, x2, y2 = bbox
        vehicle_roi = frame[y1:y2, x1:x2]

        if vehicle_roi.size == 0:
            return 'desconocido'

        # Redimensionar para eficiencia
        vehicle_small = cv2.resize(vehicle_roi, (100, 100))

        # Reshape para K-Means
        pixels = vehicle_small.reshape(-1, 3).astype(np.float32)

        # K-Means
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
        _, labels, centers = cv2.kmeans(pixels, k, None, criteria, 10,
                                        cv2.KMEANS_RANDOM_CENTERS)

        # Contar frecuencia de cada cluster
        label_counts = Counter(labels.flatten())
        dominant_cluster = max(label_counts, key=label_counts.get)

        # Color dominante en BGR
        dominant_bgr = centers[dominant_cluster].astype(int)

        # Convertir a HSV para clasificar
        dominant_hsv = cv2.cvtColor(
            np.uint8([[dominant_bgr]]),
            cv2.COLOR_BGR2HSV
        )[0][0]

        # Clasificar color
        return self._classify_hsv_to_color(dominant_hsv)

    def _classify_hsv_to_color(self, hsv: np.ndarray) -> str:
        """
        Clasifica un valor HSV a un nombre de color

        Args:
            hsv: Array HSV [H, S, V]

        Returns:
            Nombre del color
        """
        h, s, v = hsv

        # Blanco, negro o gris (baja saturación)
        if s < 30:
            if v > 200:
                return 'blanco'
            elif v < 50:
                return 'negro'
            else:
                return 'gris'

        # Clasificar por matiz (Hue)
        if h < 10 or h > 170:
            return 'rojo'
        elif 10 <= h < 20:
            return 'naranja'
        elif 20 <= h < 40:
            return 'amarillo'
        elif 40 <= h < 80:
            return 'verde'
        elif 80 <= h < 130:
            return 'azul'
        elif 130 <= h < 170:
            return 'morado'
        else:
            return 'desconocido'

    def visualize_color_detection(self,
                                  frame: np.ndarray,
                                  bbox: Tuple[int, int, int, int],
                                  color_name: str) -> np.ndarray:
        """
        Visualiza la detección de color en el frame

        Args:
            frame: Frame BGR
            bbox: Bounding box del vehículo
            color_name: Nombre del color detectado

        Returns:
            Frame con visualización
        """
        x1, y1, x2, y2 = bbox

        # Color map para visualización - Expandido para todos los colores
        color_map = {
            # Rojos
            'rojo': (0, 0, 255),
            'rojo_oscuro': (0, 0, 180),
            'rojo_claro': (0, 100, 255),
            
            # Azules
            'azul': (255, 0, 0),
            'azul_oscuro': (180, 0, 0),
            'azul_claro': (255, 100, 100),
            'azul_marino': (150, 0, 0),
            'cian': (255, 255, 0),
            
            # Verdes
            'verde': (0, 255, 0),
            'verde_oscuro': (0, 180, 0),
            'verde_claro': (100, 255, 100),
            'verde_lima': (0, 255, 100),
            'verde_esmeralda': (0, 200, 100),
            
            # Amarillos
            'amarillo': (0, 255, 255),
            'amarillo_oro': (0, 200, 255),
            'amarillo_claro': (100, 255, 255),
            'dorado': (0, 180, 255),
            
            # Naranjas
            'naranja': (0, 165, 255),
            'naranja_oscuro': (0, 120, 200),
            'naranja_claro': (100, 200, 255),
            'coral': (0, 140, 255),
            
            # Púrpuras
            'púrpura': (255, 0, 255),
            'morado': (200, 0, 200),
            'violeta': (180, 0, 180),
            'magenta': (255, 0, 255),
            'lila': (150, 100, 200),
            
            # Rosas
            'rosa': (200, 100, 255),
            'rosa_claro': (220, 150, 255),
            'fucsia': (255, 0, 200),
            
            # Marrones
            'marrón': (0, 50, 150),
            'marrón_claro': (50, 100, 200),
            'marrón_oscuro': (0, 30, 100),
            'beige': (100, 150, 255),
            'café': (0, 40, 120),
            'ocre': (0, 100, 200),
            'bronce': (0, 80, 180),
            'cobre': (0, 60, 160),
            
            # Neutros
            'blanco': (255, 255, 255),
            'negro': (50, 50, 50),
            'gris': (128, 128, 128),
            'gris_oscuro': (80, 80, 80),
            'gris_claro': (180, 180, 180),
            'plateado': (192, 192, 192),
            'gris_metalico': (150, 150, 150),
            
            # Especiales
            'turquesa': (255, 200, 0),
            'aqua': (255, 255, 100),
            
            'desconocido': (128, 128, 128)
        }

        color_bgr = color_map.get(color_name, (128, 128, 128))

        # Dibujar indicador de color
        cv2.rectangle(frame, (x1, y1 - 25), (x1 + 100, y1), color_bgr, -1)
        cv2.putText(frame, color_name.upper(), (x1 + 5, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

        return frame

    def get_detailed_color_info(self, frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> Dict:
        """
        Obtiene información detallada sobre los colores detectados
        
        Args:
            frame: Frame BGR
            bbox: Bounding box del vehículo
            
        Returns:
            Diccionario con información detallada de colores
        """
        x1, y1, x2, y2 = bbox
        vehicle_roi = frame[y1:y2, x1:x2]

        if vehicle_roi.size == 0:
            return {'primary_color': 'desconocido', 'confidence': 0.0, 'color_breakdown': {}}

        # Convertir a HSV
        hsv = cv2.cvtColor(vehicle_roi, cv2.COLOR_BGR2HSV)
        hsv = cv2.medianBlur(hsv, 5)

        # Calcular porcentajes de todos los colores
        color_percentages = {}
        for color_name, ranges in self.COLOR_RANGES.items():
            mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
            for lower, upper in ranges:
                mask |= cv2.inRange(hsv, lower, upper)
            percentage = np.sum(mask > 0) / mask.size
            color_percentages[color_name] = percentage

        # Encontrar color dominante
        primary_color = max(color_percentages, key=color_percentages.get)
        confidence = color_percentages[primary_color]

        # Filtrar colores con porcentaje significativo (>1%)
        significant_colors = {k: v for k, v in color_percentages.items() if v > 0.01}

        return {
            'primary_color': primary_color,
            'confidence': confidence,
            'color_breakdown': significant_colors,
            'total_colors_detected': len(significant_colors)
        }

    def get_color_palette_info(self) -> Dict:
        """
        Obtiene información sobre la paleta de colores disponible
        
        Returns:
            Diccionario con información de la paleta
        """
        color_categories = {
            'rojos': [color for color in self.COLOR_RANGES.keys() if 'rojo' in color],
            'azules': [color for color in self.COLOR_RANGES.keys() if 'azul' in color],
            'verdes': [color for color in self.COLOR_RANGES.keys() if 'verde' in color],
            'amarillos': [color for color in self.COLOR_RANGES.keys() if 'amarillo' in color or 'oro' in color or 'dorado' in color],
            'naranjas': [color for color in self.COLOR_RANGES.keys() if 'naranja' in color or 'coral' in color],
            'púrpuras': [color for color in self.COLOR_RANGES.keys() if 'púrpura' in color or 'morado' in color or 'violeta' in color or 'magenta' in color or 'lila' in color],
            'rosas': [color for color in self.COLOR_RANGES.keys() if 'rosa' in color or 'fucsia' in color],
            'marrones': [color for color in self.COLOR_RANGES.keys() if 'marrón' in color or 'café' in color or 'beige' in color or 'ocre' in color or 'bronce' in color or 'cobre' in color],
            'neutros': [color for color in self.COLOR_RANGES.keys() if 'blanco' in color or 'negro' in color or 'gris' in color or 'plateado' in color],
            'especiales': [color for color in self.COLOR_RANGES.keys() if color in ['turquesa', 'aqua', 'cian']]
        }

        return {
            'total_colors': len(self.COLOR_RANGES),
            'categories': color_categories,
            'color_list': list(self.COLOR_RANGES.keys())
        }