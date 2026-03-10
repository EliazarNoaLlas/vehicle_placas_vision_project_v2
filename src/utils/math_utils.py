"""
Módulo de utilidades matemáticas para análisis vehicular
"""

import numpy as np
from typing import Tuple, List


def calculate_distance(point1: Tuple[float, float],
                       point2: Tuple[float, float]) -> float:
    """
    Calcula la distancia euclidiana entre dos puntos

    Args:
        point1: (x1, y1)
        point2: (x2, y2)

    Returns:
        Distancia en píxeles
    """
    return np.sqrt((point2[0] - point1[0]) ** 2 + (point2[1] - point1[1]) ** 2)


def calculate_speed_kmh(distance_pixels: float,
                        time_seconds: float,
                        pixels_per_meter: float = 10.0) -> float:
    """
    Calcula la velocidad en km/h a partir de distancia en píxeles

    Args:
        distance_pixels: Distancia recorrida en píxeles
        time_seconds: Tiempo transcurrido en segundos
        pixels_per_meter: Factor de conversión píxel/metro (calibración)

    Returns:
        Velocidad en km/h
    """
    if time_seconds == 0:
        return 0.0

    # Convertir píxeles a metros
    distance_meters = distance_pixels / pixels_per_meter

    # Velocidad en m/s
    speed_ms = distance_meters / time_seconds

    # Convertir a km/h
    speed_kmh = speed_ms * 3.6

    return max(0, speed_kmh)  # No velocidades negativas


def get_bbox_center(bbox: Tuple[int, int, int, int]) -> Tuple[float, float]:
    """
    Calcula el centro de un bounding box

    Args:
        bbox: (x1, y1, x2, y2)

    Returns:
        (center_x, center_y)
    """
    x1, y1, x2, y2 = bbox
    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2
    return (center_x, center_y)


def get_bbox_bottom_center(bbox: Tuple[int, int, int, int]) -> Tuple[float, float]:
    """
    Calcula el punto inferior central del bounding box (mejor para tracking)

    Args:
        bbox: (x1, y1, x2, y2)

    Returns:
        (center_x, bottom_y)
    """
    x1, y1, x2, y2 = bbox
    center_x = (x1 + x2) / 2
    bottom_y = y2
    return (center_x, bottom_y)


def calculate_iou(bbox1: Tuple[int, int, int, int],
                  bbox2: Tuple[int, int, int, int]) -> float:
    """
    Calcula Intersection over Union entre dos bounding boxes (optimizado)

    Args:
        bbox1: (x1, y1, x2, y2)
        bbox2: (x1, y1, x2, y2)

    Returns:
        IoU score [0, 1]
    """
    x1_1, y1_1, x2_1, y2_1 = bbox1
    x1_2, y1_2, x2_2, y2_2 = bbox2

    # Coordenadas de intersección
    xi1 = max(x1_1, x1_2)
    yi1 = max(y1_1, y1_2)
    xi2 = min(x2_1, x2_2)
    yi2 = min(y2_1, y2_2)

    # Área de intersección
    inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)

    # Áreas de los boxes
    box1_area = (x2_1 - x1_1) * (y2_1 - y1_1)
    box2_area = (x2_2 - x1_2) * (y2_2 - y1_2)

    # Área de unión
    union_area = box1_area + box2_area - inter_area

    # IoU
    iou = inter_area / union_area if union_area > 0 else 0

    return iou

def calculate_iou_batch(bboxes1: List[Tuple[int, int, int, int]],
                       bboxes2: List[Tuple[int, int, int, int]]) -> np.ndarray:
    """
    Calcula IoU entre múltiples bounding boxes usando operaciones vectorizadas
    
    Args:
        bboxes1: Lista de bboxes (x1, y1, x2, y2)
        bboxes2: Lista de bboxes (x1, y1, x2, y2)
        
    Returns:
        Matriz de IoU de forma (len(bboxes1), len(bboxes2))
    """
    if not bboxes1 or not bboxes2:
        return np.array([])
    
    # Convertir a arrays numpy para operaciones vectorizadas
    bboxes1 = np.array(bboxes1)
    bboxes2 = np.array(bboxes2)
    
    # Expandir dimensiones para broadcasting
    bboxes1 = bboxes1[:, np.newaxis, :]  # (N1, 1, 4)
    bboxes2 = bboxes2[np.newaxis, :, :]  # (1, N2, 4)
    
    # Calcular coordenadas de intersección
    xi1 = np.maximum(bboxes1[:, :, 0], bboxes2[:, :, 0])
    yi1 = np.maximum(bboxes1[:, :, 1], bboxes2[:, :, 1])
    xi2 = np.minimum(bboxes1[:, :, 2], bboxes2[:, :, 2])
    yi2 = np.minimum(bboxes1[:, :, 3], bboxes2[:, :, 3])
    
    # Área de intersección
    inter_area = np.maximum(0, xi2 - xi1) * np.maximum(0, yi2 - yi1)
    
    # Áreas de los boxes
    box1_area = (bboxes1[:, :, 2] - bboxes1[:, :, 0]) * (bboxes1[:, :, 3] - bboxes1[:, :, 1])
    box2_area = (bboxes2[:, :, 2] - bboxes2[:, :, 0]) * (bboxes2[:, :, 3] - bboxes2[:, :, 1])
    
    # Área de unión
    union_area = box1_area + box2_area - inter_area
    
    # IoU
    iou = np.divide(inter_area, union_area, out=np.zeros_like(inter_area), where=union_area > 0)
    
    return iou


def smooth_speed_ewma(speeds: List[float], alpha: float = 0.3) -> float:
    """
    Suaviza velocidades usando Exponential Weighted Moving Average

    Args:
        speeds: Lista de velocidades históricas
        alpha: Factor de suavizado [0, 1]

    Returns:
        Velocidad suavizada
    """
    if not speeds:
        return 0.0

    smoothed = speeds[0]
    for speed in speeds[1:]:
        smoothed = alpha * speed + (1 - alpha) * smoothed

    return smoothed


def calculate_flow_rate(vehicle_count: int, time_minutes: float) -> float:
    """
    Calcula el flujo vehicular (vehiculos por minuto)

    Args:
        vehicle_count: Número de vehiculos contados
        time_minutes: Tiempo transcurrido en minutos

    Returns:
        Flujo en vehiculos/minuto
    """
    if time_minutes == 0:
        return 0.0

    return vehicle_count / time_minutes


def calibrate_pixels_per_meter(known_distance_meters: float,
                               measured_distance_pixels: float) -> float:
    """
    Calibra la relación píxeles/metro usando una distancia conocida

    Args:
        known_distance_meters: Distancia real conocida en metros
        measured_distance_pixels: Distancia medida en píxeles

    Returns:
        Factor de conversión píxeles/metro
    """
    if known_distance_meters == 0:
        return 10.0  # Valor por defecto

    return measured_distance_pixels / known_distance_meters


def is_movement_real(prev_pos: Tuple[float, float],
                    curr_pos: Tuple[float, float],
                    max_speed_mps: float = 50.0,
                    pixels_per_meter: float = 10.0) -> bool:
    """
    Valida si un movimiento es realista (no un error de detección)
    
    Args:
        prev_pos: Posición anterior (x, y)
        curr_pos: Posición actual (x, y)
        max_speed_mps: Velocidad máxima esperada en m/s
        pixels_per_meter: Factor de conversión píxel/metro
        
    Returns:
        True si el movimiento es realista, False en caso contrario
    """
    # Calcular distancia en píxeles
    distance_pixels = calculate_distance(prev_pos, curr_pos)
    
    # Convertir a metros
    distance_meters = distance_pixels / pixels_per_meter
    
    # Asumir 1 frame por segundo para simplificar (se puede mejorar)
    # En la práctica, esto debería recibir el tiempo real transcurrido
    time_seconds = 1.0 / 30.0  # Asumiendo 30 FPS
    
    if time_seconds == 0:
        return False
    
    # Calcular velocidad
    speed_ms = distance_meters / time_seconds
    
    # Verificar si la velocidad es realista
    return speed_ms <= max_speed_mps


def validate_trajectory(positions: List[Tuple[float, float]],
                       max_speed_mps: float = 50.0,
                       pixels_per_meter: float = 10.0) -> bool:
    """
    Valida si una trayectoria es consistente y realista
    
    Args:
        positions: Lista de posiciones [(x, y), ...]
        max_speed_mps: Velocidad máxima esperada en m/s
        pixels_per_meter: Factor de conversión píxel/metro
        
    Returns:
        True si la trayectoria es válida, False en caso contrario
    """
    if len(positions) < 2:
        return False
    
    # Verificar cada segmento de la trayectoria
    for i in range(1, len(positions)):
        if not is_movement_real(positions[i-1], positions[i], max_speed_mps, pixels_per_meter):
            return False
    
    return True


def calculate_trajectory_consistency(positions: List[Tuple[float, float]]) -> float:
    """
    Calcula la consistencia de una trayectoria (0-1, donde 1 es muy consistente)
    
    Args:
        positions: Lista de posiciones [(x, y), ...]
        
    Returns:
        Score de consistencia [0, 1]
    """
    if len(positions) < 3:
        return 0.0
    
    # Calcular velocidades entre puntos consecutivos
    speeds = []
    for i in range(1, len(positions)):
        distance = calculate_distance(positions[i-1], positions[i])
        speeds.append(distance)
    
    # Calcular consistencia basada en la variación de velocidades
    if not speeds:
        return 0.0
    
    speeds_array = np.array(speeds)
    mean_speed = np.mean(speeds_array)
    
    if mean_speed == 0:
        return 0.0
    
    # Coeficiente de variación (menor es más consistente)
    cv = np.std(speeds_array) / mean_speed
    
    # Convertir a score de consistencia (0-1)
    consistency = max(0, 1 - cv)
    
    return consistency


def filter_outliers_velocity(speeds: List[float], threshold: float = 2.0) -> List[float]:
    """
    Filtra velocidades atípicas usando estadísticas robustas
    
    Args:
        speeds: Lista de velocidades
        threshold: Umbral para considerar outliers (en desviaciones estándar)
        
    Returns:
        Lista de velocidades filtradas
    """
    if len(speeds) < 3:
        return speeds
    
    speeds_array = np.array(speeds)
    median = np.median(speeds_array)
    mad = np.median(np.abs(speeds_array - median))  # Median Absolute Deviation
    
    if mad == 0:
        return speeds
    
    # Filtrar outliers
    filtered_speeds = []
    for speed in speeds:
        if abs(speed - median) <= threshold * mad:
            filtered_speeds.append(speed)
    
    return filtered_speeds if filtered_speeds else speeds