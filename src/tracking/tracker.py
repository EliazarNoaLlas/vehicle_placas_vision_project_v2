"""
Módulo de seguimiento de vehiculos usando algoritmo SORT simplificado
"""

import numpy as np
from typing import List, Tuple, Dict, Optional
from collections import deque
from scipy.optimize import linear_sum_assignment


class KalmanFilter:
    """Filtro de Kalman simple para tracking 2D"""

    def __init__(self):
        # Estado: [x, y, vx, vy]
        self.state = np.zeros(4)

        # Matriz de transición
        self.F = np.array([
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ], dtype=float)

        # Matriz de medición
        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ], dtype=float)

        # Covarianzas
        self.P = np.eye(4) * 1000
        self.Q = np.eye(4) * 0.01  # Ruido del proceso
        self.R = np.eye(2) * 10    # Ruido de medición

    def predict(self):
        """Predice el siguiente estado"""
        self.state = self.F @ self.state
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.state[:2]

    def update(self, measurement: np.ndarray):
        """Actualiza con una nueva medición"""
        y = measurement - (self.H @ self.state)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)

        self.state = self.state + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P


class Track:
    """Representa un vehículo rastreado"""

    _id_counter = 0

    def __init__(self, bbox: Tuple[int, int, int, int], frame_id: int):
        """
        Inicializa un track mejorado

        Args:
            bbox: Bounding box inicial (x1, y1, x2, y2)
            frame_id: ID del frame inicial
        """
        Track._id_counter += 1
        self.id = Track._id_counter

        self.bbox = bbox
        self.kalman = KalmanFilter()

        # Inicializar Kalman con posición central
        center = self._get_center(bbox)
        self.kalman.state[:2] = center

        # Historial mejorado
        self.positions = deque(maxlen=50)  # Más historial para mejor predicción
        self.positions.append(center)
        self.bboxes = deque(maxlen=20)  # Historial de bboxes
        self.bboxes.append(bbox)

        self.speeds = deque(maxlen=15)  # Más historial de velocidades

        # Metadatos
        self.first_frame = frame_id
        self.last_frame = frame_id
        self.frames_since_update = 0
        self.hits = 1

        # Información del vehículo
        self.color = None
        self.plate = None
        self.vehicle_class = None

        # Características para re-identificación
        x1, y1, x2, y2 = bbox
        self.bbox_area = (x2 - x1) * (y2 - y1)
        self.aspect_ratio = (x2 - x1) / (y2 - y1) if (y2 - y1) > 0 else 1.0
        
        # Suavizado de velocidad
        self.velocity_smoothing = deque(maxlen=5)
        self.predicted_velocity = (0, 0)
        
        # Validación de movimiento
        self.stationary_frames = 0
        self.max_stationary_frames = 15  # Más tolerancia para vehiculos lentos
        
        # Buffer temporal para validación
        self.temp_buffer = deque(maxlen=10)

        # Estado
        self.active = True

    def predict(self):
        """Predice la siguiente posición"""
        predicted_center = self.kalman.predict()
        return self._center_to_bbox(predicted_center, self.bbox)

    def update(self, bbox: Tuple[int, int, int, int], frame_id: int):
        """Actualiza el track con una nueva detección mejorada"""
        self.bbox = bbox
        center = self._get_center(bbox)

        # Actualizar Kalman
        self.kalman.update(np.array(center))

        # Actualizar historial
        self.positions.append(center)
        self.bboxes.append(bbox)

        # Calcular velocidad y suavizar
        if len(self.positions) > 1:
            prev_center = self.positions[-2]
            velocity = (center[0] - prev_center[0], center[1] - prev_center[1])
            self.velocity_smoothing.append(velocity)
            
            # Suavizar velocidad usando media móvil
            if len(self.velocity_smoothing) > 0:
                avg_vx = sum(v[0] for v in self.velocity_smoothing) / len(self.velocity_smoothing)
                avg_vy = sum(v[1] for v in self.velocity_smoothing) / len(self.velocity_smoothing)
                self.predicted_velocity = (avg_vx, avg_vy)

        # Validar movimiento
        self._validate_movement(center)

        # Actualizar metadatos
        self.last_frame = frame_id
        self.frames_since_update = 0
        self.hits += 1

    def _validate_movement(self, center: Tuple[float, float]):
        """Valida si el vehículo se está moviendo realmente"""
        if len(self.positions) < 3:
            return
            
        # Calcular distancia desde la posición anterior
        prev_center = self.positions[-2]
        distance = np.sqrt((center[0] - prev_center[0])**2 + (center[1] - prev_center[1])**2)
        
        # Si la distancia es muy pequeña, incrementar contador de frames estacionarios
        if distance < 5.0:  # Menos de 5 píxeles de movimiento
            self.stationary_frames += 1
        else:
            self.stationary_frames = 0

    def mark_missed(self):
        """Marca el track como no detectado en este frame mejorado"""
        self.frames_since_update += 1

        # Aumentar max_age según FPS y velocidad de vehiculos
        max_age = min(15, 5 + int(len(self.positions) / 10))  # Dinámico basado en historial
        
        # Si el vehículo está estacionario por mucho tiempo, desactivar
        if self.stationary_frames > self.max_stationary_frames:
            self.active = False
        elif self.frames_since_update > max_age:
            self.active = False

    def calculate_speed(self, fps: int, pixels_per_meter: float = 10.0) -> float:
        """
        Calcula la velocidad actual del vehículo

        Args:
            fps: Frames por segundo del video
            pixels_per_meter: Factor de conversión

        Returns:
            Velocidad en km/h
        """
        if len(self.positions) < 2:
            return 0.0

        # Calcular distancia entre últimas posiciones
        recent_positions = list(self.positions)[-10:]  # Últimas 10 posiciones

        total_distance = 0
        for i in range(1, len(recent_positions)):
            p1 = recent_positions[i-1]
            p2 = recent_positions[i]
            dist = np.sqrt((p2[0] - p1[0])**2 + (p2[1] - p1[1])**2)
            total_distance += dist

        # Tiempo transcurrido
        time_seconds = (len(recent_positions) - 1) / fps

        if time_seconds == 0:
            return 0.0

        # Velocidad
        distance_meters = total_distance / pixels_per_meter
        speed_ms = distance_meters / time_seconds
        speed_kmh = speed_ms * 3.6

        # Guardar velocidad
        self.speeds.append(speed_kmh)

        return max(0, speed_kmh)

    def get_average_speed(self) -> float:
        """Obtiene la velocidad promedio"""
        if not self.speeds:
            return 0.0
        return np.mean(self.speeds)

    def compare_features(self, detection: Dict) -> float:
        """
        Compara características del track con una detección para re-identificación
        
        Args:
            detection: Diccionario con información de la detección
            
        Returns:
            Puntuación de similitud (0-1, donde 1 es idéntico)
        """
        score = 0.0
        
        # Comparar área del bbox
        det_bbox = detection['bbox']
        x1, y1, x2, y2 = det_bbox
        det_area = (x2 - x1) * (y2 - y1)
        
        if self.bbox_area > 0:
            area_ratio = min(self.bbox_area, det_area) / max(self.bbox_area, det_area)
            score += area_ratio * 0.3
        
        # Comparar color
        det_color = detection.get('color', 'desconocido')
        if self.color and det_color != 'desconocido':
            if self.color == det_color:
                score += 0.4
            elif self.color in det_color or det_color in self.color:  # Colores similares
                score += 0.2
        
        # Comparar aspecto ratio
        det_aspect = (x2 - x1) / (y2 - y1) if (y2 - y1) > 0 else 1.0
        aspect_diff = abs(self.aspect_ratio - det_aspect) / max(self.aspect_ratio, det_aspect)
        score += (1 - min(aspect_diff, 1.0)) * 0.2
        
        # Comparar placa
        det_plate = detection.get('plate', None)
        if self.plate and det_plate:
            if self.plate == det_plate:
                score += 0.1
        
        return min(score, 1.0)

    def _get_center(self, bbox: Tuple[int, int, int, int]) -> Tuple[float, float]:
        """Obtiene el centro del bbox"""
        x1, y1, x2, y2 = bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    def _center_to_bbox(self, center: np.ndarray, reference_bbox: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
        """Convierte centro a bbox usando tamaño de referencia"""
        x1, y1, x2, y2 = reference_bbox
        width = x2 - x1
        height = y2 - y1

        cx, cy = center
        new_x1 = int(cx - width / 2)
        new_y1 = int(cy - height / 2)
        new_x2 = int(cx + width / 2)
        new_y2 = int(cy + height / 2)

        return (new_x1, new_y1, new_x2, new_y2)


class VehicleTracker:
    """Sistema de seguimiento de vehiculos usando SORT"""

    def __init__(self, max_age: int = 10, iou_threshold: float = 0.3):
        """
        Inicializa el tracker mejorado

        Args:
            max_age: Número máximo de frames sin detección antes de eliminar
            iou_threshold: Umbral de IoU para asociación
        """
        self.max_age = max_age
        self.iou_threshold = iou_threshold

        self.tracks: List[Track] = []
        self.frame_count = 0

        # Estadísticas
        self.total_vehicles = 0
        self.active_vehicles = 0
        
        # Buffer temporal para validación
        self.temp_buffer = deque(maxlen=10)

    def update(self, detections: List[Dict], frame_id: int = None) -> List[Track]:
        """
        Actualiza el tracker con nuevas detecciones

        Args:
            detections: Lista de detecciones del frame actual
            frame_id: ID del frame (opcional)

        Returns:
            Lista de tracks activos
        """
        self.frame_count += 1
        if frame_id is None:
            frame_id = self.frame_count

        # Predecir nuevas posiciones para tracks existentes
        for track in self.tracks:
            if track.active:
                track.predict()

        # Ajustar umbral IoU dinámicamente
        dynamic_iou_threshold = min(0.7, 0.3 + 0.1 * len([t for t in self.tracks if t.active]) / 10)
        
        # Asociar detecciones con tracks existentes
        if len(detections) > 0 and len(self.tracks) > 0:
            matched, unmatched_dets, unmatched_tracks = self._associate_dynamic(detections, dynamic_iou_threshold)

            # Actualizar tracks asociados
            for det_idx, track_idx in matched:
                detection = detections[det_idx]
                self.tracks[track_idx].update(detection['bbox'], frame_id)

                # Actualizar información adicional
                if 'color' in detection:
                    self.tracks[track_idx].color = detection['color']
                if 'plate' in detection:
                    self.tracks[track_idx].plate = detection['plate']
                if 'class_name' in detection:
                    self.tracks[track_idx].vehicle_class = detection['class_name']

            # Marcar tracks no asociados
            for track_idx in unmatched_tracks:
                self.tracks[track_idx].mark_missed()

            # Crear nuevos tracks para detecciones no asociadas (con filtro de duplicados)
            for det_idx in unmatched_dets:
                detection = detections[det_idx]
                
                # Verificar si no es un duplicado de un track existente
                if not self._is_duplicate_detection(detection):
                    new_track = Track(detection['bbox'], frame_id)

                    if 'color' in detection:
                        new_track.color = detection['color']
                    if 'plate' in detection:
                        new_track.plate = detection['plate']
                    if 'class_name' in detection:
                        new_track.vehicle_class = detection['class_name']

                    self.tracks.append(new_track)
                    self.total_vehicles += 1

        elif len(detections) > 0:
            # No hay tracks, crear todos nuevos
            for detection in detections:
                new_track = Track(detection['bbox'], frame_id)

                if 'color' in detection:
                    new_track.color = detection['color']
                if 'plate' in detection:
                    new_track.plate = detection['plate']
                if 'class_name' in detection:
                    new_track.vehicle_class = detection['class_name']

                self.tracks.append(new_track)
                self.total_vehicles += 1

        else:
            # No hay detecciones, marcar todos como missed
            for track in self.tracks:
                if track.active:
                    track.mark_missed()

        # Eliminar tracks inactivos antiguos
        self.tracks = [t for t in self.tracks if t.active or t.frames_since_update < self.max_age]

        # Actualizar contador de vehiculos activos
        self.active_vehicles = sum(1 for t in self.tracks if t.active)

        return [t for t in self.tracks if t.active]

    def _associate(self, detections: List[Dict]) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        """
        Asocia detecciones con tracks usando IoU

        Returns:
            (matched, unmatched_detections, unmatched_tracks)
        """
        if len(self.tracks) == 0:
            return [], list(range(len(detections))), []

        active_tracks = [t for t in self.tracks if t.active]

        if len(active_tracks) == 0:
            return [], list(range(len(detections))), []

        # Calcular matriz de costos (1 - IoU)
        cost_matrix = np.zeros((len(detections), len(active_tracks)))

        for d, detection in enumerate(detections):
            for t, track in enumerate(active_tracks):
                iou = self._calculate_iou(detection['bbox'], track.bbox)
                cost_matrix[d, t] = 1 - iou

        # Resolver asignación usando algoritmo húngaro
        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        # Filtrar matches con IoU bajo
        matched = []
        unmatched_dets = list(range(len(detections)))
        unmatched_tracks = list(range(len(active_tracks)))

        for d, t in zip(row_ind, col_ind):
            iou = 1 - cost_matrix[d, t]
            if iou >= self.iou_threshold:
                matched.append((d, self.tracks.index(active_tracks[t])))
                unmatched_dets.remove(d)
                unmatched_tracks.remove(t)

        # Convertir índices de tracks activos a índices globales
        unmatched_tracks = [self.tracks.index(active_tracks[i]) for i in unmatched_tracks]

        return matched, unmatched_dets, unmatched_tracks

    def _calculate_iou(self, bbox1: Tuple[int, int, int, int], bbox2: Tuple[int, int, int, int]) -> float:
        """Calcula IoU entre dos bounding boxes"""
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2

        # Intersección
        xi1 = max(x1_1, x1_2)
        yi1 = max(y1_1, y1_2)
        xi2 = min(x2_1, x2_2)
        yi2 = min(y2_1, y2_2)

        inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)

        # Áreas
        box1_area = (x2_1 - x1_1) * (y2_1 - y1_1)
        box2_area = (x2_2 - x1_2) * (y2_2 - y1_2)

        # Unión
        union_area = box1_area + box2_area - inter_area

        return inter_area / union_area if union_area > 0 else 0

    def _associate_dynamic(self, detections: List[Dict], iou_threshold: float) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        """
        Asociación dinámica mejorada con re-identificación por características
        
        Args:
            detections: Lista de detecciones
            iou_threshold: Umbral de IoU dinámico
            
        Returns:
            Tupla con (matched, unmatched_dets, unmatched_tracks)
        """
        if not self.tracks or not detections:
            return [], list(range(len(detections))), list(range(len(self.tracks)))

        # Matriz de costos
        cost_matrix = np.zeros((len(detections), len(self.tracks)))
        
        for i, detection in enumerate(detections):
            for j, track in enumerate(self.tracks):
                if not track.active:
                    cost_matrix[i, j] = 1.0
                    continue
                    
                # Calcular IoU
                iou = self._calculate_iou(detection['bbox'], track.bbox)
                
                # Calcular similitud de características
                feature_similarity = track.compare_features(detection)
                
                # Costo combinado (menor es mejor)
                cost = 1.0 - (0.7 * iou + 0.3 * feature_similarity)
                cost_matrix[i, j] = cost

        # Asignación óptima
        det_indices, track_indices = linear_sum_assignment(cost_matrix)
        
        # Filtrar por umbral
        matched = []
        for det_idx, track_idx in zip(det_indices, track_indices):
            if cost_matrix[det_idx, track_idx] < (1.0 - iou_threshold):
                matched.append((det_idx, track_idx))

        # Encontrar no asociados
        matched_dets = set(det_idx for det_idx, _ in matched)
        matched_tracks = set(track_idx for _, track_idx in matched)
        
        unmatched_dets = [i for i in range(len(detections)) if i not in matched_dets]
        unmatched_tracks = [i for i in range(len(self.tracks)) if i not in matched_tracks]

        return matched, unmatched_dets, unmatched_tracks

    def _is_duplicate_detection(self, detection: Dict) -> bool:
        """
        Verifica si una detección es un duplicado de un track existente
        
        Args:
            detection: Detección a verificar
            
        Returns:
            True si es duplicado, False en caso contrario
        """
        for track in self.tracks:
            if not track.active:
                continue
                
            # Verificar IoU
            iou = self._calculate_iou(detection['bbox'], track.bbox)
            if iou > 0.3:
                return True
                
            # Verificar características similares
            feature_score = track.compare_features(detection)
            if feature_score > 0.7:
                return True
                
        return False

    def get_statistics(self) -> Dict:
        """Obtiene estadísticas del tracker"""
        return {
            'total_vehicles': self.total_vehicles,
            'active_vehicles': self.active_vehicles,
            'total_tracks': len(self.tracks),
            'frames_processed': self.frame_count
        }

    def get_vehicle_info(self, track_id: int) -> Optional[Dict]:
        """Obtiene información de un vehículo específico"""
        for track in self.tracks:
            if track.id == track_id:
                return {
                    'id': track.id,
                    'bbox': track.bbox,
                    'color': track.color,
                    'plate': track.plate,
                    'class': track.vehicle_class,
                    'speed': track.get_average_speed(),
                    'frames_tracked': track.hits,
                    'first_frame': track.first_frame,
                    'last_frame': track.last_frame
                }
        return None

    def reset(self):
        """Reinicia el tracker"""
        self.tracks = []
        self.frame_count = 0
        self.total_vehicles = 0
        self.active_vehicles = 0
        Track._id_counter = 0