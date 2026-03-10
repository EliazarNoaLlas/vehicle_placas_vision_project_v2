"""
Módulo de detección de vehiculos usando YOLOv8
"""

import cv2
from ultralytics import YOLO
import numpy as np
from typing import List, Tuple, Dict
from pathlib import Path


class VehicleDetector:
    """Detector de vehiculos basado en YOLOv8"""

    # Clases de vehiculos en COCO dataset
    VEHICLE_CLASSES = {
        2: 'car',
        3: 'motorcycle',
        5: 'bus',
        7: 'truck'
    }

    def __init__(self, model_path: str = "yolov8n.pt", confidence: float = 0.4):
        """
        Inicializa el detector mejorado

        Args:
            model_path: Ruta al modelo YOLO
            confidence: Umbral de confianza mínimo
        """
        self.confidence = confidence
        self.model_path = Path(model_path)

        # Cargar modelo
        try:
            print(f"🔄 Cargando modelo YOLO: {model_path}")
            self.model = YOLO(model_path)
            print(f"✅ Modelo cargado exitosamente")
        except Exception as e:
            print(f"❌ Error al cargar modelo: {e}")
            print(f"💡 Descargando modelo YOLOv8n por defecto...")
            self.model = YOLO("yolov8n.pt")

        # Estadísticas
        self.total_detections = 0
        
        # Parámetros dinámicos
        self.base_confidence = confidence
        self.nms_threshold = 0.3  # NMS optimizado
        self.detection_history = []  # Historial de detecciones para análisis
        
        # Contadores para ajuste dinámico
        self.frame_count = 0
        self.low_detection_frames = 0

    def detect(self, frame: np.ndarray) -> List[Dict]:
        """
        Detecta vehiculos en un frame con mejoras dinámicas

        Args:
            frame: Frame de entrada (BGR)

        Returns:
            Lista de detecciones mejoradas
        """
        self.frame_count += 1
        
        # Ajustar umbral de confianza dinámicamente
        dynamic_confidence = self._calculate_dynamic_confidence()
        
        # Realizar detección con umbral dinámico
        results = self.model(frame, conf=dynamic_confidence, verbose=False)

        detections = []

        for result in results:
            boxes = result.boxes

            for box in boxes:
                # Obtener datos del box
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])

                # Filtrar solo vehiculos
                if cls_id in self.VEHICLE_CLASSES:
                    detection = {
                        'bbox': (int(x1), int(y1), int(x2), int(y2)),
                        'confidence': conf,
                        'class_id': cls_id,
                        'class_name': self.VEHICLE_CLASSES[cls_id]
                    }
                    detections.append(detection)
                    self.total_detections += 1

        # Aplicar NMS optimizado
        detections = self._apply_optimized_nms(detections)
        
        # Actualizar historial y contadores
        self._update_detection_history(len(detections))

        return detections

    def _calculate_dynamic_confidence(self) -> float:
        """
        Calcula umbral de confianza dinámico basado en historial de detecciones
        
        Returns:
            Umbral de confianza ajustado
        """
        # Si hay pocas detecciones recientes, bajar el umbral
        if self.low_detection_frames > 5:
            return max(self.base_confidence * 0.5, 0.25)
        
        # Si hay muchas detecciones, subir el umbral para evitar falsos positivos
        if len(self.detection_history) > 10:
            avg_detections = sum(self.detection_history[-10:]) / 10
            if avg_detections > 10:  # Muchas detecciones
                return min(self.base_confidence * 1.2, 0.8)
        
        return self.base_confidence

    def _apply_optimized_nms(self, detections: List[Dict]) -> List[Dict]:
        """
        Aplica NMS optimizado para eliminar duplicados
        
        Args:
            detections: Lista de detecciones
            
        Returns:
            Lista de detecciones filtradas
        """
        if len(detections) <= 1:
            return detections
            
        # Ordenar por confianza
        detections.sort(key=lambda x: x['confidence'], reverse=True)
        
        filtered_detections = []
        
        for i, det in enumerate(detections):
            is_duplicate = False
            
            for j, existing_det in enumerate(filtered_detections):
                # Calcular IoU
                iou = self._calculate_iou(det['bbox'], existing_det['bbox'])
                
                if iou > self.nms_threshold:
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                filtered_detections.append(det)
        
        return filtered_detections

    def _update_detection_history(self, num_detections: int):
        """
        Actualiza el historial de detecciones para ajuste dinámico
        
        Args:
            num_detections: Número de detecciones en el frame actual
        """
        self.detection_history.append(num_detections)
        
        # Mantener solo los últimos 30 frames
        if len(self.detection_history) > 30:
            self.detection_history.pop(0)
        
        # Contar frames con pocas detecciones
        if num_detections < 2:
            self.low_detection_frames += 1
        else:
            self.low_detection_frames = 0

    def _calculate_iou(self, bbox1: Tuple[int, int, int, int], bbox2: Tuple[int, int, int, int]) -> float:
        """
        Calcula IoU entre dos bounding boxes
        
        Args:
            bbox1: Primer bbox (x1, y1, x2, y2)
            bbox2: Segundo bbox (x1, y1, x2, y2)
            
        Returns:
            Valor de IoU
        """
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

    def detect_batch(self, frames: List[np.ndarray]) -> List[List[Dict]]:
        """
        Detecta vehiculos en múltiples frames (procesamiento por lotes mejorado)

        Args:
            frames: Lista de frames

        Returns:
            Lista de listas de detecciones
        """
        # Usar umbral dinámico para batch processing
        dynamic_confidence = self._calculate_dynamic_confidence()
        
        results = self.model(frames, conf=dynamic_confidence, verbose=False)

        batch_detections = []

        for i, result in enumerate(results):
            frame_detections = []
            boxes = result.boxes

            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])

                if cls_id in self.VEHICLE_CLASSES:
                    detection = {
                        'bbox': (int(x1), int(y1), int(x2), int(y2)),
                        'confidence': conf,
                        'class_id': cls_id,
                        'class_name': self.VEHICLE_CLASSES[cls_id]
                    }
                    frame_detections.append(detection)
                    self.total_detections += 1

            # Aplicar NMS optimizado a cada frame
            frame_detections = self._apply_optimized_nms(frame_detections)
            batch_detections.append(frame_detections)
            
            # Actualizar historial
            self._update_detection_history(len(frame_detections))

        return batch_detections

    def get_detection_statistics(self) -> Dict:
        """
        Obtiene estadísticas del detector
        
        Returns:
            Diccionario con estadísticas
        """
        avg_detections = 0
        if len(self.detection_history) > 0:
            avg_detections = sum(self.detection_history) / len(self.detection_history)
        
        return {
            'total_detections': self.total_detections,
            'frames_processed': self.frame_count,
            'average_detections_per_frame': avg_detections,
            'current_confidence_threshold': self._calculate_dynamic_confidence(),
            'low_detection_frames': self.low_detection_frames,
            'detection_history_length': len(self.detection_history)
        }

    def reset_statistics(self):
        """Reinicia las estadísticas del detector"""
        self.total_detections = 0
        self.frame_count = 0
        self.low_detection_frames = 0
        self.detection_history = []

    def get_statistics(self) -> Dict:
        """
        Obtiene estadísticas del detector

        Returns:
            Diccionario con estadísticas
        """
        return {
            'total_detections': self.total_detections,
            'model': str(self.model_path),
            'confidence_threshold': self.confidence
        }


class PlateDetector:
    """Detector especializado en placas vehiculares"""

    def __init__(self, model_path: str = "yolov8n.pt", confidence: float = 0.3):
        """
        Inicializa el detector de placas

        Args:
            model_path: Ruta al modelo YOLO entrenado en placas
            confidence: Umbral de confianza
        """
        self.confidence = confidence

        try:
            self.model = YOLO(model_path)
            print(f"✅ Modelo de placas cargado: {model_path}")
        except Exception as e:
            print(f"⚠️  Advertencia: No se pudo cargar modelo de placas específico")
            print(f"   Se usará detección basada en región de vehículo")
            self.model = None

    def detect_plate_in_vehicle(self,
                                frame: np.ndarray,
                                vehicle_bbox: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
        """
        Detecta la placa dentro de un vehículo con mejoras

        Args:
            frame: Frame completo
            vehicle_bbox: Bounding box del vehículo (x1, y1, x2, y2)

        Returns:
            Bounding box de la placa (x1, y1, x2, y2) o None
        """
        x1, y1, x2, y2 = vehicle_bbox

        # Recortar región del vehículo
        vehicle_crop = frame[y1:y2, x1:x2]

        if self.model is not None:
            # Usar modelo especializado
            results = self.model(vehicle_crop, conf=self.confidence, verbose=False)

            for result in results:
                boxes = result.boxes
                if len(boxes) > 0:
                    # Tomar la primera detección (más confiable)
                    box = boxes[0]
                    px1, py1, px2, py2 = box.xyxy[0].cpu().numpy()

                    # Convertir coordenadas relativas a absolutas
                    abs_x1 = int(x1 + px1)
                    abs_y1 = int(y1 + py1)
                    abs_x2 = int(x1 + px2)
                    abs_y2 = int(y1 + py2)

                    return (abs_x1, abs_y1, abs_x2, abs_y2)

        # Método heurístico mejorado con múltiples regiones de búsqueda
        vehicle_height = y2 - y1
        vehicle_width = x2 - x1

        # Intentar múltiples regiones de búsqueda
        search_regions = [
            # Región 1: Parte inferior central (más común)
            {
                'x1': int(x1 + vehicle_width * 0.15),
                'x2': int(x1 + vehicle_width * 0.85),
                'y1': int(y2 - vehicle_height * 0.4),
                'y2': y2
            },
            # Región 2: Parte inferior más amplia
            {
                'x1': int(x1 + vehicle_width * 0.1),
                'x2': int(x1 + vehicle_width * 0.9),
                'y1': int(y2 - vehicle_height * 0.5),
                'y2': y2
            },
            # Región 3: Centro del vehículo (para placas frontales)
            {
                'x1': int(x1 + vehicle_width * 0.2),
                'x2': int(x1 + vehicle_width * 0.8),
                'y1': int(y1 + vehicle_height * 0.3),
                'y2': int(y1 + vehicle_height * 0.7)
            }
        ]

        # Buscar en cada región
        for region in search_regions:
            plate_x1, plate_x2 = region['x1'], region['x2']
            plate_y1, plate_y2 = region['y1'], region['y2']

            # Validar que la región sea válida
            if plate_x1 >= plate_x2 or plate_y1 >= plate_y2:
                continue

            # Verificar si la región tiene características de placa
            if self._has_plate_characteristics(frame, (plate_x1, plate_y1, plate_x2, plate_y2)):
                return (plate_x1, plate_y1, plate_x2, plate_y2)

        # Si no se encuentra nada, usar la primera región por defecto
        plate_x1 = int(x1 + vehicle_width * 0.15)
        plate_x2 = int(x1 + vehicle_width * 0.85)
        plate_y1 = int(y2 - vehicle_height * 0.4)
        plate_y2 = y2

        # Validar que la región sea válida
        if plate_x1 >= plate_x2 or plate_y1 >= plate_y2:
            return None

        return (plate_x1, plate_y1, plate_x2, plate_y2)

    def _has_plate_characteristics(self, frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> bool:
        """
        Verifica si una región tiene características de placa

        Args:
            frame: Frame completo
            bbox: Bounding box de la región

        Returns:
            True si tiene características de placa
        """
        x1, y1, x2, y2 = bbox
        
        # Recortar región
        region = frame[y1:y2, x1:x2]
        
        if region.size == 0:
            return False

        # Convertir a escala de grises
        gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
        
        # Verificar contraste (placas suelen tener buen contraste)
        contrast = np.std(gray)
        if contrast < 30:  # Contraste muy bajo
            return False

        # Verificar bordes (placas suelen tener bordes definidos)
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size
        
        if edge_density < 0.05:  # Muy pocos bordes
            return False

        # Verificar forma rectangular (placas son rectangulares)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            # Encontrar el contorno más grande
            largest_contour = max(contours, key=cv2.contourArea)
            
            # Verificar si es aproximadamente rectangular
            epsilon = 0.02 * cv2.arcLength(largest_contour, True)
            approx = cv2.approxPolyDP(largest_contour, epsilon, True)
            
            # Debería tener 4 vértices (rectángulo)
            if len(approx) >= 4:
                return True

        return False