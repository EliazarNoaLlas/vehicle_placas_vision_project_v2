"""
Aplicación principal del sistema de análisis vehicular
"""

import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional
from tqdm import tqdm
import time

# Imports de módulos propios
import sys

sys.path.append(str(Path(__file__).parent))

from utils.video_utils import VideoProcessor, VideoWriter
from utils.draw_utils import draw_bbox, draw_info_panel, Colors
from utils.math_utils import calculate_flow_rate
from detection.vehicle_detector import VehicleDetector, PlateDetector
from detection.color_detector import ColorDetector
from detection.plate_detector import PlateOCR
from tracking.tracker import VehicleTracker


class TrafficAnalysisSystem:
    """Sistema completo de análisis de tráfico vehicular"""

    def __init__(self,
                 video_path: str,
                 output_dir: str = "data/output",
                 save_video: bool = True,
                 save_csv: bool = True):
        """
        Inicializa el sistema

        Args:
            video_path: Ruta al video de entrada
            output_dir: Directorio de salida
            save_video: Si guardar video procesado
            save_csv: Si guardar resultados en CSV
        """
        self.video_path = Path(video_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.save_video = save_video
        self.save_csv = save_csv

        # Inicializar componentes
        print("\n" + "=" * 60)
        print("🚗 SISTEMA DE ANÁLISIS DE TRÁFICO VEHICULAR")
        print("=" * 60 + "\n")

        print("📦 Inicializando componentes...")

        # Video
        self.video = VideoProcessor(str(video_path))

        # Detectores mejorados
        self.vehicle_detector = VehicleDetector(confidence=0.4)
        self.color_detector = ColorDetector(sample_region='center')
        self.plate_detector = PlateDetector()
        self.plate_ocr = PlateOCR(languages=['es', 'en'])

        # Tracker mejorado
        self.tracker = VehicleTracker(max_age=10, iou_threshold=0.3)

        # Resultados y validación
        self.results = []
        self.frame_count = 0
        
        # Sistema de validación de vehiculos únicos
        self.counted_vehicle_ids = set()
        self.vehicle_validation_buffer = {}  # Buffer temporal para validación
        self.min_track_frames = 3  # Mínimo de frames para considerar un vehículo válido

        print("\n✅ Sistema inicializado correctamente\n")

    def process_video(self,
                      display: bool = False,
                      max_frames: Optional[int] = None) -> pd.DataFrame:
        """
        Procesa el video completo

        Args:
            display: Si mostrar video en tiempo real
            max_frames: Número máximo de frames a procesar (None = todos)

        Returns:
            DataFrame con resultados
        """
        print("🎬 Procesando video...")

        # Video writer si se va a guardar
        video_writer = None
        if self.save_video:
            output_video_path = self.output_dir / f"{self.video_path.stem}_processed.mp4"
            video_writer = VideoWriter(
                str(output_video_path),
                self.video.fps,
                self.video.width,
                self.video.height
            )

        # Calcular total de frames a procesar
        total_frames = self.video.total_frames
        if max_frames:
            total_frames = min(total_frames, max_frames)

        # Barra de progreso
        pbar = tqdm(total=total_frames, desc="Procesando frames")

        # Variables de tiempo
        start_time = time.time()
        processing_times = []

        try:
            while True:
                frame_start = time.time()

                # Leer frame
                success, frame = self.video.read_frame()

                if not success:
                    break

                self.frame_count += 1

                # Límite de frames
                if max_frames and self.frame_count > max_frames:
                    break

                # Procesar frame
                processed_frame = self.process_frame(frame)

                # Guardar video
                if video_writer:
                    video_writer.write(processed_frame)

                # Mostrar si es necesario
                if display:
                    cv2.imshow('Traffic Analysis', processed_frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break

                # Actualizar progreso
                frame_time = time.time() - frame_start
                processing_times.append(frame_time)

                fps = 1 / frame_time if frame_time > 0 else 0
                pbar.set_postfix({
                    'FPS': f'{fps:.1f}',
                    'vehiculos': self.tracker.total_vehicles
                })
                pbar.update(1)

        finally:
            pbar.close()

            # Limpiar recursos
            self.video.release()
            if video_writer:
                video_writer.release()
            if display:
                cv2.destroyAllWindows()

        # Estadísticas finales
        total_time = time.time() - start_time
        avg_fps = len(processing_times) / total_time if total_time > 0 else 0

        print(f"\n✅ Procesamiento completado")
        print(f"   ⏱️  Tiempo total: {total_time:.2f}s")
        print(f"   🎬 FPS promedio: {avg_fps:.2f}")
        print(f"   🚗 vehiculos detectados: {self.tracker.total_vehicles}")

        # Guardar resultados
        df_results = self.save_results()

        return df_results

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Procesa un frame individual

        Args:
            frame: Frame BGR

        Returns:
            Frame procesado con visualizaciones
        """
        # 1. Detectar vehiculos
        detections = self.vehicle_detector.detect(frame)

        # 2. Detectar color y placas
        for detection in detections:
            bbox = detection['bbox']

            # Color
            color = self.color_detector.detect_color(frame, bbox)
            detection['color'] = color

            # Placa (solo cada 5 frames para mejorar velocidad)
            if self.frame_count % 5 == 0:
                plate_bbox = self.plate_detector.detect_plate_in_vehicle(frame, bbox)
                if plate_bbox:
                    plate_text = self.plate_ocr.read_plate(frame, plate_bbox)
                    detection['plate'] = plate_text
                    detection['plate_valid'] = plate_text is not None
                else:
                    detection['plate'] = None
                    detection['plate_valid'] = False
            else:
                detection['plate'] = None
                detection['plate_valid'] = False

        # 3. Actualizar tracker
        active_tracks = self.tracker.update(detections, self.frame_count)

        # 4. Validar y procesar tracks únicos
        for track in active_tracks:
            # Validar que el track sea suficientemente estable
            if track.hits >= self.min_track_frames:
                speed = track.calculate_speed(self.video.fps, pixels_per_meter=10.0)

                # Validar vehículo único antes de guardar
                if self._validate_unique_vehicle(track):
                    # Guardar información del vehículo
                    vehicle_info = {
                        'frame': self.frame_count,
                        'vehicle_id': track.id,
                        'bbox': track.bbox,
                        'color': track.color,
                        'plate': track.plate,
                        'plate_valid': getattr(track, 'plate_valid', False),
                        'class': track.vehicle_class,
                        'speed_kmh': speed,
                        'timestamp': self.video.get_current_time(),
                        'track_hits': track.hits,
                        'frames_since_update': track.frames_since_update
                    }
                    self.results.append(vehicle_info)
                    
                    # Marcar como contado
                    self.counted_vehicle_ids.add(track.id)

        # 5. Visualizar
        frame_viz = self.visualize_frame(frame, active_tracks)

        return frame_viz

    def visualize_frame(self, frame: np.ndarray, tracks: List) -> np.ndarray:
        """
        Visualiza detecciones y tracking en el frame

        Args:
            frame: Frame original
            tracks: Lista de tracks activos

        Returns:
            Frame con visualizaciones
        """
        viz_frame = frame.copy()

        # Dibujar cada vehículo
        for track in tracks:
            bbox = track.bbox

            # Color del box según velocidad
            speed = track.get_average_speed()
            if speed < 30:
                box_color = Colors.GREEN
            elif speed < 60:
                box_color = Colors.YELLOW
            else:
                box_color = Colors.RED

            # Label
            label_parts = [f"ID:{track.id}"]

            if track.vehicle_class:
                label_parts.append(track.vehicle_class)

            if track.color:
                label_parts.append(track.color)

            if speed > 0:
                label_parts.append(f"{speed:.0f}km/h")

            if track.plate:
                label_parts.append(f"Placa: {track.plate}")

            label = " | ".join(label_parts)

            # Dibujar bbox
            viz_frame = draw_bbox(viz_frame, bbox, label, box_color, 2)

            # Dibujar trayectoria
            if len(track.positions) > 1:
                points = list(track.positions)
                for i in range(1, len(points)):
                    pt1 = tuple(map(int, points[i - 1]))
                    pt2 = tuple(map(int, points[i]))
                    cv2.line(viz_frame, pt1, pt2, box_color, 2)

        # Panel de información
        current_time = self.video.get_current_time()
        time_minutes = current_time / 60.0

        flow_rate = calculate_flow_rate(
            self.tracker.total_vehicles,
            time_minutes if time_minutes > 0 else 1.0
        )

        info = {
            'Frame': f'{self.frame_count}/{self.video.total_frames}',
            'Tiempo': f'{current_time:.1f}s',
            'vehiculos Totales': self.tracker.total_vehicles,
            'Activos': self.tracker.active_vehicles,
            'Flujo': f'{flow_rate:.1f} veh/min'
        }

        viz_frame = draw_info_panel(viz_frame, info, position='top-left')

        return viz_frame

    def _validate_unique_vehicle(self, track) -> bool:
        """
        Valida si un vehículo es único y no ha sido contado previamente

        Args:
            track: Track del vehículo a validar

        Returns:
            True si es un vehículo único válido, False en caso contrario
        """
        # Si ya fue contado, no contar de nuevo
        if track.id in self.counted_vehicle_ids:
            return False

        # Validar que el track tenga suficiente estabilidad
        if track.hits < self.min_track_frames:
            return False

        # Validar que no esté estacionario por mucho tiempo
        if hasattr(track, 'stationary_frames') and track.stationary_frames > 10:
            return False

        # Validar que tenga movimiento significativo
        if len(track.positions) >= 2:
            # Calcular distancia total recorrida
            total_distance = 0
            for i in range(1, len(track.positions)):
                prev_pos = track.positions[i-1]
                curr_pos = track.positions[i]
                distance = np.sqrt((curr_pos[0] - prev_pos[0])**2 + (curr_pos[1] - prev_pos[1])**2)
                total_distance += distance

            # Si no se ha movido lo suficiente, no contar
            if total_distance < 20:  # Menos de 20 píxeles de movimiento
                return False

        # Validar que no sea un duplicado en el buffer temporal
        for buffered_id, buffered_track in self.vehicle_validation_buffer.items():
            if self._tracks_are_similar(track, buffered_track):
                return False

        # Agregar al buffer temporal para validación futura
        self.vehicle_validation_buffer[track.id] = track

        # Limpiar buffer temporal (mantener solo últimos 50 vehiculos)
        if len(self.vehicle_validation_buffer) > 50:
            oldest_id = min(self.vehicle_validation_buffer.keys())
            del self.vehicle_validation_buffer[oldest_id]

        return True

    def _tracks_are_similar(self, track1, track2) -> bool:
        """
        Compara si dos tracks son similares (posible duplicado)

        Args:
            track1: Primer track
            track2: Segundo track

        Returns:
            True si son similares, False en caso contrario
        """
        # Comparar color
        if track1.color and track2.color and track1.color == track2.color:
            # Comparar área del bbox
            area1 = (track1.bbox[2] - track1.bbox[0]) * (track1.bbox[3] - track1.bbox[1])
            area2 = (track2.bbox[2] - track2.bbox[0]) * (track2.bbox[3] - track2.bbox[1])

            area_ratio = min(area1, area2) / max(area1, area2)
            if area_ratio > 0.8:  # Áreas muy similares
                return True

        # Comparar placas
        if track1.plate and track2.plate and track1.plate == track2.plate:
            return True

        return False

    def save_results(self) -> pd.DataFrame:
        """
        Guarda los resultados en CSV

        Returns:
            DataFrame con resultados
        """
        if not self.results:
            print("⚠️  No hay resultados para guardar")
            return pd.DataFrame()

        # Convertir a DataFrame
        df = pd.DataFrame(self.results)

        if self.save_csv:
            csv_path = self.output_dir / f"{self.video_path.stem}_results.csv"
            df.to_csv(csv_path, index=False)
            print(f"\n💾 Resultados guardados: {csv_path}")

        # Generar resumen
        self.generate_summary(df)

        return df

    def generate_summary(self, df: pd.DataFrame):
        """
        Genera resumen estadístico

        Args:
            df: DataFrame con resultados
        """
        print("\n" + "=" * 60)
        print("📊 RESUMEN ESTADÍSTICO")
        print("=" * 60)

        # vehiculos únicos
        unique_vehicles = df['vehicle_id'].nunique()
        print(f"\n🚗 Total de vehiculos detectados: {unique_vehicles}")

        # Velocidad promedio (por vehículo único)
        speeds_per_vehicle = df[df['speed_kmh'] > 0].groupby('vehicle_id')['speed_kmh'].mean()
        if len(speeds_per_vehicle) > 0:
            print(f"🏎️  Velocidad promedio: {speeds_per_vehicle.mean():.2f} km/h")
            print(f"   Velocidad máxima: {speeds_per_vehicle.max():.2f} km/h")
            print(f"   Velocidad mínima: {speeds_per_vehicle.min():.2f} km/h")

        # Distribución por color (vehiculos únicos)
        colors_unique = df.dropna(subset=['color']).groupby('vehicle_id')['color'].first().value_counts()
        if len(colors_unique) > 0:
            print(f"\n🎨 Colores más comunes:")
            for color, count in colors_unique.head(5).items():
                print(f"   - {color}: {count}")

        # Placas detectadas (vehiculos únicos con placas)
        plates_data = df.dropna(subset=['plate']).groupby('vehicle_id')['plate'].first()
        unique_plates = plates_data.nunique()
        print(f"\n🔢 Placas detectadas: {unique_plates}")

        # Flujo vehicular
        total_time_minutes = df['timestamp'].max() / 60.0 if len(df) > 0 else 1.0
        flow = unique_vehicles / total_time_minutes
        print(f"\n📈 Flujo vehicular: {flow:.2f} vehiculos/minuto")

        # Información adicional
        total_detections = len(df)
        avg_detections_per_vehicle = total_detections / unique_vehicles if unique_vehicles > 0 else 0
        print(f"\n📊 Información adicional:")
        print(f"   Total de detecciones: {total_detections}")
        print(f"   Promedio de detecciones por vehículo: {avg_detections_per_vehicle:.1f}")
        
        # Duración del video
        print(f"   Duración del video: {total_time_minutes:.1f} minutos")

        print("\n" + "=" * 60 + "\n")


def main():
    """Función principal"""
    # Configuración
    video_path = "data/input/placas_peru.mp4"
    output_dir = "data/output"

    # Verificar que existe el video
    if not Path(video_path).exists():
        print(f"❌ Error: No se encuentra el video en {video_path}")
        print("💡 Coloca el video 'placas_peru.mp4' en la carpeta data/input/")
        return

    # Crear sistema
    system = TrafficAnalysisSystem(
        video_path=video_path,
        output_dir=output_dir,
        save_video=True,
        save_csv=True
    )

    # Procesar video
    # Para pruebas rápidas, limita los frames: max_frames=300
    results = system.process_video(
        display=False,  # Cambiar a True para ver en tiempo real
        max_frames=None  # None = procesar todo el video
    )

    print("\n✅ ¡Proceso completado exitosamente!")
    print(f"📁 Resultados guardados en: {output_dir}")


if __name__ == "__main__":
    main()