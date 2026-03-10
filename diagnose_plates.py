"""
Script de diagnóstico para detectar problemas en la detección de placas
"""

import cv2
import numpy as np
from pathlib import Path
import sys

# Agregar src al path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from detection.vehicle_detector import VehicleDetector, PlateDetector
from detection.plate_detector import PlateOCR
from detection.color_detector import ColorDetector


def diagnose_plate_detection(video_path: str, max_frames: int = 100):
    """
    Diagnostica problemas en la detección de placas
    
    Args:
        video_path: Ruta al video
        max_frames: Máximo número de frames a procesar
    """
    print("🔍 DIAGNÓSTICO DE DETECCIÓN DE PLACAS")
    print("=" * 50)
    
    # Verificar que el video existe
    if not Path(video_path).exists():
        print(f"❌ Error: Video no encontrado: {video_path}")
        return
    
    # Inicializar componentes
    print("📦 Inicializando componentes...")
    vehicle_detector = VehicleDetector(confidence=0.4)
    plate_detector = PlateDetector(confidence=0.3)
    plate_ocr = PlateOCR(languages=['es', 'en'])
    color_detector = ColorDetector(sample_region='center')
    
    # Abrir video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Error: No se puede abrir el video")
        return
    
    frame_count = 0
    vehicle_count = 0
    plate_bbox_count = 0
    plate_text_count = 0
    ocr_attempts = 0
    ocr_successes = 0
    
    print(f"🎬 Procesando video: {video_path}")
    print(f"📊 Máximo de frames: {max_frames}")
    print()
    
    while frame_count < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        # Detectar vehiculos
        vehicle_detections = vehicle_detector.detect(frame)
        
        if vehicle_detections:
            vehicle_count += len(vehicle_detections)
            
            for detection in vehicle_detections:
                bbox = detection['bbox']
                
                # Intentar detectar placa
                plate_bbox = plate_detector.detect_plate_in_vehicle(frame, bbox)
                
                if plate_bbox:
                    plate_bbox_count += 1
                    ocr_attempts += 1
                    
                    # Intentar OCR
                    plate_text = plate_ocr.read_plate(frame, plate_bbox)
                    
                    if plate_text:
                        plate_text_count += 1
                        ocr_successes += 1
                        print(f"✅ Frame {frame_count}: Placa detectada: {plate_text}")
        
        # Mostrar progreso cada 20 frames
        if frame_count % 20 == 0:
            print(f"📈 Progreso: {frame_count}/{max_frames} frames procesados")
    
    cap.release()
    
    # Mostrar estadísticas
    print("\n" + "=" * 50)
    print("📊 ESTADÍSTICAS DE DIAGNÓSTICO")
    print("=" * 50)
    
    print(f"🎬 Frames procesados: {frame_count}")
    print(f"🚗 vehiculos detectados: {vehicle_count}")
    print(f"🔍 Regiones de placa encontradas: {plate_bbox_count}")
    print(f"📝 Textos de placa leídos: {plate_text_count}")
    print(f"🎯 Intentos de OCR: {ocr_attempts}")
    print(f"✅ OCR exitosos: {ocr_successes}")
    
    # Calcular porcentajes
    if vehicle_count > 0:
        plate_bbox_rate = (plate_bbox_count / vehicle_count) * 100
        print(f"📊 Tasa de detección de regiones de placa: {plate_bbox_rate:.1f}%")
    
    if ocr_attempts > 0:
        ocr_success_rate = (ocr_successes / ocr_attempts) * 100
        print(f"📊 Tasa de éxito de OCR: {ocr_success_rate:.1f}%")
    
    # Diagnóstico
    print("\n🔍 DIAGNÓSTICO:")
    
    if plate_bbox_count == 0:
        print("❌ PROBLEMA: No se detectaron regiones de placa")
        print("   💡 Soluciones:")
        print("      - Verificar que el video tenga placas visibles")
        print("      - Reducir el umbral de confianza del detector")
        print("      - Mejorar el método heurístico de detección")
    
    elif plate_text_count == 0:
        print("❌ PROBLEMA: Se detectaron regiones de placa pero no se leyó texto")
        print("   💡 Soluciones:")
        print("      - Reducir el umbral de confianza del OCR")
        print("      - Mejorar el preprocesamiento de imágenes")
        print("      - Hacer más flexible la validación de formato")
    
    else:
        print("✅ DIAGNÓSTICO: El sistema está funcionando correctamente")
        print(f"   Se detectaron {plate_text_count} placas en {frame_count} frames")
    
    print("\n" + "=" * 50)


def main():
    """Función principal"""
    # Configuración
    video_path = "data/input/placas_peru.mp4"  # Cambiar por tu video
    
    print("🚗 DIAGNÓSTICO DE DETECCIÓN DE PLACAS")
    print("Este script te ayudará a entender por qué no se detectan placas")
    print()
    
    # Verificar que existe el video
    if not Path(video_path).exists():
        print(f"❌ Video no encontrado: {video_path}")
        print("💡 Coloca tu video en data/input/ y actualiza la ruta en el script")
        return
    
    # Ejecutar diagnóstico
    diagnose_plate_detection(video_path, max_frames=100)


if __name__ == "__main__":
    main()
