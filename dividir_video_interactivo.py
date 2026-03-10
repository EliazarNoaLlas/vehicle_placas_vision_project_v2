"""
Script interactivo para dividir videos
Permite seleccionar el video y configurar la división
"""

import cv2
import os
from pathlib import Path
import time

def find_all_videos():
    """Encuentra todos los videos en las carpetas comunes"""
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.MOV', '.MP4']
    video_dirs = ['data/input', 'data', 'input', 'videos', '.']
    
    videos = []
    
    for directory in video_dirs:
        if os.path.exists(directory):
            try:
                for file in os.listdir(directory):
                    if any(file.endswith(ext) for ext in video_extensions):
                        full_path = os.path.join(directory, file)
                        file_size = os.path.getsize(full_path) / (1024 * 1024 * 1024)  # GB
                        videos.append({
                            'path': full_path,
                            'name': file,
                            'size_gb': file_size,
                            'directory': directory
                        })
            except PermissionError:
                continue
    
    return videos

def get_video_info(video_path):
    """Obtiene información básica del video"""
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration_seconds = total_frames / fps if fps > 0 else 0
        
        cap.release()
        
        return {
            'fps': fps,
            'total_frames': total_frames,
            'width': width,
            'height': height,
            'duration_seconds': duration_seconds,
            'duration_minutes': duration_seconds / 60
        }
    except:
        return None

def select_video():
    """Permite al usuario seleccionar un video"""
    print("🔍 Buscando videos disponibles...")
    
    videos = find_all_videos()
    
    if not videos:
        print("❌ No se encontraron videos en las carpetas comunes.")
        print("💡 Coloca tu video en una de estas carpetas:")
        print("   • data/input/")
        print("   • data/")
        print("   • input/")
        print("   • videos/")
        print("   • Carpeta actual")
        return None
    
    print(f"\n📁 Videos encontrados ({len(videos)}):")
    print("-" * 80)
    
    for i, video in enumerate(videos, 1):
        info = get_video_info(video['path'])
        if info:
            duration_str = f"{info['duration_minutes']:.1f} min" if info['duration_minutes'] < 60 else f"{info['duration_minutes']/60:.1f} horas"
            print(f"  {i:2d}. {video['name']}")
            print(f"      📂 Carpeta: {video['directory']}")
            print(f"      📏 Tamaño: {video['size_gb']:.2f} GB")
            print(f"      ⏱️  Duración: {duration_str}")
            print(f"      🎬 Resolución: {info['width']}x{info['height']}")
            print()
        else:
            print(f"  {i:2d}. {video['name']} (❌ No se puede leer)")
            print()
    
    while True:
        try:
            choice = input(f"Selecciona un video (1-{len(videos)}): ").strip()
            choice_num = int(choice)
            
            if 1 <= choice_num <= len(videos):
                selected_video = videos[choice_num - 1]
                print(f"✅ Video seleccionado: {selected_video['name']}")
                return selected_video['path']
            else:
                print(f"❌ Por favor selecciona un número entre 1 y {len(videos)}")
        except ValueError:
            print("❌ Por favor ingresa un número válido")
        except KeyboardInterrupt:
            print("\n👋 Operación cancelada")
            return None

def configure_division():
    """Permite configurar los parámetros de división"""
    print("\n⚙️ Configuración de división:")
    
    while True:
        try:
            parts = input("¿En cuántas partes dividir el video? (default: 40): ").strip()
            if not parts:
                return 40
            parts_num = int(parts)
            if parts_num > 0:
                return parts_num
            else:
                print("❌ El número debe ser mayor a 0")
        except ValueError:
            print("❌ Por favor ingresa un número válido")

def main():
    """Función principal interactiva"""
    print("=" * 70)
    print(" " * 20 + "DIVISOR DE VIDEO INTERACTIVO")
    print("=" * 70)
    
    # Seleccionar video
    video_path = select_video()
    if not video_path:
        return
    
    # Obtener información del video
    print(f"\n📊 Analizando video: {os.path.basename(video_path)}")
    info = get_video_info(video_path)
    
    if not info:
        print("❌ No se puede leer el video seleccionado")
        return
    
    print(f"   ⏱️  Duración: {info['duration_minutes']:.2f} minutos")
    print(f"   🎬 Resolución: {info['width']}x{info['height']}")
    print(f"   📈 FPS: {info['fps']:.2f}")
    
    # Configurar división
    num_parts = configure_division()
    
    # Calcular información de división
    duration_per_part = info['duration_seconds'] / num_parts
    frames_per_part = info['total_frames'] // num_parts
    
    print(f"\n📏 Información de división:")
    print(f"   🔢 Partes: {num_parts}")
    print(f"   ⏱️  Duración por parte: {duration_per_part:.2f} segundos")
    print(f"   🎬 Frames por parte: {frames_per_part}")
    
    # Confirmar
    confirm = input(f"\n¿Proceder con la división? (s/n): ").strip().lower()
    if confirm not in ['s', 'si', 'sí', 'y', 'yes']:
        print("👋 Operación cancelada")
        return
    
    # Configurar carpeta de salida
    output_folder = "data/output/videos_divididos"
    os.makedirs(output_folder, exist_ok=True)
    
    print(f"\n🚀 Iniciando división...")
    print(f"📂 Carpeta de salida: {output_folder}")
    
    # Importar y usar el VideoSplitter
    try:
        from dividir_video import VideoSplitter
        
        splitter = VideoSplitter(
            input_video=video_path,
            output_folder=output_folder,
            num_parts=num_parts
        )
        
        splitter.split_video()
        
        print("\n🎉 ¡División completada exitosamente!")
        print(f"\n💡 Los videos divididos están listos en: {output_folder}/")
        print("   Puedes usarlos para procesar con el sistema de análisis vehicular")
        
    except ImportError:
        print("❌ Error: No se puede importar VideoSplitter")
        print("💡 Asegúrate de que dividir_video.py esté en la misma carpeta")
    except Exception as e:
        print(f"❌ Error durante la división: {e}")

if __name__ == "__main__":
    main()
