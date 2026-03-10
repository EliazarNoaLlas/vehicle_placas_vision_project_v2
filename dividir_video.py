"""
Script para dividir un video largo en múltiples segmentos
Optimizado para dividir video de 8 minutos en 40 partes

Requisitos:
    pip install opencv-python

Uso:
    python dividir_video.py
"""

import cv2
import os
from pathlib import Path
import time


class VideoSplitter:
    """Clase para dividir videos en múltiples segmentos"""

    def __init__(self, input_video, output_folder='videos_divididos', num_parts=40):
        """
        Inicializa el divisor de video

        Args:
            input_video: Ruta al video de entrada
            output_folder: Carpeta donde se guardarán los segmentos
            num_parts: Número de partes en las que dividir el video
        """
        self.input_video = input_video
        self.output_folder = output_folder
        self.num_parts = num_parts

        # Crear carpeta de salida
        os.makedirs(self.output_folder, exist_ok=True)

    def get_video_info(self):
        """Obtiene información del video"""
        cap = cv2.VideoCapture(self.input_video)

        if not cap.isOpened():
            raise ValueError(f"❌ No se pudo abrir el video: {self.input_video}")

        # Obtener propiedades del video
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration_seconds = total_frames / fps

        cap.release()

        info = {
            'fps': fps,
            'total_frames': total_frames,
            'width': width,
            'height': height,
            'duration_seconds': duration_seconds,
            'duration_minutes': duration_seconds / 60
        }

        return info

    def split_video(self):
        """Divide el video en múltiples partes"""

        print("=" * 70)
        print(" " * 20 + "DIVISOR DE VIDEO")
        print("=" * 70)

        # Obtener información del video
        print(f"\n📹 Analizando video: {self.input_video}")
        info = self.get_video_info()

        print(f"\n📊 INFORMACIÓN DEL VIDEO:")
        print(f"   • Duración: {info['duration_minutes']:.2f} minutos ({info['duration_seconds']:.2f} segundos)")
        print(f"   • FPS: {info['fps']:.2f}")
        print(f"   • Total de frames: {info['total_frames']}")
        print(f"   • Resolución: {info['width']}x{info['height']}")
        print(f"   • Dividir en: {self.num_parts} partes")

        # Calcular frames por segmento
        frames_per_segment = info['total_frames'] // self.num_parts
        duration_per_segment = frames_per_segment / info['fps']

        print(f"\n📏 CONFIGURACIÓN DE DIVISIÓN:")
        print(f"   • Frames por segmento: {frames_per_segment}")
        print(f"   • Duración por segmento: {duration_per_segment:.2f} segundos")
        print(f"   • Carpeta de salida: {self.output_folder}/")

        # Confirmar
        print(f"\n⏳ Iniciando división del video...")
        time.sleep(1)

        # Abrir video
        cap = cv2.VideoCapture(self.input_video)

        # Configurar codec
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')

        # Variables de control
        current_segment = 1
        frame_count = 0
        start_time = time.time()

        # Crear primer escritor de video
        output_filename = os.path.join(
            self.output_folder,
            f'segmento_{current_segment:02d}.mp4'
        )
        writer = cv2.VideoWriter(
            output_filename,
            fourcc,
            info['fps'],
            (info['width'], info['height'])
        )

        print(f"\n🎬 Procesando segmento {current_segment}/{self.num_parts}...", end='', flush=True)

        try:
            while True:
                ret, frame = cap.read()

                if not ret:
                    break

                # Escribir frame
                writer.write(frame)
                frame_count += 1

                # Verificar si completamos un segmento
                if frame_count >= frames_per_segment and current_segment < self.num_parts:
                    # Cerrar escritor actual
                    writer.release()
                    print(f" ✓ ({duration_per_segment:.1f}s)")

                    # Iniciar nuevo segmento
                    current_segment += 1
                    frame_count = 0

                    output_filename = os.path.join(
                        self.output_folder,
                        f'segmento_{current_segment:02d}.mp4'
                    )
                    writer = cv2.VideoWriter(
                        output_filename,
                        fourcc,
                        info['fps'],
                        (info['width'], info['height'])
                    )

                    print(f"🎬 Procesando segmento {current_segment}/{self.num_parts}...", end='', flush=True)

                # Mostrar progreso cada 100 frames
                if frame_count % 100 == 0:
                    print('.', end='', flush=True)

        finally:
            # Cerrar último escritor
            writer.release()
            cap.release()
            print(f" ✓")

        # Tiempo total
        total_time = time.time() - start_time

        # Verificar archivos generados
        generated_files = sorted([f for f in os.listdir(self.output_folder) if f.endswith('.mp4')])

        print(f"\n✅ DIVISIÓN COMPLETADA EN {total_time:.2f} SEGUNDOS")
        print(f"\n📁 ARCHIVOS GENERADOS ({len(generated_files)} videos):")

        for i, filename in enumerate(generated_files, 1):
            filepath = os.path.join(self.output_folder, filename)
            file_size = os.path.getsize(filepath) / (1024 * 1024)  # MB
            print(f"   {i:2d}. {filename} ({file_size:.2f} MB)")

        print(f"\n📂 Ubicación: {os.path.abspath(self.output_folder)}")
        print("=" * 70)

        return generated_files

    def split_video_by_time(self, seconds_per_segment=24):
        """
        Divide el video por tiempo específico (alternativa)

        Args:
            seconds_per_segment: Duración en segundos de cada segmento
        """
        info = self.get_video_info()

        # Calcular número de segmentos necesarios
        num_segments = int(info['duration_seconds'] / seconds_per_segment) + 1

        print(f"📊 Dividiendo en segmentos de {seconds_per_segment} segundos")
        print(f"   Total de segmentos: {num_segments}")

        self.num_parts = num_segments
        return self.split_video()


def find_video_file(video_name):
    """
    Busca el archivo de video en diferentes ubicaciones comunes
    
    Args:
        video_name: Nombre del archivo de video
        
    Returns:
        Ruta completa al video o None si no se encuentra
    """
    possible_paths = [
        video_name,  # Carpeta actual
        f"data/input/{video_name}",  # Carpeta de datos de entrada
        f"data/{video_name}",  # Carpeta de datos
        f"input/{video_name}",  # Carpeta input
        f"videos/{video_name}",  # Carpeta videos
    ]
    
    for path in possible_paths:
        if os.path.exists(path):
            return path
    
    return None

def list_available_videos():
    """Lista los videos disponibles en las carpetas comunes"""
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.MOV', '.MP4']
    video_dirs = ['data/input', 'data', 'input', 'videos', '.']
    
    available_videos = []
    
    for directory in video_dirs:
        if os.path.exists(directory):
            for file in os.listdir(directory):
                if any(file.endswith(ext) for ext in video_extensions):
                    full_path = os.path.join(directory, file)
                    available_videos.append(full_path)
    
    return available_videos

def main():
    """Función principal"""

    # ===========================================
    # CONFIGURACIÓN - MODIFICA AQUÍ
    # ===========================================

    # Nombre de tu video (se buscará automáticamente)
    VIDEO_NAME = "vehiculos_entrada.mp4"

    # Carpeta donde se guardarán los videos divididos
    CARPETA_SALIDA = "data/output/videos_divididos"

    # Número de partes en las que dividir
    NUMERO_DE_PARTES = 40

    # ===========================================

    # Buscar el video
    VIDEO_INPUT = find_video_file(VIDEO_NAME)
    
    if VIDEO_INPUT is None:
        print(f"❌ ERROR: No se encuentra el video '{VIDEO_NAME}'")
        print(f"\n🔍 Buscando videos disponibles...")
        
        available_videos = list_available_videos()
        
        if available_videos:
            print(f"\n📁 Videos encontrados:")
            for i, video in enumerate(available_videos, 1):
                print(f"   {i}. {video}")
            
            print(f"\n💡 Para usar un video específico, modifica la variable VIDEO_NAME en el script:")
            print(f"   VIDEO_NAME = '{available_videos[0].split('/')[-1]}'")
        else:
            print(f"\n❌ No se encontraron videos en las carpetas comunes:")
            print(f"   • Carpeta actual")
            print(f"   • data/input/")
            print(f"   • data/")
            print(f"   • input/")
            print(f"   • videos/")
            print(f"\n💡 Coloca tu video en una de estas carpetas y ejecuta el script nuevamente")
        
        return

    # Mostrar información del video encontrado
    print(f"✅ Video encontrado: {VIDEO_INPUT}")
    print(f"📂 Carpeta de salida: {CARPETA_SALIDA}")
    print(f"🔢 Número de partes: {NUMERO_DE_PARTES}")
    print()

    try:
        # Crear divisor
        splitter = VideoSplitter(
            input_video=VIDEO_INPUT,
            output_folder=CARPETA_SALIDA,
            num_parts=NUMERO_DE_PARTES
        )

        # Dividir video
        splitter.split_video()

        print("\n🎉 ¡Proceso completado exitosamente!")
        print(f"\n💡 TIPS:")
        print(f"   • Los videos están en: {CARPETA_SALIDA}/")
        print(f"   • Cada video tiene aproximadamente {8 * 60 / NUMERO_DE_PARTES:.1f} segundos")
        print(f"   • Puedes cambiar NUMERO_DE_PARTES para más/menos segmentos")
        print(f"   • Los videos divididos están listos para procesar con el sistema de análisis")

    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()