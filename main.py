"""
Script principal para ejecutar el sistema de análisis vehicular
Opciones: GUI (interfaz gráfica) o CLI (línea de comandos)
"""

import sys
import argparse
from pathlib import Path

# Agregar src al path
sys.path.insert(0, str(Path(__file__).parent / "src"))


def run_gui():
    """Ejecuta la interfaz gráfica"""
    print("🚀 Iniciando interfaz gráfica...")
    from src.gui.main_window import run_gui
    run_gui()


def run_cli(video_path: str, output_dir: str, max_frames: int = None):
    """Ejecuta el sistema en modo línea de comandos"""
    print("🚀 Iniciando sistema en modo CLI...")
    from src.app import TrafficAnalysisSystem

    # Verificar que existe el video
    if not Path(video_path).exists():
        print(f"❌ Error: No se encuentra el video en {video_path}")
        return

    # Crear y ejecutar sistema
    system = TrafficAnalysisSystem(
        video_path=video_path,
        output_dir=output_dir,
        save_video=True,
        save_csv=True
    )

    # Procesar
    results = system.process_video(
        display=False,
        max_frames=max_frames
    )

    print("\n✅ Proceso completado")
    print(f"📁 Resultados guardados en: {output_dir}")


def main():
    """Función principal con argumentos de línea de comandos"""
    parser = argparse.ArgumentParser(
        description="Sistema de Análisis de Tráfico Vehicular",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos de uso:

  # Ejecutar con interfaz gráfica (recomendado)
  python run.py --gui

  # Ejecutar en modo CLI
  python run.py --video data/input/placas_peru.mp4

  # Procesar solo los primeros 300 frames (prueba rápida)
  python run.py --video data/input/placas_peru.mp4 --max-frames 300

  # Especificar directorio de salida
  python run.py --video data/input/placas_peru.mp4 --output data/resultados
        """
    )

    parser.add_argument(
        '--gui',
        action='store_true',
        help='Ejecutar con interfaz gráfica (PyQt5)'
    )

    parser.add_argument(
        '--video',
        type=str,
        default='data/input/placas_peru.mp4',
        help='Ruta al video de entrada (default: data/input/placas_peru.mp4)'
    )

    parser.add_argument(
        '--output',
        type=str,
        default='data/output',
        help='Directorio de salida (default: data/output)'
    )

    parser.add_argument(
        '--max-frames',
        type=int,
        default=None,
        help='Número máximo de frames a procesar (default: todos)'
    )

    args = parser.parse_args()

    # Ejecutar según modo
    if args.gui:
        run_gui()
    else:
        run_cli(args.video, args.output, args.max_frames)


if __name__ == "__main__":
    # Si no hay argumentos, ejecutar GUI por defecto
    if len(sys.argv) == 1:
        print("ℹ️  No se especificaron argumentos, ejecutando GUI...")
        print("💡 Usa 'python run.py --help' para ver opciones\n")
        run_gui()
    else:
        main()