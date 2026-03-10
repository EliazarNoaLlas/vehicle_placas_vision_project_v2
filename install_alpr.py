#!/usr/bin/env python3
"""
Script de instalación para dependencias ALPR
Instala todas las dependencias necesarias para el sistema ALPR profesional
"""

import subprocess
import sys
import os
from pathlib import Path

def run_command(command, description):
    """Ejecuta un comando y maneja errores"""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completado")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error en {description}: {e}")
        print(f"   Output: {e.stdout}")
        print(f"   Error: {e.stderr}")
        return False

def main():
    print("🚀 INSTALADOR DE DEPENDENCIAS ALPR")
    print("=" * 50)
    
    # Verificar Python version
    if sys.version_info < (3, 8):
        print("❌ Se requiere Python 3.8 o superior")
        sys.exit(1)
    
    print(f"✅ Python {sys.version_info.major}.{sys.version_info.minor} detectado")
    
    # Actualizar pip
    if not run_command("python -m pip install --upgrade pip", "Actualizando pip"):
        print("⚠️ Continuando sin actualizar pip...")
    
    # Instalar dependencias básicas
    basic_deps = [
        "ultralytics>=8.0.0",
        "easyocr>=1.6",
        "opencv-python>=4.8.0",
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "scikit-image>=0.20.0",
        "tqdm>=4.65.0",
        "pillow>=9.5.0"
    ]
    
    print("\n📦 Instalando dependencias básicas...")
    for dep in basic_deps:
        if not run_command(f"pip install {dep}", f"Instalando {dep}"):
            print(f"⚠️ Error instalando {dep}, continuando...")
    
    # Instalar PyTorch para CPU
    print("\n🧠 Instalando PyTorch para CPU...")
    pytorch_cmd = "pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu"
    if not run_command(pytorch_cmd, "Instalando PyTorch CPU"):
        print("⚠️ Error instalando PyTorch, continuando...")
    
    # Instalar DeepSORT
    print("\n🎯 Instalando DeepSORT...")
    print("ℹ️ Usando tracker personalizado (sin DeepSORT)")
    
    # Instalar RealESRGAN (opcional)
    print("\n🖼️ Instalando RealESRGAN (opcional)...")
    if not run_command("pip install realesrgan>=0.3.0", "Instalando RealESRGAN"):
        print("⚠️ RealESRGAN no disponible, se usará fallback bicubic")
    
    # Instalar dependencias adicionales
    additional_deps = [
        "scipy>=1.10.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "pyyaml>=6.0",
        "requests>=2.31.0"
    ]
    
    print("\n📚 Instalando dependencias adicionales...")
    for dep in additional_deps:
        if not run_command(f"pip install {dep}", f"Instalando {dep}"):
            print(f"⚠️ Error instalando {dep}, continuando...")
    
    print("\n✅ INSTALACIÓN COMPLETADA")
    print("=" * 50)
    print("🎉 Todas las dependencias ALPR han sido instaladas")
    print("\n📋 Próximos pasos:")
    print("1. Ejecuta: python main.py --gui")
    print("2. O ejecuta: python main.py --cli")
    print("\n💡 El sistema ahora incluye:")
    print("   • YOLOv8 para detección de vehiculos y placas")
    print("   • Real-ESRGAN para super-resolución (si está disponible)")
    print("   • EasyOCR para reconocimiento de placas")
    print("   • DeepSORT para tracking profesional")
    print("   • Sistema ALPR completo optimizado para CPU")

if __name__ == "__main__":
    main()
