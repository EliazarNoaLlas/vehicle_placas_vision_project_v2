# 🚀 Guía de Instalación - Sistema de Análisis de Tráfico Vehicular

Esta guía te ayudará a instalar y configurar el Sistema de Análisis de Tráfico Vehicular paso a paso.

## 📋 Requisitos del Sistema

### Requisitos Mínimos
- **Sistema Operativo**: Windows 10/11, macOS 10.15+, Ubuntu 18.04+
- **Python**: 3.8 o superior
- **RAM**: Mínimo 8GB (recomendado 16GB)
- **Espacio en Disco**: Mínimo 5GB libres
- **GPU**: Opcional (se ejecuta en CPU)

### Requisitos Recomendados
- **Python**: 3.9 o 3.10
- **RAM**: 16GB o más
- **GPU**: NVIDIA con CUDA (para mejor rendimiento)
- **CPU**: Intel i5 o AMD Ryzen 5 o superior

## 🔧 Instalación Paso a Paso

### Paso 1: Verificar Python

Abre una terminal (CMD en Windows, Terminal en macOS/Linux) y verifica que tienes Python instalado:

```bash
python --version
# o
python3 --version
```

**Si no tienes Python instalado:**
- **Windows**: Descarga desde [python.org](https://www.python.org/downloads/)
- **macOS**: `brew install python3` o descarga desde python.org
- **Ubuntu/Debian**: `sudo apt update && sudo apt install python3 python3-pip`

### Paso 2: Clonar el Repositorio

```bash
# Clonar el repositorio
git clone https://github.com/tu-usuario/vehicle-placas-vision-project.git
cd vehicle-placas-vision-project
```

**Si no tienes Git instalado:**
- **Windows**: Descarga desde [git-scm.com](https://git-scm.com/download/win)
- **macOS**: `brew install git`
- **Ubuntu/Debian**: `sudo apt install git`

### Paso 3: Crear Entorno Virtual

```bash
# Crear entorno virtual
python -m venv .venv

# Activar entorno virtual
# Windows:
.venv\Scripts\activate

# macOS/Linux:
source .venv/bin/activate
```

**Verificar que el entorno virtual está activo:**
```bash
# Deberías ver (.venv) al inicio de la línea de comandos
(.venv) C:\Users\tu-usuario\vehicle-placas-vision-project>
```

### Paso 4: Actualizar pip

```bash
# Actualizar pip a la última versión
python -m pip install --upgrade pip
```

### Paso 5: Instalar Dependencias

```bash
# Instalar todas las dependencias
pip install -r requirements.txt
```

**Si encuentras errores, instala las dependencias una por una:**

```bash
# Dependencias principales
pip install opencv-python==4.8.1.78
pip install ultralytics==8.0.196
pip install easyocr==1.7.1
pip install PyQt5==5.15.9
pip install numpy==1.24.3
pip install pandas==2.0.3
pip install tqdm==4.65.0
pip install scikit-image==0.21.0

# PyTorch (CPU)
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cpu

# Dependencias adicionales
pip install pillow==9.5.0
pip install matplotlib==3.7.2
pip install seaborn==0.12.2
pip install scipy==1.11.1
```

### Paso 6: Verificar Instalación

```bash
# Verificar que todas las dependencias están instaladas
python -c "import cv2, ultralytics, easyocr, PyQt5; print('✅ Todas las dependencias instaladas correctamente')"
```

### Paso 7: Descargar Modelos YOLO

```bash
# Los modelos se descargan automáticamente la primera vez que ejecutes el sistema
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
```

## 🚀 Iniciar el Proyecto

### Opción 1: Interfaz Gráfica (Recomendado)

```bash
# Activar entorno virtual (si no está activo)
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # macOS/Linux

# Ejecutar interfaz gráfica
python main.py --gui
```

### Opción 2: Línea de Comandos

```bash
# Procesar un video específico
python main.py --cli --video data/input/mi_video.mp4

# Procesar con opciones específicas
python main.py --cli --video data/input/mi_video.mp4 --output data/resultados --max-frames 300
```

### Opción 3: División de Videos

```bash
# Dividir video en 40 segmentos
python dividir_video.py

# División interactiva
python dividir_video_interactivo.py
```

## 📁 Estructura del Proyecto

```
vehicle-placas-vision-project/
├── src/                    # Código fuente
│   ├── app.py             # Sistema principal
│   ├── detection/         # Detectores
│   ├── tracking/          # Sistema de tracking
│   ├── utils/             # Utilidades
│   └── gui/               # Interfaz gráfica
├── data/                  # Datos del proyecto
│   ├── input/             # Videos de entrada
│   └── output/            # Resultados
├── requirements.txt       # Dependencias
├── main.py               # Punto de entrada
├── dividir_video.py      # Divisor de videos
└── README.md             # Documentación
```

## 🎯 Uso del Sistema

### 1. Interfaz Gráfica

1. **Ejecutar**: `python main.py --gui`
2. **Seleccionar Video**: Hacer clic en "📹 Seleccionar Video"
3. **Configurar Opciones**: Ajustar parámetros según necesidad
4. **Procesar**: Hacer clic en "▶️ Iniciar Procesamiento"
5. **Ver Resultados**: Los resultados aparecen en las pestañas

### 2. Procesamiento de Imágenes

1. **Seleccionar Imagen**: Hacer clic en "🖼️ Seleccionar Imagen"
2. **Procesar**: Hacer clic en "🔍 Procesar Imagen"
3. **Ver Resultados**: Las placas detectadas aparecen en la pestaña de estadísticas

### 3. División de Videos

1. **Ejecutar**: `python dividir_video.py`
2. **Configurar**: Modificar parámetros en el archivo si es necesario
3. **Procesar**: El video se dividirá automáticamente en 40 segmentos

## 🔧 Solución de Problemas

### Error: "No module named 'cv2'"

```bash
pip install opencv-python
```

### Error: "No module named 'ultralytics'"

```bash
pip install ultralytics
```

### Error: "No module named 'easyocr'"

```bash
pip install easyocr
```

### Error: "No module named 'PyQt5'"

```bash
pip install PyQt5
```

### Error: "CUDA out of memory"

El sistema funciona en CPU por defecto. Si tienes GPU y quieres usarla:

```bash
# Desinstalar versión CPU
pip uninstall torch torchvision

# Instalar versión GPU
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### Error: "PIL.Image has no attribute 'ANTIALIAS'"

```bash
pip install pillow==9.5.0
```

### Error: "Permission denied"

```bash
# Windows: Ejecutar como administrador
# macOS/Linux: Usar sudo si es necesario
sudo pip install -r requirements.txt
```

## 📊 Verificación de Instalación

### Script de Verificación

Crea un archivo `test_installation.py`:

```python
#!/usr/bin/env python3
"""
Script de verificación de instalación
"""

def test_imports():
    """Probar todas las importaciones"""
    try:
        import cv2
        print("✅ OpenCV instalado correctamente")
    except ImportError:
        print("❌ OpenCV no instalado")
    
    try:
        import ultralytics
        print("✅ Ultralytics instalado correctamente")
    except ImportError:
        print("❌ Ultralytics no instalado")
    
    try:
        import easyocr
        print("✅ EasyOCR instalado correctamente")
    except ImportError:
        print("❌ EasyOCR no instalado")
    
    try:
        import PyQt5
        print("✅ PyQt5 instalado correctamente")
    except ImportError:
        print("❌ PyQt5 no instalado")
    
    try:
        import numpy
        print("✅ NumPy instalado correctamente")
    except ImportError:
        print("❌ NumPy no instalado")
    
    try:
        import pandas
        print("✅ Pandas instalado correctamente")
    except ImportError:
        print("❌ Pandas no instalado")

if __name__ == "__main__":
    print("🔍 Verificando instalación...")
    test_imports()
    print("✅ Verificación completada")
```

Ejecutar el script:

```bash
python test_installation.py
```

## 🎉 ¡Instalación Completada!

Una vez completada la instalación, puedes:

1. **Ejecutar la interfaz gráfica**: `python main.py --gui`
2. **Procesar videos**: Seleccionar video y hacer clic en "Iniciar Procesamiento"
3. **Procesar imágenes**: Seleccionar imagen y hacer clic en "Procesar Imagen"
4. **Dividir videos**: Ejecutar `python dividir_video.py`

## 📞 Soporte

Si encuentras problemas durante la instalación:

1. **Verificar Python**: Asegúrate de tener Python 3.8+
2. **Verificar pip**: Actualiza pip con `python -m pip install --upgrade pip`
3. **Verificar entorno virtual**: Asegúrate de que esté activo
4. **Revisar logs**: Los errores suelen aparecer en la terminal

## 🔄 Actualización del Proyecto

Para actualizar el proyecto:

```bash
# Activar entorno virtual
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # macOS/Linux

# Actualizar dependencias
pip install -r requirements.txt --upgrade

# Actualizar código (si usas Git)
git pull origin main
```

---

**¡Disfruta usando el Sistema de Análisis de Tráfico Vehicular! 🚗✨**

