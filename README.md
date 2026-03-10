# 🚗 Sistema Inteligente de Análisis de Tráfico Vehicular

Sistema completo de visión por computadora para análisis de tráfico vehicular utilizando **YOLOv8**, **tracking personalizado**, **EasyOCR** y **PyQt5**.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Production-success)

## 📋 Características Principales

✅ **Detección de vehiculos** - YOLOv8 para detección precisa de automóviles, motocicletas, buses y camiones

✅ **Tracking Inteligente** - Algoritmo SORT mejorado con filtro de Kalman y re-identificación

✅ **Estimación de Velocidad** - Cálculo de velocidad basado en movimiento entre frames

✅ **Detección de Color Avanzada** - Identificación de 46 colores diferentes usando espacio HSV

✅ **Reconocimiento de Placas Mejorado** - OCR con EasyOCR y múltiples técnicas de preprocesamiento

✅ **Análisis de Flujo Vehicular** - Cálculo de vehiculos por minuto

✅ **Interfaz Gráfica Profesional** - GUI intuitiva con PyQt5

✅ **Exportación de Datos** - Resultados en CSV y video procesado

## 🖼️ Capturas de Pantalla

### Interfaz Principal
![Interfaz Principal](img_1.png)

### Selección de Video
![Selección de Video](img_2.png)

### Análisis en Tiempo Real
![Análisis en Tiempo Real](img_3.png)

### Estadísticas Detalladas
![Estadísticas Detalladas](img_4.png)

## 🏗️ Arquitectura del Sistema

### Diagrama de Arquitectura General

```
┌─────────────────┐
│  Video Input    │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ YOLOv8 Detector │────► Detección de vehiculos
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Color Detector  │────► Identificación de Color
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Plate Detector  │────► Detección de Placas
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   Plate OCR     │────► Reconocimiento de Texto
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Vehicle Tracker │────► Seguimiento de vehiculos
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Data Processor  │────► Análisis y Estadísticas
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   Results       │────► CSV + Video Procesado
└─────────────────┘
```

### Pipeline de Procesamiento

```mermaid
graph TD
    A[Video Input] --> B[Frame Extraction]
    B --> C[Vehicle Detection]
    C --> D[Color Detection]
    C --> E[Plate Detection]
    E --> F[Plate OCR]
    D --> G[Vehicle Tracking]
    F --> G
    G --> H[Speed Calculation]
    H --> I[Data Analysis]
    I --> J[Results Export]
    
    style A fill:#e1f5fe
    style J fill:#e8f5e8
    style C fill:#fff3e0
    style E fill:#fce4ec
    style F fill:#f3e5f5
```

## 🔬 Metodología Aplicada

### 1. Detección de vehiculos

**Tecnología:** YOLOv8 (You Only Look Once v8)

**Proceso:**
1. **Preprocesamiento:** Redimensionamiento a 640x640
2. **Detección:** Red neuronal convolucional
3. **Post-procesamiento:** NMS (Non-Maximum Suppression)
4. **Clasificación:** Car, Motorcycle, Bus, Truck

**Clases Detectadas:**
- 🚗 **Car** (ID: 2)
- 🏍️ **Motorcycle** (ID: 3)
- 🚌 **Bus** (ID: 5)
- 🚛 **Truck** (ID: 7)

### 2. Detección de Color

**Tecnología:** Análisis de espacio HSV

**Paleta de Colores (46 colores):**
- 🔴 **Rojos:** rojo, rojo_oscuro, rojo_claro, rojo_carmesí
- 🔵 **Azules:** azul, azul_oscuro, azul_claro, azul_marino
- 🟢 **Verdes:** verde, verde_oscuro, verde_claro, verde_lima
- 🟡 **Amarillos:** amarillo, amarillo_oscuro, amarillo_claro
- ⚫ **Grises:** gris, gris_oscuro, gris_claro, gris_plateado
- ⚪ **Blancos:** blanco, blanco_roto, crema
- 🟤 **Marrones:** marrón, marrón_oscuro, marrón_claro
- 🟣 **Morados:** morado, morado_oscuro, morado_claro
- 🟠 **Naranjas:** naranja, naranja_oscuro, naranja_claro
- ⚫ **Negros:** negro, negro_azabache

### 3. Detección de Placas

**Tecnología:** Detección heurística mejorada

**Métodos de Detección:**

#### A. Múltiples Regiones de Búsqueda
```python
# Región 1: Parte inferior central (más común)
x1 = x + width * 0.15
x2 = x + width * 0.85
y1 = y + height * 0.6
y2 = y + height

# Región 2: Parte inferior más amplia
x1 = x + width * 0.1
x2 = x + width * 0.9
y1 = y + height * 0.5
y2 = y + height

# Región 3: Centro del vehículo (placas frontales)
x1 = x + width * 0.2
x2 = x + width * 0.8
y1 = y + height * 0.3
y2 = y + height * 0.7
```

#### B. Verificación de Características
- **Contraste:** Verificación de contraste mínimo
- **Bordes:** Detección de bordes con Canny
- **Forma:** Verificación de forma rectangular
- **Densidad:** Análisis de densidad de bordes

### 4. Reconocimiento de Placas (OCR)

**Tecnología:** EasyOCR con preprocesamiento avanzado

**Métodos de Preprocesamiento:**

#### A. Preprocesamiento Estándar
```python
1. Conversión a escala de grises
2. Redimensionamiento (altura mínima 100px)
3. CLAHE (Contrast Limited Adaptive Histogram Equalization)
4. Filtro bilateral
5. Filtro de mediana
6. Stretching de contraste
7. Binarización adaptativa
8. Operaciones morfológicas
```

#### B. Preprocesamiento Alternativo
```python
1. Upscaling 2x con interpolación cúbica
2. Filtro gaussiano
3. Binarización adaptativa
```

#### C. Preprocesamiento con Contraste
```python
1. Mejora de contraste (alpha=1.5, beta=30)
2. Filtro de mediana
```

**Patrones de Placas Peruanas:**
- **Formato Antiguo:** `AAA-123` (3 letras + 3 números)
- **Formato Nuevo:** `A1B-234` (letra + número + letra + 3 números)
- **Formato Alternativo:** `AB1-234` (2 letras + número + 3 números)

### 5. Tracking de vehiculos

**Tecnología:** Algoritmo SORT mejorado

**Características:**
- **Filtro de Kalman:** Predicción de posición
- **Asociación de datos:** IoU (Intersection over Union)
- **Re-identificación:** Comparación de características
- **Persistencia:** Manejo de oclusiones temporales

**Parámetros:**
- `max_age`: 10 frames
- `iou_threshold`: 0.3
- `min_track_frames`: 3

## 🚀 Instalación y Configuración

### Requisitos del Sistema

- **Python:** 3.8 o superior
- **Sistema Operativo:** Windows, macOS, Linux
- **RAM:** Mínimo 8GB (recomendado 16GB)
- **GPU:** Opcional (se ejecuta en CPU)

### Instalación

1. **Clonar el repositorio:**
```bash
git clone https://github.com/tu-usuario/vehicle-placas-vision-project.git
cd vehicle-placas-vision-project
```

2. **Crear entorno virtual:**
```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate
```

3. **Instalar dependencias:**
```bash
pip install -r requirements.txt
```

### Dependencias Principales

```txt
# Computer Vision
opencv-python==4.8.1.78
ultralytics==8.0.196

# Machine Learning
torch==2.0.1
torchvision==0.15.2

# OCR
easyocr==1.7.1

# GUI
PyQt5==5.15.9

# Data Processing
numpy==1.24.3
pandas==2.0.3
```

## 📖 Manual de Usuario

### 1. Interfaz Gráfica (Recomendado)

#### Paso 1: Ejecutar la Interfaz
```bash
python main.py --gui
```

#### Paso 2: Seleccionar Video
1. Hacer clic en **"Seleccionar Video"**
2. Navegar a la carpeta donde está tu video
3. Seleccionar el archivo de video (formatos soportados: MP4, AVI, MOV, MKV)

#### Paso 3: Configurar Parámetros
- **Directorio de Salida:** Donde se guardarán los resultados
- **Guardar Video:** Si deseas el video procesado
- **Guardar CSV:** Si deseas los datos en formato CSV

#### Paso 4: Iniciar Procesamiento
1. Hacer clic en **"Iniciar Procesamiento"**
2. El sistema comenzará a procesar frame por frame
3. Podrás ver el progreso en tiempo real

#### Paso 5: Ver Resultados
- **Estadísticas:** Resumen de vehiculos detectados
- **Datos:** Información detallada por vehículo
- **Logs:** Registro de eventos del sistema

### 2. Línea de Comandos

#### Procesamiento Básico
```bash
python main.py --cli --video data/input/mi_video.mp4
```

#### Procesamiento con Parámetros
```bash
python main.py --cli \
  --video data/input/mi_video.mp4 \
  --output data/resultados \
  --max-frames 1000
```

#### Procesamiento Rápido (Prueba)
```bash
python main.py --cli \
  --video data/input/mi_video.mp4 \
  --max-frames 300
```

### 3. División de Videos

#### División Automática
```bash
python dividir_video.py
```

#### División Interactiva
```bash
python dividir_video_interactivo.py
```

**Configuración:**
- **Número de partes:** 40 segmentos (configurable)
- **Duración por segmento:** ~12 segundos
- **Formato de salida:** MP4

### 4. Estructura de Archivos

```
vehicle-placas-vision-project/
├── src/
│   ├── app.py                 # Sistema principal
│   ├── detection/
│   │   ├── vehicle_detector.py # Detector de vehiculos
│   │   ├── plate_detector.py   # Detector de placas
│   │   └── color_detector.py   # Detector de colores
│   ├── tracking/
│   │   └── tracker.py          # Sistema de tracking
│   ├── utils/
│   │   ├── video_utils.py      # Utilidades de video
│   │   ├── draw_utils.py       # Utilidades de dibujo
│   │   └── math_utils.py       # Utilidades matemáticas
│   └── gui/
│       └── main_window.py      # Interfaz gráfica
├── data/
│   ├── input/                  # Videos de entrada
│   └── output/                 # Resultados
├── requirements.txt            # Dependencias
└── README.md                   # Este archivo
```

## 📊 Interpretación de Resultados

### 1. Estadísticas Generales

```
📊 RESUMEN ESTADÍSTICO
============================================================
🚗 Total de vehiculos detectados: 25
🏎️  Velocidad promedio: 45.2 km/h
   Velocidad máxima: 78.5 km/h
   Velocidad mínima: 12.3 km/h
🎨 Colores más comunes:
   - azul: 8
   - blanco: 6
   - gris: 4
   - rojo: 3
🔢 Placas detectadas: 15
📈 Flujo vehicular: 12.5 vehiculos/minuto
```

### 2. Datos CSV

El archivo CSV contiene información detallada por vehículo:

| Columna | Descripción |
|---------|-------------|
| `frame` | Número de frame |
| `vehicle_id` | ID único del vehículo |
| `bbox` | Coordenadas del bounding box |
| `color` | Color detectado |
| `plate` | Texto de la placa |
| `class` | Tipo de vehículo |
| `speed_kmh` | Velocidad en km/h |
| `timestamp` | Tiempo en segundos |

### 3. Video Procesado

El video procesado incluye:
- **Bounding boxes** alrededor de cada vehículo
- **Etiquetas** con información del vehículo
- **Colores** según la velocidad
- **Panel de información** en tiempo real

## 🔧 Configuración Avanzada

### 1. Ajustar Parámetros de Detección

```python
# En src/app.py
self.vehicle_detector = VehicleDetector(confidence=0.4)  # Umbral de confianza
self.plate_detector = PlateDetector(confidence=0.3)      # Confianza para placas
```

### 2. Modificar Paleta de Colores

```python
# En src/detection/color_detector.py
COLOR_RANGES = {
    'mi_color': [
        (np.array([h_min, s_min, v_min]), np.array([h_max, s_max, v_max]))
    ]
}
```

### 3. Ajustar Tracking

```python
# En src/app.py
self.tracker = VehicleTracker(
    max_age=10,           # Frames antes de eliminar track
    iou_threshold=0.3     # Umbral de IoU para asociación
)
```

## 🐛 Solución de Problemas

### Problemas Comunes

#### 1. Error de Importación
```
ModuleNotFoundError: No module named 'cv2'
```
**Solución:**
```bash
pip install opencv-python
```

#### 2. Error de GPU
```
CUDA out of memory
```
**Solución:** El sistema funciona en CPU por defecto.

#### 3. Video no se reproduce
```
Error al abrir video
```
**Solución:** Verificar que el formato sea compatible (MP4, AVI, MOV).

#### 4. Placas no se detectan
**Solución:**
- Verificar calidad del video
- Ajustar umbral de confianza
- Verificar iluminación

### Logs de Debug

Para activar logs detallados:
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

## 📈 Mejoras Implementadas

### Versión 2.0 - Mejoras de Detección

#### 1. Detección de Placas Mejorada
- ✅ **Múltiples regiones de búsqueda** (3 regiones diferentes)
- ✅ **Verificación de características** (contraste, bordes, forma)
- ✅ **Detección heurística mejorada** para placas frontales y traseras

#### 2. OCR Optimizado
- ✅ **Múltiples métodos de preprocesamiento** (3 técnicas diferentes)
- ✅ **Preprocesamiento mejorado** (CLAHE, filtros, binarización)
- ✅ **Múltiples intentos** para mejor reconocimiento
- ✅ **Umbral de confianza optimizado** (0.15 en lugar de 0.2)

#### 3. Detección de Color Expandida
- ✅ **Paleta de 46 colores** (antes 10)
- ✅ **Categorías específicas** (rojos, azules, verdes, etc.)
- ✅ **Rangos HSV precisos** para mejor identificación

#### 4. Sistema de Tracking Mejorado
- ✅ **Re-identificación por características** (área, color, aspecto)
- ✅ **Asociación dinámica** con umbrales adaptativos
- ✅ **Validación de movimiento** para evitar falsos positivos
- ✅ **Persistencia mejorada** para manejo de oclusiones

#### 5. Optimizaciones de Rendimiento
- ✅ **Detección por lotes** para múltiples frames
- ✅ **Cálculos vectorizados** con NumPy
- ✅ **Filtros temporales** para reducir ruido
- ✅ **Validación de trayectorias** para consistencia

## 🤝 Contribuciones

### Cómo Contribuir

1. **Fork** el repositorio
2. **Crear** una rama para tu feature (`git checkout -b feature/nueva-funcionalidad`)
3. **Commit** tus cambios (`git commit -am 'Agregar nueva funcionalidad'`)
4. **Push** a la rama (`git push origin feature/nueva-funcionalidad`)
5. **Crear** un Pull Request

### Áreas de Mejora

- 🔍 **Detección de más tipos de vehiculos**
- 🎯 **Mejora de precisión en OCR**
- 🚀 **Optimización de rendimiento**
- 📱 **Aplicación móvil**
- 🌐 **API REST**

## 📄 Licencia

Este proyecto está bajo la Licencia MIT. Ver el archivo `LICENSE` para más detalles.

## 👥 Autores

- **Tu Nombre** - *Desarrollo inicial* - [tu-github](https://github.com/tu-usuario)

## 🙏 Agradecimientos

- **Ultralytics** por YOLOv8
- **EasyOCR** por el reconocimiento de texto
- **OpenCV** por las herramientas de visión por computadora
- **PyQt5** por la interfaz gráfica

## 📞 Contacto

- **Email:** tu-email@ejemplo.com
- **GitHub:** [tu-github](https://github.com/tu-usuario)
- **LinkedIn:** [tu-linkedin](https://linkedin.com/in/tu-usuario)

---

**¡Gracias por usar nuestro sistema de análisis de tráfico vehicular! 🚗✨**