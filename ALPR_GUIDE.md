# 🚗 **GUÍA COMPLETA DEL SISTEMA ALPR PROFESIONAL**

## 📋 **Resumen del Sistema**

El sistema ALPR (Automatic License Plate Recognition) implementado es un pipeline completo de reconocimiento automático de placas vehiculares que incluye:

### **🔧 Componentes Principales:**
1. **YOLOv8** - Detección de vehiculos y placas
2. **Real-ESRGAN** - Super-resolución para mejorar calidad de placas
3. **EasyOCR** - Reconocimiento óptico de caracteres
4. **Tracker Personalizado** - Tracking robusto de vehiculos
5. **Sistema de Identidad Única** - Garantiza ID único por placa + color

---

## 🚀 **Instalación**

### **Opción 1: Instalación Automática**
```bash
python install_alpr.py
```

### **Opción 2: Instalación Manual**
```bash
# Dependencias básicas
pip install ultralytics>=8.0.0 easyocr>=1.6 opencv-python>=4.8.0

# PyTorch para CPU
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# RealESRGAN para super-resolución
pip install realesrgan>=0.3.0

# Dependencias adicionales
pip install scikit-image>=0.20.0 tqdm>=4.65.0 pillow>=9.5.0
```

---

## 🎮 **Uso del Sistema**

### **Interfaz Gráfica**
```bash
python main.py --gui
```

### **Línea de Comandos**
```bash
python main.py --cli
```

---

## 🔍 **Pipeline ALPR Detallado**

### **Paso 1: Detección de vehiculos**
- **Herramienta**: YOLOv8
- **Objetivo**: Detectar vehiculos en el frame
- **Parámetros**: Confianza mínima 0.3 (ajustable)

### **Paso 2: Detección de Placas**
- **Herramienta**: YOLOv8 especializado en placas
- **Objetivo**: Detectar regiones de placa dentro del vehículo
- **Parámetros**: Confianza mínima 0.2 (ajustable)

### **Paso 3: Super-Resolución**
- **Herramienta**: Real-ESRGAN (con fallback bicubic)
- **Objetivo**: Mejorar calidad de placas borrosas o pequeñas
- **Fallback**: Bicubic + unsharp mask si Real-ESRGAN no está disponible

### **Paso 4: OCR**
- **Herramienta**: EasyOCR
- **Objetivo**: Leer texto de la placa
- **Múltiples intentos**: 3 estrategias de preprocesamiento diferentes

### **Paso 5: Validación**
- **Herramienta**: Validador de placas peruanas
- **Objetivo**: Verificar formato de placa
- **Patrones**: AAA-123, A1B-234, AA1234, etc.

### **Paso 6: Tracking**
- **Herramienta**: DeepSORT
- **Objetivo**: Seguir vehiculos y mantener ID único
- **Características**: Re-identificación por placa + color

### **Paso 7: Identidad Única**
- **Lógica**: Placa válida → ID basado en placa
- **Fallback**: Color + track ID si no hay placa
- **Garantía**: Mismo vehículo = mismo ID

---

## ⚙️ **Configuración Avanzada**

### **Parámetros del Sistema ALPR**

```python
# En src/app.py
self.plate_alpr = PlateALPR(
    yolo_plate_weights="yolov8n.pt",  # Modelo YOLO para placas
    plate_conf=0.2,                   # Confianza mínima para placas
    ocr_langs=['es', 'en'],           # Idiomas para OCR
    device='cpu'                      # Dispositivo (cpu/cuda)
)
```

### **Parámetros de DeepSORT**

```python
# En src/app.py
self.deepsort = DeepSort(
    max_age=30,              # Frames sin detección antes de eliminar track
    n_init=3,               # Frames necesarios para confirmar track
    max_cosine_distance=0.2, # Distancia máxima para asociación
    embedder=None           # Sin embedder para CPU
)
```

### **Control de Frecuencia de OCR**

```python
# En src/app.py
self.plate_attempt_interval = 3  # Intentar OCR cada N frames por track
```

---

## 🎯 **Optimización para CPU**

### **Configuración Recomendada para CPU:**

1. **YOLOv8**: Usar `yolov8n.pt` (más rápido) o `yolov8s.pt`
2. **Confianza**: 0.2-0.25 para placas (detectar más placas)
3. **OCR Frecuencia**: Cada 3-5 frames por track
4. **Real-ESRGAN**: Desactivar si es muy lento (usa fallback)
5. **DeepSORT**: Sin embedder (embedder=None)

### **Parámetros de Rendimiento:**

```python
# Configuración optimizada para CPU
PLATE_CONFIDENCE = 0.2          # Más permisivo
OCR_INTERVAL = 3                # Cada 3 frames
DEEPSORT_MAX_AGE = 30           # Más tolerante
DEEPSORT_N_INIT = 3             # Confirmación rápida
```

---

## 📊 **Estadísticas y Monitoreo**

### **Estadísticas del Sistema ALPR**

```python
# Obtener estadísticas
stats = self.plate_alpr.get_statistics()
print(f"Detecciones totales: {stats['total_detections']}")
print(f"Placas válidas: {stats['valid_plates']}")
print(f"Tasa de éxito: {stats['success_rate']:.1f}%")
print(f"Mejoras usadas: {stats['enhancement_used']}")
```

### **Estadísticas de Tracking**

```python
# Información de identidades únicas
print(f"Placas registradas: {len(self.plate_to_identity)}")
print(f"Tracks activos: {len(self.track_to_identity)}")
```

---

## 🔧 **Solución de Problemas**

### **Problema: Real-ESRGAN no se instala**
**Solución**: El sistema usa fallback automático (bicubic + unsharp mask)

### **Problema: DeepSORT no está disponible**
**Solución**: El sistema usa tracker personalizado automáticamente

### **Problema: OCR lento**
**Solución**: Aumentar `plate_attempt_interval` a 5-10 frames

### **Problema: Pocas placas detectadas**
**Solución**: Reducir `plate_conf` a 0.15-0.2

### **Problema: Falsos positivos en placas**
**Solución**: Aumentar `plate_conf` a 0.3-0.4

---

## 📈 **Mejoras de Rendimiento**

### **Para Videos en Tiempo Real:**

1. **Reducir resolución de entrada**: 640x480 en lugar de 1920x1080
2. **Aumentar intervalo de OCR**: Cada 5-10 frames
3. **Usar YOLOv8n**: Modelo más pequeño y rápido
4. **Desactivar Real-ESRGAN**: Usar solo fallback bicubic

### **Para Máxima Precisión:**

1. **Usar YOLOv8l**: Modelo más grande y preciso
2. **Reducir intervalo de OCR**: Cada 1-2 frames
3. **Activar Real-ESRGAN**: Para mejor calidad de placas
4. **Ajustar confianza**: 0.25-0.3 para balance

---

## 🎨 **Personalización**

### **Agregar Nuevos Patrones de Placa**

```python
# En src/detection/plate_alpr.py
self.plate_patterns = [
    r'^[A-Z]{3}-\d{3}$',      # AAA-123 (Perú)
    r'^[A-Z]\d[A-Z]-\d{3}$',  # A1B-234 (Perú)
    r'^[A-Z]{2}\d{4}$',       # AA1234 (Argentina)
    r'^[A-Z]{3}\d{3}$',       # AAA123 (México)
    # Agregar más patrones aquí
]
```

### **Cambiar Idiomas de OCR**

```python
# En src/app.py
self.plate_alpr = PlateALPR(
    ocr_langs=['es', 'en', 'pt']  # Español, Inglés, Portugués
)
```

---

## 📋 **Estructura de Resultados**

### **Formato de Salida CSV:**

```csv
frame,vehicle_id,track_id,bbox_x1,bbox_y1,bbox_x2,bbox_y2,color,plate,plate_valid,timestamp
1,PLATE_ABC123,1,100,200,300,400,rojo,ABC-123,True,0.0
2,PLATE_ABC123,1,105,205,305,405,rojo,ABC-123,True,0.03
3,TRACK_azul_1,2,150,250,350,450,azul,None,False,0.06
```

### **Información de cada vehículo:**

- **vehicle_id**: Identidad canónica única
- **track_id**: ID temporal del tracker
- **bbox**: Coordenadas del vehículo
- **color**: Color detectado
- **plate**: Texto de la placa (si se detectó)
- **plate_valid**: Si la placa es válida
- **timestamp**: Tiempo en el video

---

## 🎯 **Casos de Uso**

### **1. Tráfico Vehicular**
- Conteo de vehiculos por tipo
- Análisis de flujo vehicular
- Detección de velocidades

### **2. Seguridad**
- Identificación de vehiculos específicos
- Monitoreo de acceso
- Control de estacionamiento

### **3. Análisis de Datos**
- Estadísticas de tráfico
- Patrones de movimiento
- Análisis temporal

---

## 🚀 **Próximas Mejoras**

### **Funcionalidades Futuras:**

1. **Base de Datos de Placas**: Almacenar placas conocidas
2. **Alertas en Tiempo Real**: Notificaciones por placas específicas
3. **Análisis de Comportamiento**: Detección de patrones anómalos
4. **API REST**: Interfaz web para consultas
5. **Machine Learning**: Mejora continua del reconocimiento

### **Optimizaciones:**

1. **GPU Support**: Aceleración con CUDA
2. **Batch Processing**: Procesamiento por lotes
3. **Streaming**: Procesamiento en tiempo real
4. **Cloud Integration**: Procesamiento en la nube

---

## 📞 **Soporte**

Para problemas o preguntas:

1. **Revisar logs**: Los mensajes de error aparecen en consola
2. **Verificar dependencias**: Usar `pip list` para verificar instalación
3. **Probar con video simple**: Usar video de baja resolución primero
4. **Ajustar parámetros**: Modificar confianzas según necesidad

---

## ✅ **Checklist de Verificación**

Antes de usar el sistema, verificar:

- [ ] Python 3.8+ instalado
- [ ] Dependencias ALPR instaladas
- [ ] Video de entrada disponible
- [ ] Permisos de escritura en carpeta de salida
- [ ] Memoria RAM suficiente (>4GB recomendado)

¡El sistema ALPR está listo para usar! 🎉
