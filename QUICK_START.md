# ⚡ Inicio Rápido - Sistema de Análisis de Tráfico Vehicular

Guía rápida para instalar y ejecutar el sistema en menos de 5 minutos.

## 🚀 Instalación Rápida

### 1. Clonar y Navegar
```bash
git clone https://github.com/tu-usuario/vehicle-placas-vision-project.git
cd vehicle-placas-vision-project
```

### 2. Crear Entorno Virtual
```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS/Linux
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Instalar Dependencias
```bash
pip install -r requirements.txt
```

### 4. Ejecutar
```bash
python main.py --gui
```

## 🎯 Uso Básico

### Interfaz Gráfica
1. **Ejecutar**: `python main.py --gui`
2. **Seleccionar Video**: Botón "📹 Seleccionar Video"
3. **Procesar**: Botón "▶️ Iniciar Procesamiento"

### Procesar Imagen
1. **Seleccionar Imagen**: Botón "🖼️ Seleccionar Imagen"
2. **Procesar**: Botón "🔍 Procesar Imagen"

### División de Videos
```bash
python dividir_video.py
```

## 🔧 Solución Rápida de Problemas

### Error de Importación
```bash
pip install opencv-python ultralytics easyocr PyQt5
```

### Error de PIL
```bash
pip install pillow==9.5.0
```

### Error de PyTorch
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

## 📁 Estructura Básica

```
├── src/           # Código fuente
├── data/          # Datos
│   ├── input/     # Videos de entrada
│   └── output/    # Resultados
├── main.py        # Ejecutar sistema
└── requirements.txt
```

## 🎉 ¡Listo!

Una vez instalado, puedes procesar videos e imágenes automáticamente.

---

**Para más detalles, consulta `INSTALLATION.md`**

