#!/bin/bash

echo "========================================"
echo "Sistema de Analisis de Trafico Vehicular"
echo "========================================"
echo

echo "[1/6] Verificando Python..."
if ! command -v python3 &> /dev/null; then
    echo "❌ Python3 no encontrado. Por favor instala Python 3.8+"
    exit 1
fi
echo "✅ Python encontrado"

echo
echo "[2/6] Creando entorno virtual..."
python3 -m venv .venv
if [ $? -ne 0 ]; then
    echo "❌ Error creando entorno virtual"
    exit 1
fi
echo "✅ Entorno virtual creado"

echo
echo "[3/6] Activando entorno virtual..."
source .venv/bin/activate
if [ $? -ne 0 ]; then
    echo "❌ Error activando entorno virtual"
    exit 1
fi
echo "✅ Entorno virtual activado"

echo
echo "[4/6] Actualizando pip..."
python -m pip install --upgrade pip
echo "✅ pip actualizado"

echo
echo "[5/6] Instalando dependencias..."
pip install -r requirements.txt
if [ $? -ne 0 ]; then
    echo "❌ Error instalando dependencias"
    echo "Intentando instalacion individual..."
    pip install opencv-python==4.8.1.78
    pip install ultralytics==8.0.196
    pip install easyocr==1.7.1
    pip install PyQt5==5.15.9
    pip install numpy==1.24.3
    pip install pandas==2.0.3
    pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cpu
    pip install pillow==9.5.0
    pip install tqdm==4.65.0
    pip install scikit-image==0.21.0
fi
echo "✅ Dependencias instaladas"

echo
echo "[6/6] Verificando instalacion..."
python -c "import cv2, ultralytics, easyocr, PyQt5; print('✅ Instalacion completada exitosamente')"
if [ $? -ne 0 ]; then
    echo "❌ Error en la verificacion"
    exit 1
fi

echo
echo "========================================"
echo "✅ INSTALACION COMPLETADA EXITOSAMENTE"
echo "========================================"
echo
echo "Para ejecutar el sistema:"
echo "  python main.py --gui"
echo
echo "Para procesar un video:"
echo "  python main.py --cli --video data/input/mi_video.mp4"
echo
echo "Para dividir videos:"
echo "  python dividir_video.py"
echo

