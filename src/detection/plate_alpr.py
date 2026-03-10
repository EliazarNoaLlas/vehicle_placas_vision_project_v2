"""
Módulo ALPR (Automatic License Plate Recognition) completo
Pipeline: YOLOv8 preentrenado + super-res/enhance + EasyOCR + validación
Optimizado para CPU con fallbacks inteligentes
"""

import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
import easyocr
from collections import Counter
import importlib.util
import math
import re
from typing import Optional, Tuple, List, Dict
import warnings
warnings.filterwarnings("ignore")

# Optional: try import realesrgan (may not be available on CPU env)
_realesrgan_spec = importlib.util.find_spec("realesrgan")
if _realesrgan_spec:
    try:
        from realesrgan import RealESRGAN
        REALESRGAN_AVAILABLE = True
    except ImportError:
        RealESRGAN = None
        REALESRGAN_AVAILABLE = False
else:
    RealESRGAN = None
    REALESRGAN_AVAILABLE = False


class SuperResEnhancer:
    """Mejora la imagen de placa: usa Real-ESRGAN si está, si no fallback bicubic + unsharp."""
    
    def __init__(self, device='cpu', model_name='RealESRGAN_x4plus'):
        self.device = device
        self.available = False
        
        if REALESRGAN_AVAILABLE and RealESRGAN:
            try:
                print("🔄 Inicializando Real-ESRGAN para super-resolución...")
                self.model = RealESRGAN(device=device, scale=4)
                self.model.load_weights(model_name)
                self.available = True
                print("✅ Real-ESRGAN inicializado correctamente")
            except Exception as e:
                print(f"⚠️ Real-ESRGAN no disponible o falló la carga: {e}")
                self.available = False
        else:
            print("ℹ️ Real-ESRGAN no disponible, usando fallback bicubic")
            self.available = False

    def enhance(self, img: np.ndarray) -> np.ndarray:
        """
        Input BGR, returns BGR enhanced
        """
        if img is None or img.size == 0:
            return img
            
        if self.available:
            # Real-ESRGAN espera RGB PIL-like / numpy
            try:
                enhanced = self.model.predict(img)
                return enhanced
            except Exception as e:
                print(f"⚠️ Real-ESRGAN predict falló: {e}")
                # fallback
        
        # Fallback: Bicubic upscale + unsharp mask
        return self._bicubic_enhance(img)

    def _bicubic_enhance(self, img: np.ndarray) -> np.ndarray:
        """Fallback enhancement usando bicubic + unsharp mask"""
        h, w = img.shape[:2]
        
        # Si la imagen es muy pequeña, escalar más
        factor = max(2, int(80 / max(1, h)))  # mínimo factor 2x
        new_w, new_h = w * factor, h * factor
        
        # Upscale con bicubic
        up = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        
        # Unsharp mask para mejorar contraste
        gaussian = cv2.GaussianBlur(up, (0, 0), sigmaX=1.0)
        sharp = cv2.addWeighted(up, 1.5, gaussian, -0.5, 0)
        
        # Aplicar contraste adicional
        lab = cv2.cvtColor(sharp, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.equalizeHist(l)
        lab = cv2.merge((l, a, b))
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
        return enhanced


class PlateALPR:
    """
    Pipeline ALPR completo: YOLOv8 plates -> (optional) superres -> EasyOCR -> validator
    Optimizado para CPU con parámetros configurables
    """
    
    def __init__(self,
                 yolo_plate_weights: str = "yolov8n.pt",
                 plate_conf: float = 0.25,
                 ocr_langs: list = ['es', 'en'],
                 device: str = 'cpu'):
        """
        Inicializa el sistema ALPR
        
        Args:
            yolo_plate_weights: ruta a pesos YOLO entrenados para placas
            plate_conf: umbral de detección de placa
            ocr_langs: idiomas para EasyOCR
            device: dispositivo (cpu/cuda)
        """
        self.device = device
        self.plate_conf = plate_conf
        self.model_path = Path(yolo_plate_weights)
        
        print(f"🔄 Inicializando sistema ALPR...")
        print(f"   📁 Modelo YOLO: {yolo_plate_weights}")
        print(f"   🎯 Confianza mínima: {plate_conf}")
        print(f"   🌐 Idiomas OCR: {ocr_langs}")
        print(f"   💻 Dispositivo: {device}")
        
        # Cargar modelo YOLO
        try:
            self.model = YOLO(str(self.model_path))
            print("✅ YOLO cargado correctamente")
        except Exception as e:
            print(f"❌ No pudo cargar YOLOv8 especificado: {e}")
            print("💡 Cargando yolov8n.pt por defecto...")
            self.model = YOLO("yolov8n.pt")

        # Inicializar EasyOCR
        print("🔄 Inicializando EasyOCR...")
        try:
            self.reader = easyocr.Reader(ocr_langs, gpu=(device == 'cuda'))
            print("✅ EasyOCR inicializado correctamente")
        except Exception as e:
            print(f"❌ Error al inicializar EasyOCR: {e}")
            raise

        # Inicializar enhancer
        self.enhancer = SuperResEnhancer(device=device)
        
        # Patrones de placas (Perú y variantes)
        self.plate_patterns = [
            r'^[A-Z]{3}-\d{3}$',      # AAA-123
            r'^[A-Z]\d[A-Z]-\d{3}$',  # A1B-234
            r'^[A-Z0-9]{3,6}-\d{2,4}$',
            r'^[A-Z0-9]{5,8}$',
            r'^[A-Z]{2}\d{4}$',       # AA1234
            r'^[A-Z]{2}-\d{4}$',      # AA-1234
        ]
        
        # Estadísticas
        self.total_detections = 0
        self.total_valid_plates = 0
        self.enhancement_used = 0

    def detect_plate_bboxes(self, frame: np.ndarray) -> List[Dict]:
        """
        Detecta regiones de placa en el frame
        
        Args:
            frame: Frame BGR
            
        Returns:
            Lista de detecciones: [{'bbox':(x1,y1,x2,y2), 'conf': float}, ...]
        """
        # Usar inferencia rápida para CPU
        results = self.model.predict(frame, conf=self.plate_conf, verbose=False, imgsz=640)
        
        detections = []
        for res in results:
            if not hasattr(res, 'boxes') or res.boxes is None:
                continue
                
            boxes = res.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0])
                cls = int(box.cls[0]) if hasattr(box, 'cls') else 0
                
                detections.append({
                    'bbox': (int(x1), int(y1), int(x2), int(y2)),
                    'conf': conf,
                    'class': cls
                })
                
        self.total_detections += len(detections)
        return detections

    @staticmethod
    def _safe_crop(frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> np.ndarray:
        """Corta región de forma segura evitando índices fuera de rango"""
        x1, y1, x2, y2 = bbox
        h, w = frame.shape[:2]
        
        # Validar coordenadas
        x1c = max(0, min(w-1, x1))
        x2c = max(0, min(w, x2))
        y1c = max(0, min(h-1, y1))
        y2c = max(0, min(h, y2))
        
        if x2c <= x1c or y2c <= y1c:
            return np.zeros((1, 1, 3), dtype=np.uint8)
            
        return frame[y1c:y2c, x1c:x2c]

    def ocr_plate(self, plate_img: np.ndarray, attempts: int = 3) -> Optional[str]:
        """
        Realiza OCR sobre la imagen de placa con múltiples intentos y mejoras
        
        Args:
            plate_img: Imagen de la placa (BGR)
            attempts: Número de intentos con diferentes preprocesamientos
            
        Returns:
            Texto de la placa limpio o None
        """
        if plate_img is None or plate_img.size == 0:
            return None
            
        texts = []
        
        for i in range(attempts):
            img = plate_img.copy()
            
            # Diferentes estrategias de preprocesamiento
            if i == 0:
                # Intento 1: Mejora de resolución si es pequeña
                if img.shape[0] < 80 and self.enhancer:
                    img = self.enhancer.enhance(img)
                    self.enhancement_used += 1
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                
            elif i == 1:
                # Intento 2: Mejora de contraste
                lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)
                l = cv2.equalizeHist(l)
                lab = cv2.merge((l, a, b))
                img2 = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
                gray = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
                
            else:
                # Intento 3: Upscale + unsharp mask
                up = cv2.resize(img, (0, 0), fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
                blur = cv2.GaussianBlur(up, (3, 3), 0)
                sharp = cv2.addWeighted(up, 1.5, blur, -0.5, 0)
                gray = cv2.cvtColor(sharp, cv2.COLOR_BGR2GRAY)

            # Aplicar filtros adicionales
            gray = cv2.medianBlur(gray, 3)
            
            # EasyOCR
            try:
                res = self.reader.readtext(gray, detail=1, width_ths=0.7, height_ths=0.7)
            except Exception as e:
                print(f"⚠️ EasyOCR falló en intento {i+1}: {e}")
                continue

            if res:
                # Elegir el resultado de mayor confianza
                best = max(res, key=lambda x: x[2])
                text = best[1]
                conf = best[2]
                
                # Limpiar texto
                text_clean = self.clean_plate_text(text)
                
                # Aceptar si confianza es razonable y texto es válido
                if conf >= 0.15 and text_clean:
                    texts.append(text_clean)
                    
        if not texts:
            return None
            
        # Devolver el más frecuente
        counter = Counter(texts)
        return counter.most_common(1)[0][0]

    def clean_plate_text(self, text: str) -> str:
        """
        Limpia y corrige el texto de la placa
        
        Args:
            text: Texto crudo del OCR
            
        Returns:
            Texto limpio y corregido
        """
        if not text:
            return ""
            
        # Limpiar espacios y convertir a mayúsculas
        text = text.replace(' ', '').replace('\n', '').upper()
        
        # Remover caracteres no válidos
        text = re.sub(r'[^A-Z0-9-]', '', text)
        
        # Correcciones comunes de OCR
        corrections = {
            'O': '0', 'Q': '0', 'D': '0',
            'I': '1', 'L': '1', '|': '1',
            'S': '5', 'B': '8',
            'Z': '2', 'G': '6'
        }
        
        # Si tiene guión, corregir lado derecho como numérico
        if '-' in text:
            parts = text.split('-')
            if len(parts) == 2:
                left, right = parts
                # Corregir lado derecho
                right_corrected = ''.join(corrections.get(ch, ch) for ch in right)
                text = f"{left}-{right_corrected}"
        else:
            # Aplicar correcciones a todo el texto
            text = ''.join(corrections.get(ch, ch) for ch in text)
            
        # Intentar insertar guión si no existe y longitud es 6
        if '-' not in text and len(text) == 6:
            text = f"{text[:3]}-{text[3:]}"
            
        return text

    def validate_plate(self, plate_text: str) -> bool:
        """
        Valida si el texto de la placa tiene formato válido
        
        Args:
            plate_text: Texto de la placa
            
        Returns:
            True si es válida, False en caso contrario
        """
        if not plate_text or len(plate_text) < 3:
            return False
            
        # Verificar patrones específicos
        for pattern in self.plate_patterns:
            if re.match(pattern, plate_text):
                return True
                
        # Permitir variaciones menores: mezcla de letras/números con longitud 5-8
        if re.match(r'^[A-Z0-9-]{5,8}$', plate_text):
            return True
            
        return False

    def detect_and_read(self, frame: np.ndarray) -> List[Dict]:
        """
        Pipeline completo: detectar bboxes de placa -> crop -> enhance -> OCR -> validar
        
        Args:
            frame: Frame BGR
            
        Returns:
            Lista de resultados: [{'bbox':(...), 'plate': str|None, 'valid': bool, 'conf': float}, ...]
        """
        # Detectar placas
        detected = self.detect_plate_bboxes(frame)
        outputs = []
        
        for d in detected:
            bbox = d['bbox']
            conf = d.get('conf', 0.0)
            
            # Cortar región de la placa
            crop = self._safe_crop(frame, bbox)
            if crop.size == 0:
                continue
                
            # OCR
            plate_text = self.ocr_plate(crop, attempts=3)
            
            # Validar
            valid = False
            if plate_text and self.validate_plate(plate_text):
                valid = True
                self.total_valid_plates += 1
                
            outputs.append({
                'bbox': bbox,
                'plate': plate_text,
                'valid': valid,
                'conf': conf,
                'class': d.get('class', 0)
            })
            
        return outputs

    def get_statistics(self) -> Dict:
        """
        Obtiene estadísticas del sistema ALPR
        
        Returns:
            Diccionario con estadísticas
        """
        success_rate = 0
        if self.total_detections > 0:
            success_rate = (self.total_valid_plates / self.total_detections) * 100
            
        return {
            'total_detections': self.total_detections,
            'valid_plates': self.total_valid_plates,
            'success_rate': success_rate,
            'enhancement_used': self.enhancement_used,
            'enhancer_available': self.enhancer.available
        }

    def reset_statistics(self):
        """Reinicia las estadísticas"""
        self.total_detections = 0
        self.total_valid_plates = 0
        self.enhancement_used = 0
