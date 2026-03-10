"""
Módulo de reconocimiento OCR de placas vehiculares
"""

import cv2
import numpy as np
import easyocr
import re
from typing import Tuple, Optional, Dict


class PlateOCR:
    """Reconocedor OCR de placas vehiculares"""

    def __init__(self, languages: list = ['es', 'en']):
        """
        Inicializa el lector OCR

        Args:
            languages: Lista de idiomas para OCR
        """
        print(f"🔄 Inicializando EasyOCR con idiomas: {languages}")
        self.reader = easyocr.Reader(languages, gpu=False)
        print(f"✅ EasyOCR listo")
        self.frame_count = 0

        # Patrones de placas peruanas
        # Formato antiguo: AAA-123 (3 letras + 3 números)
        # Formato nuevo: ABC-123 o A1B-234
        self.plate_patterns = [
            r'^[A-Z]{3}-\d{3}$',  # AAA-123
            r'^[A-Z]\d[A-Z]-\d{3}$',  # A1B-234
            r'^[A-Z]{2}\d-\d{3}$',  # AB1-234
        ]

    def preprocess_plate(self, plate_img: np.ndarray) -> np.ndarray:
        """
        Preprocesa la imagen de la placa para mejorar OCR con múltiples técnicas

        Args:
            plate_img: Imagen de la placa en BGR

        Returns:
            Imagen procesada
        """
        # Convertir a escala de grises
        gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)

        # Redimensionar para mejor OCR (altura mínima 100px para mejor calidad)
        h, w = gray.shape
        if h < 100:
            scale = 100 / h
            new_w = int(w * scale)
            gray = cv2.resize(gray, (new_w, 100), interpolation=cv2.INTER_CUBIC)

        # Mejorar contraste con CLAHE
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)

        # Aplicar filtro bilateral para reducir ruido
        gray = cv2.bilateralFilter(gray, 11, 17, 17)

        # Aplicar filtro de mediana para reducir ruido adicional
        gray = cv2.medianBlur(gray, 3)

        # Mejorar contraste con stretching
        gray = cv2.convertScaleAbs(gray, alpha=1.2, beta=10)

        # Binarización adaptativa mejorada
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 15, 2
        )

        # Morphological operations para limpiar
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        
        # Eliminar ruido pequeño
        kernel_noise = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_noise)

        return binary

    def read_plate(self,
                   frame: np.ndarray,
                   plate_bbox: Tuple[int, int, int, int],
                   preprocess: bool = True) -> Optional[str]:
        """
        Lee el texto de una placa con múltiples intentos

        Args:
            frame: Frame completo BGR
            plate_bbox: Bounding box de la placa (x1, y1, x2, y2)
            preprocess: Si aplicar preprocesamiento

        Returns:
            Texto de la placa o None
        """
        x1, y1, x2, y2 = plate_bbox

        # Validar bbox
        if x1 >= x2 or y1 >= y2:
            return None

        # Recortar placa
        plate_img = frame[y1:y2, x1:x2]

        if plate_img.size == 0:
            return None

        # Intentar múltiples métodos de preprocesamiento
        processed_images = []
        
        if preprocess:
            # Método 1: Preprocesamiento estándar
            processed_images.append(self.preprocess_plate(plate_img))
            
            # Método 2: Preprocesamiento alternativo
            gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, (gray.shape[1] * 2, gray.shape[0] * 2), interpolation=cv2.INTER_CUBIC)
            gray = cv2.GaussianBlur(gray, (3, 3), 0)
            gray = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
            processed_images.append(gray)
            
            # Método 3: Preprocesamiento con contraste mejorado
            gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
            gray = cv2.convertScaleAbs(gray, alpha=1.5, beta=30)
            gray = cv2.medianBlur(gray, 3)
            processed_images.append(gray)
        else:
            processed_images.append(cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY))

        # Intentar OCR en cada imagen procesada
        all_results = []
        
        for i, processed_img in enumerate(processed_images):
            try:
                results = self.reader.readtext(processed_img, detail=1)
                
                if results:
                    for result in results:
                        text = result[1]
                        confidence = result[2]
                        
                        # Filtrar si la confianza es muy baja
                        if confidence < 0.15:  # Más permisivo
                            continue
                            
                        # Limpiar y formatear texto
                        plate_text = self.clean_plate_text(text)
                        
                        if plate_text:
                            all_results.append((plate_text, confidence, i))

            except Exception as e:
                if self.frame_count % 100 == 0:
                    print(f"⚠️ Error en OCR método {i}: {e}")
                continue

        if not all_results:
            # Debug: mostrar cuando no se encuentra texto
            if self.frame_count % 100 == 0:
                print(f"🔍 OCR: No se encontró texto en placa (frame {self.frame_count})")
            return None

        # Seleccionar el mejor resultado
        best_result = max(all_results, key=lambda x: x[1])
        plate_text = best_result[0]

        # Validar formato
        if self.validate_plate_format(plate_text):
            return plate_text

        return None

    def clean_plate_text(self, text: str) -> str:
        """
        Limpia y formatea el texto de la placa

        Args:
            text: Texto crudo del OCR

        Returns:
            Texto limpio
        """
        # Remover espacios
        text = text.replace(' ', '')

        # Convertir a mayúsculas
        text = text.upper()

        # Remover caracteres no alfanuméricos excepto guión
        text = re.sub(r'[^A-Z0-9-]', '', text)

        # Correcciones comunes OCR
        # O → 0, I → 1, S → 5, etc.
        corrections = {
            'O': '0',
            'I': '1',
            'L': '1',
            'S': '5',
            'Z': '2',
            'B': '8'
        }

        # Aplicar correcciones solo a la parte numérica
        parts = text.split('-')
        if len(parts) == 2:
            letters, numbers = parts
            # Corregir números
            for old, new in corrections.items():
                numbers = numbers.replace(old, new)
            text = f"{letters}-{numbers}"

        # Agregar guión si falta (formato AAA123 → AAA-123)
        if '-' not in text and len(text) == 6:
            text = f"{text[:3]}-{text[3:]}"

        return text

    def validate_plate_format(self, plate_text: str) -> bool:
        """
        Valida si el texto tiene formato de placa peruana

        Args:
            plate_text: Texto de la placa

        Returns:
            True si es válido
        """
        for pattern in self.plate_patterns:
            if re.match(pattern, plate_text):
                return True

        # Validación más flexible
        # Patrón básico: al menos 3 caracteres alfanuméricos + guión + al menos 2 números
        if re.match(r'^[A-Z0-9]{3,6}-\d{2,4}$', plate_text):
            return True
        
        # Patrón sin guión pero con formato similar
        if re.match(r'^[A-Z0-9]{5,8}$', plate_text):
            return True

        return False

    def read_multiple_attempts(self,
                              frame: np.ndarray,
                              plate_bbox: Tuple[int, int, int, int],
                              attempts: int = 3) -> Optional[str]:
        """
        Intenta leer la placa múltiples veces con diferentes configuraciones

        Args:
            frame: Frame completo
            plate_bbox: Bounding box de la placa
            attempts: Número de intentos

        Returns:
            Mejor lectura de placa
        """
        results = []

        for i in range(attempts):
            if i == 0:
                # Intento normal con preprocesamiento
                text = self.read_plate(frame, plate_bbox, preprocess=True)
            elif i == 1:
                # Sin preprocesamiento
                text = self.read_plate(frame, plate_bbox, preprocess=False)
            else:
                # Con ajuste de contraste adicional
                x1, y1, x2, y2 = plate_bbox
                plate_img = frame[y1:y2, x1:x2]
                enhanced = cv2.convertScaleAbs(plate_img, alpha=1.5, beta=30)
                text = self.read_plate(enhanced, (0, 0, x2-x1, y2-y1), True)

            if text:
                results.append(text)

        if not results:
            return None

        # Retornar el más común
        from collections import Counter
        counter = Counter(results)
        return counter.most_common(1)[0][0]

    def get_plate_info(self,
                      frame: np.ndarray,
                      plate_bbox: Tuple[int, int, int, int]) -> Dict:
        """
        Obtiene información completa de la placa

        Args:
            frame: Frame completo
            plate_bbox: Bounding box de la placa

        Returns:
            Diccionario con información
        """
        plate_text = self.read_multiple_attempts(frame, plate_bbox)

        info = {
            'text': plate_text,
            'valid': False,
            'format': 'unknown'
        }

        if plate_text:
            info['valid'] = self.validate_plate_format(plate_text)

            # Determinar formato
            if re.match(r'^[A-Z]{3}-\d{3}$', plate_text):
                info['format'] = 'old_format'  # Formato antiguo
            elif re.match(r'^[A-Z]\d[A-Z]-\d{3}$', plate_text):
                info['format'] = 'new_format'  # Formato nuevo

        return info

    def update_frame_count(self, frame_count: int):
        """Actualiza el contador de frames para debug"""
        self.frame_count = frame_count