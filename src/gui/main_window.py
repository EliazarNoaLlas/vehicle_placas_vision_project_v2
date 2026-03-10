"""
Interfaz gráfica principal del sistema de análisis vehicular
"""

import sys
import cv2
import numpy as np
from pathlib import Path
from typing import Optional
import threading
import time

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
    QPushButton, QLabel, QFileDialog, QProgressBar, QTextEdit,
    QSpinBox, QCheckBox, QGroupBox, QGridLayout, QMessageBox,
    QTabWidget, QTableWidget, QTableWidgetItem, QHeaderView,
    QSplitter, QFrame
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer
from PyQt5.QtGui import QPixmap, QImage, QFont

# Importar el sistema de análisis
sys.path.append(str(Path(__file__).parent.parent))
from app import TrafficAnalysisSystem


class VideoProcessorThread(QThread):
    """Thread para procesar video en segundo plano"""
    
    progress_updated = pyqtSignal(int)
    frame_processed = pyqtSignal(np.ndarray)
    processing_finished = pyqtSignal(object)  # DataFrame con resultados
    error_occurred = pyqtSignal(str)
    
    def __init__(self, video_path, output_dir, max_frames=None, save_video=True, save_csv=True):
        super().__init__()
        self.video_path = video_path
        self.output_dir = output_dir
        self.max_frames = max_frames
        self.save_video = save_video
        self.save_csv = save_csv
        self.system = None
        self.is_running = True
        
    def run(self):
        try:
            # Crear sistema
            self.system = TrafficAnalysisSystem(
                video_path=self.video_path,
                output_dir=self.output_dir,
                save_video=self.save_video,
                save_csv=self.save_csv
            )
            
            # Procesar video
            results = self.system.process_video(
                display=False,
                max_frames=self.max_frames
            )
            
            if self.is_running:
                self.processing_finished.emit(results)
                
        except Exception as e:
            if self.is_running:
                self.error_occurred.emit(str(e))
    
    def stop(self):
        self.is_running = False
        self.quit()
        self.wait()


class MainWindow(QMainWindow):
    """Ventana principal de la aplicación"""
    
    def __init__(self):
        super().__init__()
        self.video_path = None
        self.image_path = None
        self.output_dir = "data/output"
        self.processing_thread = None
        
        self.init_ui()
        
    def init_ui(self):
        """Inicializar la interfaz de usuario"""
        self.setWindowTitle("🚗 Sistema de Análisis de Tráfico Vehicular")
        self.setGeometry(100, 100, 1200, 800)
        
        # Widget central
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Layout principal
        main_layout = QHBoxLayout(central_widget)
        
        # Splitter para dividir la ventana
        splitter = QSplitter(Qt.Horizontal)
        main_layout.addWidget(splitter)
        
        # Panel izquierdo - Controles
        left_panel = self.create_control_panel()
        splitter.addWidget(left_panel)
        
        # Panel derecho - Resultados y visualización
        right_panel = self.create_results_panel()
        splitter.addWidget(right_panel)
        
        # Configurar proporciones del splitter
        splitter.setSizes([400, 800])
        
    def create_control_panel(self):
        """Crear panel de controles"""
        panel = QFrame()
        panel.setFrameStyle(QFrame.StyledPanel)
        layout = QVBoxLayout(panel)
        
        # Título
        title = QLabel("🎛️ Configuracion")
        title.setFont(QFont("Arial", 14, QFont.Bold))
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)
        
        # Grupo de archivos
        file_group = QGroupBox("📁 Archivos")
        file_layout = QVBoxLayout(file_group)
        
        # Selección de video
        self.video_label = QLabel("Video: No seleccionado")
        self.video_label.setWordWrap(True)
        file_layout.addWidget(self.video_label)
        
        self.select_video_btn = QPushButton("📹 Seleccionar Video")
        self.select_video_btn.clicked.connect(self.select_video)
        file_layout.addWidget(self.select_video_btn)
        
        # Separador
        separator = QFrame()
        separator.setFrameShape(QFrame.HLine)
        separator.setFrameShadow(QFrame.Sunken)
        file_layout.addWidget(separator)
        
        # Selección de imagen
        self.image_label = QLabel("Imagen: No seleccionada")
        self.image_label.setWordWrap(True)
        file_layout.addWidget(self.image_label)
        
        self.select_image_btn = QPushButton("🖼️ Seleccionar Imagen")
        self.select_image_btn.clicked.connect(self.select_image)
        file_layout.addWidget(self.select_image_btn)
        
        self.process_image_btn = QPushButton("🔍 Procesar Imagen")
        self.process_image_btn.clicked.connect(self.process_image)
        self.process_image_btn.setEnabled(False)
        self.process_image_btn.setStyleSheet("QPushButton { background-color: #2196F3; color: white; font-weight: bold; }")
        file_layout.addWidget(self.process_image_btn)
        
        # Directorio de salida
        self.output_label = QLabel(f"Salida: {self.output_dir}")
        self.output_label.setWordWrap(True)
        file_layout.addWidget(self.output_label)
        
        self.select_output_btn = QPushButton("📂 Seleccionar Directorio de Salida")
        self.select_output_btn.clicked.connect(self.select_output_dir)
        file_layout.addWidget(self.select_output_btn)
        
        layout.addWidget(file_group)
        
        # Grupo de opciones
        options_group = QGroupBox("⚙️ Opciones de Procesamiento")
        options_layout = QGridLayout(options_group)
        
        # Máximo de frames
        options_layout.addWidget(QLabel("Máx. Frames:"), 0, 0)
        self.max_frames_spin = QSpinBox()
        self.max_frames_spin.setRange(0, 999999)
        self.max_frames_spin.setValue(0)  # 0 = todos los frames
        self.max_frames_spin.setSpecialValueText("Todos")
        options_layout.addWidget(self.max_frames_spin, 0, 1)
        
        # Guardar video
        self.save_video_cb = QCheckBox("Guardar Video Procesado")
        self.save_video_cb.setChecked(True)
        options_layout.addWidget(self.save_video_cb, 1, 0, 1, 2)
        
        # Guardar CSV
        self.save_csv_cb = QCheckBox("Guardar Resultados CSV")
        self.save_csv_cb.setChecked(True)
        options_layout.addWidget(self.save_csv_cb, 2, 0, 1, 2)
        
        layout.addWidget(options_group)
        
        # Grupo de procesamiento
        process_group = QGroupBox("🚀 Procesamiento")
        process_layout = QVBoxLayout(process_group)
        
        # Botones de control
        self.start_btn = QPushButton("▶️ Iniciar Procesamiento")
        self.start_btn.clicked.connect(self.start_processing)
        self.start_btn.setStyleSheet("QPushButton { background-color: #4CAF50; color: white; font-weight: bold; }")
        process_layout.addWidget(self.start_btn)
        
        self.stop_btn = QPushButton("⏹️ Detener")
        self.stop_btn.clicked.connect(self.stop_processing)
        self.stop_btn.setEnabled(False)
        self.stop_btn.setStyleSheet("QPushButton { background-color: #f44336; color: white; font-weight: bold; }")
        process_layout.addWidget(self.stop_btn)

        # Barra de progreso
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        process_layout.addWidget(self.progress_bar)
        
        # Estado
        self.status_label = QLabel("Listo para procesar")
        self.status_label.setAlignment(Qt.AlignCenter)
        process_layout.addWidget(self.status_label)
        
        layout.addWidget(process_group)
        
        # Espaciador
        layout.addStretch()
        
        return panel
    
    def create_results_panel(self):
        """Crear panel de resultados"""
        panel = QFrame()
        panel.setFrameStyle(QFrame.StyledPanel)
        layout = QVBoxLayout(panel)
        
        # Título
        title = QLabel("📊 Resultados")
        title.setFont(QFont("Arial", 14, QFont.Bold))
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)
        
        # Pestañas
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)
        
        # Pestaña de estadísticas
        stats_tab = QWidget()
        stats_layout = QVBoxLayout(stats_tab)
        
        self.stats_text = QTextEdit()
        self.stats_text.setReadOnly(True)
        self.stats_text.setFont(QFont("Consolas", 10))
        stats_layout.addWidget(self.stats_text)
        
        self.tabs.addTab(stats_tab, "📈 Estadísticas")
        
        # Pestaña de datos
        data_tab = QWidget()
        data_layout = QVBoxLayout(data_tab)
        
        self.data_table = QTableWidget()
        self.data_table.setAlternatingRowColors(True)
        self.data_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        data_layout.addWidget(self.data_table)
        
        self.tabs.addTab(data_tab, "📋 Datos")
        
        # Pestaña de logs
        logs_tab = QWidget()
        logs_layout = QVBoxLayout(logs_tab)
        
        self.logs_text = QTextEdit()
        self.logs_text.setReadOnly(True)
        self.logs_text.setFont(QFont("Consolas", 9))
        logs_layout.addWidget(self.logs_text)
        
        self.tabs.addTab(logs_tab, "📝 Logs")
        
        return panel
    
    def select_video(self):
        """Seleccionar archivo de video"""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Seleccionar Video",
            "",
            "Archivos de Video (*.mp4 *.avi *.mov *.mkv);;Todos los archivos (*)"
        )
        
        if file_path:
            self.video_path = file_path
            self.video_label.setText(f"Video: {Path(file_path).name}")
            self.log_message(f"Video seleccionado: {file_path}")
    
    def select_output_dir(self):
        """Seleccionar directorio de salida"""
        dir_path = QFileDialog.getExistingDirectory(
            self,
            "Seleccionar Directorio de Salida",
            self.output_dir
        )
        
        if dir_path:
            self.output_dir = dir_path
            self.output_label.setText(f"Salida: {dir_path}")
            self.log_message(f"Directorio de salida: {dir_path}")
    
    def select_image(self):
        """Seleccionar archivo de imagen"""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Seleccionar Imagen",
            "",
            "Archivos de Imagen (*.jpg *.jpeg *.png *.bmp *.tiff);;Todos los archivos (*)"
        )
        
        if file_path:
            self.image_path = file_path
            self.image_label.setText(f"Imagen: {Path(file_path).name}")
            self.process_image_btn.setEnabled(True)
            self.log_message(f"Imagen seleccionada: {file_path}")
    
    def process_image(self):
        """Procesar imagen para detectar placas"""
        if not self.image_path:
            QMessageBox.warning(self, "Error", "Por favor selecciona una imagen")
            return
        
        if not Path(self.image_path).exists():
            QMessageBox.critical(self, "Error", "El archivo de imagen no existe")
            return
        
        try:
            # Importar detectores
            from detection.vehicle_detector import VehicleDetector, PlateDetector
            from detection.plate_detector import PlateOCR
            
            # Inicializar detectores
            vehicle_detector = VehicleDetector(confidence=0.4)
            plate_detector = PlateDetector()
            plate_ocr = PlateOCR(languages=['es', 'en'])
            
            # Cargar imagen
            import cv2
            image = cv2.imread(self.image_path)
            if image is None:
                QMessageBox.critical(self, "Error", "No se pudo cargar la imagen")
                return
            
            # Detectar vehiculos
            detections = vehicle_detector.detect(image)
            
            # Buscar placas en cada vehículo
            plates_found = []
            for detection in detections:
                bbox = detection['bbox']
                plate_bbox = plate_detector.detect_plate_in_vehicle(image, bbox)
                if plate_bbox:
                    plate_text = plate_ocr.read_plate(image, plate_bbox)
                    if plate_text:
                        plates_found.append(plate_text)
            
            # Mostrar resultados
            if plates_found:
                results_text = "🔍 PLACAS DETECTADAS:\n\n"
                for i, plate_text in enumerate(plates_found, 1):
                    results_text += f"✅ Placa {i}: {plate_text}\n"
                
                # Mostrar en la pestaña de estadísticas
                self.stats_text.setText(results_text)
                self.tabs.setCurrentIndex(0)  # Cambiar a pestaña de estadísticas
                
                self.log_message(f"Procesamiento de imagen completado. {len(plates_found)} placas detectadas.")
                
            else:
                self.stats_text.setText("❌ No se detectaron placas en la imagen")
                self.tabs.setCurrentIndex(0)
                self.log_message("No se detectaron placas en la imagen")
                
        except Exception as e:
            error_msg = f"Error al procesar imagen: {str(e)}"
            self.log_message(error_msg)
            QMessageBox.critical(self, "Error", error_msg)
    
    def start_processing(self):
        """Iniciar procesamiento de video"""
        if not self.video_path:
            QMessageBox.warning(self, "Error", "Por favor selecciona un archivo de video")
            return
        
        if not Path(self.video_path).exists():
            QMessageBox.critical(self, "Error", "El archivo de video no existe")
            return
        
        # Configurar interfaz
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.status_label.setText("Procesando...")
        
        # Configurar opciones
        max_frames = self.max_frames_spin.value() if self.max_frames_spin.value() > 0 else None
        save_video = self.save_video_cb.isChecked()
        save_csv = self.save_csv_cb.isChecked()
        
        # Crear thread de procesamiento
        self.processing_thread = VideoProcessorThread(
            self.video_path, self.output_dir, max_frames, save_video, save_csv
        )
        
        # Conectar señales
        self.processing_thread.processing_finished.connect(self.on_processing_finished)
        self.processing_thread.error_occurred.connect(self.on_processing_error)
        
        # Iniciar procesamiento
        self.processing_thread.start()
        self.log_message("Iniciando procesamiento...")
    
    def stop_processing(self):
        """Detener procesamiento"""
        if self.processing_thread and self.processing_thread.isRunning():
            self.processing_thread.stop()
            self.status_label.setText("Deteniendo...")
            self.log_message("Deteniendo procesamiento...")
    
    def on_processing_finished(self, results):
        """Manejar finalización del procesamiento"""
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.progress_bar.setVisible(False)
        self.status_label.setText("Procesamiento completado")
        
        # Mostrar resultados
        self.display_results(results)
        self.log_message("Procesamiento completado exitosamente")
        
        QMessageBox.information(
            self, 
            "Procesamiento Completado", 
            f"El procesamiento se completó exitosamente.\nResultados guardados en: {self.output_dir}"
        )
    
    def on_processing_error(self, error_msg):
        """Manejar error en el procesamiento"""
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.progress_bar.setVisible(False)
        self.status_label.setText("Error en el procesamiento")
        
        self.log_message(f"Error: {error_msg}")
        QMessageBox.critical(self, "Error", f"Error durante el procesamiento:\n{error_msg}")
    
    def display_results(self, results):
        """Mostrar resultados en la interfaz"""
        if results is None or results.empty:
            self.stats_text.setText("No se encontraron resultados")
            return
        
        # Estadísticas
        stats_text = self.generate_stats_text(results)
        self.stats_text.setText(stats_text)
        
        # Datos en tabla
        self.populate_data_table(results)
    
    def generate_stats_text(self, df):
        """Generar texto de estadísticas"""
        stats = []
        stats.append("=" * 60)
        stats.append("📊 RESUMEN ESTADÍSTICO")
        stats.append("=" * 60)
        stats.append("")

        # Vehiculos unicos
        unique_vehicles = df['vehicle_id'].nunique()
        stats.append(f"🚗 Total de vehiculos detectados: {unique_vehicles}")

        # Velocidad promedio (por vehiculo unico)
        speeds_per_vehicle = df[df['speed_kmh'] > 0].groupby('vehicle_id')['speed_kmh'].mean()
        if len(speeds_per_vehicle) > 0:
            stats.append(f"🏎️  Velocidad promedio: {speeds_per_vehicle.mean():.2f} km/h")
            stats.append(f"   Velocidad maxima: {speeds_per_vehicle.max():.2f} km/h")
            stats.append(f"   Velocidad minima: {speeds_per_vehicle.min():.2f} km/h")

        # Distribucion por color (vehiculos unicos)
        colors_unique = df.dropna(subset=['color']).groupby('vehicle_id')['color'].first().value_counts()
        if len(colors_unique) > 0:
            stats.append(f"\n🎨 Colores mas comunes:")
            for color, count in colors_unique.head(5).items():
                stats.append(f"   - {color}: {count}")

        # Placas detectadas (vehiculos unicos con placas)
        plates_data = df.dropna(subset=['plate']).groupby('vehicle_id')['plate'].first()
        unique_plates = plates_data.nunique()
        stats.append(f"\n🔢 Placas detectadas: {unique_plates}")

        # Flujo vehicular
        total_time_minutes = df['timestamp'].max() / 60.0 if len(df) > 0 else 1.0
        flow = unique_vehicles / total_time_minutes
        stats.append(f"\n📈 Flujo vehicular: {flow:.2f} vehiculos/minuto")

        # Informacion adicional
        total_detections = len(df)
        avg_detections_per_vehicle = total_detections / unique_vehicles if unique_vehicles > 0 else 0
        stats.append(f"\n📊 Informacion adicional:")
        stats.append(f"   Total de detecciones: {total_detections}")
        stats.append(f"   Promedio de detecciones por vehiculo: {avg_detections_per_vehicle:.1f}")
        stats.append(f"   Duracion del video: {total_time_minutes:.1f} minutos")
        
        stats.append("\n" + "=" * 60)
        
        return "\n".join(stats)

    def populate_data_table(self, df):
        """Poblar tabla con datos desde un DataFrame de pandas"""
        # Validar entrada
        if df is None or df.empty:
            self.data_table.setRowCount(0)
            self.data_table.setColumnCount(0)
        return

        # Configurar tabla
        self.data_table.setRowCount(len(df))
        self.data_table.setColumnCount(len(df.columns))
        self.data_table.setHorizontalHeaderLabels(df.columns.astype(str).tolist())

        # Llenar datos
        for i, (_, row) in enumerate(df.iterrows()):
            for j, value in enumerate(row):
                item = QTableWidgetItem(str(value))
                item.setFlags(item.flags() ^ 0x2)  # Opcional: evita edición de celdas
                self.data_table.setItem(i, j, item)

        # Ajustar columnas automáticamente
        self.data_table.resizeColumnsToContents()
    
    def log_message(self, message):
        """Agregar mensaje al log"""
        timestamp = time.strftime("%H:%M:%S")
        log_entry = f"[{timestamp}] {message}"
        self.logs_text.append(log_entry)
        
        # Scroll al final
        cursor = self.logs_text.textCursor()
        cursor.movePosition(cursor.End)
        self.logs_text.setTextCursor(cursor)


def run_gui():
    """Función principal para ejecutar la GUI"""
    app = QApplication(sys.argv)
    
    # Configurar estilo
    app.setStyle('Fusion')
    
    # Crear ventana principal
    window = MainWindow()
    window.show()
    
    # Ejecutar aplicación
    sys.exit(app.exec_())


if __name__ == "__main__":
    run_gui()