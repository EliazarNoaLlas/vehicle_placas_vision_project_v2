# 📊 Diagramas del Sistema de Análisis Vehicular

## 1. Arquitectura General del Sistema

```mermaid
graph TD
    A[Video Input] --> B[Frame Extraction]
    B --> C[YOLOv8 Vehicle Detection]
    C --> D[Color Detection HSV]
    C --> E[Plate Detection Heuristic]
    E --> F[EasyOCR Text Recognition]
    D --> G[Vehicle Tracking SORT]
    F --> G
    G --> H[Speed Calculation]
    H --> I[Data Analysis]
    I --> J[CSV Export]
    I --> K[Video Export]
    I --> L[GUI Display]
    
    style A fill:#e1f5fe
    style J fill:#e8f5e8
    style K fill:#e8f5e8
    style L fill:#fff3e0
    style C fill:#ffebee
    style E fill:#fce4ec
    style F fill:#f3e5f5
```

## 2. Pipeline de Detección de Placas

```mermaid
flowchart TD
    A[Vehicle Bbox] --> B[Multiple Search Regions]
    B --> C[Region 1: Lower Central]
    B --> D[Region 2: Lower Extended]
    B --> E[Region 3: Center Frontal]
    
    C --> F[Plate Characteristics Check]
    D --> F
    E --> F
    
    F --> G{Has Plate Characteristics?}
    G -->|Yes| H[Plate Bbox Found]
    G -->|No| I[Try Next Region]
    I --> F
    
    H --> J[Multiple Preprocessing Methods]
    J --> K[Method 1: Standard]
    J --> L[Method 2: Alternative]
    J --> M[Method 3: Enhanced Contrast]
    
    K --> N[EasyOCR Recognition]
    L --> N
    M --> N
    
    N --> O[Best Result Selection]
    O --> P[Plate Text Validation]
    P --> Q[Final Plate Text]
    
    style A fill:#e3f2fd
    style Q fill:#e8f5e8
    style F fill:#fff3e0
    style N fill:#fce4ec
```

## 3. Sistema de Tracking de vehiculos

```mermaid
sequenceDiagram
    participant D as Detections
    participant T as Tracker
    participant K as Kalman Filter
    participant A as Association
    participant V as Validation
    
    D->>T: New Detections
    T->>K: Predict Current Tracks
    K-->>T: Predicted Positions
    T->>A: Associate Detections with Tracks
    A->>A: Calculate IoU Matrix
    A->>A: Feature Similarity
    A-->>T: Matched Pairs
    T->>T: Update Matched Tracks
    T->>T: Create New Tracks
    T->>V: Validate Track Quality
    V->>V: Check Movement Consistency
    V->>V: Verify Track Persistence
    V-->>T: Valid Tracks
    T->>T: Remove Invalid Tracks
    T-->>D: Active Tracks
```

## 4. Flujo de Procesamiento de Frames

```mermaid
flowchart LR
    A[Frame Input] --> B[Vehicle Detection]
    B --> C[Color Detection]
    B --> D[Plate Detection]
    D --> E[OCR Processing]
    C --> F[Tracking Update]
    E --> F
    F --> G[Speed Calculation]
    G --> H[Data Storage]
    H --> I[Visualization]
    I --> J[Output Frame]
    
    style A fill:#e1f5fe
    style J fill:#e8f5e8
    style B fill:#ffebee
    style D fill:#fce4ec
    style E fill:#f3e5f5
```

## 5. Estructura de Datos del Sistema

```mermaid
classDiagram
    class TrafficAnalysisSystem {
        +VideoProcessor video
        +VehicleDetector vehicle_detector
        +ColorDetector color_detector
        +PlateDetector plate_detector
        +PlateOCR plate_ocr
        +VehicleTracker tracker
        +List results
        +process_frame()
        +generate_summary()
    }
    
    class VehicleDetector {
        +YOLO model
        +float confidence
        +detect()
        +detect_batch()
    }
    
    class PlateDetector {
        +detect_plate_in_vehicle()
        +_has_plate_characteristics()
    }
    
    class PlateOCR {
        +EasyOCR reader
        +preprocess_plate()
        +read_plate()
        +read_multiple_attempts()
    }
    
    class VehicleTracker {
        +List tracks
        +update()
        +_associate_dynamic()
    }
    
    TrafficAnalysisSystem --> VehicleDetector
    TrafficAnalysisSystem --> PlateDetector
    TrafficAnalysisSystem --> PlateOCR
    TrafficAnalysisSystem --> VehicleTracker
```

## 6. Paleta de Colores HSV

```mermaid
graph LR
    A[Color Detection] --> B[HSV Conversion]
    B --> C[Color Categories]
    
    C --> D[Red Family]
    C --> E[Blue Family]
    C --> F[Green Family]
    C --> G[Yellow Family]
    C --> H[Gray Family]
    C --> I[Other Colors]
    
    D --> D1[rojo]
    D --> D2[rojo_oscuro]
    D --> D3[rojo_claro]
    
    E --> E1[azul]
    E --> E2[azul_oscuro]
    E --> E3[azul_claro]
    
    F --> F1[verde]
    F --> F2[verde_oscuro]
    F --> F3[verde_claro]
    
    style A fill:#e1f5fe
    style D fill:#ffebee
    style E fill:#e3f2fd
    style F fill:#e8f5e8
    style G fill:#fffde7
    style H fill:#fafafa
```

## 7. Métodos de Preprocesamiento de Placas

```mermaid
flowchart TD
    A[Plate Image] --> B[Method 1: Standard]
    A --> C[Method 2: Alternative]
    A --> D[Method 3: Enhanced Contrast]
    
    B --> B1[Grayscale Conversion]
    B1 --> B2[Resize to 100px height]
    B2 --> B3[CLAHE Enhancement]
    B3 --> B4[Bilateral Filter]
    B4 --> B5[Median Filter]
    B5 --> B6[Contrast Stretching]
    B6 --> B7[Adaptive Threshold]
    B7 --> B8[Morphological Operations]
    
    C --> C1[Grayscale Conversion]
    C1 --> C2[2x Upscaling]
    C2 --> C3[Gaussian Blur]
    C3 --> C4[Adaptive Threshold]
    
    D --> D1[Grayscale Conversion]
    D1 --> D2[Contrast Enhancement]
    D2 --> D3[Median Filter]
    
    B8 --> E[EasyOCR Recognition]
    C4 --> E
    D3 --> E
    
    E --> F[Best Result Selection]
    F --> G[Plate Text Output]
    
    style A fill:#e1f5fe
    style G fill:#e8f5e8
    style B fill:#fff3e0
    style C fill:#fce4ec
    style D fill:#f3e5f5
```

## 8. Validación de Características de Placa

```mermaid
flowchart TD
    A[Plate Region] --> B[Contrast Check]
    B --> C{Contrast > 30?}
    C -->|No| D[Reject Region]
    C -->|Yes| E[Edge Detection]
    
    E --> F[Canny Edge Detection]
    F --> G[Edge Density Check]
    G --> H{Density > 0.05?}
    H -->|No| D
    H -->|Yes| I[Shape Analysis]
    
    I --> J[Find Contours]
    J --> K[Largest Contour]
    K --> L[Polygonal Approximation]
    L --> M{4+ Vertices?}
    M -->|No| D
    M -->|Yes| N[Accept as Plate]
    
    style A fill:#e1f5fe
    style N fill:#e8f5e8
    style D fill:#ffebee
    style C fill:#fff3e0
    style H fill:#fff3e0
    style M fill:#fff3e0
```

## 9. Flujo de Datos de Resultados

```mermaid
flowchart LR
    A[Frame Processing] --> B[Vehicle Data]
    B --> C[Track Information]
    C --> D[Plate Information]
    D --> E[Color Information]
    E --> F[Speed Information]
    
    F --> G[Data Aggregation]
    G --> H[CSV Export]
    G --> I[Video Export]
    G --> J[GUI Display]
    
    H --> K[Statistical Analysis]
    I --> L[Visual Results]
    J --> M[Real-time Monitoring]
    
    style A fill:#e1f5fe
    style K fill:#e8f5e8
    style L fill:#e8f5e8
    style M fill:#fff3e0
```

## 10. Interfaz de Usuario - Flujo de Trabajo

```mermaid
flowchart TD
    A[Start Application] --> B[Select Video]
    B --> C[Configure Parameters]
    C --> D[Start Processing]
    D --> E[Real-time Monitoring]
    
    E --> F[Progress Bar]
    E --> G[Live Statistics]
    E --> H[Video Preview]
    
    D --> I[Frame Processing]
    I --> J[Vehicle Detection]
    J --> K[Plate Recognition]
    K --> L[Data Collection]
    
    L --> M[Processing Complete]
    M --> N[Results Display]
    N --> O[Export Options]
    
    O --> P[Save CSV]
    O --> Q[Save Video]
    O --> R[View Statistics]
    
    style A fill:#e1f5fe
    style M fill:#e8f5e8
    style P fill:#fff3e0
    style Q fill:#fff3e0
    style R fill:#fff3e0
```
