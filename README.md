# 🐄 Detección de Ganado con YOLOv8

Un proyecto de visión por computadora para la detección y localización automática de ganado en imágenes aéreas capturadas por drones (UAV) utilizando YOLOv8.

## Descripción General del Proyecto

Este proyecto implementa un modelo de detección de objetos de última generación basado en YOLOv8 para identificar y localizar ganado en imágenes aéreas capturadas por Vehículos Aéreos No Tripulados (UAV). El modelo se entrena en un conjunto de datos completo que contiene 2,368 imágenes anotadas con anotaciones precisas de cuadros delimitadores.

### Características Principales
- **Arquitectura YOLOv8**: Utiliza el último modelo YOLOv8 para detección de objetos en tiempo real
- **Imágenes de UAV**: Entrenado en imágenes aéreas proporcionando una perspectiva única para monitoreo de ganado
- **Alta Precisión**: Pesos de modelo optimizados para detección confiable de ganado
- **Escalable**: Capaz de procesar operaciones de monitoreo de ganado a gran escala
- **Fácil Integración**: Modelos pre-entrenados listos para inferencia

## Conjunto de Datos

**Fuente**: Roboflow - Detección de Ganado con Imágenes de UAV (v1)  
**Licencia**: CC BY 4.0  
**Tamaño**: 2,368 imágenes anotadas  
**Formato**: Formato YOLOv8 con anotaciones de cuadros delimitadores

### División de Datos
- **Conjunto de Entrenamiento**: Imágenes y etiquetas para entrenar el modelo
- **Conjunto de Validación**: Imágenes y etiquetas para validar el modelo
- **Conjunto de Prueba**: Imágenes y etiquetas para probar el modelo

### Preprocesamiento
- Orientación automática de datos de píxeles (eliminación de EXIF)
- Redimensionado a 640x640 (Estiramiento)
- Múltiples versiones aumentadas creadas para entrenamiento robusto

## Inicio Rápido

### Requisitos Previos
- Python 3.8 o superior
- CUDA 11.0+ (GPU recomendada)
- PyTorch 1.9+
- Jupyter Notebook

### Instalación

```bash
# Clonar el repositorio
git clone https://github.com/yourusername/cattle-detection-yolov8.git
cd cattle-detection-yolov8

# Crear entorno virtual
python -m venv venv
source venv/bin/activate  # En Windows: venv\Scripts\activate

# Instalar dependencias
pip install -r requirements.txt
```

### Entrenamiento

```python
from ultralytics import YOLO

# Cargar un modelo
model = YOLO('yolov8n.pt')

# Entrenar el modelo
results = model.train(
    data='cows.yolov8/data.yaml',
    epochs=100,
    imgsz=640,
    device=0  # Dispositivo GPU
)
```

### Inferencia

```python
from ultralytics import YOLO

# Cargar modelo entrenado
model = YOLO('Output/train10/best.pt')

# Predicción en imagen
results = model.predict(source='path/to/image.jpg')

# Visualizar resultados
results[0].show()
```

## Rendimiento del Modelo

Los modelos entrenados están disponibles en el directorio `Output/`:

| Modelo | Épocas | Estado |
|--------|--------|--------|
| train10 | 100 | Mejores pesos: `best.pt` |
| train2 | 100 | Último punto de control: `last.pt` |

Los resultados incluyendo precisión, recall y métricas de mAP se registran en `results.csv`.

## Estructura del Proyecto

```
├── cows.yolov8/                 # Conjunto de datos en formato YOLOv8
│   ├── data.yaml               # Configuración del conjunto de datos
│   ├── train/                  # Imágenes y etiquetas de entrenamiento
│   ├── valid/                  # Imágenes y etiquetas de validación
│   └── test/                   # Imágenes y etiquetas de prueba
├── Output/                      # Salidas de entrenamiento
│   ├── train10/                # Mejores resultados de entrenamiento
│   │   ├── best.pt            # Mejores pesos del modelo
│   │   ├── last.pt            # Último punto de control
│   │   ├── args.yaml          # Argumentos de entrenamiento
│   │   └── results.csv        # Métricas de rendimiento
│   └── train2/                 # Ejecución de entrenamiento alternativa
├── cows_yolo1.ipynb           # Cuaderno 1 para entrenamiento/inferencia
├── cows-yolo.ipynb            # Cuaderno 2 para entrenamiento/inferencia
└── README.md                    # Este archivo
```

## Cuadernos

Se proporcionan dos cuadernos de Jupyter para experimentación y análisis:

- **`cows_yolo1.ipynb`**: Canalización inicial de entrenamiento y evaluación
- **`cows-yolo.ipynb`**: Enfoques alternativos y experimentos

## 🔧 Tecnologías Utilizadas

- **YOLOv8**: Marco de detección de objetos
- **PyTorch**: Marco de aprendizaje profundo
- **Python**: Lenguaje de programación
- **Jupyter**: Cuadernos interactivos para desarrollo
- **Roboflow**: Gestión de conjuntos de datos y anotación

## Ejemplos de Uso

### Detección de una Imagen Individual
```python
from ultralytics import YOLO

model = YOLO('Output/train10/best.pt')
results = model.predict('field.jpg', conf=0.5)
```

### Procesamiento por Lotes
```python
import os
from ultralytics import YOLO

model = YOLO('Output/train10/best.pt')

for image_file in os.listdir('images/'):
    if image_file.endswith(('.jpg', '.png')):
        results = model.predict(f'images/{image_file}')
```

### Procesamiento de Video
```python
from ultralytics import YOLO

model = YOLO('Output/train10/best.pt')
results = model.predict('drone_footage.mp4', conf=0.5, save=True)
```

## Resultados y Métricas

Los resultados del entrenamiento se guardan en `Output/train10/results.csv` incluyendo:
- Métricas de pérdida (pérdida de caja, pérdida de clase, pérdida dfl)
- Precisión y Recuperación
- Precisión Promedio Media (mAP@0.5 y mAP@0.5:0.95)

## Contribuir

¡Las contribuciones son bienvenidas! Por favor siéntete libre de:
1. Hacer un fork del repositorio
2. Crear una rama de característica (`git checkout -b feature/improvement`)
3. Confirmar cambios (`git commit -m 'Agregar mejora'`)
4. Empujar a la rama (`git push origin feature/improvement`)
5. Abrir una Solicitud de Extracción

## Licencia

Este conjunto de datos está licenciado bajo CC BY 4.0. Consulta el archivo LICENSE para obtener más detalles.

El modelo YOLOv8 es parte del repositorio de Ultralytics y está disponible bajo la licencia AGPL-3.0.


## Referencias

- [Documentación de YOLOv8](https://docs.ultralytics.com/)
- [Conjunto de Datos de Roboflow](https://universe.roboflow.com/lairg-mfclj/cattle-detection-with-uav-image)
- [Papers de YOLO](https://arxiv.org/abs/2309.02676)

