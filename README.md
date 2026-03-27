# Workshop 2 - Machine Learning y Deep Learning Aplicado

Universidad EAFIT - Introducción a la Inteligencia Artificial (2026-01)

## Integrantes

- Felipe Gómez Daza
- Samuel Henao Castrillón
- Tomás Ramírez Galeano
- José David Cárdenas Lucas

## Descripción General

Este repositorio contiene el desarrollo de dos problemas supervisados:

1. **Clasificación**: detección de fatiga muscular a partir de señales EMG.
2. **Regresión**: estimación de edad a partir de imágenes faciales usando CNN.

Cada problema incluye implementación, procesamiento de datos, entrenamiento y evaluación.

## Estructura del Proyecto

```text
workshop_2/
├── README.md
├── clasificacion/
│   ├── ejercicio_1.py
│   ├── Patient1.csv
│   ├── Patient2.csv
│   └── Patient3.csv
└── regresion/
    └── age_regression_dataloader_pytorch.ipynb
```

## Requisitos

Se recomienda usar un entorno virtual con Python 3.10+.

### Dependencias

- pandas
- numpy
- scipy
- scikit-learn
- matplotlib
- seaborn
- tensorflow
- torch
- torchvision
- pillow
- kagglehub

Instalación sugerida:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\python -m pip install pandas numpy scipy scikit-learn matplotlib seaborn tensorflow torch torchvision pillow kagglehub
```

## Ejecución

### 1) Problema de Clasificación

Desde la raíz del proyecto:

```powershell
cd "workshop_2\clasificacion"
& "..\..\.venv\Scripts\python.exe" ".\ejercicio_1.py"
```

Si tu entorno virtual está en otra ruta, cambia la ruta del ejecutable de Python por la correspondiente.

### 2) Problema de Regresión

1. Abrir `workshop_2/regresion/age_regression_dataloader_pytorch.ipynb`.
2. Seleccionar kernel del entorno virtual.
3. Ejecutar celdas en orden.

## Problema 1 - Clasificación (EMG Fatiga Muscular)

### Resumen de la metodología

- Carga y unión de `Patient1.csv`, `Patient2.csv`, `Patient3.csv`.
- Binarización del target (`2 -> 1`).
- Ventaneo de 1 segundo (`fs = 1000`).
- Extracción de características por canal:
  - Tiempo: RMS, varianza, MAV, zero crossings.
  - Frecuencia: frecuencia media, frecuencia mediana, potencia espectral.
- División de datos en train/val/test.
- Entrenamiento de modelos:
  - kNN
  - Decision Tree
  - Random Forest
  - Gradient Boosting
  - DNN (Keras)

### Salidas principales del script

- Métricas de entrenamiento, validación y prueba.
- `classification_report` en test.
- Matriz de confusión (Random Forest).
- Predicción de muestra de prueba.

## Problema 2 - Regresión (Edad Facial)

### Resumen de la metodología

- Descarga y preparación de imágenes con `kagglehub`.
- Separación en `train/val/test` (70/15/15).
- `Dataset` y `DataLoader` personalizados en PyTorch.
- Transformaciones y data augmentation.
- Modelo `SimpleCNN` para regresión.
- Entrenamiento con:
  - `MSELoss`
  - `Adam`
  - `ReduceLROnPlateau`
- Evaluación en test con MAE y RMSE.

### Salidas principales del notebook

- Curvas de entrenamiento y validación.
- Métricas en test (MAE/RMSE).
- Gráficas de predicción vs valor real.
- Inferencia sobre imagen individual.

## Entregables Relacionados

- `documentacion.tex`: documento técnico consolidado del workshop.
- `Workshop2.pdf`: versión compilada de la documentación.

## Notas

- El proyecto de clasificación se ejecuta como script.
- El proyecto de regresión se trabaja en notebook por su flujo experimental.
- Por el tamaño de los CSV, el problema de clasificación puede tardar en ejecución completa.
