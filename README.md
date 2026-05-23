# Segmentación de células e interpretación de texto

**Proyecto Integrador de Aprendizaje Automático — Sección 11.20**

Implementación de la Sección 11.20 del libro de Deep Learning del Dr. Lihki Rubio. El entregable se divide en tres bloques:

- **Bloque 1 — Segmentación:** Segmentación de imágenes biomédicas con el dataset *Sartorius - Cell Instance Segmentation*.
- **Bloque 2 — NLP:** Clasificación de texto con el dataset *Jarvis Calling Hiring Contest*.
- **Bloque 3 — MLOps:** Servicio de inferencia básico con FastAPI + Docker + CI/CD.

## Estructura del proyecto

```
Proyecto3_deep/
├── README.md                      Este archivo
├── requirements.txt               Dependencias núcleo (ver Uso)
├── .gitignore
├── Dockerfile                     Placeholder para la fase MLOps
├── docs/                          PDF de referencia (Sección 11.20)
├── data/
│   ├── sartorius/
│   │   ├── raw/                   Dataset Sartorius original (Kaggle)
│   │   └── processed/             Máscaras / tensores listos para entrenar
│   └── jarvis/
│       ├── raw/                   Dataset Jarvis Calling Hiring Contest
│       └── processed/             Corpus tokenizado / embeddings
├── notebooks/
│   ├── segmentation/              Notebooks del Bloque 1
│   └── nlp/                       Notebooks del Bloque 2
├── models/
│   ├── segmentation/              Pesos entrenados de segmentación
│   └── nlp/                       Pesos entrenados de NLP
├── figures/
│   ├── segmentation/              Visualizaciones del Bloque 1
│   └── nlp/                       Visualizaciones del Bloque 2
├── results/
│   ├── segmentation/              Métricas Bloque 1 (CSV / JSON)
│   └── nlp/                       Métricas Bloque 2 (CSV / JSON)
├── app/                           API FastAPI para inferencia (Bloque 3)
├── .venv/                         Entorno virtual (no versionado)
└── archive/
    └── fase_lstm_pm25/            Trabajo previo (ver nota abajo)
```

## Nota sobre `archive/fase_lstm_pm25/`

Esa carpeta contiene el trabajo realizado sobre una versión **desactualizada** del PDF, cuando la Sección 11.20 trataba sobre *"Aplicación: LSTM para la predicción de series de tiempo"* con el dataset PRSA de PM2.5 (Beijing 2010–2014). Se conserva únicamente como **referencia técnica** (estructura de notebooks, callbacks de Keras, pipeline EDA → preprocesamiento → modelo → evaluación) y **no forma parte del entregable final**.

## Datasets

- **Bloque 1:** [Sartorius - Cell Instance Segmentation](https://www.kaggle.com/competitions/sartorius-cell-instance-segmentation) (Kaggle).
- **Bloque 2:** [Jarvis Calling Hiring Contest](https://www.kaggle.com/) (Kaggle) — clasificación de texto.

## Uso

```powershell
# 1. Activar el entorno virtual (Windows PowerShell)
.\.venv\Scripts\Activate.ps1

# 2. Instalar dependencias núcleo
pip install -r requirements.txt

# 3. Abrir Jupyter y seleccionar el kernel "Python (proyecto3-deep)"
jupyter notebook
```

Las dependencias específicas de cada bloque (TensorFlow / PyTorch, Transformers, FastAPI, etc.) se irán añadiendo conforme avance cada fase.

## Referencia

PDF del curso en `docs/` — Sección **11.20. Proyecto Integrador de Aprendizaje Automático** (Dr. Lihki Rubio).
