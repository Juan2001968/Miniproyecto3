# Segmentación de células e interpretación de texto

**Proyecto Integrador de Aprendizaje Automático — Sección 11.20**

Bienvenida al libro digital del proyecto integrador de la sección 11.20 del curso de Deep Learning del Dr. Lihki Rubio. Aquí encontrarás, en orden narrativo, todo el trabajo del bloque de segmentación de imágenes biomédicas: el análisis exploratorio, las decisiones técnicas que se tomaron a partir de los datos, el pipeline de preprocesamiento, y los dos modelos entrenados sobre el dataset *Sartorius - Cell Instance Segmentation*.

## Estructura del proyecto

El entregable completo se divide en tres bloques:

| Bloque | Tema | Estado |
|---|---|---|
| **1** | Segmentación de imágenes biomédicas (Sartorius) | **En curso** — esta es la parte que documenta este libro |
| **2** | Clasificación de texto / NLP (Jarvis Calling Hiring Contest) | Pendiente |
| **3** | MLOps básico (FastAPI + Docker + CI/CD) | Pendiente |

## Cómo leer este libro

La sidebar de la izquierda lista los capítulos en orden cronológico de cómo se construyó el proyecto. Cada notebook es ejecutable: puedes abrir cualquiera de ellos en Google Colab con el botón del cohete (🚀) en la parte superior, o descargarlo como `.ipynb`. Los capítulos `Decisiones de…` son documentos cortos donde se fija, con cifras concretas, qué se va a hacer en la siguiente fase y por qué.

```{note}
Los notebooks **03 (U-Net++)** y **04 (Mask R-CNN)** entrenan en GPU; están pensados para ejecutarse en Google Colab Free con runtime T4. Los notebooks **01 (EDA)** y **02 (preprocesamiento)** corren en CPU local sin problemas.
```

## Dataset

- **Bloque 1:** [Sartorius - Cell Instance Segmentation](https://www.kaggle.com/competitions/sartorius-cell-instance-segmentation) (Kaggle). 606 imágenes 704×520 px de phase contrast con 73 585 anotaciones distribuidas en tres tipos celulares: `cort` (52.8 %), `shsy5y` (25.6 %) y `astro` (21.6 %).

## Reproducibilidad

El código fuente del libro vive en el repositorio de GitHub enlazado en la barra superior. El `requirements.txt` cubre las dependencias núcleo; las específicas de cada fase (`torch`, `segmentation-models-pytorch`, `albumentations`, etc.) se instalan dentro del notebook correspondiente. Para el Bloque 1 hace falta descargar el dataset desde Kaggle (≈ 2.3 GB) — el notebook **2. Pipeline de preprocesamiento** explica el flujo completo.

## Créditos

Curso de **Deep Learning** del **Dr. Lihki Rubio** — material disponible en
[lihkir.github.io/MachineLearning](https://lihkir.github.io/MachineLearning/ann_model.html).
