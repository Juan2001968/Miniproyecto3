# Decisiones técnicas para Fase 2 — Segmentación Sartorius

Documento que fija las decisiones de modelado a partir del EDA realizado en `notebooks/segmentation/01_eda_sartorius.ipynb`. Todas las decisiones están justificadas con cifras del propio dataset.

## Cifras de referencia

| Dimensión | Valor |
|---|---|
| Imágenes en train/ | 606 (todas 704×520 px) |
| Anotaciones totales | 73 585 |
| cell_type por imagen | cort 320 (52.8%) · shsy5y 155 (25.6%) · astro 131 (21.6%) |
| Anotaciones por cell_type | shsy5y 52 286 (71%) · cort 10 777 (14.6%) · astro 10 522 (14.3%) |
| Mediana `num_cells/img` por clase | cort 30 · astro 73 · shsy5y 324 |
| Mediana `mask_area` por clase | shsy5y 193 px² · cort 208 px² · astro 665 px² |
| Mediana global `mask_area` | 215 px² (0.06% del área de imagen) |
| p5 / p95 global `mask_area` | 83 / 907 px² |
| Anotaciones < 50 px² | 558 (0.76%) |
| Anotaciones < 100 px² | 6 633 (9.0%) |

---

## 1. Resize target → **512×512**

| Resize | Factor de área | p5 area shsy5y | p5 area cort | Mediana shsy5y | Mediana cort |
|---|---:|---:|---:|---:|---:|
| 256×256 | 0.179 | **13.8 px²** | 17.0 px² | 34.6 px² | 37.2 px² |
| 512×512 | 0.716 | **55.1 px²** | 68.0 px² | 138.2 px² | 148.9 px² |

Con 256×256, el percentil 5 del área celular de `shsy5y` cae por debajo de **14 px²** — eso es un cuadrado de menos de 4 píxeles de lado y se confunde con ruido tras la primera capa de convolución/pooling. Con 512×512 las células más pequeñas todavía ocupan ~55 px² (~7 px de lado), suficientes para que un encoder estándar las preserve hasta el bottleneck.

> **Decisión:** entrenar a **512×512** (cuadrado). Como la imagen original es 704×520 (rect.), aplicar primero **letterbox / pad** a cuadrado y luego resize, o usar resize directo aceptando una pequeña distorsión de aspecto (≈1.35×). Yo prefiero resize directo: la distorsión es uniforme, las máscaras se transforman igual, y no se introducen píxeles de padding que el encoder tenga que aprender a ignorar.

## 2. Normalización → **÷255 + mean/std del train; ImageNet stats si transfer learning**

`fig_04` muestra que las intensidades de las tres clases están concentradas en una ventana muy estrecha (~110–150 sobre 0–255), prácticamente solapadas. Eso significa que normalizar **per-image** con mean/std propio aplastaría aún más la señal entre clases. Normalizar **per-cell_type** acopla el modelo al conocimiento de la etiqueta y no escala a inferencia donde la clase es desconocida.

> **Decisión por defecto** (modelo entrenado desde cero, grayscale 1 canal):
> - dividir entre 255
> - restar la media global del train y dividir por la std global del train (calculadas una vez sobre todas las imágenes del split de train)
>
> **Si se usa un backbone preentrenado en ImageNet** (ej. U-Net con encoder `resnet34` o `efficientnet-b0`):
> - replicar el grayscale a 3 canales
> - aplicar `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]` (ImageNet)

## 3. Augmentación → conservadora, válida para microscopía

Microscopía de contraste de fase es **isótropa** (sin orientación natural arriba/abajo) y monocromática, así que rotaciones y flips no introducen sesgo. En cambio, deformaciones elásticas agresivas distorsionan la morfología que el modelo debe aprender a segmentar.

| Transformación | Probabilidad | Rango | Razón |
|---|---:|---|---|
| `HorizontalFlip` | 0.5 | — | isotropía |
| `VerticalFlip` | 0.5 | — | isotropía |
| `RandomRotate90` | 0.5 | {0°,90°,180°,270°} | sin interpolación, preserva máscaras 1:1 |
| `ShiftScaleRotate` | 0.5 | shift ±0.05, scale ±0.10, rotate ±15° | rotaciones arbitrarias suaves |
| `RandomBrightnessContrast` | 0.5 | brightness ±0.15, contrast ±0.15 | mitiga la ventana estrecha de intensidades |
| `GaussNoise` | 0.2 | var (10, 50) | regulariza contra el ruido sutil de phase contrast |
| `ElasticTransform` | **0.0** | — | descartada: destruye la morfología celular |
| `GridDistortion` / `OpticalDistortion` | **0.0** | — | descartadas por la misma razón |

> **Decisión:** pipeline anterior, aplicado **igual a imagen y máscara** (Albumentations garantiza la sincronización con `additional_targets={'mask': 'mask'}` o usando `mask=` directamente).

## 4. Split + desbalance → **train/val/test 70/15/15 estratificado por cell_type + class weights**

Tamaños de split (`StratifiedShuffleSplit`, seed 42):

| Split | astro | cort | shsy5y | Total |
|---|---:|---:|---:|---:|
| train (70%) | 92 | 224 | 108 | 424 |
| val (15%) | 19 | 48 | 23 | 91 |
| test (15%) | 20 | 48 | 24 | 91 |

Estratificar por `cell_type` resuelve el desbalance **a nivel de imagen**. Pero el desbalance crítico está **a nivel de píxel/instancia**: shsy5y aporta 71% de las anotaciones. Posibles correcciones (ordenadas por intervención mínima):

1. **Class weights en la loss** (Dice/CE pondera 1/freq por clase). Recomendado como primera línea.
2. **WeightedRandomSampler** que muestree imágenes con probabilidad inversa al `cell_type` para igualar exposición durante el entrenamiento. Útil si el modelo tarda en aprender astro/cort.
3. Mantener el sampler uniforme y solo medir métricas por clase (mAP por cell_type) en validación.

> **Decisión:** empezar con estratificación + class weights en la loss; si las métricas por clase en `cort`/`astro` quedan claramente por debajo de `shsy5y` (>10 pts mAP), añadir `WeightedRandomSampler`.

> Semilla fija `42` para reproducibilidad; guardar la lista de IDs por split en `data/sartorius/processed/split_ids.json` para que toda Fase 2 use el mismo corte.

## 5. Librería de augmentación → **Albumentations**

- **Albumentations** maneja máscaras y bboxes de forma sincronizada por defecto, soporta `additional_targets`, está optimizado en C++/SIMD y es estándar en competiciones de segmentación de Kaggle (incluida la propia Sartorius). API limpia y pipelines serializables a JSON.
- **torchvision.transforms** (v1) **no sincroniza** imagen y máscara automáticamente. `torchvision.transforms.v2` ya lo hace, pero el ecosistema de transformaciones específicas para microscopía es más pobre y la API aún cambia.
- **Keras `tf.image` / `tf.keras.layers.RandomXxx`** introduce ambigüedad sobre cuándo se ejecuta (CPU/GPU) y la sincronización imagen-máscara requiere `tf.data` boilerplate.

> **Decisión:** **Albumentations** (confirmando la propuesta del enunciado). Concretamente: `pip install albumentations` cuando arranque Fase 2; ya está en la lista de paquetes a instalar entonces, no se instala ahora.

## 6. Máscaras → **decodificar RLE on-the-fly en `__getitem__`, con caché LRU**

Trade-off cuantitativo:

| Estrategia | Espacio en disco | Lectura por epoch | Precomputo |
|---|---:|---|---|
| RLE on-the-fly | 0 (ya está en `train.csv`, 24 MB) | decodificar 73 585 RLE/epoch ≈ 70 ms × N_batches en CPU | ninguno |
| PNG binario por anotación | 73 585 PNGs ≈ 73 585 × ~1–4 KB = **70–290 MB** | leer 73 585 PNGs (≈ I/O dominated) | una vez (~minutos) |
| Mask multi-instancia por imagen (uint16) | 606 × 704 × 520 × 2 B ≈ **440 MB** | leer 606 PNGs/numpy (rápido) | una vez (~minutos) |

Decodificar un RLE con la función `rle_decode` ya implementada es **del orden de microsegundos** por anotación con NumPy vectorizado. Para 320 imágenes shsy5y × 324 anotaciones promedio = 100 000 decodificaciones/epoch sobre 70% del split: completamente despreciable frente al tiempo de `forward+backward` de la red.

> **Decisión:** **decodificación on-the-fly** en `__getitem__` del `Dataset`. No se pre-genera ningún PNG. Si más adelante el data loading se vuelve cuello de botella (improbable), se pre-genera la versión `uint16` multi-instancia por imagen (440 MB total, cabe sin problema).

---

## Bonus — outliers detectados y propuesta de manejo

| Outlier | Cantidad | Propuesta |
|---|---:|---|
| Imágenes con `num_cells ≤ 8` | 7 (5 cort + 1 astro + 1 cort) | **Mantener**: son válidas (`mask_area` normal), simplemente cultivos poco confluentes. |
| Imágenes con `num_cells > 600` | 5 (todas shsy5y) | **Mantener** y registrar: pueden inflar la loss; con `WeightedRandomSampler` no son problema. |
| Anotaciones `mask_area < 50 px²` | 558 (0.76%) | **Marcar para revisión visual**; si tras revisar son artefactos de anotación, **filtrarlas en train** (no en val/test, para no falsear métricas). |
| `mask_area = 0` | 0 | Limpio. |
| Astro con `mask_area > 5 000 px²` | ~30 | Probablemente células agrupadas anotadas como una sola; **mantener**, son distribución natural. |

---

## Resumen ejecutivo

| Decisión | Valor |
|---|---|
| 1. Resize | **512×512** (resize directo con distorsión 1.35×) |
| 2. Normalización | **÷255 + mean/std del train** (ImageNet si transfer learning) |
| 3. Augmentación | flips H+V + RandomRotate90 + ShiftScaleRotate suave + brightness/contrast ±0.15 + GaussNoise leve · **sin elastic** |
| 4. Split + desbalance | **70/15/15 estratificado por cell_type (seed 42)** + class weights en la loss |
| 5. Librería augmentación | **Albumentations** |
| 6. Máscaras | **decodificación RLE on-the-fly** en `__getitem__` |
