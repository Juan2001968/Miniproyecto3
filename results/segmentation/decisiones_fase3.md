# Decisiones técnicas para Fase 3 — U-Net++ + Watershed (primer modelo)

Documento que fija las decisiones de modelado para el primer entrenamiento de segmentación sobre Sartorius. Todas justificadas con las cifras del preprocesamiento (`data/sartorius/processed/splits.csv`, `norm_stats.json`) y del EDA (`results/segmentation/eda_*.csv`).

## Cifras de referencia

| Concepto | Valor |
|---|---|
| Imágenes train / val / test | 424 / 91 / 91 |
| Estratificación preservada (astro / cort / shsy5y) | 21.7 / 52.8 / 25.5 (train), 20.9 / 52.7 / 26.4 (val), 22.0 / 52.7 / 25.3 (test) |
| Anotaciones totales | 73 027 (descartadas 558 por `mask_area < 50`) |
| Mediana células / imagen por clase (tras filtro) | cort 30 · astro 73 · shsy5y 324 |
| Mediana área celular | shsy5y 193 · cort 208 · astro 665 px² |
| `norm_stats` (entrenamiento) | mean = 0.5018, std = 0.0541 (3 canales idénticos) |
| Resolución de entrada | 512×512 (letterbox de 704×520) |

> **Nota sobre `norm_stats`:** la std de **0.054** es muy baja porque las imágenes de phase contrast tienen intensidades concentradas en un rango muy estrecho (~110–150 sobre 0–255). Normalizar con esta std va a expandir la señal **~18×** en el dominio de la red — buena señal para optimización, pero hay que confirmar visualmente que no introduce inestabilidad.

---

## 1. Tarea de aprendizaje → **multiclase 4 canales (3 cell_type + background)**

| Opción | Pros | Contras |
|---|---|---|
| Binary fg/bg | Más simple, una sola loss, balanceo más fácil | Pierde la señal de cell_type, no permite mAP por clase |
| Multiclase 3 cells + bg (softmax) | Reporta mAP por cell_type (requerido por la sección 11.20.5.4) | Loss ligeramente más compleja |

El EDA muestra que `astro` es morfológicamente muy distinta (mediana de área 3× mayor) y que el desbalance entre clases es severo (shsy5y 71% de las anotaciones); usar 3 canales permite que la red aprenda esa estructura y que reportemos métricas por clase, requeridas para la rúbrica del proyecto.

> **Decisión:** **semantic segmentation multiclase**, 4 canales de salida con **softmax** y argmax para predicción. El componente *instance* (separar células pegadas) se delega a Watershed (decisión 7). En las imágenes shsy5y con 500+ células pegadas, semantic + watershed es estándar y suficiente para la rúbrica; Mask R-CNN se evaluaría en una iteración posterior.

## 2. Librería → **`segmentation_models_pytorch` (smp)**

- **Sí — smp**: ofrece U-Net++ pre-implementado, soporta múltiples backbones con pesos ImageNet, API estable y muy usada en Kaggle de microscopía. Una línea: `smp.UnetPlusPlus(encoder_name=..., encoder_weights='imagenet', classes=4, activation=None)`.
- **No implementación manual**: U-Net++ tiene 2 backbones × N decoder blocks; reimplementarlo es ~300 líneas con riesgo de bugs sutiles (skip connections, deep supervision). El proyecto entrega métricas, no la arquitectura.

> **Decisión:** **`segmentation-models-pytorch`** (instalar en Fase 3: `pip install segmentation-models-pytorch`). Arquitectura: **U-Net++** (`smp.UnetPlusPlus`).

## 3. Backbone → **ResNet34 pretrained ImageNet**

| Backbone | Params encoder | Train time/epoch CPU (estimado, 424 imgs, batch 4) | Train time/epoch Colab T4 | Buena ImageNet? |
|---|---:|---:|---:|---|
| ResNet18 | 11.7 M | ~3–4 min | ~30–40 s | sí |
| **ResNet34** | **21.3 M** | **~5–7 min** | **~50–70 s** | **sí (estándar smp)** |
| ResNet50 | 25.6 M | ~8–10 min | ~80 s | sí, pero diminishing returns para 424 imgs |
| EfficientNet-B0 | 5.3 M | ~6 min | ~60 s | sí, pero require `efficientnet_pytorch` y tuning de lr |

Con 424 imágenes (split de train), un encoder grande sobreajusta rápido. ResNet34 es el sweet spot: ~21 M params, pretrained funciona bien en grayscale-replicado-a-3 (smp soporta este caso nativamente), suficiente capacidad para 4 clases.

> **Decisión:** **`encoder_name='resnet34'`, `encoder_weights='imagenet'`**.
> Las primeras 1–2 épocas: **congelar encoder** (`freeze_encoder=True` en smp o manual) y solo entrenar decoder; luego unfreeze para fine-tuning completo. Esto evita destruir los pesos preentrenados con gradientes ruidosos del decoder inicializado al azar.

> Cuando se usa `imagenet`, en el `SartoriusDataset` hay que pasar `normalize_mode='imagenet'` en lugar de `'train_stats'` (esto ya está soportado en el código de Fase 2).

## 4. Loss → **Dice + CrossEntropy (suma 50/50) con class weights inversos a la frecuencia**

| Combinación | Por qué |
|---|---|
| **Dice loss multiclase** | Robusta al desbalance (mide overlap, no cuenta de píxeles); estándar en segmentación médica. |
| **+ CrossEntropy con weights** | Suaviza gradientes cerca del óptimo (Dice da gradientes nulos cuando no hay overlap inicial); los weights corrigen el desbalance shsy5y vs astro vs cort. |
| Focal en lugar de CE | Útil si CE no converge, pero añade tuning de `γ`. Lo dejo como plan B. |

**Class weights** (inversos a la frecuencia de **píxeles foreground** en train, no a número de anotaciones):

- Frecuencia aprox. de píxeles fg por clase (≈ `num_anotaciones × mediana_area`):
  - shsy5y: 36 600 × 193 ≈ 7.07 M px
  - cort: 7 540 × 208 ≈ 1.57 M px
  - astro: 7 360 × 665 ≈ 4.89 M px
  - background: domina (~10 G px sobre 424 imgs de 512²)
- Pesos sugeridos para CE (background, cort, shsy5y, astro): aproximadamente `(0.1, 1.0, 0.25, 0.45)` (escala relativa, normalizar para que sumen 4).

> **Decisión:** **`loss = 0.5 * DiceLoss(mode='multiclass') + 0.5 * CrossEntropyLoss(weight=class_weights)`**. Calcular `class_weights` empíricamente en la primera celda de Fase 3 leyendo las máscaras de train (ya en disco vía RLE).

## 5. Optimizador + LR schedule → **AdamW lr=1e-3, CosineAnnealingLR sin warm restarts**

- **AdamW** con `weight_decay=1e-4`: estándar para segmentation_models_pytorch, robusto sin tunear.
- **lr inicial = 1e-3** con encoder congelado las primeras 2 épocas, luego `1e-4` para fine-tuning con encoder descongelado (LR diferencial: encoder a `1e-4`, decoder a `1e-3` durante fine-tuning).
- **`CosineAnnealingLR(T_max=epochs)`** desde el momento de descongelar el encoder; lleva el lr suavemente a cero al final del entrenamiento.
- **`ReduceLROnPlateau(patience=3)`** como alternativa más conservadora si Cosine resulta agresiva.

> **Decisión:** **AdamW (`lr=1e-3, weight_decay=1e-4`) + Cosine Annealing**. Phase 1 (epochs 1–2) encoder congelado; Phase 2 (epochs 3–N) unfreeze con LR diferencial.

## 6. Batch size + épocas + dónde correr → **Colab Free (T4), batch 8, 30–40 épocas**

| Entorno | Batch | Tiempo/época (412 imgs train) | 30 épocas total |
|---|---:|---:|---:|
| Local CPU (i7/Ryzen 5 promedio) | 2–4 | **~5–8 min** | **2.5–4 h** |
| Local CPU agresivo (batch 4, 8 workers) | 4 | ~4–6 min | 2–3 h |
| Colab Free T4 (GPU 16 GB) | **8** | **~50–80 s** | **~30 min** |
| Colab Pro / Kaggle P100 | 16 | ~30 s | ~15 min |

CPU local **no es viable** para iteración: cada experimento toma ~3 h y typically se hacen 3–5 experimentos (cambiar loss, backbone, augmentation). Colab Free T4 reduce a ~30 min y permite iterar.

> **Decisión:** **Correr en Colab Free (T4)**. Subir el notebook + los CSVs preprocesados a Drive, montar Drive, y leer las imágenes de Sartorius desde Drive (~131 MB). Batch size **8**, **30 épocas** baseline con early stopping (`patience=7` sobre val Dice).

> Si T4 no está disponible, alternar a Kaggle Kernels (P100, 30 h/semana gratis).

## 7. Watershed post-processing → **sobre máscara binarizada + distance transform**

Algoritmo (sobre la máscara binaria de cada cell_type por separado, después del argmax):

1. `mask = pred_class == k` (binarizar para cell_type `k`).
2. `dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)` — distancia al borde más cercano.
3. `markers = (dist > min_distance).astype(np.int32)` — semillas en el centro de cada célula.
4. `cv2.watershed(image_rgb, markers)` → instancias separadas.

**Parámetros clave:**

| Parámetro | Valor inicial | Justificación |
|---|---:|---|
| `prob_threshold` (binarizar pred multiclase) | 0.5 (softmax > 0.5) | Estándar. Ajustar en val si oversegmenta. |
| `min_distance` (umbral para semillas) | **0.3 × radio mediano** | shsy5y mediana 193 px² ⇒ radio ≈ 7.8 px ⇒ min_distance ≈ 2–3 px. astro ⇒ ~5 px. |
| `cv2.distanceTransform` métrica | L2 (Euclidiana) | Mejor que L1 para células circulares. |
| Filtro de instancias finales | `area < 50 px²` descarta | Coherente con el filtro de entrenamiento (Fase 2). |

> **Decisión:** Watershed sobre **máscara binarizada** (no sobre probabilidad cruda) usando `cv2.distanceTransform` + thresholding adaptativo del marker por cell_type. Implementar en celda de post-proceso del notebook de inferencia.

Alternativa más fuerte si Watershed no separa bien shsy5y aglomerada: cambiar a **`scipy.ndimage.label` + `skimage.segmentation.watershed`** que acepta probabilidad continua como elevation.

## 8. Métricas → **Dice global, Dice/IoU por cell_type, mAP @ IoU 0.5–0.9 por cell_type, Hausdorff selectivo**

| Métrica | Tipo | Por qué |
|---|---|---|
| **Dice score global** (todas las clases) | semantic, escalar | Resumen único, sirve para early stopping. |
| **Dice / IoU por cell_type** | semantic, 3 valores | Detectar fallo en clase específica (astro/cort vs shsy5y). Crítico dado el desbalance. |
| **mAP @ IoU ∈ [0.5, 0.55, ..., 0.9]** por cell_type | instance, 3 valores + global | Es **la métrica oficial de la competencia Sartorius** y la que pide la sección 11.20.5.4 del PDF (compara componente conexa contra ground truth instance). |
| **mAP global (mean over cell_types)** | instance, escalar | Tabla resumen comparable con benchmarks de Kaggle. |
| **Hausdorff95 (selectivo)** | semantic, 1 valor por clase | Solo en val/test, no en cada época: detecta bordes mal segmentados (importante para astro que tiene formas irregulares). |

> **Decisión:** reportar las cinco. Early stopping sobre **Dice global de val**. Tabla final con todas las métricas en `results/segmentation/metrics_unetpp_resnet34_v1.csv` y figura de comparación por cell_type.

---

## Resumen ejecutivo Fase 3

| # | Decisión | Valor elegido | Razón en 1 línea |
|---|---|---|---|
| 1 | Tarea | **Multiclase 4 canales (3 cells + bg, softmax)** | Permite mAP por cell_type que pide la rúbrica. |
| 2 | Librería | **`segmentation_models_pytorch`** | U-Net++ pre-implementado con encoders ImageNet, estándar Kaggle. |
| 3 | Backbone | **ResNet34 pretrained ImageNet**, encoder congelado 2 épocas + unfreeze | Sweet spot capacidad/sobreajuste para 424 imágenes. |
| 4 | Loss | **0.5 · DiceLoss + 0.5 · CE(weights=inverse_freq)** | Dice robusta al desbalance, CE da gradientes suaves; weights por clase de píxeles. |
| 5 | Optimizador | **AdamW lr 1e-3 + CosineAnnealing**, LR diferencial al unfreeze | Default robusto para smp. |
| 6 | Batch + entorno | **Colab Free T4, batch 8, 30 ep + early stop pat 7** | CPU local toma 3 h/experimento, no permite iterar. |
| 7 | Watershed | **Sobre máscara binarizada + distanceTransform L2, min_distance ≈ 2–5 px** | Estándar OpenCV, parámetro por cell_type según radio mediano. |
| 8 | Métricas | **Dice global · Dice/IoU por cell_type · mAP@[0.5,0.9] por clase · Hausdorff95 selectivo** | mAP es métrica oficial Sartorius; resto detectan fallos por clase. |

### Red flags

1. **`std = 0.054` muy baja.** Normalizar con esta std va a **escalar la señal ~18×** vs ImageNet (donde std≈0.22). Si se entrena from scratch con `normalize_mode='train_stats'` esto está bien; pero si se usa **encoder pretrained ImageNet** hay que usar **`normalize_mode='imagenet'`** (mean/std de ImageNet), no `train_stats`, para que el encoder vea valores en el rango que aprendió. Confirmar en Fase 3.
2. **Datos limitados (424 train).** Con sólo 424 imágenes y 3 cell_types muy desbalanceados, hay riesgo real de overfitting. La augmentación de Fase 2 ayuda, pero conviene tener **early stopping agresivo** y **monitorear val por separado por cell_type**.
3. **Imágenes con < 5 células filtradas:** 2 casos extremos (`eec79772cb99` con 4 células reales en train, `e92c56871769` con 4 en val). No degradan el batch (batch_size 8 promedia) pero conviene tenerlas registradas.
4. **shsy5y aglomerado (25 imágenes con >500 células).** Watershed con `min_distance` fijo va a fallar aquí. Plan B: distance transform adaptativo por imagen, o cambiar a Mask R-CNN solo para shsy5y en una iteración posterior.
5. **Colab Free puede expulsar sesiones >12 h o si la GPU está congestionada.** Guardar checkpoints cada época en Drive y poder reanudar.
