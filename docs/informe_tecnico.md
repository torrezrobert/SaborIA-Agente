# Informe Técnico — Proyecto SaborIA
**Sistema Inteligente de Análisis de Sentimientos de Reseñas de Restaurantes**  
**Materia:** Tópicos y Programación Avanzada  
**Autores:** Nicolás (`@Nicolas-zv`) y Roberto (`@Roberto`)  
**Versión:** 1.0.0 (`entrega-final`)

---

## 1. Problema a Resolver

Las opiniones de clientes en plataformas gastronómicas combinan lenguaje coloquial, modismos culinarios, emojis, puntuación enfática y construcciones con negación (*"no estaba mala, pero..."*). **SaborIA** resuelve la clasificación automática de reseñas de restaurantes en español en tres categorías de sentimiento (**Positivo**, **Neutral** y **Negativo**), entregando la clase predicha, el vector de probabilidades de confianza y la trazabilidad completa del procesamiento lingüístico a través de una aplicación web conectada a una API REST.

---

## 2. Arquitectura de 5 Capas y Flujo End-to-End

```text
[1. Dataset Crudo]  data/resenas_restaurantes.csv (730 reseñas) + EDA
        │
        ▼
[2. Pipeline NLP]   Normalización -> Tokenización -> Stop Words (negaciones) -> Lematización/Stemming -> N-gramas / TF-IDF
        │
        ▼
[3. Modelos ML]     Naive Bayes Multinomial  |  Regresión Logística (GridSearchCV 5 folds, class_weight='balanced')
        │
        ▼           Serialización (.joblib) sin duplicar lógica en producción
[4. Backend REST]   FastAPI (/health, /predict, /predict/logistic, /predict/logistic/batch, /preprocess, /metrics, /errors)
        ▲
        │           Peticiones HTTP / JSON
        ▼
[5. Frontend Web]   Analizador individual y por lotes (.txt/.csv), Visualizador NLP, Dashboard Comparativo y Errores
```

### Flujo de una predicción
1. El usuario escribe una reseña (o carga un archivo `.txt`/`.csv`) en `frontend/index.html`.
2. `frontend/app.js` envía la petición `POST /predict/logistic` (o `/predict/logistic/batch`) con payload JSON al servidor FastAPI (`backend/main.py`).
3. FastAPI valida longitud (`1` a `2000` caracteres) y formato con Pydantic, e invoca el artefacto serializado `models/regresion_logistica.joblib`.
4. El `Pipeline` de Scikit-Learn ejecuta exactamente la misma normalización, tokenización y vectorización TF-IDF del entrenamiento y calcula las probabilidades por clase.
5. La respuesta JSON retorna al navegador para renderizar el sentimiento, confianza, barras de probabilidad y la inspección paso a paso mediante `/preprocess`.

---

## 3. Capa 1: Dataset y Análisis Exploratorio (EDA)

- **Origen:** `HorecaReviews-ES` (`mrcsgh/horeca-spanish-reviews` en Hugging Face), descargado y procesado mediante `src/descargar_dataset.py`.
- **Licencia:** MIT License (`mit`).
- **Fecha de obtención:** 28 de octubre de 2026.
- **Tamaño:** 730 reseñas de restaurantes en español (filtradas estrictamente con `negocio == "restaurante"` de los 5.717 registros originales), 0 valores nulos y 0 duplicados. *(Nota: el enunciado sugiere 1.000 registros de referencia; el subconjunto estricto de restaurantes del corpus limpio consta de 730 registros completos).*
- **Distribución de clases (desbalance moderado):**
  - **Positivo** (4–5 estrellas): 391 (53,56 %)
  - **Negativo** (1–2 estrellas): 209 (28,63 %)
  - **Neutral** (3 estrellas): 130 (17,81 %)
- **Longitud y vocabulario frecuente:** Promedio de 15,67 palabras por reseña (`notebooks/01_analisis_exploratorio.ipynb`). Tras filtrar stop words conservando negaciones, destacan términos de dominio como *servicio*, *comida*, *plato*, *mesa*, *precio*, *no*, *excelente* y *calidad*.
- **Partición estratificada aislada:** 80 % entrenamiento (584 reseñas) y 20 % prueba (146 reseñas) con `random_state=42` y `stratify=y`. El conjunto de prueba se mantuvo aislado hasta la evaluación final.
- **Tratamiento del desbalance:** Uso de `class_weight="balanced"` en Regresión Logística y evaluación prioritaria mediante **F1-Score Macro** y **F1-Score Ponderado** además de Exactitud.

---

## 4. Capa 2: Pipeline de NLP y Decisiones Técnicas

| Paso | Implementación | Justificación Técnica | Ejemplo Antes ➔ Después |
|---|---|---|---|
| **1. Normalización** (`src/nlp/normalizer.py`) | Minúsculas, conservación de tildes/ñ, remoción de URLs/menciones, mapeo léxico de emojis (`😋` ➔ `delicioso`, `😡` ➔ `pesimo`) y tokens de énfasis (`!!!` ➔ `[EXCLAMACION]`). | Preserva carga emocional clave que un limpiador agresivo destruiría. | `"¡¡Pesima comida!! 😡"` ➔ `"pesima comida [EXCLAMACION] pesimo"` |
| **2. Tokenización** (`src/nlp/tokenizer.py`) | Unión de compuestos culinarios (`menu degustacion` ➔ `menu_degustacion`, `calidad-precio` ➔ `calidad_precio`), expansión de contracciones (`al` ➔ `a el`, `del` ➔ `de el`) y respeto de marcadores `[EXCLAMACION]`. | Evita fragmentar modismos del dominio gastronómico. | `"Buen menú degustación del chef!"` ➔ `['buen', 'menu_degustacion', 'de', 'el', 'chef', '[EXCLAMACION]']` |
| **3. Stop words** (`src/stopwords_es.py`) | Lista española de NLTK **excluyendo negaciones** (`no`, `nunca`, `jamás`, `jamas`, `ni`, `sin`, `tampoco`). | Eliminar negaciones invierte el sentimiento (`"no bueno"` ➔ `"bueno"`). | `"la comida no estuvo buena"` ➔ `['comida', 'no', 'buena']` |
| **4. Stemming vs. Lematización** (`src/comparar_stemming_lematizacion.py`, `src/nlp/pipeline.py`) | SnowballStemmer (`spanish`) vs. spaCy (`es_core_news_sm`). | Comparación cualitativa y cuantitativa sobre el dataset (ver tabla abajo). | `"los camareros atendieron"` ➔ Stemming: `['camarer', 'atend']` / Lematización: `['camarero', 'atender']` |
| **5. N-gramas** (`src/nlp/ngram_comparator.py`) | Comparación `(1, 1)` vs. `(1, 2)`. | `(1, 2)` captura pares como `"no recomiendo"` o `"muy buena"`, aunque aumenta la dimensionalidad; `GridSearchCV` seleccionó `(1, 1)` para LR y `(1, 2)` para NB. | `['no', 'recomiendo', 'no recomiendo']` |
| **6. TF-IDF** (`src/nlp/vectorizer.py`) | `max_features=1500` (óptimo CV), `min_df=2`, `max_df=0.95`, `sublinear_tf=True`. | `min_df=2` elimina erratas únicas, `max_df=0.95` filtra términos ubicuos y `sublinear_tf=True` aplica $1 + \log(\text{tf})$. | Matriz dispersa normalizada L2 |

### Comparación experimental: Stemming vs. Lematización (Test Set, 146 reseñas)

| Configuración NLP | Modelo | Accuracy | F1 Macro | F1 Ponderado |
|---|---|---:|---:|---:|
| `PipelineNLP` (`ninguno`, sin stopwords) | Regresión Logística | 66,44 % | 56,71 % | 65,58 % |
| `PipelineNLP` (`stemming` — Snowball) | Regresión Logística | 71,23 % | 63,49 % | 70,64 % |
| `PipelineNLP` (`lematizacion` — spaCy) | Regresión Logística | 69,86 % | 61,70 % | 69,36 % |
| **`Normalización + Tokenización` (producción)** | **Regresión Logística** | **69,86 %** | **63,88 %** | **69,80 %** |
| `PipelineNLP` (`ninguno`, sin stopwords) | Naive Bayes | 69,86 % | 62,31 % | 70,07 % |
| `PipelineNLP` (`stemming` — Snowball) | Naive Bayes | 69,18 % | 59,82 % | 69,10 % |
| `PipelineNLP` (`lematizacion` — spaCy) | Naive Bayes | 70,55 % | 62,58 % | 70,11 % |

Se mantuvo `Normalización + Tokenización + TF-IDF` en el artefacto de producción de Regresión Logística por lograr el mayor **F1 Macro (63,88 %)**, mayor acierto en clase neutral (**12/26**) y latencia `< 2 ms`, mientras `PipelineNLP` (con lematización por defecto y soporte para stemming) impulsa la inspección lingüística paso a paso en `/preprocess`.

---

## 5. Capa 3: Modelos de Machine Learning, Comparación y Errores

Se entrenaron dos modelos supervisados sobre la misma partición estratificada (`random_state=42`) optimizados con `GridSearchCV` (5 folds) y comparados contra un **Baseline Dummy (`most_frequent`)**:

| Modelo | Hiperparámetros Óptimos (CV 5-fold) | Accuracy | F1 Macro | F1 Ponderado | Aciertos Neutral (de 26) | Estado |
|---|---|---:|---:|---:|---:|---|
| Baseline Dummy (`most_frequent`) | — | 53,42 % | 23,21 % | 37,21 % | 0 / 26 | Línea Base |
| Naive Bayes Multinomial | `alpha=0.1`, `fit_prior=False`, `ngram_range=(1,2)` | 69,86 % | 58,29 % | 68,49 % | 6 / 26 | Alternativo |
| **Regresión Logística (TF-IDF)** | `C=1.0`, `class_weight='balanced'`, `max_features=1500`, `ngram_range=(1,1)` | **69,86 %** | **63,88 %** | **69,80 %** | **12 / 26** | **Producción** |

### Justificación del modelo en producción
Aunque ambos modelos empatan en exactitud (**69,86 %**, +16,44 puntos sobre el Dummy), **Regresión Logística** logra un **F1 Macro 5,59 puntos superior** a Naive Bayes (`63,88 %` vs. `58,29 %`) y **duplica la detección de reseñas neutrales** (`12/26` vs. `6/26`) gracias a `class_weight="balanced"` y a la calibración probabilística multinomial.

### Resumen de análisis cualitativo de errores (`docs/ANALISIS_ERRORES.md` y `models/analisis_errores.json`)
1. **Lenguaje figurado / hipérboles:** *"La carne estaba tan tierna que sospecho que fue masajeada por ángeles..."* (real: positivo, predicho: negativo) por vocabulario poco común en elogios estándar.
2. **Opiniones mixtas y contrastes:** *"Nos ofrecieron una mesa junto a la puerta que resultaba muy incómoda..., aunque la comida estuvo aceptable"* (real: neutral, predicho: negativo) por mayor peso léxico de términos negativos iniciales.
3. **Negaciones atenuadas:** *"La relación calidad-precio no es del todo competitiva..."* (real: neutral, predicho: negativo) al asociar la negación con crítica fuerte.
4. **Limitación del dataset:** Las reseñas son sintéticas y sus etiquetas provienen de estrellas (1–5), lo cual introduce ruido entre tono textual y etiqueta neutral.

---

## 6. Capas 4 y 5: Reproducibilidad, Backend, Frontend y Pruebas

- **Entrenamiento reproducible en 1 comando:**
  - `python -m src.models.train` (Regresión Logística, Dummy Baseline, métricas comparativas y análisis de errores).
  - `python src/entrenar_naive_bayes.py` (Naive Bayes Multinomial).
- **Backend FastAPI (`backend/main.py`):**
  - Carga directa de los `.joblib` sin reimplementar el preprocesamiento de inferencia.
  - Endpoints: `/health`, `/predecir`, `/predict`, `/predict/batch`, `/predict/logistic`, `/predict/logistic/batch`, `/preprocess`, `/metrics` y `/errors`.
  - Validación robusta con Pydantic y FastAPI: textos vacíos (`422`), solo espacios (`400`), longitud máxima (`2000` caracteres por reseña, `100` reseñas por lote) y archivos JSON faltantes/corruptos (`404`/`500`).
- **Frontend Web (`frontend/`):**
  - Analizador individual y carga masiva de `.txt`/`.csv` con barras de probabilidad.
  - Visualizador NLP paso a paso conectado a `/preprocess`.
  - Dashboard de métricas con KPIs, matriz de confusión, comparativa contra Dummy Baseline y tabla comparativa entre Naive Bayes y Regresión Logística.
  - Panel de casos cualitativos de error conectado a `/errors`.
- **Pruebas automatizadas (`tests/`):** Batería verificada con `pytest` cubriendo normalización, tokenización, vectorizador, comparador de n-gramas, pipeline NLP, regresión logística y endpoints/validaciones de la API.

---

## 7. Declaración de Uso de Asistentes de IA (Honestidad Académica)

En cumplimiento de las normas académicas del proyecto, se declara que durante el desarrollo se utilizaron asistentes de inteligencia artificial como apoyo para la redacción de documentación técnica, estructuración de pruebas automatizadas y refinamiento de la interfaz web. Todo el código fuente, experimentos, métricas y configuraciones fueron ejecutados, validados y comprendidos íntegramente por los integrantes del equipo, quienes están en capacidad de explicar y modificar en vivo cualquier componente del sistema.
