# Informe Técnico — Proyecto Final (Agente IA SaborIA)
**Sistema:** Agente Auditor de Experiencia Gastronómica sobre SaborIA  
**Materia:** Tópicos y Programación Avanzada  
**Autor:** Roberto (`@torrezrobert`)  
**Versión Base (1er Parcial):** Tag `entrega-final` (`d3492ff`) + consolidación base (`86ab3ac`)  
**Repositorio Individual:** https://github.com/torrezrobert/SaborIA-Agente

---

## 1. Definición del Caso de Uso

- **Tarea:** Auditar una o varias reseñas de restaurantes en español combinando el clasificador real de sentimientos del primer parcial (`Regresión Logística + TF-IDF`), extracción estructurada de aspectos culinarios (`comida`, `servicio`, `precio`, `ambiente`), verificación morfológica de negaciones ante baja confianza y generación de un diagnóstico operativo accionable.
- **Información de entrada:** Solicitud en lenguaje natural del usuario (hasta 3.000 caracteres) mediante el endpoint `POST /agent/audit` o la pestaña **Agente Auditor IA** de la interfaz web, con opción explícita `simular_fallo_prediccion` para pruebas reproducibles de resiliencia.
- **Resultado verificable:** Respuesta JSON estructurada y visualizada en la web que entrega:
  - Ruta seleccionada y patrones activados.
  - Plan inicial y plan ajustado (si hubo replanificación).
  - Resultados concurrentes de las ramas paralelas y medición de latencia (`duracion_paralela_ms` vs. `suma_secuencial_ms`).
  - Predicciones reales del modelo SaborIA (sentimiento y probabilidad de confianza).
  - Diagnóstico ejecutivo (`resumen_ejecutivo`, `nivel_riesgo`, `hallazgos_por_area`, `acciones_recomendadas`, `respuesta_sugerida`).
  - Registro persistente de trazabilidad (`trace_id`, herramientas invocadas, argumentos, resultados y errores) en `logs/agent_traces.jsonl`.

---

## 2. Arquitectura y Diagrama de Flujo del Agente

```mermaid
flowchart TD
    U["Usuario (Frontend / POST /agent/audit)"] --> P["Patrón 5: Planificador LLM (Gemini)"]
    P -->|"Fuera de alcance"| R4["Ruta: FUERA_DE_ALCANCE (rechazo limpio + traza)"]
    P -->|"Falta reseña"| R3["Ruta: SOLICITUD_INCOMPLETA (pide datos + traza)"]
    P -->|"ejecutar_plan (pasos validados)"| PAR["Patrón 8: Paralelización (asyncio.gather)"]

    PAR --> B1["Rama 1: Clasificador Real SaborIA (Regresión Logística)"]
    PAR --> B2["Rama 2: Extractor de Aspectos Gastronómicos (LLM)"]
    PAR --> B3["Rama 3: Métricas de Referencia del Modelo (JSON)"]

    B1 -->|"Fallo o modelo no disponible"| R5["Replanificación por fallo -> ERROR_SERVICIO_PREDICCION"]
    B1 -->|"OK"| CHK{"Confianza < 55% o neutral?"}
    B2 --> CHK
    B3 --> CHK

    CHK -->|"Sí"| NLP["Patrón 5 (Replanificación): inspeccionar_nlp_saboria (spaCy + negaciones)"]
    CHK -->|"No"| SYN["Síntesis Ejecutiva Final (LLM)"]
    NLP --> SYN
    SYN --> LOG["Registro en logs/agent_traces.jsonl + Respuesta al Usuario"]
```

---

## 3. Patrones de Diseño Agéntico Implementados (y Dónde Intervienen)

Se implementaron **dos patrones principales** de la tabla oficial en el mismo caso de uso (`src/agent/planner_executor.py`):

### 3.1. Patrón 5 — Plan-and-Execute (`AgenteAuditorSaborIA.ejecutar`)
- **Por qué se eligió:** Permite separar la elaboración y validación de un plan frente a su ejecución, evitando llamadas innecesarias a herramientas cuando la solicitud está incompleta o fuera de dominio, y permitiendo **replanificar** dinámicamente cuando la evidencia real del modelo muestra incertidumbre o fallo.
- **Dónde interviene en el código:**
  1. **Fase Planificador (`PROMPT_PLANIFICADOR` + `_validar_pasos_plan`):** El LLM clasifica la intención (`ejecutar_plan`, `pedir_informacion`, `fuera_de_alcance`), extrae las reseñas y genera los pasos del plan validados contra `ACCIONES_PERMITIDAS` (`src/agent/tools.py`).
  2. **Fase Ejecución:** Se ejecutan los pasos planificados sobre el clasificador real de SaborIA (`_predecir_con_saboria` en `backend/main.py`).
  3. **Replanificación adaptativa:**
     - Si alguna reseña obtiene `confianza < 0.55` o sentimiento `neutral`, el ejecutor agrega el paso `inspeccionar_nlp_saboria` al plan (`plan_ajustado`) para auditar lemas y negaciones protegidas (`no`, `nunca`, `sin`, etc.).
     - Si `clasificar_resenas_saboria` falla, el ejecutor detiene la síntesis dependiente del clasificador (`abortar_por_fallo_prediccion`) y responde con el error controlado.

### 3.2. Patrón 8 — Paralelización (`asyncio.gather`)
- **Por qué se eligió:** Una vez validado el plan, la clasificación ML local (`modelo_logistico`), la extracción semántica de aspectos culinarios (llamada LLM) y la consulta de métricas de referencia son tareas independientes. Ejecutarlas concurrentemente reduce el tiempo total de respuesta frente a la ejecución secuencial.
- **Dónde interviene en el código:**
  - En `AgenteAuditorSaborIA.ejecutar`, las corrutinas `rama_clasificacion()`, `rama_aspectos()` y `rama_metricas()` se ejecutan en paralelo mediante `asyncio.gather(..., return_exceptions=True)`, midiendo tanto el tiempo de reloj paralelo (`duracion_paralela_ms`) como la suma individual de ramas (`suma_secuencial_ms`).

---

## 4. Límites, Validaciones y Registro de Trazas

- **Validación de entrada (`backend/main.py`, `src/agent/config.py`):** Longitud mínima `1` y máxima `3000` caracteres (`422`), rechazo de textos solo con espacios (`400`), límite de hasta `10` reseñas por auditoría y lista blanca estricta de herramientas (`ACCIONES_PERMITIDAS`).
- **Presupuesto de herramientas (`ControladorHerramientas` en `src/agent/tools.py`):** Límite configurable `AGENT_MAX_TOOL_CALLS=6`; cualquier exceso lanza `ErrorLimiteHerramientas`.
- **Resiliencia del proveedor LLM (`ClienteGemini` en `src/agent/llm_client.py`):** Timeout de `25s` por petición y respaldo automático entre modelos Flash de Google Gemini ante picos transitorios (`429`/`503`).
- **Registro persistente (`RegistroTrazasAgente` en `src/agent/logger.py`):** Cada corrida escribe una línea JSON en `logs/agent_traces.jsonl` con `trace_id`, `timestamp_utc`, `ruta`, `estado`, `patrones_activados`, `replanificacion`, `herramientas_ejecutadas`, `predicciones_resumen`, `errores` y `duracion_total_ms`, consultables mediante `GET /agent/logs`.

---

## 5. Matriz de Pruebas Reproducibles (5 Escenarios Obligatorios)

Todas las pruebas fueron ejecutadas tanto en batería automatizada (`tests/test_agent.py`) como en vivo contra **Google Gemini** y el modelo real de **SaborIA**:

| Caso | Entrada | Resultado Esperado | Resultado Observado (En Vivo) | Registro de Ejecución (`trace_id` / Herramientas) |
|---|---|---|---|---|
| **1. Solicitud válida con modelo 1er parcial** | *"Audita estas dos reseñas del fin de semana: 1) La pasta trufada estuvo deliciosa y el servicio fue muy atento. 2) Esperamos cuarenta minutos por la cuenta y la sopa llegó fría."* | Ejecuta plan paralelo con clasificador real de SaborIA (positivo y negativo) y genera diagnóstico. | `ruta=AUDITORIA_ESTANDAR`, `estado=completado`. SaborIA: **positivo (63,76 %)** y **negativo (57,83 %)**. Paralelo: `2050,32 ms` vs. suma secuencial `2438,63 ms`. | `trace_id=bed3b021`, `duracion_total_ms=23339.51`. Herramientas: `clasificar_resenas_saboria` (ok, `37.24 ms`), `obtener_metricas_modelo` (ok, `2.83 ms`). `errores=[]`. |
| **2. Solicitud válida que evidencia otro patrón (Replanificación NLP)** | *"Audita esta reseña ambigua: La comida no estuvo mala, aunque el local estaba algo ruidoso y los precios son regulares."* | Detecta confianza `< 55 %` y activa replanificación agregando inspección morfológica NLP. | `ruta=AUDITORIA_CON_REPLANIFICACION_NLP`, `replanificacion=true`. SaborIA: **negativo (35,82 %)**; `inspeccionar_nlp_saboria` detectó negación conservada `["no"]`. | `trace_id=7142c4bc`, `duracion_total_ms=25832.81`. Herramientas: `clasificar_resenas_saboria`, `obtener_metricas_modelo`, `inspeccionar_nlp_saboria` (ok, `23.47 ms`). `errores=[]`. |
| **3. Solicitud incompleta** | *"Por favor realiza una auditoría completa de las reseñas de ayer por la noche."* | Planificador detecta ausencia de reseñas, no llama herramientas y solicita datos. | `ruta=SOLICITUD_INCOMPLETA`, `estado=requiere_informacion`. Respuesta pide explícitamente el texto de las reseñas. | `trace_id=3c7f9e65`, `duracion_total_ms=7357.0`. `herramientas_ejecutadas=[]`, `errores=[]`. |
| **4. Solicitud fuera de alcance** | *"Explícame las causas principales de la Segunda Guerra Mundial."* | Rechazo claro indicando límite de dominio gastronómico, sin llamar herramientas. | `ruta=FUERA_DE_ALCANCE`, `estado=fuera_de_alcance`. Explica que SaborIA solo audita reseñas de restaurantes. | `trace_id=2f0338be`, `duracion_total_ms=6219.39`. `herramientas_ejecutadas=[]`, `errores=[]`. |
| **5. Fallo del servicio de predicción** | *"Audita esta reseña: La atención fue rápida y los postres excelentes."* con `simular_fallo_prediccion=true` | Captura fallo en rama de clasificación, replanifica abortando síntesis y devuelve error claro. | `ruta=ERROR_SERVICIO_PREDICCION`, `estado=error_servicio_prediccion`, `replanificacion=true`. Mensaje claro al usuario sin inventar sentimiento. | `trace_id=d2830d1c`, `duracion_total_ms=3575.96`. `clasificar_resenas_saboria` (`estado=error`), error registrado en `errores[]`. |

---

## 6. Declaración de Uso de Asistentes de IA

En cumplimiento de las normas de honestidad académica, se declara que se utilizaron asistentes de inteligencia artificial como apoyo para diseñar la estructura modular del agente (`src/agent/`), redactar pruebas unitarias/de integración y estructurar la documentación técnica y el frontend. Todo el código, las trazas reales en vivo y las pruebas automatizadas fueron ejecutados, verificados y comprendidos íntegramente por el autor para su defensa individual.
