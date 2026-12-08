"""Orquestador agéntico de SaborIA con Plan-and-Execute y Paralelización."""

import asyncio
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from .config import (
    DEFAULT_MAX_TOOL_CALLS,
    MAX_RESENAS_AUDITORIA,
    UMBRAL_CONFIANZA_REPLAN,
)
from .logger import RegistroTrazasAgente
from .tools import (
    ACCIONES_PERMITIDAS,
    ControladorHerramientas,
    ErrorServicioPrediccion,
    clasificar_resenas_saboria,
    inspeccionar_nlp_saboria,
    obtener_metricas_modelo,
)

PROMPT_PLANIFICADOR = """Eres el módulo Planificador del Agente Auditor de Experiencia Gastronómica de SaborIA.
Tu dominio es exclusivamente: análisis y auditoría de reseñas de restaurantes en español (calidad de comida, servicio, precio, ambiente y respuesta al cliente).

Analiza la solicitud del usuario y clasifícala en exactamente uno de tres estados:
1. "ejecutar_plan": el usuario proporciona al menos una reseña o comentario concreto de restaurante para auditar.
2. "pedir_informacion": la solicitud pertenece al dominio gastronómico/reseñas pero NO incluye el texto de ninguna reseña concreta (por ejemplo: "audita las reseñas de ayer" sin pegar texto).
3. "fuera_de_alcance": la solicitud no trata sobre reseñas de restaurantes ni gestión gastronómica (por ejemplo: historia, programación general, matemáticas, cocina sin reseña).

Acciones válidas únicamente para "pasos_plan":
- "clasificar_resenas_saboria"
- "extraer_aspectos_gastronomicos"
- "obtener_metricas_modelo"

Responde estrictamente en JSON válido con este esquema:
{
  "estado_plan": "ejecutar_plan" | "pedir_informacion" | "fuera_de_alcance",
  "objetivo": "descripción breve del objetivo",
  "resenas_detectadas": ["texto exacto de cada reseña encontrada"],
  "pasos_plan": [
    {"id": 1, "accion": "clasificar_resenas_saboria", "descripcion": "..."},
    {"id": 2, "accion": "extraer_aspectos_gastronomicos", "descripcion": "..."},
    {"id": 3, "accion": "obtener_metricas_modelo", "descripcion": "..."}
  ],
  "mensaje_usuario": "pregunta aclaratoria si falta información o mensaje de rechazo si está fuera de alcance; vacío si ejecutar_plan"
}"""

PROMPT_ASPECTOS = """Eres el módulo especialista en extracción de aspectos gastronómicos de SaborIA.
Para cada reseña recibida, identifica los aspectos mencionados (comida, servicio, precio, ambiente), puntos fuertes y quejas concretas.
Responde estrictamente en JSON válido con este esquema:
{
  "analisis_por_resena": [
    {
      "resena": "texto resumido",
      "aspectos": {"comida": "...", "servicio": "...", "precio": "...", "ambiente": "..."},
      "fortalezas": ["..."],
      "quejas": ["..."]
    }
  ],
  "temas_recurrentes": ["..."]
}"""

PROMPT_SINTESIS = """Eres el módulo de síntesis ejecutiva del Agente Auditor de SaborIA.
Recibirás resultados REALES del modelo de Machine Learning de SaborIA (sentimiento y confianza), aspectos extraídos en paralelo, métricas del modelo y, si hubo replanificación, el análisis NLP de negaciones/lemas.
No inventes sentimientos distintos a los devueltos por SaborIA.
Responde estrictamente en JSON válido con este esquema:
{
  "resumen_ejecutivo": "síntesis clara en 2-3 oraciones basada en las predicciones reales",
  "nivel_riesgo": "bajo" | "medio" | "alto",
  "hallazgos_por_area": [
    {"area": "Comida | Servicio | Precio | Ambiente", "estado": "positivo | mixto | critico", "detalle": "..."}
  ],
  "acciones_recomendadas": ["acción operativa concreta 1", "acción 2"],
  "respuesta_sugerida": "mensaje profesional sugerido para responder al cliente"
}"""


class AgenteAuditorSaborIA:
    """
    Agente de IA para SaborIA que combina:
    - Patrón 5 (Plan-and-Execute): planifica, valida viabilidad, ejecuta y replanifica ante baja confianza/neutralidad o error.
    - Patrón 8 (Paralelización): ejecuta concurrentemente la clasificación SaborIA, extracción de aspectos y consulta de métricas.
    """

    def __init__(
        self,
        llm_client: Any,
        predictor_fn: Optional[Callable[[List[str]], List[Dict[str, Any]]]],
        logger: Optional[RegistroTrazasAgente] = None,
        max_llamadas: int = DEFAULT_MAX_TOOL_CALLS,
    ):
        self.llm_client = llm_client
        self.predictor_fn = predictor_fn
        self.logger = logger or RegistroTrazasAgente()
        self.max_llamadas = max_llamadas

    async def ejecutar(
        self,
        solicitud: str,
        simular_fallo_prediccion: bool = False,
    ) -> Dict[str, Any]:
        """Ejecuta el ciclo completo del agente y registra la traza en disco."""
        inicio_total = time.perf_counter()
        trace_id = str(uuid.uuid4())[:8]
        controlador = ControladorHerramientas(max_llamadas=self.max_llamadas)
        errores: List[str] = []

        # ------------------------------------------------------------------
        # FASE 1 — Patrón 5 (Plan-and-Execute): Planificación y validación
        # ------------------------------------------------------------------
        plan_bruto = await self.llm_client.generar_json(
            PROMPT_PLANIFICADOR,
            f"Solicitud del usuario:\n{solicitud}",
            temperatura=0.1,
        )

        estado_plan = str(plan_bruto.get("estado_plan", "pedir_informacion")).strip()
        resenas = [
            str(r).strip()
            for r in (plan_bruto.get("resenas_detectadas") or [])
            if str(r).strip()
        ][:MAX_RESENAS_AUDITORIA]

        pasos_validados = self._validar_pasos_plan(plan_bruto.get("pasos_plan") or [])
        plan_inicial = {
            "objetivo": plan_bruto.get("objetivo", "Auditar reseñas gastronómicas"),
            "pasos": pasos_validados,
        }

        if estado_plan == "fuera_de_alcance":
            mensaje = plan_bruto.get("mensaje_usuario") or (
                "Esta solicitud está fuera del alcance de SaborIA. Solo puedo auditar reseñas y experiencias de restaurantes."
            )
            return self._finalizar_y_registrar(
                trace_id=trace_id,
                solicitud=solicitud,
                ruta="FUERA_DE_ALCANCE",
                estado="fuera_de_alcance",
                patrones=["Plan-and-Execute (Planificador)"],
                plan_inicial=plan_inicial,
                plan_ajustado=plan_inicial,
                replanificacion=False,
                motivo_replanificacion=None,
                ejecucion_paralela=None,
                predicciones=[],
                auditoria_nlp=[],
                diagnostico=None,
                herramientas=controlador.historial,
                errores=errores,
                mensaje_usuario=mensaje,
                inicio_total=inicio_total,
            )

        if estado_plan == "pedir_informacion" or not resenas:
            mensaje = plan_bruto.get("mensaje_usuario") or (
                "Falta información para iniciar la auditoría. Por favor incluye el texto de al menos una reseña de restaurante."
            )
            return self._finalizar_y_registrar(
                trace_id=trace_id,
                solicitud=solicitud,
                ruta="SOLICITUD_INCOMPLETA",
                estado="requiere_informacion",
                patrones=["Plan-and-Execute (Planificador)"],
                plan_inicial=plan_inicial,
                plan_ajustado=plan_inicial,
                replanificacion=False,
                motivo_replanificacion=None,
                ejecucion_paralela=None,
                predicciones=[],
                auditoria_nlp=[],
                diagnostico=None,
                herramientas=controlador.historial,
                errores=errores,
                mensaje_usuario=mensaje,
                inicio_total=inicio_total,
            )

        # ------------------------------------------------------------------
        # FASE 2 — Patrón 8 (Paralelización): Ramas independientes concurrentes
        # ------------------------------------------------------------------
        async def rama_clasificacion() -> Dict[str, Any]:
            t0 = time.perf_counter()
            res = await asyncio.to_thread(
                controlador.ejecutar,
                "clasificar_resenas_saboria",
                {"cantidad_resenas": len(resenas), "simular_fallo": simular_fallo_prediccion},
                lambda: clasificar_resenas_saboria(
                    resenas,
                    self.predictor_fn,
                    simular_fallo=simular_fallo_prediccion,
                ),
            )
            return {"datos": res, "duracion_ms": round((time.perf_counter() - t0) * 1000, 2)}

        async def rama_aspectos() -> Dict[str, Any]:
            t0 = time.perf_counter()
            res = await self.llm_client.generar_json(
                PROMPT_ASPECTOS,
                f"Reseñas a analizar:\n" + "\n".join(f"- {r}" for r in resenas),
                temperatura=0.2,
            )
            return {"datos": res, "duracion_ms": round((time.perf_counter() - t0) * 1000, 2)}

        async def rama_metricas() -> Dict[str, Any]:
            t0 = time.perf_counter()
            res = await asyncio.to_thread(
                controlador.ejecutar,
                "obtener_metricas_modelo",
                {"fuente": "models/metricas_regresion_logistica.json"},
                obtener_metricas_modelo,
            )
            return {"datos": res, "duracion_ms": round((time.perf_counter() - t0) * 1000, 2)}

        t_paralelo_inicio = time.perf_counter()
        res_clasif, res_aspectos, res_metricas = await asyncio.gather(
            rama_clasificacion(),
            rama_aspectos(),
            rama_metricas(),
            return_exceptions=True,
        )
        duracion_paralela_ms = round((time.perf_counter() - t_paralelo_inicio) * 1000, 2)

        # Manejo explícito de fallo en el servicio de predicción (Caso 5)
        if isinstance(res_clasif, Exception):
            detalle_error = str(res_clasif)
            errores.append(detalle_error)
            plan_ajustado = {
                "objetivo": plan_inicial["objetivo"],
                "pasos": plan_inicial["pasos"]
                + [
                    {
                        "id": len(plan_inicial["pasos"]) + 1,
                        "accion": "abortar_por_fallo_prediccion",
                        "descripcion": "Detener síntesis porque el clasificador real de SaborIA falló.",
                    }
                ],
            }
            return self._finalizar_y_registrar(
                trace_id=trace_id,
                solicitud=solicitud,
                ruta="ERROR_SERVICIO_PREDICCION",
                estado="error_servicio_prediccion",
                patrones=["Plan-and-Execute (Replanificación por fallo)", "Paralelización"],
                plan_inicial=plan_inicial,
                plan_ajustado=plan_ajustado,
                replanificacion=True,
                motivo_replanificacion=f"Fallo en clasificador SaborIA: {detalle_error}",
                ejecucion_paralela={
                    "duracion_paralela_ms": duracion_paralela_ms,
                    "ramas": {
                        "clasificacion_saboria": {"estado": "error", "error": detalle_error},
                        "extraccion_aspectos_llm": {
                            "estado": "error" if isinstance(res_aspectos, Exception) else "ok",
                            "duracion_ms": None if isinstance(res_aspectos, Exception) else res_aspectos["duracion_ms"],
                        },
                        "contexto_metricas_saboria": {
                            "estado": "error" if isinstance(res_metricas, Exception) else "ok",
                            "duracion_ms": None if isinstance(res_metricas, Exception) else res_metricas["duracion_ms"],
                        },
                    },
                },
                predicciones=[],
                auditoria_nlp=[],
                diagnostico=None,
                herramientas=controlador.historial,
                errores=errores,
                mensaje_usuario=(
                    "No se pudo completar la auditoría porque el servicio de predicción de SaborIA "
                    f"no respondió correctamente ({detalle_error}). Intenta nuevamente cuando el modelo esté disponible."
                ),
                inicio_total=inicio_total,
            )

        predicciones_saboria = res_clasif["datos"]
        aspectos_data = {} if isinstance(res_aspectos, Exception) else res_aspectos["datos"]
        metricas_data = {} if isinstance(res_metricas, Exception) else res_metricas["datos"]
        if isinstance(res_aspectos, Exception):
            errores.append(f"Extracción de aspectos omitida: {res_aspectos}")
        if isinstance(res_metricas, Exception):
            errores.append(f"Consulta de métricas omitida: {res_metricas}")

        ramas_info = {
            "clasificacion_saboria": {"estado": "ok", "duracion_ms": res_clasif["duracion_ms"]},
            "extraccion_aspectos_llm": {
                "estado": "error" if isinstance(res_aspectos, Exception) else "ok",
                "duracion_ms": None if isinstance(res_aspectos, Exception) else res_aspectos["duracion_ms"],
            },
            "contexto_metricas_saboria": {
                "estado": "error" if isinstance(res_metricas, Exception) else "ok",
                "duracion_ms": None if isinstance(res_metricas, Exception) else res_metricas["duracion_ms"],
            },
        }
        suma_secuencial_ms = round(
            sum(r["duracion_ms"] for r in ramas_info.values() if r["duracion_ms"] is not None),
            2,
        )

        # ------------------------------------------------------------------
        # FASE 3 — Patrón 5 (Replanificación): Inspección NLP si hay duda/neutral
        # ------------------------------------------------------------------
        resenas_ambiguas = [
            p["texto"]
            for p in predicciones_saboria
            if p.get("confianza", 1.0) < UMBRAL_CONFIANZA_REPLAN
            or p.get("sentimiento_predicho") == "neutral"
        ]

        replanificacion = False
        motivo_replanificacion = None
        auditoria_nlp: List[Dict[str, Any]] = []
        plan_ajustado = {"objetivo": plan_inicial["objetivo"], "pasos": list(plan_inicial["pasos"])}
        ruta = "AUDITORIA_ESTANDAR"
        patrones = ["Plan-and-Execute", "Paralelización"]

        if resenas_ambiguas:
            replanificacion = True
            ruta = "AUDITORIA_CON_REPLANIFICACION_NLP"
            patrones = ["Plan-and-Execute (con Replanificación)", "Paralelización"]
            motivo_replanificacion = (
                f"Se detectaron {len(resenas_ambiguas)} reseña(s) neutral(es) o con confianza "
                f"inferior a {int(UMBRAL_CONFIANZA_REPLAN * 100)}%; se agregó inspección morfológica de negaciones."
            )
            plan_ajustado["pasos"].append(
                {
                    "id": len(plan_ajustado["pasos"]) + 1,
                    "accion": "inspeccionar_nlp_saboria",
                    "descripcion": "Inspección profunda de lemas y negaciones conservadas por ambigüedad.",
                    "agregado_por_replanificacion": True,
                }
            )
            auditoria_nlp = await asyncio.to_thread(
                controlador.ejecutar,
                "inspeccionar_nlp_saboria",
                {"cantidad_resenas_ambiguas": len(resenas_ambiguas)},
                lambda: inspeccionar_nlp_saboria(resenas_ambiguas),
            )

        # ------------------------------------------------------------------
        # FASE 4 — Síntesis Ejecutiva Final
        # ------------------------------------------------------------------
        contexto_sintesis = {
            "objetivo": plan_inicial["objetivo"],
            "predicciones_reales_saboria": predicciones_saboria,
            "aspectos_extraidos": aspectos_data,
            "metricas_modelo_referencia": metricas_data,
            "replanificacion_activada": replanificacion,
            "auditoria_nlp": auditoria_nlp,
        }
        diagnostico = await self.llm_client.generar_json(
            PROMPT_SINTESIS,
            f"Datos verificados para sintetizar:\n{contexto_sintesis}",
            temperatura=0.25,
        )

        return self._finalizar_y_registrar(
            trace_id=trace_id,
            solicitud=solicitud,
            ruta=ruta,
            estado="completado",
            patrones=patrones,
            plan_inicial=plan_inicial,
            plan_ajustado=plan_ajustado,
            replanificacion=replanificacion,
            motivo_replanificacion=motivo_replanificacion,
            ejecucion_paralela={
                "duracion_paralela_ms": duracion_paralela_ms,
                "suma_secuencial_ms": suma_secuencial_ms,
                "ramas": ramas_info,
            },
            predicciones=predicciones_saboria,
            auditoria_nlp=auditoria_nlp,
            diagnostico=diagnostico,
            herramientas=controlador.historial,
            errores=errores,
            mensaje_usuario=diagnostico.get("resumen_ejecutivo", "Auditoría completada."),
            inicio_total=inicio_total,
        )

    @staticmethod
    def _validar_pasos_plan(pasos: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Filtra y valida los pasos propuestos por el LLM contra acciones permitidas."""
        validados: List[Dict[str, Any]] = []
        for idx, paso in enumerate(pasos, start=1):
            accion = str(paso.get("accion", "")).strip()
            if accion in ACCIONES_PERMITIDAS:
                validados.append(
                    {
                        "id": idx,
                        "accion": accion,
                        "descripcion": str(paso.get("descripcion", "")),
                    }
                )
        if not validados:
            validados = [
                {"id": 1, "accion": "clasificar_resenas_saboria", "descripcion": "Clasificar reseñas con SaborIA"},
                {"id": 2, "accion": "extraer_aspectos_gastronomicos", "descripcion": "Extraer aspectos culinarios"},
                {"id": 3, "accion": "obtener_metricas_modelo", "descripcion": "Consultar métricas de referencia"},
            ]
        return validados

    def _finalizar_y_registrar(
        self,
        *,
        trace_id: str,
        solicitud: str,
        ruta: str,
        estado: str,
        patrones: List[str],
        plan_inicial: Dict[str, Any],
        plan_ajustado: Dict[str, Any],
        replanificacion: bool,
        motivo_replanificacion: Optional[str],
        ejecucion_paralela: Optional[Dict[str, Any]],
        predicciones: List[Dict[str, Any]],
        auditoria_nlp: List[Dict[str, Any]],
        diagnostico: Optional[Dict[str, Any]],
        herramientas: List[Dict[str, Any]],
        errores: List[str],
        mensaje_usuario: str,
        inicio_total: float,
    ) -> Dict[str, Any]:
        duracion_total_ms = round((time.perf_counter() - inicio_total) * 1000, 2)
        respuesta = {
            "trace_id": trace_id,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "estado": estado,
            "ruta": ruta,
            "patrones_activados": patrones,
            "plan_inicial": plan_inicial,
            "plan_ajustado": plan_ajustado,
            "replanificacion": replanificacion,
            "motivo_replanificacion": motivo_replanificacion,
            "ejecucion_paralela": ejecucion_paralela,
            "predicciones_saboria": predicciones,
            "auditoria_nlp": auditoria_nlp,
            "diagnostico": diagnostico,
            "herramientas_ejecutadas": herramientas,
            "errores": errores,
            "mensaje_usuario": mensaje_usuario,
            "duracion_total_ms": duracion_total_ms,
        }
        self.logger.registrar(
            {
                "trace_id": trace_id,
                "timestamp_utc": respuesta["timestamp_utc"],
                "solicitud": solicitud[:300],
                "estado": estado,
                "ruta": ruta,
                "patrones_activados": patrones,
                "replanificacion": replanificacion,
                "motivo_replanificacion": motivo_replanificacion,
                "herramientas_ejecutadas": herramientas,
                "predicciones_resumen": [
                    {
                        "sentimiento": p.get("sentimiento_predicho"),
                        "confianza": round(float(p.get("confianza", 0.0)), 4),
                    }
                    for p in predicciones
                ],
                "errores": errores,
                "duracion_total_ms": duracion_total_ms,
            }
        )
        return respuesta
