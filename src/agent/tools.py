"""Herramientas acotadas del agente conectadas a los servicios reales de SaborIA."""

import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from ..nlp.pipeline import PipelineNLP
from .config import DEFAULT_MAX_TOOL_CALLS, RUTA_RAIZ

ACCIONES_PERMITIDAS = {
    "clasificar_resenas_saboria",
    "extraer_aspectos_gastronomicos",
    "inspeccionar_nlp_saboria",
    "obtener_metricas_modelo",
}


class ErrorServicioPrediccion(RuntimeError):
    """Error cuando el clasificador real del primer parcial no está disponible o falla."""


class ErrorLimiteHerramientas(RuntimeError):
    """Error cuando el flujo excede el presupuesto máximo de llamadas a herramientas."""


class ControladorHerramientas:
    """Controla el límite máximo de invocaciones y registra cada herramienta ejecutada."""

    def __init__(self, max_llamadas: int = DEFAULT_MAX_TOOL_CALLS):
        self.max_llamadas = max_llamadas
        self.llamadas_realizadas = 0
        self.historial: List[Dict[str, Any]] = []

    def _verificar_presupuesto(self, nombre_herramienta: str) -> None:
        if self.llamadas_realizadas >= self.max_llamadas:
            raise ErrorLimiteHerramientas(
                f"Se alcanzó el límite máximo de {self.max_llamadas} llamadas al intentar ejecutar '{nombre_herramienta}'."
            )
        self.llamadas_realizadas += 1

    def ejecutar(
        self,
        nombre_herramienta: str,
        argumentos_resumen: Dict[str, Any],
        funcion: Callable[[], Any],
    ) -> Any:
        """Ejecuta una herramienta síncrona midiendo duración y registrando resultado o error."""
        self._verificar_presupuesto(nombre_herramienta)
        inicio = time.perf_counter()
        try:
            resultado = funcion()
            duracion_ms = round((time.perf_counter() - inicio) * 1000, 2)
            self.historial.append(
                {
                    "herramienta": nombre_herramienta,
                    "argumentos": argumentos_resumen,
                    "estado": "ok",
                    "duracion_ms": duracion_ms,
                    "resumen_resultado": self._resumir_salida(resultado),
                }
            )
            return resultado
        except Exception as exc:
            duracion_ms = round((time.perf_counter() - inicio) * 1000, 2)
            self.historial.append(
                {
                    "herramienta": nombre_herramienta,
                    "argumentos": argumentos_resumen,
                    "estado": "error",
                    "duracion_ms": duracion_ms,
                    "error": str(exc),
                }
            )
            raise

    @staticmethod
    def _resumir_salida(resultado: Any) -> Any:
        if isinstance(resultado, list):
            return {"cantidad_elementos": len(resultado)}
        if isinstance(resultado, dict):
            return {k: resultado[k] for k in list(resultado.keys())[:5]}
        return str(resultado)[:120]


def clasificar_resenas_saboria(
    resenas: List[str],
    predictor_fn: Optional[Callable[[List[str]], List[Dict[str, Any]]]],
    simular_fallo: bool = False,
) -> List[Dict[str, Any]]:
    """Invoca el clasificador real de SaborIA (Regresión Logística) o reporta fallo explícito."""
    if simular_fallo:
        raise ErrorServicioPrediccion(
            "Servicio de predicción de SaborIA no disponible (fallo simulado para verificación)."
        )
    if predictor_fn is None:
        raise ErrorServicioPrediccion(
            "El modelo de clasificación de SaborIA no está cargado en el servidor."
        )
    try:
        resultados = predictor_fn(resenas)
    except Exception as exc:
        raise ErrorServicioPrediccion(
            f"Fallo al ejecutar el clasificador de SaborIA: {exc}"
        ) from exc

    if not isinstance(resultados, list) or len(resultados) != len(resenas):
        raise ErrorServicioPrediccion(
            "El servicio de predicción devolvió un formato inesperado."
        )
    return resultados


def inspeccionar_nlp_saboria(resenas: List[str]) -> List[Dict[str, Any]]:
    """Aplica el PipelineNLP de SaborIA para detectar negaciones conservadas y lemas."""
    pipeline = PipelineNLP(metodo_reduccion="lematizacion", conservar_negaciones=True)
    negaciones_clave = {"no", "nunca", "jamás", "jamas", "ni", "sin", "tampoco"}
    inspecciones: List[Dict[str, Any]] = []

    for texto in resenas:
        detalle = pipeline.procesar_paso_a_paso(texto)
        tokens_filtrados = detalle.get("paso_3_sin_stopwords", [])
        negaciones_detectadas = [
            tok for tok in tokens_filtrados if tok.lower() in negaciones_clave
        ]
        inspecciones.append(
            {
                "texto_original": texto,
                "texto_normalizado": detalle.get("paso_1_normalizacion", ""),
                "tokens_sin_stopwords": tokens_filtrados,
                "lemas": detalle.get("paso_4_reduccion", {}).get("tokens", []),
                "negaciones_conservadas": negaciones_detectadas,
            }
        )
    return inspecciones


def obtener_metricas_modelo(ruta_metricas: Optional[Path] = None) -> Dict[str, Any]:
    """Lee las métricas reales evaluadas del modelo de producción de SaborIA."""
    archivo = ruta_metricas or (RUTA_RAIZ / "models" / "metricas_regresion_logistica.json")
    if not archivo.exists():
        return {"disponible": False}

    datos = json.loads(archivo.read_text(encoding="utf-8"))
    metricas_test = datos.get("metricas_test", {})
    return {
        "disponible": True,
        "modelo": datos.get("modelo", "Regresión Logística (TF-IDF)"),
        "accuracy": metricas_test.get("accuracy"),
        "f1_macro": metricas_test.get("f1_macro"),
        "f1_weighted": metricas_test.get("f1_weighted"),
    }
