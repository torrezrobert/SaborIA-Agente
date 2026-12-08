"""Pruebas automatizadas del Agente Auditor de SaborIA (5 casos obligatorios y validaciones)."""

import asyncio
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import backend.main as backend_main
from backend.main import _predecir_con_saboria, app
from src.agent import AgenteAuditorSaborIA, RegistroTrazasAgente
from src.agent.tools import ControladorHerramientas, ErrorLimiteHerramientas


class LLMStub:
    """Stub determinista de LLM para probar flujos reales de SaborIA sin depender de red."""

    def __init__(self, escenario: str):
        self.escenario = escenario
        self.llamadas = 0

    async def generar_json(self, prompt_sistema: str, prompt_usuario: str, temperatura: float = 0.2):
        self.llamadas += 1
        if "Módulo Planificador" in prompt_sistema or "Planificador" in prompt_sistema:
            if self.escenario == "incompleta":
                return {
                    "estado_plan": "pedir_informacion",
                    "objetivo": "Auditar reseñas pendientes",
                    "resenas_detectadas": [],
                    "pasos_plan": [],
                    "mensaje_usuario": "Por favor proporciona el texto de al menos una reseña para auditarla.",
                }
            if self.escenario == "fuera_alcance":
                return {
                    "estado_plan": "fuera_de_alcance",
                    "objetivo": "Consulta ajena al dominio",
                    "resenas_detectadas": [],
                    "pasos_plan": [],
                    "mensaje_usuario": "Esta solicitud está fuera del alcance de SaborIA.",
                }
            if self.escenario == "ambigua":
                return {
                    "estado_plan": "ejecutar_plan",
                    "objetivo": "Auditar reseña ambigua",
                    "resenas_detectadas": [
                        "La comida no estuvo mala, aunque el local estaba algo ruidoso y los precios son regulares."
                    ],
                    "pasos_plan": [
                        {"id": 1, "accion": "clasificar_resenas_saboria", "descripcion": "Clasificar reseña"},
                        {"id": 2, "accion": "extraer_aspectos_gastronomicos", "descripcion": "Extraer aspectos"},
                        {"id": 3, "accion": "obtener_metricas_modelo", "descripcion": "Consultar métricas"},
                    ],
                    "mensaje_usuario": "",
                }
            return {
                "estado_plan": "ejecutar_plan",
                "objetivo": "Auditar reseñas de clientes",
                "resenas_detectadas": [
                    "La pasta trufada estuvo deliciosa y el servicio fue muy atento.",
                    "Esperamos cuarenta minutos por la cuenta y la sopa llegó fría.",
                ],
                "pasos_plan": [
                    {"id": 1, "accion": "clasificar_resenas_saboria", "descripcion": "Clasificar reseñas"},
                    {"id": 2, "accion": "extraer_aspectos_gastronomicos", "descripcion": "Extraer aspectos"},
                    {"id": 3, "accion": "obtener_metricas_modelo", "descripcion": "Consultar métricas"},
                ],
                "mensaje_usuario": "",
            }

        if "extracción de aspectos" in prompt_sistema:
            await asyncio.sleep(0.01)
            return {
                "analisis_por_resena": [
                    {
                        "resena": "Reseña analizada",
                        "aspectos": {"comida": "destacada", "servicio": "mixto", "precio": "regular", "ambiente": "ruidoso"},
                        "fortalezas": ["sabor"],
                        "quejas": ["espera"],
                    }
                ],
                "temas_recurrentes": ["servicio", "comida"],
            }

        return {
            "resumen_ejecutivo": "Auditoría completada usando las predicciones reales de SaborIA.",
            "nivel_riesgo": "medio",
            "hallazgos_por_area": [
                {"area": "Servicio", "estado": "mixto", "detalle": "Demora puntual en cuenta."}
            ],
            "acciones_recomendadas": ["Reforzar tiempos de entrega en hora pico."],
            "respuesta_sugerida": "Gracias por su visita, trabajaremos en agilizar nuestro servicio.",
        }


def _crear_agente_prueba(tmp_path: Path, escenario: str, predictor_fn=_predecir_con_saboria):
    logger = RegistroTrazasAgente(ruta_archivo=tmp_path / "traces.jsonl")
    return AgenteAuditorSaborIA(
        llm_client=LLMStub(escenario),
        predictor_fn=predictor_fn,
        logger=logger,
        max_llamadas=6,
    ), logger


def test_caso_1_auditoria_valida_con_modelo_real_y_paralelizacion(tmp_path: Path):
    agente, logger = _crear_agente_prueba(tmp_path, "estandar")
    res = asyncio.run(agente.ejecutar("Audita estas dos reseñas del fin de semana."))

    assert res["estado"] == "completado"
    assert len(res["predicciones_saboria"]) == 2
    assert res["predicciones_saboria"][0]["sentimiento_predicho"] == "positivo"
    assert res["predicciones_saboria"][1]["sentimiento_predicho"] == "negativo"
    assert "Paralelización" in " ".join(res["patrones_activados"])
    assert res["ejecucion_paralela"]["duracion_paralela_ms"] >= 0
    assert len(logger.leer_recientes()) == 1


def test_caso_2_replanificacion_nlp_ante_resena_ambigua(tmp_path: Path):
    agente, _ = _crear_agente_prueba(tmp_path, "ambigua")
    res = asyncio.run(agente.ejecutar("Audita esta reseña ambigua."))

    assert res["ruta"] == "AUDITORIA_CON_REPLANIFICACION_NLP"
    assert res["replanificacion"] is True
    assert len(res["auditoria_nlp"]) == 1
    assert "no" in res["auditoria_nlp"][0]["negaciones_conservadas"]
    assert any(p["accion"] == "inspeccionar_nlp_saboria" for p in res["plan_ajustado"]["pasos"])


def test_caso_3_solicitud_incompleta_pide_datos(tmp_path: Path):
    agente, logger = _crear_agente_prueba(tmp_path, "incompleta")
    res = asyncio.run(agente.ejecutar("Audita las reseñas de ayer."))

    assert res["ruta"] == "SOLICITUD_INCOMPLETA"
    assert res["estado"] == "requiere_informacion"
    assert res["herramientas_ejecutadas"] == []
    assert "reseña" in res["mensaje_usuario"].lower()
    assert len(logger.leer_recientes()) == 1


def test_caso_4_fuera_de_alcance_rechaza_limpiamente(tmp_path: Path):
    agente, _ = _crear_agente_prueba(tmp_path, "fuera_alcance")
    res = asyncio.run(agente.ejecutar("Explícame la Segunda Guerra Mundial."))

    assert res["ruta"] == "FUERA_DE_ALCANCE"
    assert res["estado"] == "fuera_de_alcance"
    assert res["herramientas_ejecutadas"] == []


def test_caso_5_fallo_servicio_prediccion(tmp_path: Path):
    agente_sim, _ = _crear_agente_prueba(tmp_path, "estandar")
    res_sim = asyncio.run(
        agente_sim.ejecutar("Audita esta reseña.", simular_fallo_prediccion=True)
    )
    assert res_sim["ruta"] == "ERROR_SERVICIO_PREDICCION"
    assert res_sim["estado"] == "error_servicio_prediccion"
    assert len(res_sim["errores"]) >= 1

    agente_none, _ = _crear_agente_prueba(tmp_path, "estandar", predictor_fn=None)
    res_none = asyncio.run(agente_none.ejecutar("Audita esta reseña."))
    assert res_none["ruta"] == "ERROR_SERVICIO_PREDICCION"


def test_limite_maximo_llamadas_herramientas():
    controlador = ControladorHerramientas(max_llamadas=2)
    controlador.ejecutar("t1", {}, lambda: "ok1")
    controlador.ejecutar("t2", {}, lambda: "ok2")
    with pytest.raises(ErrorLimiteHerramientas):
        controlador.ejecutar("t3", {}, lambda: "ok3")


def test_endpoints_api_agente_y_validaciones(tmp_path: Path, monkeypatch):
    logger_prueba = RegistroTrazasAgente(ruta_archivo=tmp_path / "api_traces.jsonl")
    monkeypatch.setattr(backend_main, "registro_trazas_agente", logger_prueba)
    monkeypatch.setattr(
        backend_main,
        "_crear_agente_auditor",
        lambda: AgenteAuditorSaborIA(
            llm_client=LLMStub("estandar"),
            predictor_fn=_predecir_con_saboria,
            logger=logger_prueba,
            max_llamadas=6,
        ),
    )

    client = TestClient(app)

    assert client.post("/agent/audit", json={"solicitud": ""}).status_code == 422
    assert client.post("/agent/audit", json={"solicitud": "   "}).status_code == 400
    assert client.post("/agent/audit", json={"solicitud": "a" * 3001}).status_code == 422

    resp_ok = client.post(
        "/agent/audit",
        json={"solicitud": "Audita estas reseñas: excelente pasta y mal servicio."},
    )
    assert resp_ok.status_code == 200
    datos = resp_ok.json()
    assert datos["estado"] == "completado"

    resp_logs = client.get("/agent/logs?limite=5")
    assert resp_logs.status_code == 200
    assert resp_logs.json()["total"] == 1
