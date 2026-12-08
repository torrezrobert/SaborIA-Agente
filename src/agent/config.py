"""Configuración y carga segura de variables de entorno para el Agente SaborIA."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import List

RUTA_RAIZ = Path(__file__).resolve().parent.parent.parent

MAX_LONGITUD_SOLICITUD = 3000
MAX_RESENAS_AUDITORIA = 10
UMBRAL_CONFIANZA_REPLAN = 0.55
DEFAULT_MAX_TOOL_CALLS = 6
DEFAULT_LLM_TIMEOUT = 25.0
DEFAULT_MODEL = "gemini-flash-lite-latest"

FALLBACK_MODELS: List[str] = [
    "gemini-flash-lite-latest",
    "gemini-2.5-flash-lite",
    "gemini-3.1-flash-lite-preview",
    "gemini-3.1-flash-lite",
    "gemini-flash-latest",
]


def cargar_env_local(ruta_env: Path | None = None) -> None:
    """Carga pares clave=valor desde .env local sin sobrescribir variables ya definidas."""
    archivo = ruta_env or (RUTA_RAIZ / ".env")
    if not archivo.exists():
        return

    for linea in archivo.read_text(encoding="utf-8").splitlines():
        linea_limpia = linea.strip()
        if not linea_limpia or linea_limpia.startswith("#") or "=" not in linea_limpia:
            continue
        clave, valor = linea_limpia.split("=", 1)
        clave = clave.strip()
        valor = valor.strip().strip('"').strip("'")
        if clave and valor:
            os.environ.setdefault(clave, valor)


@dataclass(frozen=True)
class ConfigAgente:
    """Parámetros de ejecución del agente cargados desde entorno."""

    api_key: str
    modelo: str
    max_llamadas_herramientas: int
    timeout_segundos: float


def obtener_config_agente() -> ConfigAgente:
    """Devuelve la configuración vigente del agente cargando .env si existe."""
    cargar_env_local()
    return ConfigAgente(
        api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        modelo=os.getenv("GEMINI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL,
        max_llamadas_herramientas=int(os.getenv("AGENT_MAX_TOOL_CALLS", str(DEFAULT_MAX_TOOL_CALLS))),
        timeout_segundos=float(os.getenv("AGENT_LLM_TIMEOUT", str(DEFAULT_LLM_TIMEOUT))),
    )
