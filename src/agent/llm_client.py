"""Cliente asíncrono para Google Gemini con salida JSON estructurada y respaldo de modelos."""

import asyncio
import json
import re
from typing import Any, Dict, List, Optional

import httpx

from .config import DEFAULT_LLM_TIMEOUT, DEFAULT_MODEL, FALLBACK_MODELS


class ErrorClienteLLM(RuntimeError):
    """Error controlado al comunicarse con el proveedor de lenguaje."""


def _limpiar_bloques_json(texto: str) -> str:
    """Elimina cercas markdown opcionales alrededor de una respuesta JSON."""
    limpio = texto.strip()
    if limpio.startswith("```"):
        limpio = re.sub(r"^```(?:json)?\s*", "", limpio, flags=re.IGNORECASE)
        limpio = re.sub(r"\s*```$", "", limpio)
    return limpio.strip()


class ClienteGemini:
    """Cliente HTTP asíncrono para la API REST de Google Gemini (generateContent)."""

    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(
        self,
        api_key: str,
        modelo: str = DEFAULT_MODEL,
        timeout_segundos: float = DEFAULT_LLM_TIMEOUT,
        modelos_respaldo: Optional[List[str]] = None,
    ):
        self.api_key = (api_key or "").strip()
        self.modelo = (modelo or DEFAULT_MODEL).strip()
        self.timeout_segundos = timeout_segundos
        base_fallbacks = modelos_respaldo if modelos_respaldo is not None else FALLBACK_MODELS
        # Garantiza intentar primero el modelo configurado sin duplicados
        orden = [self.modelo] + [m for m in base_fallbacks if m != self.modelo]
        self.modelos_candidatos = orden

    async def generar_json(
        self,
        prompt_sistema: str,
        prompt_usuario: str,
        temperatura: float = 0.2,
    ) -> Dict[str, Any]:
        """Solicita una respuesta JSON estructurada al modelo de lenguaje."""
        if not self.api_key:
            raise ErrorClienteLLM(
                "No se encontró GEMINI_API_KEY en el entorno o archivo .env."
            )

        payload = {
            "systemInstruction": {
                "parts": [{"text": prompt_sistema}],
            },
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": prompt_usuario}],
                }
            ],
            "generationConfig": {
                "temperature": temperatura,
                "responseMimeType": "application/json",
            },
        }

        errores: List[str] = []
        async with httpx.AsyncClient(timeout=self.timeout_segundos) as cliente:
            for ronda in range(2):
                for modelo_actual in self.modelos_candidatos:
                    url = f"{self.BASE_URL}/{modelo_actual}:generateContent"
                    try:
                        respuesta = await cliente.post(
                            url,
                            params={"key": self.api_key},
                            json=payload,
                        )
                    except httpx.HTTPError as exc:
                        errores.append(f"{modelo_actual}: error de red ({type(exc).__name__})")
                        continue

                    if respuesta.status_code in (404, 429, 500, 502, 503, 504):
                        errores.append(f"{modelo_actual}: HTTP {respuesta.status_code}")
                        continue

                    if respuesta.status_code >= 400:
                        raise ErrorClienteLLM(
                            f"Error de API Gemini ({respuesta.status_code}) en {modelo_actual}."
                        )

                    try:
                        cuerpo = respuesta.json()
                        texto_crudo = cuerpo["candidates"][0]["content"]["parts"][0]["text"]
                        return json.loads(_limpiar_bloques_json(texto_crudo))
                    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
                        raise ErrorClienteLLM(
                            f"Respuesta JSON inválida recibida de {modelo_actual}: {exc}"
                        ) from exc
                if ronda == 0:
                    await asyncio.sleep(1.0)

        raise ErrorClienteLLM(
            "No fue posible obtener respuesta del LLM tras intentar modelos de respaldo: "
            + "; ".join(errores)
        )
