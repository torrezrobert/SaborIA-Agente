"""Registro persistente de trazas de ejecución del Agente SaborIA en formato JSONL."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import RUTA_RAIZ


class RegistroTrazasAgente:
    """Almacena y consulta trazas reproducibles de cada ejecución del agente."""

    def __init__(self, ruta_archivo: Optional[Path] = None):
        self.ruta_archivo = ruta_archivo or (RUTA_RAIZ / "logs" / "agent_traces.jsonl")

    def registrar(self, traza: Dict[str, Any]) -> None:
        """Agrega una traza completa como una línea JSON en disco."""
        self.ruta_archivo.parent.mkdir(parents=True, exist_ok=True)
        with open(self.ruta_archivo, "a", encoding="utf-8") as archivo:
            archivo.write(json.dumps(traza, ensure_ascii=False) + "\n")

    def leer_recientes(self, limite: int = 20) -> List[Dict[str, Any]]:
        """Devuelve las últimas trazas registradas en orden inverso (más reciente primero)."""
        if not self.ruta_archivo.exists():
            return []

        lineas = self.ruta_archivo.read_text(encoding="utf-8").splitlines()
        registros: List[Dict[str, Any]] = []
        for linea in reversed(lineas):
            if not linea.strip():
                continue
            try:
                registros.append(json.loads(linea))
            except json.JSONDecodeError:
                continue
            if len(registros) >= limite:
                break
        return registros
