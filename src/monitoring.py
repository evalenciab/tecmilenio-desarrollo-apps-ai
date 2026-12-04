"""Monitoreo basico (Tema 14 §14.3): contadores, latencias, errores y bitacora JSONL.

Nunca se registra el texto del usuario ni la imagen: solo metadatos.
"""
from __future__ import annotations

import json
import threading
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np

BITACORA = Path(__file__).resolve().parents[1] / "logs" / "eventos.jsonl"


class Monitor:
    def __init__(self, bitacora: Path | None = BITACORA) -> None:
        self.inicio = time.time()
        self.bitacora = bitacora
        self._candado = threading.Lock()
        self.estados: Counter = Counter()
        self.rutas: Counter = Counter()
        self.intenciones: Counter = Counter()
        self.acciones: Counter = Counter()
        self.latencias: deque = deque(maxlen=500)
        self.p_dano: deque = deque(maxlen=500)
        self.errores: deque = deque(maxlen=20)

    def registrar(self, ruta: str, estado: int, ms: float, intencion: str | None = None,
                  accion: str | None = None, p_dano: float | None = None,
                  error: str | None = None, peticion: str = "") -> None:
        evento = {"ts": round(time.time(), 3), "id": peticion, "ruta": ruta, "estado": estado,
                  "ms": round(ms, 1), "intencion": intencion, "accion": accion,
                  "p_dano": p_dano, "error": error}
        with self._candado:
            self.rutas[ruta] += 1
            self.estados[str(estado)] += 1
            self.latencias.append(ms)
            if intencion:
                self.intenciones[intencion] += 1
            if accion:
                self.acciones[accion] += 1
            if p_dano is not None:
                self.p_dano.append(p_dano)
            if error:
                self.errores.append({"ts": evento["ts"], "ruta": ruta, "estado": estado,
                                     "error": error, "id": peticion})
            if self.bitacora is not None:
                try:
                    self.bitacora.parent.mkdir(exist_ok=True)
                    with self.bitacora.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps({k: v for k, v in evento.items() if v is not None},
                                            ensure_ascii=False) + "\n")
                except OSError:  # disco de solo lectura: el servicio sigue
                    self.bitacora = None

    def resumen(self) -> dict:
        with self._candado:
            lat = list(self.latencias)
            total = sum(self.rutas.values())
            texto = sum(self.intenciones.values())
            return {
                "uptime_s": round(time.time() - self.inicio),
                "peticiones": total,
                "errores_4xx": sum(v for k, v in self.estados.items() if k.startswith("4")),
                "errores_5xx": sum(v for k, v in self.estados.items() if k.startswith("5")),
                "latencia_ms_media": round(float(np.mean(lat)), 1) if lat else 0.0,
                "latencia_ms_p95": round(float(np.percentile(lat, 95)), 1) if lat else 0.0,
                "tasa_fallback": round(self.intenciones["fallback"] / texto, 3) if texto else 0.0,
                "p_dano_media": round(float(np.mean(self.p_dano)), 3) if self.p_dano else None,
                "por_ruta": dict(self.rutas),
                "por_estado": dict(self.estados),
                "por_intencion": dict(self.intenciones),
                "por_accion": dict(self.acciones),
                "ultimos_errores": list(self.errores),
            }
