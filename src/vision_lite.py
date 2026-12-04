"""Inferencia ligera del clasificador visual (TFLite): sin TensorFlow en produccion.

El modelo .keras del Avance 2 pesa ~200 MB (GitHub rechaza > 100 MB) y obliga a instalar
TensorFlow completo. `scripts/convertir_tflite.py` lo cuantiza (rango dinamico) y este
modulo lo ejecuta con `ai-edge-litert`, replicando el preprocesamiento del entrenamiento.
"""
from __future__ import annotations

import io
import json
import threading
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

RAIZ = Path(__file__).resolve().parents[1]
MODELO = RAIZ / "modelos" / "resnet50_cajas_q.tflite"
UMBRAL_JSON = RAIZ / "modelos" / "umbral.json"
TAM = 224
LADO_DATASET = 256  # las fotos de entrenamiento se redujeron a este lado mayor


def _bilineal(a: np.ndarray, tam: int = TAM) -> np.ndarray:
    """Redimensionado bilineal sin antialias, equivalente a `tf.image.resize`."""
    alto, ancho = a.shape[:2]

    def ejes(n: int):
        c = np.clip((np.arange(tam) + 0.5) * n / tam - 0.5, 0, n - 1)
        i0 = np.floor(c).astype(int)
        return i0, np.minimum(i0 + 1, n - 1), (c - i0).astype(np.float32)

    y0, y1, wy = ejes(alto)
    x0, x1, wx = ejes(ancho)
    a = a.astype(np.float32)
    wx = wx[None, :, None]
    arriba = a[y0][:, x0] * (1 - wx) + a[y0][:, x1] * wx
    abajo = a[y1][:, x0] * (1 - wx) + a[y1][:, x1] * wx
    return arriba * (1 - wy[:, None, None]) + abajo * wy[:, None, None]


def preprocesar(origen: str | Path | bytes) -> np.ndarray:
    """Foto (ruta o bytes) -> tensor 1x224x224x3 en RGB 0..255 (el modelo normaliza)."""
    fuente = io.BytesIO(origen) if isinstance(origen, bytes) else origen
    with Image.open(fuente) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")  # fotos de celular giradas
        im.thumbnail((LADO_DATASET, LADO_DATASET))
        return _bilineal(np.asarray(im))[None].astype(np.float32)


class ClasificadorCajas:
    """P(caja integra). El interprete TFLite no es reentrante: se protege con candado."""

    def __init__(self, ruta: Path = MODELO) -> None:
        from ai_edge_litert.interpreter import Interpreter

        self._it = Interpreter(model_path=str(ruta), num_threads=2)
        self._it.allocate_tensors()
        self._entrada = self._it.get_input_details()[0]["index"]
        self._salida = self._it.get_output_details()[0]["index"]
        self._candado = threading.Lock()

    def p_good(self, origen: str | Path | bytes) -> float:
        x = preprocesar(origen)
        with self._candado:
            self._it.set_tensor(self._entrada, x)
            self._it.invoke()
            return float(self._it.get_tensor(self._salida)[0][0])


def umbral() -> float:
    try:
        return float(json.loads(UMBRAL_JSON.read_text())["umbral_good"])
    except (OSError, KeyError, ValueError):
        return 0.5
