"""API REST (Flask) que expone la inferencia: chatbot, clasificador visual y agente.

    python -m api.server                       # desarrollo, puerto 5001
    gunicorn -w 1 --threads 4 'api.server:create_app()'

Un solo proceso a proposito: las sesiones viven en memoria (ver plan de mejoras).
"""
from __future__ import annotations

import io
import logging
import os
import re
import sys
import threading
import time
import uuid
from collections import defaultdict, deque
from pathlib import Path

from flask import Flask, g, jsonify, request
from PIL import Image, UnidentifiedImageError
from werkzeug.exceptions import HTTPException
from werkzeug.utils import secure_filename

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import text_classifier as tc  # noqa: E402
from src import vision_lite as vl  # noqa: E402
from src.agent import MAX_CARACTERES, Agente, nivel_de_dano  # noqa: E402
from src.knowledge_base import BaseConocimiento  # noqa: E402
from src.monitoring import Monitor  # noqa: E402

MAX_BYTES = 5 * 1024 * 1024
MAX_PIXELES = 25_000_000
FORMATOS = {"JPEG", "PNG"}
TTL_SESION = 30 * 60
MAX_SESIONES = 200
LIMITE_POR_MINUTO = 60
_RE_SESION = re.compile(r"^[A-Za-z0-9-]{8,64}$")
log = logging.getLogger("api")


class ErrorEntrada(Exception):
    def __init__(self, mensaje: str, estado: int = 400) -> None:
        super().__init__(mensaje)
        self.estado = estado


class Sesiones:
    """Un agente por sesion, con expiracion. Evita que la memoria se mezcle entre usuarios."""

    def __init__(self, fabrica) -> None:
        self.fabrica = fabrica
        self._datos: dict[str, list] = {}  # id -> [agente, candado, ultimo_uso]
        self._candado = threading.Lock()

    def obtener(self, sid: str):
        ahora = time.time()
        with self._candado:
            for k in [k for k, v in self._datos.items() if ahora - v[2] > TTL_SESION]:
                del self._datos[k]
            if sid not in self._datos:
                if len(self._datos) >= MAX_SESIONES:
                    del self._datos[min(self._datos, key=lambda k: self._datos[k][2])]
                self._datos[sid] = [self.fabrica(), threading.Lock(), ahora]
            self._datos[sid][2] = ahora
            return self._datos[sid][0], self._datos[sid][1]

    def borrar(self, sid: str) -> bool:
        with self._candado:
            return self._datos.pop(sid, None) is not None

    def __len__(self) -> int:
        return len(self._datos)


def validar_imagen(archivo) -> tuple[bytes, str]:
    """Verifica contenido real (no solo la extension) antes de llegar al modelo."""
    nombre = secure_filename(archivo.filename or "") or "foto"
    datos = archivo.read()
    if not datos:
        raise ErrorEntrada("El archivo está vacío.")
    try:
        with Image.open(io.BytesIO(datos)) as im:
            if im.format not in FORMATOS:
                raise ErrorEntrada("Formato no admitido: usa JPG o PNG.", 415)
            if im.width * im.height > MAX_PIXELES:
                raise ErrorEntrada("La imagen tiene demasiados píxeles (máximo 25 MP).", 413)
            im.load()  # decodifica: detecta archivos truncados
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as e:
        raise ErrorEntrada("El archivo no es una imagen válida.", 415) from e
    return datos, nombre


def create_app(monitor: Monitor | None = None, limite_por_minuto: int = LIMITE_POR_MINUTO) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_BYTES
    app.json.ensure_ascii = False
    monitor = monitor or Monitor()

    # Recursos compartidos de solo lectura: se cargan una vez.
    kb = BaseConocimiento()
    modelo_texto = tc.cargar_modelo()
    try:
        vision = vl.ClasificadorCajas()
    except Exception:  # el servicio sigue respondiendo texto
        log.exception("No se pudo cargar el modelo visual")
        vision = None
    sesiones = Sesiones(lambda: Agente(kb, modelo_texto=modelo_texto, modelo_vision=vision))
    visitas: dict[str, deque] = defaultdict(deque)
    candado_visitas = threading.Lock()
    app.extensions["monitor"] = monitor

    def sid_de(valor: str | None) -> str:
        if not valor:
            return uuid.uuid4().hex
        if not _RE_SESION.match(valor):
            raise ErrorEntrada("session_id no válido (8 a 64 letras, números o guiones).")
        return valor

    @app.before_request
    def antes():
        g.inicio = time.perf_counter()
        g.id = uuid.uuid4().hex[:12]
        g.meta = {}
        if request.method != "POST":
            return
        # Detras de Cloudflare la IP real llega en CF-Connecting-IP.
        quien = request.headers.get("CF-Connecting-IP") or (
            f"{request.remote_addr}|{request.headers.get('X-Session-Id', '')}")
        ahora = time.time()
        with candado_visitas:
            if len(visitas) > 5000:
                visitas.clear()
            cola = visitas[quien]
            while cola and ahora - cola[0] > 60:
                cola.popleft()
            if len(cola) >= limite_por_minuto:
                raise ErrorEntrada("Demasiadas solicitudes; espera un minuto.", 429)
            cola.append(ahora)

    @app.after_request
    def despues(resp):
        ms = (time.perf_counter() - g.get("inicio", time.perf_counter())) * 1000
        ruta = request.url_rule.rule if request.url_rule else "desconocida"
        if ruta != "/metrics":
            monitor.registrar(ruta, resp.status_code, ms, peticion=g.get("id", ""), **g.get("meta", {}))
        resp.headers["X-Request-Id"] = g.get("id", "")
        resp.headers["Cache-Control"] = "no-store"
        return resp

    def fallo(mensaje: str, estado: int):
        g.meta = {"error": mensaje}
        return jsonify(error=mensaje, request_id=g.get("id", "")), estado

    @app.errorhandler(ErrorEntrada)
    def error_entrada(e):
        return fallo(str(e), e.estado)

    @app.errorhandler(HTTPException)
    def error_http(e):
        mensajes = {404: "Ruta no encontrada.", 405: "Método no permitido.",
                    413: "El archivo excede el máximo de 5 MB."}
        return fallo(mensajes.get(e.code, e.description), e.code)

    @app.errorhandler(Exception)
    def error_interno(e):
        log.exception("Error no controlado (%s)", g.get("id"))
        return fallo("Error interno. Intenta de nuevo.", 500)  # sin detalles al cliente

    @app.get("/")
    def raiz():
        return jsonify(servicio="Asistente de Supplier Risk", endpoints=[
            "GET /health", "GET /metrics", "POST /chat", "POST /predict-image",
            "POST /agent", "DELETE /session/<id>"])

    @app.get("/health")
    def health():
        return jsonify(estado="ok" if vision else "degradado", modelo_texto=True,
                       modelo_vision=vision is not None, proveedores=kb.total_proveedores,
                       sesiones=len(sesiones))

    @app.get("/metrics")
    def metrics():
        return jsonify(monitor.resumen() | {"sesiones_activas": len(sesiones)})

    def ejecutar(mensaje: str, imagen: bytes | None, nombre: str | None, sid: str):
        agente, candado = sesiones.obtener(sid)
        with candado:
            d = agente.procesar(mensaje, imagen, nombre)
        g.meta = {"intencion": d.intencion, "accion": d.accion,
                  "p_dano": d.dictamen["p_dano"] if d.dictamen else None}
        return jsonify(d.como_dict() | {"session_id": sid, "request_id": g.id})

    def cuerpo_json() -> dict:
        datos = request.get_json(silent=True)
        if not isinstance(datos, dict):
            raise ErrorEntrada("Envía un objeto JSON.")
        return datos

    def texto_de(valor) -> str:
        if not isinstance(valor, str):
            raise ErrorEntrada("«message» debe ser texto.")
        if len(valor) > MAX_CARACTERES:
            raise ErrorEntrada(f"«message» excede {MAX_CARACTERES} caracteres.")
        return valor.strip()

    @app.post("/chat")
    def chat():
        datos = cuerpo_json()
        mensaje = texto_de(datos.get("message", ""))
        if not mensaje:
            raise ErrorEntrada("«message» es obligatorio.")
        sid = datos.get("session_id")
        if sid is not None and not isinstance(sid, str):
            raise ErrorEntrada("session_id debe ser texto.")
        return ejecutar(mensaje, None, None, sid_de(sid))

    @app.post("/predict-image")
    def predict_image():
        if "image" not in request.files:
            raise ErrorEntrada("Falta el archivo en el campo «image».")
        datos, nombre = validar_imagen(request.files["image"])
        if vision is None:
            raise ErrorEntrada("El clasificador visual no está disponible.", 503)
        p_good = vision.p_good(datos)
        umbral = vl.umbral()
        clase = "good" if p_good >= umbral else "bad"
        g.meta = {"p_dano": round(1 - p_good, 4)}
        return jsonify(archivo=nombre, clase=clase, p_dano=round(1 - p_good, 4),
                       nivel=nivel_de_dano(1 - p_good, clase), umbral_good=umbral,
                       modelo="resnet50_cajas_q.tflite", request_id=g.id)

    @app.post("/agent")
    def agent():
        mensaje = texto_de(request.form.get("message", ""))
        imagen = nombre = None
        if "image" in request.files:
            imagen, nombre = validar_imagen(request.files["image"])
        if not mensaje and imagen is None:
            raise ErrorEntrada("Envía «message», «image» o ambos.")
        return ejecutar(mensaje, imagen, nombre, sid_de(request.form.get("session_id")))

    @app.delete("/session/<sid>")
    def borrar(sid):
        return jsonify(borrada=sesiones.borrar(sid_de(sid)))

    return app


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    create_app().run(host="127.0.0.1", port=int(os.environ.get("PORT", 5001)), threaded=True)
