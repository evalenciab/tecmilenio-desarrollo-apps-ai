"""Chatbot multimodal (Avance 2): texto + imagen.

Extiende el chatbot del Avance 1 con dos capacidades:

1. **Clasificador de intenciones estadistico** (TF-IDF + SVM, `src.text_classifier`) que
   puede usarse solo (`modo="ml"`), junto con las reglas (`modo="hibrido"`) o no usarse
   (`modo="reglas"`, comportamiento del Avance 1). Las entidades (proveedor, metrico,
   unidad...) siguen extrayendose con `src.entities`: el modelo decide *que* quiere el
   usuario, el extractor *sobre que*.
2. **Clasificador visual** (ResNet50 cuantizado, `src.vision_lite`): si el mensaje trae una
   foto, el sistema ejecuta las tres operaciones que pide el Avance 2 --procesar el texto,
   clasificar la imagen y comunicar el resultado-- y lo enlaza con el metrico *quality*
   del proveedor mencionado.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from src import intents
from src.chatbot import Chatbot, Respuesta
from src.entities import Entidades
from src.intents import Evidencia
from src import text_classifier as tc



class ChatbotMultimodal(Chatbot):
    """Chatbot con clasificador de intenciones ML y analisis de imagenes.

    >>> bot = ChatbotMultimodal(modo="ml", modelo_vision=None)
    >>> bot.responder("hola").intencion
    'saludo'
    """

    def __init__(self, kb=None, modo: str = "hibrido", modelo_texto=None,
                 modelo_vision="auto", peso_ml: float = 0.5, umbral: float | None = None) -> None:
        super().__init__(kb)
        if modo not in ("reglas", "ml", "hibrido"):
            raise ValueError(modo)
        self.modo = modo
        self.peso_ml = peso_ml
        self.modelo_texto = modelo_texto if modelo_texto is not None else (
            tc.cargar_modelo() if modo != "reglas" else None)
        self._modelo_vision = modelo_vision
        self._imagen: bytes | Path | None = None
        self._nombre_imagen = ""
        self.ultimo_dictamen: tuple[str, float] | None = None
        if umbral is not None:
            self.umbral = umbral
        elif modo == "ml":
            self.umbral = 0.40
        elif modo == "hibrido":
            self.umbral = 0.40

    # -- vision (carga perezosa) ---------------------------------------------

    @property
    def modelo_vision(self):
        if self._modelo_vision == "auto":
            from src import vision_lite as v
            self._modelo_vision = v.ClasificadorCajas() if v.MODELO.exists() else None
        return self._modelo_vision

    # -- ciclo --------------------------------------------------------------

    def responder(self, mensaje: str, imagen: str | Path | bytes | None = None,
                  nombre_imagen: str | None = None) -> Respuesta:
        self.ultimo_dictamen = None
        if isinstance(imagen, bytes):
            self._imagen, self._nombre_imagen = imagen, nombre_imagen or "foto"
        elif imagen:
            self._imagen = Path(imagen)
            self._nombre_imagen = nombre_imagen or self._imagen.name
        else:
            self._imagen = None
        return super().responder(mensaje)

    def _clasificar(self, mensaje: str, entidades: Entidades) -> list[Evidencia]:
        if self._imagen is not None:  # la modalidad decide: hay foto -> inspeccion
            return [Evidencia("analizar_imagen", 1.0, 1.0, (), "imagen adjunta")]
        reglas = super()._clasificar(mensaje, entidades)
        if self.modo == "reglas":
            return reglas
        probs = self._probabilidades(mensaje)
        base = {e.intencion: e for e in reglas}
        combinadas = []
        for nombre in intents.ORDEN_INTENCIONES:
            p_ml = probs.get(nombre, 0.0)
            p_re = base[nombre].score if nombre in base else 0.0
            score = p_ml if self.modo == "ml" else (
                self.peso_ml * p_ml + (1 - self.peso_ml) * p_re)
            combinadas.append(replace(base[nombre], score=round(float(score), 3)))
        return sorted(combinadas, key=lambda e: (-e.score, intents.ORDEN_INTENCIONES.index(e.intencion)))

    def _probabilidades(self, mensaje: str) -> dict[str, float]:
        d = self.modelo_texto.decision_function([mensaje])[0]
        e = np.exp(3.0 * (d - d.max()))
        return dict(zip(self.modelo_texto.classes_, (e / e.sum()).tolist()))

    # -- manejador de imagen ------------------------------------------------

    def _analizar_imagen(self, entidades: Entidades) -> str:
        if self._imagen is None:
            return ("Para inspeccionar una caja necesito la foto. Adjúntala junto con tu mensaje "
                    "(y, si quieres vincularla a un proveedor, menciona su número).")
        if self.modelo_vision is None:
            return "El clasificador visual no está disponible en este momento; puedo seguir respondiendo texto."
        from src import vision_lite as v
        p_good = self.modelo_vision.p_good(self._imagen)
        umbral = v.umbral()
        p_dano = 1.0 - p_good
        clase = "good" if p_good >= umbral else "bad"
        self.ultimo_dictamen = (clase, p_dano)
        dictamen = "ÍNTEGRA (sin anomalías visibles)" if clase == "good" else "CON ANOMALÍA / DAÑO"
        lineas = [f"Inspección visual de «{self._nombre_imagen}»",
                  f"  Dictamen del modelo (ResNet50): caja {dictamen}",
                  f"  Probabilidad de daño estimada: {p_dano:.0%}  "
                  f"(se alerta desde {1 - umbral:.0%}: umbral conservador fijado en validación)"]
        duda = (clase == "bad" and p_dano < 0.5) or (clase == "good" and p_dano > 0.10)
        if duda:
            lineas.append("  ⚠ Zona de incertidumbre: requiere revisión humana antes de actuar.")
        numero = entidades.sujeto or self.contexto.ultimo_proveedor
        if numero is not None and self.kb.existe(numero):
            fila = self.kb.proveedor(numero)
            lineas += ["", f"Proveedor asociado: {numero} — {fila['supplier_name']}",
                       f"  Quality actual: {float(fila['quality_score']):.1f}/100 · "
                       f"NC abiertas: {int(fila['quality_nc_abiertas'])} · "
                       f"PPM de defectos: {int(fila['quality_ppm_defectos']):,}"]
            if clase == "bad":
                lineas.append("  Siguiente paso sugerido: registrar una no conformidad (cada NC abierta "
                              "resta puntos al Quality) y adjuntar esta evidencia.")
            elif duda:
                lineas.append("  Sin acción automática: confirma con una inspección humana antes de cerrar la recepción.")
            else:
                lineas.append("  Sin acción: no se registra no conformidad por esta recepción.")
            self.contexto.ultimo_proveedor = numero
        else:
            lineas += ["", "No indicaste un proveedor; menciona su número para vincular el hallazgo "
                       "a su métrico Quality."]
        lineas += ["", "Nota: el dictamen es una ayuda a la inspección, no sustituye al inspector de calidad."]
        return "\n".join(lineas)
