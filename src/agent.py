"""Agente inteligente HIBRIDO de inspeccion de recibo (Tema 11).

Coordina los componentes ya existentes (NLP y vision) y agrega decision:

* **Capa reactiva** (reglas condicion-accion, inmediatas): entradas vacias o demasiado
  largas, confirmar / cancelar una accion pendiente, degradacion si falta el modelo
  visual y consultas informativas, que responde directamente el chatbot.
* **Capa deliberativa** (objetivo: decidir que hacer con la recepcion): arma un plan de
  pasos -percibir, identificar proveedor, consultar riesgo, revisar memoria, decidir y
  proponer- y deja registrada la traza para que la decision sea explicable.

Autonomia limitada a proposito: el agente **propone**; retener una caja o levantar una
no conformidad (NC) exige confirmacion humana, y la NC es un borrador de la sesion (no
modifica el dataset).
"""
from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass, field

from src.knowledge_base import BaseConocimiento
from src.multimodal import ChatbotMultimodal

MAX_CARACTERES = 500

ACCIONES = {
    "ACEPTAR": "Aceptar la recepción (sin no conformidad).",
    "REVISION_HUMANA": "Apartar la caja y pedir inspección humana antes de decidir.",
    "PEDIR_PROVEEDOR": "Retener la caja e identificar al proveedor.",
    "RETENER_NC": "Retener la caja y levantar una no conformidad.",
    "RETENER_ESCALAR": "Retener la caja, levantar no conformidad y escalar a compras.",
}
REQUIEREN_CONFIRMACION = {"RETENER_NC", "RETENER_ESCALAR"}

_RE_CONFIRMAR = re.compile(r"^\s*(s[ií],?\s+)?(confirmar?|confirmo|apruebo|aprobar)\b", re.I)
_RE_CANCELAR = re.compile(r"^\s*(no,?\s+)?(cancelar?|cancelo|descartar?|rechazar?|rechazo)\b", re.I)
_RE_DECIDIR = re.compile(r"(qu[eé] (hago|hacemos|procede)|decide|dictamina la recepci[oó]n)", re.I)


def nivel_de_dano(p_dano: float, clase: str) -> str:
    """Mismas zonas que el chatbot del Avance 2: integra / duda / dano."""
    if clase == "bad":
        return "dano" if p_dano >= 0.5 else "duda"
    return "duda" if p_dano > 0.10 else "integra"


def politica(nivel: str, hay_proveedor: bool, riesgo: str | None,
             prioridad: str | None, danadas_previas: int) -> tuple[str, str]:
    """Politica de decision explicita (pi). Devuelve (accion, motivo)."""
    if nivel == "integra":
        return "ACEPTAR", "el modelo no detecta daño y la probabilidad de daño es baja"
    if nivel == "duda":
        return "REVISION_HUMANA", "la probabilidad cae en la zona de incertidumbre del modelo"
    if not hay_proveedor:
        return "PEDIR_PROVEEDOR", "hay daño visible, pero falta saber de qué proveedor es"
    motivos = []
    if riesgo == "Alto":
        motivos.append("el proveedor ya está en riesgo alto")
    if prioridad in ("CRÍTICA", "ALTA"):
        motivos.append(f"la matriz riesgo × spend da prioridad {prioridad}")
    if danadas_previas:
        motivos.append(f"ya hubo {danadas_previas} caja(s) dañada(s) suya(s) en esta sesión")
    if motivos:
        return "RETENER_ESCALAR", "hay daño visible y " + "; ".join(motivos)
    return "RETENER_NC", "hay daño visible en un proveedor sin agravantes"


@dataclass
class Paso:
    nombre: str
    detalle: str


@dataclass
class Inspeccion:
    archivo: str
    nivel: str
    p_dano: float
    proveedor: int | None
    accion: str = ""
    estado: str = "informada"  # informada | pendiente | confirmada | cancelada


@dataclass
class Decision:
    respuesta: str
    capa: str                       # reactiva | deliberativa
    intencion: str
    confianza: float
    accion: str | None = None
    requiere_confirmacion: bool = False
    dictamen: dict | None = None
    plan: list[Paso] = field(default_factory=list)
    ms: float = 0.0

    def como_dict(self) -> dict:
        return asdict(self)


class Agente:
    """Un agente por sesion de usuario: su memoria no se comparte con nadie."""

    def __init__(self, kb: BaseConocimiento | None = None, modelo_texto=None,
                 modelo_vision="auto") -> None:
        self.bot = ChatbotMultimodal(kb, modelo_texto=modelo_texto, modelo_vision=modelo_vision)
        self.kb = self.bot.kb
        self.inspecciones: list[Inspeccion] = []

    @property
    def pendiente(self) -> Inspeccion | None:
        if self.inspecciones and self.inspecciones[-1].estado == "pendiente":
            return self.inspecciones[-1]
        return None

    # -- punto de entrada ---------------------------------------------------

    def procesar(self, mensaje: str = "", imagen: bytes | None = None,
                 nombre_imagen: str | None = None) -> Decision:
        inicio = time.perf_counter()
        decision = self._procesar((mensaje or "").strip(), imagen, nombre_imagen)
        decision.ms = round((time.perf_counter() - inicio) * 1000, 1)
        return decision

    def _procesar(self, mensaje: str, imagen: bytes | None, nombre: str | None) -> Decision:
        # --- reglas reactivas de proteccion ---
        if not mensaje and imagen is None:
            return self._reactiva("Escribe una consulta o adjunta la foto de una caja.", "entrada_vacia")
        if len(mensaje) > MAX_CARACTERES:
            return self._reactiva(
                f"El mensaje excede {MAX_CARACTERES} caracteres. Resúmelo, por favor.", "entrada_larga")
        if imagen is not None:
            return self._inspeccionar(mensaje, imagen, nombre or "foto")

        if _RE_CONFIRMAR.match(mensaje):
            return self._resolver_pendiente(True)
        if _RE_CANCELAR.match(mensaje):
            return self._resolver_pendiente(False)

        ultima = self.inspecciones[-1] if self.inspecciones else None
        if ultima is not None:
            numeros = [int(n) for n in re.findall(r"\b\d{6}\b", mensaje) if self.kb.existe(int(n))]
            if ultima.accion == "PEDIR_PROVEEDOR" and numeros:
                ultima.proveedor = numeros[0]
                self.bot.contexto.ultimo_proveedor = numeros[0]
                return self._deliberar(ultima, [Paso("recordar", f"foto previa «{ultima.archivo}»")])
            if _RE_DECIDIR.search(mensaje) and (not numeros or numeros[0] == ultima.proveedor):
                return self._deliberar(
                    ultima, [Paso("recordar", f"última inspección «{ultima.archivo}»")])

        # --- consulta informativa: la resuelve el chatbot ---
        r = self.bot.responder(mensaje)
        return Decision(r.texto, "reactiva", r.intencion, round(float(r.score), 3))

    # -- capa reactiva ------------------------------------------------------

    def _reactiva(self, texto: str, intencion: str, accion: str | None = None) -> Decision:
        return Decision(texto, "reactiva", intencion, 1.0, accion=accion)

    def _resolver_pendiente(self, confirmar: bool) -> Decision:
        p = self.pendiente
        if p is None:
            return self._reactiva("No hay ninguna acción pendiente de confirmación.", "sin_pendiente")
        if not confirmar:
            p.estado = "cancelada"
            return self._reactiva(
                "Acción cancelada. Se registra que la persona inspectora no aceptó la propuesta "
                "del agente.", "cancelar", p.accion)
        p.estado = "confirmada"
        n = sum(i.estado == "confirmada" for i in self.inspecciones)
        fila = self.kb.proveedor(p.proveedor)
        texto = (f"Confirmado. Borrador NC-SESIÓN-{n:03d} para {p.proveedor} — {fila['supplier_name']}: "
                 f"evidencia «{p.archivo}», probabilidad de daño {p.p_dano:.0%}. "
                 f"Acción: {ACCIONES[p.accion]}\nEs un borrador de la sesión: no modifica el sistema "
                 "de calidad.")
        return self._reactiva(texto, "confirmar", p.accion)

    # -- capa deliberativa --------------------------------------------------

    def _inspeccionar(self, mensaje: str, imagen: bytes, nombre: str) -> Decision:
        # El proveedor sale del mensaje o de la memoria conversacional.
        r = self.bot.responder(mensaje, imagen=imagen, nombre_imagen=nombre)
        if self.bot.ultimo_dictamen is None:  # sin modelo visual: degradacion controlada
            return self._reactiva(r.texto, "vision_no_disponible")
        clase, p_dano = self.bot.ultimo_dictamen
        numeros = [n for n in r.entidades.sujetos if self.kb.existe(n)]
        proveedor = numeros[0] if numeros else self.bot.contexto.ultimo_proveedor
        insp = Inspeccion(nombre, nivel_de_dano(p_dano, clase), round(p_dano, 4), proveedor)
        self.inspecciones.append(insp)
        previos = [Paso("percibir", f"ResNet50: probabilidad de daño {p_dano:.0%} → {insp.nivel}")]
        return self._deliberar(insp, previos, dictamen_texto=r.texto)

    def _deliberar(self, insp: Inspeccion, plan: list[Paso], dictamen_texto: str | None = None) -> Decision:
        riesgo = prioridad = None
        if insp.proveedor is not None and self.kb.existe(insp.proveedor):
            fila = self.kb.proveedor(insp.proveedor)
            riesgo = str(fila["risk_flag"])
            prioridad = self.kb.prioridad(insp.proveedor).nivel
            plan.append(Paso("identificar proveedor", f"{insp.proveedor} — {fila['supplier_name']}"))
            plan.append(Paso("consultar riesgo", f"riesgo {riesgo}, prioridad {prioridad}, "
                             f"quality {float(fila['quality_score']):.1f}"))
        else:
            plan.append(Paso("identificar proveedor", "no se indicó"))
        previas = sum(
            1 for i in self.inspecciones
            if i is not insp and i.nivel == "dano" and i.estado != "cancelada"
            and insp.proveedor is not None and i.proveedor == insp.proveedor)
        plan.append(Paso("revisar memoria", f"{previas} caja(s) dañada(s) previas del proveedor"))

        accion, motivo = politica(insp.nivel, riesgo is not None, riesgo, prioridad, previas)
        confirmar = accion in REQUIEREN_CONFIRMACION and insp.estado != "confirmada"
        insp.accion = accion
        if insp.estado not in ("confirmada", "cancelada"):
            insp.estado = "pendiente" if confirmar else "informada"
        plan.append(Paso("decidir", f"{accion}: {motivo}"))

        lineas = []
        if dictamen_texto:  # se conserva el dictamen, no la sugerencia generica del chatbot
            for corte in ("\n  Siguiente paso", "\n  Sin ac", "\n\nNota:"):
                dictamen_texto = dictamen_texto.split(corte)[0]
            lineas = [dictamen_texto, ""]
        lineas += [f"Decisión del agente: {ACCIONES[accion]}", f"Motivo: {motivo}."]
        if accion == "PEDIR_PROVEEDOR":
            lineas.append("Dime el número de proveedor (6 dígitos) para completar el plan.")
        if confirmar:
            lineas.append("Escribe «confirmar» para generar el borrador de NC o «cancelar» para descartar.")
        lineas.append("El dictamen es una ayuda: la decisión final es de la persona inspectora.")
        return Decision(
            "\n".join(lineas), "deliberativa", "analizar_imagen", 1.0, accion=accion,
            requiere_confirmacion=confirmar, plan=plan,
            dictamen={"archivo": insp.archivo, "nivel": insp.nivel, "p_dano": insp.p_dano,
                      "proveedor": insp.proveedor})
