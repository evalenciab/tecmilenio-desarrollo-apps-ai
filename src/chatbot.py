"""Orquestador del asistente: clasificar -> extraer -> decidir -> responder.

Reune los componentes (2) a (6) de la arquitectura conceptual y recorre las siete
etapas del flujo conversacional del Tema 4, 4.1:

    1. saludo            -> intencion `saludo`
    2. identificacion    -> el mensaje del usuario
    3. clasificacion     -> `src.intents.puntuaciones` + ajustes por entidades
    4. extraccion        -> `src.entities.Extractor` + slot filling
    5. respuesta         -> consulta a `BaseConocimiento` + plantilla con cifras
    6. confirmacion      -> cada respuesta ofrece el siguiente paso
    7. cierre            -> intencion `despedida` con resumen de la sesion

Tres decisiones de diseno que no estaban en el spec y que la implementacion obligo a
tomar (quedan registradas como desviaciones en el spec principal):

* **Las entidades se extraen antes de clasificar.** El spec dibuja clasificacion (2)
  antes de extraccion (3), pero desambiguar "spend del proveedor 104823" de "dame el
  proveedor 104823" necesita saber que entidades trae el mensaje. El orden del diagrama
  es el del flujo de datos; el de la implementacion es extraer, clasificar con esa
  informacion y volver a usar las entidades al responder.
* **Continuacion eliptica antes del fallback.** "y con 110455?" no tiene vocabulario
  propio: su score es 0 en las 12 intenciones. Si el mensaje aporta al menos una entidad
  y hay una intencion previa, se repite esa intencion con las nuevas entidades. Sin esta
  regla, la mitad de los turnos de seguimiento de una conversacion real caen al fallback.
* **El contexto llena slots obligatorios.** "y el desglose de quality?" hereda el
  proveedor del turno anterior en vez de preguntarlo. Se indica en la respuesta de que
  proveedor se esta hablando, para que heredar nunca sea silencioso.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field, replace

import pandas as pd

from src import intents, rules
from src.entities import Entidades, Extractor
from src.nlp_pipeline import stems_de
from src.intents import (
    INTENCIONES,
    SLOT_SUJETO,
    SLOT_UNIDAD,
    MAX_INTENTOS_SLOT,
    PLANTILLA_AYUDA,
    PLANTILLA_DESPEDIDA,
    PLANTILLA_FALLBACK,
    PLANTILLA_FUENTE,
    PLANTILLA_SALUDO,
    UMBRAL_CONFIANZA,
    Evidencia,
    Slot,
    puntuaciones,
)
from src.knowledge_base import (
    COLUMNA_METRICO,
    BaseConocimiento,
    ProveedorNoEncontrado,
    UnidadNoEncontrada,
)

#: Score desde el cual un mensaje nuevo abandona un slot pendiente. Si el usuario
#: cambia de tema en medio de una pregunta de slot filling, se le hace caso.
UMBRAL_CAMBIO_TEMA: float = 0.70

#: Intenciones que no admiten continuacion eliptica (no tienen sujeto que heredar).
SIN_ELIPSIS: frozenset[str] = frozenset({"saludo", "ayuda", "despedida"})

#: Consultas de conjunto: no exigen unidad, pero si el turno anterior hablaba de una,
#: lo natural es seguir en ella ("...en Electronics" -> "y los 3 peores por desempeno?").
INTENCIONES_DE_CONJUNTO: frozenset[str] = frozenset(
    {"listar_alto_riesgo", "ranking_desempeno", "consultar_spend"}
)

#: Formas con las que el usuario pide explicitamente salir del ambito heredado.
RE_AMBITO_GLOBAL = re.compile(
    r"\b(todo el dataset|todos los proveedores|todas las unidades|en general|global|"
    r"globalmente|sin filtro|en total)\b"
)


# ---------------------------------------------------------------------------
# Estado del dialogo (componente 6: GESTOR DE DIALOGO)
# ---------------------------------------------------------------------------


@dataclass
class Contexto:
    """Memoria de la sesion: lo ultimo mencionado y lo acumulado."""

    ultimo_proveedor: int | None = None
    ultima_unidad: str | None = None
    ultimo_metrico: str | None = None
    ultima_intencion: str | None = None
    proveedores: list[int] = field(default_factory=list)
    unidades: list[str] = field(default_factory=list)

    def registrar(self, entidades: Entidades, intencion: str) -> None:
        self.ultima_intencion = intencion
        if entidades.sujeto is not None:
            self.ultimo_proveedor = entidades.sujeto
            for numero in entidades.sujetos:
                if numero not in self.proveedores:
                    self.proveedores.append(numero)
        if entidades.unit_code:
            self.ultima_unidad = entidades.unit_code
            if entidades.unit_code not in self.unidades:
                self.unidades.append(entidades.unit_code)
        if entidades.metrico:
            self.ultimo_metrico = entidades.metrico


@dataclass
class Pendiente:
    """Slot obligatorio que el bot pregunto y aun espera."""

    intencion: str
    entidades: Entidades
    slot: Slot
    intentos: int = 1


@dataclass(frozen=True)
class Respuesta:
    """Resultado de un turno. Lo que consumen las pruebas y la evaluacion."""

    texto: str
    intencion: str
    score: float
    entidades: Entidades
    ms: float
    #: Evidencia de la clasificacion: por que se eligio esa intencion.
    evidencia: str = ""
    #: True si la intencion se heredo del turno anterior (continuacion eliptica).
    eliptica: bool = False
    #: Slot que quedo pendiente de respuesta, si el turno fue una pregunta.
    slot_pendiente: str | None = None

    def __str__(self) -> str:
        return self.texto


# ---------------------------------------------------------------------------
# Formato
# ---------------------------------------------------------------------------

_ETIQUETA_METRICO = {
    "quality": "Quality",
    "delivery": "Delivery",
    "financial": "Financial",
    "overall": "Overall performance",
    "spend": "Spend anual",
}


def _usd(valor: float) -> str:
    return f"USD {valor:,.0f}"


def _num(valor: float) -> str:
    """Formatea un valor de desglose sin decimales si no los tiene.

    El PPM de defectos y las NC abiertas son conteos: "1,840" se lee mejor que
    "1,840.0". El ratio de liquidez si necesita decimales.
    """
    return f"{valor:,.0f}" if float(valor).is_integer() else f"{valor:,.2f}"


def _marca(metrico: str, valor: float) -> str:
    """Senal visual de si el metrico esta dentro de su rango saludable."""
    piso = rules.RANGO_SALUDABLE.get(metrico)
    if piso is None:
        return ""
    if valor < piso:
        return f"▼ bajo el rango saludable (>{piso:g})"
    return f"▲ dentro del rango saludable (>{piso:g})"


def _recortar(texto: str, ancho: int) -> str:
    """Recorta un nombre largo marcando que se recorto."""
    return texto if len(texto) <= ancho else texto[: ancho - 1] + "…"


def _linea_score(metrico: str, valor: float) -> str:
    return f"  {_ETIQUETA_METRICO[metrico]:<20}{valor:>6.1f}  {_marca(metrico, valor)}".rstrip()


# ---------------------------------------------------------------------------
# Chatbot
# ---------------------------------------------------------------------------


class Chatbot:
    """Asistente conversacional de Supplier Risk basado en reglas.

    >>> bot = Chatbot()
    >>> bot.responder("hola").intencion
    'saludo'
    >>> r = bot.responder("dame el proveedor 104823")
    >>> r.intencion, "ACME Components S.A." in r.texto
    ('consultar_proveedor', True)
    >>> bot.responder("y el desglose de quality?").intencion
    'consultar_metrico'
    """

    #: Score minimo para aceptar una clasificacion (sobrescribible por subclase).
    umbral: float = UMBRAL_CONFIANZA

    def __init__(self, kb: BaseConocimiento | None = None) -> None:
        self.kb = kb if kb is not None else BaseConocimiento()
        self.extractor = Extractor(self.kb)
        self.contexto = Contexto()
        self.historial: list[Respuesta] = []
        self._pendiente: Pendiente | None = None
        self._manejadores = {
            "saludo": self._saludo,
            "ayuda": self._ayuda,
            "despedida": self._despedida,
            "consultar_proveedor": self._consultar_proveedor,
            "consultar_metrico": self._consultar_metrico,
            "explicar_metrico": self._explicar_metrico,
            "listar_alto_riesgo": self._listar_alto_riesgo,
            "ranking_desempeno": self._ranking_desempeno,
            "consultar_spend": self._consultar_spend,
            "resumen_unidad": self._resumen_unidad,
            "comparar_proveedores": self._comparar_proveedores,
            "recomendar_accion": self._recomendar_accion,
            "analizar_imagen": self._analizar_imagen,
        }

    # -- ciclo principal ----------------------------------------------------

    def reiniciar(self) -> None:
        """Olvida la sesion. Las pruebas lo usan entre conversaciones."""
        self.contexto = Contexto()
        self.historial = []
        self._pendiente = None

    def responder(self, mensaje: str) -> Respuesta:
        """Procesa un mensaje y devuelve la respuesta del asistente."""
        inicio = time.perf_counter()

        entidades = self.extractor.extraer(mensaje)
        evidencias = self._clasificar(mensaje, entidades)
        mejor = evidencias[0]
        intencion, score = mejor.intencion, mejor.score
        eliptica = False

        if self._pendiente is not None:
            resultado = self._atender_pendiente(mensaje, entidades, mejor)
            if resultado is not None:
                intencion, entidades, score = resultado
            # Si `_atender_pendiente` devolvio None, el usuario cambio de tema y se
            # sigue con la intencion recien clasificada.

        if score < self.umbral:
            heredada = self._heredar_intencion(entidades)
            if heredada is None:
                return self._cerrar(
                    PLANTILLA_FALLBACK, "fallback", score, entidades, inicio, str(mejor)
                )
            intencion, eliptica = heredada, True

        entidades = self._heredar_ambito(intencion, entidades)

        # Slot filling (etapa 4): completar con contexto o preguntar.
        entidades, pregunta, slot = self._resolver_slots(intencion, entidades)
        if pregunta is not None:
            return self._cerrar(
                pregunta, intencion, score, entidades, inicio, str(mejor), eliptica, slot
            )

        intencion, entidades = self._redirigir(intencion, entidades)

        try:
            texto = self._manejadores[intencion](entidades)
        except (ProveedorNoEncontrado, UnidadNoEncontrada) as error:  # red de seguridad
            texto = (
                f"No encontré «{error}» en el dataset. "
                f"Escribe «ayuda» para ver ejemplos de consultas válidas."
            )
            return self._cerrar(texto, "fallback", score, entidades, inicio, str(mejor))

        self.contexto.registrar(entidades, intencion)
        self._pendiente = None
        return self._cerrar(texto, intencion, score, entidades, inicio, str(mejor), eliptica)

    def _cerrar(
        self,
        texto: str,
        intencion: str,
        score: float,
        entidades: Entidades,
        inicio: float,
        evidencia: str,
        eliptica: bool = False,
        slot: str | None = None,
    ) -> Respuesta:
        respuesta = Respuesta(
            texto=texto,
            intencion=intencion,
            score=score,
            entidades=entidades,
            ms=round((time.perf_counter() - inicio) * 1000, 2),
            evidencia=evidencia,
            eliptica=eliptica,
            slot_pendiente=slot,
        )
        self.historial.append(respuesta)
        return respuesta

    # -- componente 2: clasificacion ---------------------------------------

    def _clasificar(self, mensaje: str, entidades: Entidades) -> list[Evidencia]:
        """Puntua las intenciones y aplica los ajustes por entidades.

        Los ajustes son reglas explicitas (no pesos aprendidos) que resuelven las
        ambiguedades que el solo vocabulario no distingue. Estan documentados en el
        spec principal, seccion 9.ter, como tabla de desambiguacion.
        """
        base = {e.intencion: e for e in puntuaciones(mensaje)}
        ajustes: dict[str, float] = {}

        def ajustar(nombre: str, delta: float, _por: str) -> None:
            ajustes[nombre] = ajustes.get(nombre, 0.0) + delta

        hay_sujeto = bool(entidades.sujetos) or (
            entidades.candidatos != () and entidades.nombre_ambiguo is not None
        )
        metrico_real = entidades.metrico is not None and entidades.metrico != "risk_flag"

        if metrico_real and (hay_sujeto or self.contexto.ultimo_proveedor is not None):
            ajustar("consultar_metrico", 0.25, "metrico + proveedor")
        if entidades.metrico is not None and not hay_sujeto:
            ajustar("explicar_metrico", 0.15, "metrico sin proveedor")
        if len(entidades.sujetos) >= 2:
            # +0.50 y no +0.40: nombrar dos proveedores existentes en un mismo mensaje
            # es evidencia estructural de comparacion y por si sola cruza el umbral.
            # Sin esto, "quien esta peor, 104823 o 110455" caia al fallback con 0.40.
            ajustar("comparar_proveedores", 0.50, "dos proveedores")
        if entidades.top_n is not None:
            ajustar("listar_alto_riesgo", 0.10, "top_n")
            ajustar("ranking_desempeno", 0.10, "top_n")
        if entidades.risk_flag == "Alto":
            ajustar("listar_alto_riesgo", 0.15, "risk_flag alto")
        if entidades.unit_code and not hay_sujeto and not metrico_real:
            ajustar("resumen_unidad", 0.10, "unidad sola")
        if hay_sujeto and not metrico_real:
            ajustar("consultar_proveedor", 0.35, "proveedor sin metrico")
        if hay_sujeto:
            # Las consultas de conjunto no nombran un proveedor concreto: si el
            # mensaje lo nombra, casi seguro no quiere una lista.
            ajustar("listar_alto_riesgo", -0.30, "proveedor nombrado")
            ajustar("ranking_desempeno", -0.30, "proveedor nombrado")

        ajustadas = [
            replace(
                evidencia,
                score=round(max(0.0, min(1.0, evidencia.score + ajustes.get(nombre, 0.0))), 3),
            )
            for nombre, evidencia in base.items()
        ]
        return sorted(
            ajustadas,
            key=lambda e: (-e.score, intents.ORDEN_INTENCIONES.index(e.intencion)),
        )

    def _heredar_intencion(self, entidades: Entidades) -> str | None:
        """Continuacion eliptica: repetir la ultima intencion con nuevas entidades."""
        anterior = self.contexto.ultima_intencion
        if anterior is None or anterior in SIN_ELIPSIS or not entidades.hay_algo():
            return None
        return anterior

    def _heredar_ambito(self, intencion: str, entidades: Entidades) -> Entidades:
        """Mantiene la unidad del turno anterior en las consultas de conjunto.

        La herencia nunca es silenciosa: la respuesta dice que el ambito viene del
        turno anterior y como quitarlo. Sin eso, "y los 3 peores por desempeno?" tras
        una consulta de Electronics contestaria sobre los 400 proveedores, que no es
        lo que el usuario pregunto.
        """
        if intencion not in INTENCIONES_DE_CONJUNTO:
            return entidades
        if entidades.unit_code or entidades.sujetos:
            return entidades
        if self.contexto.ultima_unidad is None:
            return entidades
        if RE_AMBITO_GLOBAL.search(entidades.normalizado):
            return entidades
        return replace(entidades, unit_code=self.contexto.ultima_unidad, ambito_heredado=True)

    # -- componente 4: slot filling ----------------------------------------

    def _atender_pendiente(
        self, mensaje: str, entidades: Entidades, mejor: Evidencia
    ) -> tuple[str, Entidades, float] | None:
        """Decide si el mensaje responde al slot pendiente o cambia de tema."""
        pendiente = self._pendiente
        assert pendiente is not None

        cambio_de_tema = (
            mejor.score >= UMBRAL_CAMBIO_TEMA
            and mejor.intencion != pendiente.intencion
            and self._aporta_vocabulario(entidades)
        )
        if cambio_de_tema:
            self._pendiente = None
            return None

        fusionadas = self._fusionar(pendiente.entidades, entidades)
        if any(fusionadas.tiene(alt) for alt in pendiente.slot.alternativas):
            self._pendiente = None
            return pendiente.intencion, fusionadas, max(mejor.score, UMBRAL_CONFIANZA)

        if pendiente.intentos >= MAX_INTENTOS_SLOT:
            self._pendiente = None
            return None  # cae al fallback por score bajo

        pendiente.intentos += 1
        pendiente.entidades = fusionadas
        return pendiente.intencion, fusionadas, max(mejor.score, UMBRAL_CONFIANZA)

    @staticmethod
    def _aporta_vocabulario(entidades: Entidades) -> bool:
        """True si el mensaje dice algo mas alla de las entidades que contiene.

        Responder "delivery" a "¿que metrico te interesa?" no es cambiar de tema, aun
        cuando esa palabra sola puntua alto en `explicar_metrico`: todos sus stems se
        explican por la entidad extraida. "mejor dame el spend de 104823" si cambia de
        tema, porque deja residuo lexico ("dame", "proveedor") ademas de la entidad.
        """
        usados: set[str] = set()
        for forma in entidades.evidencia.values():
            usados |= set(stems_de(forma))
        return bool(set(entidades.stems) - usados)

    @staticmethod
    def _fusionar(previas: Entidades, nuevas: Entidades) -> Entidades:
        """Combina lo que ya se sabia con lo que trae el mensaje nuevo."""
        sujetos = list(nuevas.sujetos) + [s for s in previas.sujetos if s not in nuevas.sujetos]
        return replace(
            nuevas,
            sujetos=tuple(sujetos),
            unit_code=nuevas.unit_code or previas.unit_code,
            metrico=nuevas.metrico or previas.metrico,
            risk_flag=nuevas.risk_flag or previas.risk_flag,
            top_n=nuevas.top_n or previas.top_n,
            orden=nuevas.orden or previas.orden,
        )

    def _resolver_slots(
        self, intencion: str, entidades: Entidades
    ) -> tuple[Entidades, str | None, str | None]:
        """Completa los slots obligatorios con el contexto o formula la pregunta."""
        # Validaciones que preceden al slot filling: lo que el usuario dijo pero no existe.
        if entidades.numeros_desconocidos and not entidades.sujetos:
            numero = entidades.numeros_desconocidos[0]
            # Queda pendiente igual que cualquier slot: el usuario corrige el numero
            # en el turno siguiente y la consulta continua sin repetirla.
            self._anotar_pendiente(intencion, entidades, SLOT_SUJETO)
            return entidades, (
                f"No encontré el proveedor {numero} en el dataset "
                f"({self.kb.total_proveedores} proveedores). ¿Verificas el número?"
            ), "sujeto"
        if entidades.unidad_desconocida:
            unidades = ", ".join(f"{c} {n}" for c, n in self.kb.unidades())
            self._anotar_pendiente(intencion, entidades, SLOT_UNIDAD)
            return entidades, (
                f"No tengo una unidad llamada «{entidades.unidad_desconocida}». "
                f"Las unidades del dataset son: {unidades}."
            ), "unidad"

        for slot in INTENCIONES[intencion].slots:
            if any(entidades.tiene(alt) for alt in slot.alternativas):
                continue

            if slot.clave == "sujeto" and entidades.candidatos:
                return entidades, self._pedir_desambiguacion(entidades, intencion, slot), "sujeto"

            heredado = self._heredar_slot(slot, entidades)
            if heredado is not None:
                entidades = heredado
                continue

            self._anotar_pendiente(intencion, entidades, slot)
            return entidades, slot.pregunta, slot.clave

        return entidades, None, None

    def _anotar_pendiente(self, intencion: str, entidades: Entidades, slot: Slot) -> None:
        """Registra el slot que se acaba de preguntar, **sin reiniciar los intentos**.

        Si ya habia un pendiente por el mismo slot y la misma intencion, se conserva su
        contador: de lo contrario el bot preguntaria lo mismo indefinidamente, porque
        cada pregunta crearia un pendiente nuevo con el contador en uno.
        """
        actual = self._pendiente
        if actual is not None and actual.intencion == intencion and actual.slot.clave == slot.clave:
            actual.entidades = entidades
            return
        self._pendiente = Pendiente(intencion, entidades, slot)

    def _heredar_slot(self, slot: Slot, entidades: Entidades) -> Entidades | None:
        """Intenta llenar un slot con la ultima entidad mencionada en la sesion."""
        if not slot.usa_contexto:
            return None
        if slot.clave == "sujeto" and self.contexto.ultimo_proveedor is not None:
            return replace(entidades, sujetos=(self.contexto.ultimo_proveedor,))
        if slot.clave == "unidad" and self.contexto.ultima_unidad is not None:
            return replace(entidades, unit_code=self.contexto.ultima_unidad)
        if slot.clave == "metrico" and self.contexto.ultimo_metrico is not None:
            return replace(entidades, metrico=self.contexto.ultimo_metrico)
        return None

    def _pedir_desambiguacion(self, entidades: Entidades, intencion: str, slot: Slot) -> str:
        """Pregunta cual de los candidatos es, en vez de elegir por su cuenta."""
        self._anotar_pendiente(intencion, entidades, slot)
        lineas = [
            f"  • {c.supplier_number}  {c.supplier_name}" for c in entidades.candidatos
        ]
        cuantos = entidades.total_candidatos
        encabezado = (
            f"Hay {cuantos} proveedores cuyo nombre contiene «{entidades.nombre_ambiguo}»"
            if cuantos > len(entidades.candidatos)
            else f"Encontré {cuantos} proveedores que coinciden con «{entidades.nombre_ambiguo}»"
        )
        sufijo = ". Estos son los más cercanos:" if cuantos > len(entidades.candidatos) else ":"
        return (
            f"{encabezado}{sufijo}\n"
            + "\n".join(lineas)
            + "\n\n¿Cuál de ellos? Puedes responderme con el número."
        )

    @staticmethod
    def _redirigir(intencion: str, entidades: Entidades) -> tuple[str, Entidades]:
        """Correcciones de ultima hora que evitan responder algo imposible.

        `consultar_metrico` no puede desglosar `spend` (es un dato, no un score
        calculado) ni `risk_flag` (es una clasificacion). En ambos casos la consulta
        util es otra y se redirige en silencio.
        """
        if intencion == "consultar_metrico":
            if entidades.metrico == "spend":
                return "consultar_spend", entidades
            if entidades.metrico == "risk_flag":
                return "explicar_metrico", entidades
        return intencion, entidades

    # -- componente 5: generador de respuestas -----------------------------

    @property
    def _fuente(self) -> str:
        return PLANTILLA_FUENTE.format(fecha=self.kb.fecha_evaluacion)

    def _saludo(self, _entidades: Entidades) -> str:
        return PLANTILLA_SALUDO.format(
            total=self.kb.total_proveedores, unidades=len(self.kb.unidades())
        )

    def _ayuda(self, _entidades: Entidades) -> str:
        return PLANTILLA_AYUDA.format(
            total=self.kb.total_proveedores,
            unidades=", ".join(nombre for _, nombre in self.kb.unidades()),
        )

    def _despedida(self, _entidades: Entidades) -> str:
        partes = []
        if self.contexto.proveedores:
            nombres = [
                f"{n} ({self.kb.proveedor(n)['supplier_name']})"
                for n in self.contexto.proveedores
            ]
            partes.append("Proveedores revisados en esta sesión: " + "; ".join(nombres) + ".")
        if self.contexto.unidades:
            mapa = dict(self.kb.unidades())
            partes.append(
                "Unidades revisadas: "
                + ", ".join(f"{c} {mapa.get(c, '')}".strip() for c in self.contexto.unidades)
                + "."
            )
        resumen = " ".join(partes) if partes else "No alcanzamos a revisar ningún proveedor."
        return PLANTILLA_DESPEDIDA.format(resumen=resumen, fecha=self.kb.fecha_evaluacion)

    def _consultar_proveedor(self, entidades: Entidades) -> str:
        numero = entidades.sujeto
        assert numero is not None
        fila = self.kb.proveedor(numero)
        prioridad = self.kb.prioridad(numero)
        razones = self.kb.razones_de_riesgo(numero)

        lineas = [
            f"Proveedor {numero} — {fila['supplier_name']}",
            f"Unidad: {fila['unit_code']} {fila['unit_name']}",
            "",
            _linea_score("quality", float(fila["quality_score"])),
            _linea_score("delivery", float(fila["delivery_score"])),
            _linea_score("financial", float(fila["financial_score"])),
            _linea_score("overall", float(fila["overall_performance"])),
            "",
            f"  Risk flag: {fila['risk_flag']}        Spend anual: {_usd(float(fila['spend_usd']))}",
        ]
        if razones:
            lineas.append("  Motivo del flag: " + "; ".join(razones))
        lineas += [
            f"  Prioridad: {prioridad.nivel} ({prioridad.justificacion})",
            "",
            self._fuente,
            "",
            "¿Quieres el desglose de un métrico o la acción recomendada?",
        ]
        return "\n".join(lineas)

    def _consultar_metrico(self, entidades: Entidades) -> str:
        numero = entidades.sujeto
        metrico = entidades.metrico
        assert numero is not None and metrico is not None
        fila = self.kb.proveedor(numero)
        valor = float(fila[COLUMNA_METRICO[metrico]])

        if metrico == "overall":
            return self._desglose_overall(numero, fila, valor)

        campos = self.kb.desglose(numero, metrico)
        componentes = rules.COMPONENTES[metrico]
        formula = " + ".join(f"{c.peso:.0%} {c.etiqueta}" for c in componentes)
        debil = self.kb.componente_mas_debil(numero, metrico)

        lineas = [
            f"{_ETIQUETA_METRICO[metrico]} de {numero} — {fila['supplier_name']}: "
            f"{valor:.1f} / 100  (rango saludable: >{rules.RANGO_SALUDABLE[metrico]:g})",
            "",
            f"Desglose del cálculo ({formula}):",
        ]
        for campo in campos:
            marca = "▼" if not campo.cumple_meta else "▲"
            lineas.append(
                f"  {campo.etiqueta:<22}{_num(campo.valor):>9}   {marca} {campo.meta_texto:<14}"
                f" aporta {campo.aporte:.1f} de {campo.puntos_posibles:.0f}"
            )
        if debil is not None:
            lineas += [
                "",
                f"Lo que más arrastra el score: {debil.etiqueta} "
                f"({debil.puntos_perdidos:.1f} puntos perdidos de {debil.puntos_posibles:.0f} posibles).",
            ]
        lineas += [self._fuente, "", "¿Quieres la acción recomendada para este proveedor?"]
        return "\n".join(lineas)

    def _desglose_overall(self, numero: int, fila: pd.Series, valor: float) -> str:
        """El overall no tiene campos propios: se desglosa en los otros tres metricos."""
        lineas = [
            f"Overall performance de {numero} — {fila['supplier_name']}: {valor:.1f} / 100 "
            f"(rango saludable: >{rules.RANGO_SALUDABLE['overall']:g})",
            "",
            "Desglose del cálculo ("
            + " + ".join(f"{p:.0%} {m}" for m, p in rules.PESOS_OVERALL.items())
            + "):",
        ]
        for metrico, peso in rules.PESOS_OVERALL.items():
            sub = float(fila[COLUMNA_METRICO[metrico]])
            lineas.append(
                f"  {_ETIQUETA_METRICO[metrico]:<22}{sub:>9.1f}   "
                f"{'▼' if rules.esta_bajo_rango_saludable(metrico, sub) else '▲'} "
                f"meta >{rules.RANGO_SALUDABLE[metrico]:g}      aporta {peso * sub:.1f} de {peso * 100:.0f}"
            )
        perdidas = {m: p * (100 - float(fila[COLUMNA_METRICO[m]])) for m, p in rules.PESOS_OVERALL.items()}
        peor = max(perdidas, key=lambda m: perdidas[m])
        lineas += [
            "",
            f"Lo que más arrastra el overall: {_ETIQUETA_METRICO[peor]} "
            f"({perdidas[peor]:.1f} puntos perdidos de {rules.PESOS_OVERALL[peor] * 100:.0f} posibles).",
            self._fuente,
            "",
            f"¿Quieres el desglose de {peor}?",
        ]
        return "\n".join(lineas)

    def _explicar_metrico(self, entidades: Entidades) -> str:
        metrico = entidades.metrico
        assert metrico is not None

        if metrico == "risk_flag":
            definicion = self.kb.definicion_risk_flag()
            umbrales = definicion["umbrales_alto"]
            return "\n".join(
                [
                    f"Risk flag — {definicion['descripcion']}",
                    "",
                    "  Alto   si overall < {overall:g}  o  financial < {financial:g}  o  quality < {quality:g}".format(
                        **umbrales
                    ),
                    f"  Medio  si {umbrales['overall']:g} <= overall < {definicion['umbral_bajo']:g}",
                    f"  Bajo   si overall >= {definicion['umbral_bajo']:g}",
                    "",
                    f"Es una regla OR: basta un métrico crítico para marcar Alto, aunque el "
                    f"overall se vea aceptable. Cruzado con un spend mayor a "
                    f"{_usd(definicion['spend_material'])} define la prioridad de acción.",
                    "",
                    self._fuente,
                    "",
                    "¿Quieres ver los proveedores en alto riesgo?",
                ]
            )

        definicion = self.kb.definicion_metrico(metrico)
        if definicion is None:  # pragma: no cover - el catalogo cubre los 5 metricos
            return PLANTILLA_FALLBACK

        lineas = [
            f"{definicion['nombre']} ({definicion.get('nombre_es', '')}) — {definicion['descripcion']}",
            "",
            f"Cómo se calcula: {definicion['formula_descripcion']}.",
        ]
        if definicion.get("formula_renderizada"):
            lineas.append(f"Fórmula: {definicion['formula_renderizada']}")
        if definicion.get("rango_saludable"):
            lineas.append(f"Rango saludable: > {definicion['rango_saludable']:g}")
        lineas += ["", f"Interpretación: {definicion['interpretacion']}"]
        if definicion.get("componentes"):
            # La etiqueta legible de cada componente vive en rules.py, no en el JSON:
            # asi el nombre que ve el usuario es el mismo en la definicion y en el
            # desglose de un proveedor (AD-9).
            etiquetas = {c.campo: c.etiqueta for c in rules.COMPONENTES.get(metrico, ())}
            if metrico == "overall":  # sus "componentes" son los otros tres metricos
                etiquetas = {
                    COLUMNA_METRICO[m]: _ETIQUETA_METRICO[m] for m in rules.PESOS_OVERALL
                }
            lineas.append("")
            lineas.append("Componentes:")
            for campo, detalle in definicion["componentes"].items():
                etiqueta = etiquetas.get(campo, campo.split("_", 1)[-1].replace("_", " "))
                lineas.append(f"  • {etiqueta}: {detalle['descripcion']}")
        lineas += [
            "",
            self._fuente.replace("Fuente: ", "Fuente de las definiciones: metric_definitions.json · datos: "),
            "",
            f"¿Quieres ver el {definicion['nombre']} de un proveedor en particular?",
        ]
        return "\n".join(lineas)

    def _texto_ambito(self, entidades: Entidades) -> str:
        """Describe sobre que conjunto se respondio, heredado o no."""
        if not entidades.unit_code:
            return "todo el dataset"
        nombre = f"{entidades.unit_code} {dict(self.kb.unidades())[entidades.unit_code]}"
        if entidades.ambito_heredado:
            return f"{nombre} (ámbito heredado del turno anterior; di «en todo el dataset» para quitarlo)"
        return nombre

    def _listar_alto_riesgo(self, entidades: Entidades) -> str:
        flag = entidades.risk_flag or "Alto"
        top_n = entidades.top_n or 5
        unidad = entidades.unit_code
        df = self.kb.alto_riesgo(top_n, unit_code=unidad, risk_flag=flag)
        resumen = self.kb.resumen_spend(unit_code=unidad, risk_flag=flag)

        ambito = self._texto_ambito(entidades)
        if df.empty:
            return (
                f"No hay proveedores con risk flag {flag} en {ambito}.\n\n{self._fuente}"
            )

        lineas = [
            f"Proveedores con risk flag {flag} en {ambito}: {resumen['proveedores']} "
            f"con {_usd(resumen['spend'])} de spend.",
            f"Los {min(top_n, len(df))} de mayor exposición económica:",
            "",
            f"  {'#':<3}{'Número':<9}{'Proveedor':<32}{'Overall':>8}{'Spend':>16}",
        ]
        for posicion, (_, fila) in enumerate(df.iterrows(), start=1):
            lineas.append(
                f"  {posicion:<3}{int(fila['supplier_number']):<9}"
                f"{_recortar(str(fila['supplier_name']), 30):<32}"
                f"{float(fila['overall_performance']):>8.1f}"
                f"{_usd(float(fila['spend_usd'])):>16}"
            )
        lineas += [
            "",
            f"Spend acumulado de los mostrados: {_usd(float(df['spend_usd'].sum()))} "
            f"({float(df['spend_usd'].sum()) / self.kb.spend_total * 100:.1f}% del spend total).",
            self._fuente,
            "",
            "¿Quieres la ficha de alguno o la acción recomendada?",
        ]
        return "\n".join(lineas)

    def _ranking_desempeno(self, entidades: Entidades) -> str:
        orden = entidades.orden or "peor"
        top_n = entidades.top_n or 10
        unidad = entidades.unit_code
        df = self.kb.ranking(top_n, orden=orden, unit_code=unidad)

        ambito = self._texto_ambito(entidades)
        titulo = "mejores" if orden == "mejor" else "peores"

        lineas = [
            f"Los {len(df)} {titulo} proveedores por overall performance en {ambito}:",
            "",
            f"  {'#':<3}{'Número':<9}{'Proveedor':<32}{'Overall':>8}{'Flag':>8}{'Spend':>16}",
        ]
        for posicion, (_, fila) in enumerate(df.iterrows(), start=1):
            lineas.append(
                f"  {posicion:<3}{int(fila['supplier_number']):<9}"
                f"{_recortar(str(fila['supplier_name']), 30):<32}"
                f"{float(fila['overall_performance']):>8.1f}"
                f"{str(fila['risk_flag']):>8}"
                f"{_usd(float(fila['spend_usd'])):>16}"
            )
        lineas += [
            "",
            f"Rango saludable del overall: > {rules.RANGO_SALUDABLE['overall']:g}.",
            self._fuente,
            "",
            "¿Quieres el desglose de alguno de ellos?",
        ]
        return "\n".join(lineas)

    def _consultar_spend(self, entidades: Entidades) -> str:
        if entidades.sujeto is not None:
            numero = entidades.sujeto
            fila = self.kb.proveedor(numero)
            spend = float(fila["spend_usd"])
            prioridad = self.kb.prioridad(numero)
            return "\n".join(
                [
                    f"Spend anual de {numero} — {fila['supplier_name']}: {_usd(spend)}",
                    "",
                    f"  Representa el {spend / self.kb.spend_total * 100:.2f}% del spend total "
                    f"({_usd(self.kb.spend_total)}).",
                    f"  Risk flag: {fila['risk_flag']}  ·  Prioridad: {prioridad.nivel}",
                    f"  Umbral de exposición material: {_usd(rules.SPEND_MATERIAL)} "
                    f"({'por encima' if spend >= rules.SPEND_MATERIAL else 'por debajo'}).",
                    "",
                    self._fuente,
                    "",
                    "¿Quieres la ficha completa o la acción recomendada?",
                ]
            )

        unidad = entidades.unit_code
        resumen = self.kb.resumen_spend(unit_code=unidad)
        ambito = self._texto_ambito(entidades)

        lineas = [
            f"Exposición económica en {ambito}: {_usd(resumen['spend'])} "
            f"({resumen['pct_del_total']}% del spend total) en {resumen['proveedores']} proveedores.",
            "",
            f"  En riesgo alto   {_usd(resumen['spend_por_flag']['Alto'])}   "
            f"({resumen['pct_en_riesgo']}% del spend de este ámbito)",
            f"  En riesgo medio  {_usd(resumen['spend_por_flag']['Medio'])}",
            f"  En riesgo bajo   {_usd(resumen['spend_por_flag']['Bajo'])}",
            "",
            f"El spend en riesgo alto es el dinero que depende de proveedores que ya "
            f"incumplen al menos un umbral crítico.",
            self._fuente,
            "",
            "¿Quieres ver qué proveedores lo concentran?",
        ]
        return "\n".join(lineas)

    def _resumen_unidad(self, entidades: Entidades) -> str:
        unidad = entidades.unit_code
        assert unidad is not None
        datos = self.kb.resumen_unidad(unidad)
        promedios = datos["promedios"]

        lineas = [
            f"Unidad {datos['unit_code']} {datos['unit_name']} — {datos['proveedores']} proveedores",
            "",
            "  Promedios de la unidad:",
            "  " + _linea_score("quality", promedios["quality"]),
            "  " + _linea_score("delivery", promedios["delivery"]),
            "  " + _linea_score("financial", promedios["financial"]),
            "  " + _linea_score("overall", promedios["overall"]),
            "",
            "  Distribución de riesgo:",
        ]
        for flag in ("Alto", "Medio", "Bajo"):
            lineas.append(
                f"    {flag:<6}{datos['conteo_por_flag'][flag]:>4} proveedores "
                f"({datos['pct_por_flag'][flag]}%)"
            )
        lineas += [
            "",
            f"  Spend de la unidad: {_usd(datos['spend'])}  ·  en riesgo alto: "
            f"{_usd(datos['spend_en_riesgo'])} "
            f"({datos['spend_en_riesgo'] / datos['spend'] * 100:.1f}%)",
            "",
            "  Los 3 de mayor exposición en riesgo alto:",
        ]
        for _, fila in datos["top_criticos"].iterrows():
            lineas.append(
                f"    {int(fila['supplier_number'])}  {_recortar(str(fila['supplier_name']), 30):<32}"
                f"overall {float(fila['overall_performance']):>5.1f}  "
                f"{_usd(float(fila['spend_usd']))}"
            )
        lineas += ["", self._fuente, "", "¿Quieres la ficha de alguno de ellos?"]
        return "\n".join(lineas)

    def _comparar_proveedores(self, entidades: Entidades) -> str:
        numero_a, numero_b = entidades.sujetos[0], entidades.sujetos[1]
        datos = self.kb.comparar(numero_a, numero_b)
        a, b = datos["a"], datos["b"]

        lineas = [
            f"Comparación {numero_a} vs {numero_b}",
            f"  A: {numero_a} — {a['supplier_name']} ({a['unit_code']} {a['unit_name']})",
            f"  B: {numero_b} — {b['supplier_name']} ({b['unit_code']} {b['unit_name']})",
            "",
            f"  {'Métrico':<22}{'A':>8}{'B':>8}{'Dif.':>9}   Ventaja",
        ]
        for renglon in datos["metricos"]:
            ventaja = {"a": "A", "b": "B", "empate": "="}[renglon["gana"]]
            lineas.append(
                f"  {_ETIQUETA_METRICO[renglon['metrico']]:<22}"
                f"{renglon['valor_a']:>8.1f}{renglon['valor_b']:>8.1f}"
                f"{renglon['diferencia']:>+9.1f}   {ventaja}"
            )
        # Estas tres filas no entran en el ancho de la tabla numerica, asi que se
        # rotulan con A y B en vez de fingir que estan alineadas con ella.
        def fila_ancha(etiqueta: str, valor_a: str, valor_b: str) -> str:
            return f"  {etiqueta:<22}A: {valor_a:<18}B: {valor_b}"

        lineas += [
            "",
            fila_ancha("Risk flag", str(a["risk_flag"]), str(b["risk_flag"])),
            fila_ancha("Spend anual", _usd(float(a["spend_usd"])), _usd(float(b["spend_usd"]))),
            fila_ancha(
                "Prioridad",
                self.kb.prioridad(numero_a).nivel,
                self.kb.prioridad(numero_b).nivel,
            ),
            "",
        ]

        veredicto = {
            "a": f"{numero_a} gana en {datos['ventajas_a']} de 4 métricos",
            "b": f"{numero_b} gana en {datos['ventajas_b']} de 4 métricos",
            "empate": "empatan en número de métricos ganados",
        }[datos["mejor_global"]]
        riesgosos = [
            str(numero) for numero, fila in ((numero_a, a), (numero_b, b)) if fila["risk_flag"] == "Alto"
        ]
        lineas.append(f"Veredicto: {veredicto}.")
        if riesgosos:
            lineas.append(
                f"Atención: {' y '.join(riesgosos)} está marcado como riesgo alto, así que "
                f"ganar métricos sueltos no lo saca de la lista de acción."
            )
        lineas += [
            self._fuente,
            "",
            "¿Quieres el desglose de un métrico de alguno de los dos?",
        ]
        return "\n".join(lineas)

    def _recomendar_accion(self, entidades: Entidades) -> str:
        numero = entidades.sujeto
        assert numero is not None
        fila = self.kb.proveedor(numero)
        prioridad = self.kb.prioridad(numero)
        razones = self.kb.razones_de_riesgo(numero)
        debiles = [
            (metrico, self.kb.componente_mas_debil(numero, metrico))
            for metrico in rules.METRICOS_BASE
        ]
        peor = max(
            (par for par in debiles if par[1] is not None),
            key=lambda par: par[1].puntos_perdidos,
        )

        lineas = [
            f"Prioridad {prioridad.nivel} para {numero} — {fila['supplier_name']}",
            "",
            f"  Acción sugerida: {prioridad.accion}",
            f"  Por qué: {prioridad.justificacion}.",
        ]
        if razones:
            lineas.append("  Umbrales incumplidos: " + "; ".join(razones) + ".")
        lineas += [
            f"  Dónde atacar primero: {peor[1].etiqueta} del métrico {peor[0]} "
            f"({peor[1].puntos_perdidos:.1f} puntos perdidos; valor actual "
            f"{_num(peor[1].valor)}, {peor[1].meta_texto}).",
            "",
            self._fuente,
            "",
            "La decisión final es del analista: esta recomendación solo aplica la matriz "
            "riesgo × spend documentada, no considera contratos ni alternativas de suministro.",
        ]
        return "\n".join(lineas)

    def _analizar_imagen(self, _entidades: Entidades) -> str:
        """Sin imagen adjunta (la version multimodal lo sobrescribe)."""
        return "Para inspeccionar una caja necesito que adjuntes la foto."

    # -- utilidades de demostracion ----------------------------------------

    def transcribir(self, mensajes: list[str], titulo: str = "") -> str:
        """Ejecuta una conversacion completa y devuelve su transcripcion.

        Es lo que alimenta `evidencias/transcripciones.txt` y las capturas del
        documento.
        """
        self.reiniciar()
        lineas = []
        if titulo:
            lineas += [f"=== {titulo} ===", ""]
        for mensaje in mensajes:
            respuesta = self.responder(mensaje)
            marcas = ""
            if respuesta.eliptica:
                marcas += " · continuación elíptica"
            if respuesta.slot_pendiente:
                marcas += f" · pregunta por «{respuesta.slot_pendiente}»"
            lineas += [
                f"Usuario> {mensaje}",
                f"[intención: {respuesta.intencion} · score {respuesta.score:.2f} · "
                f"{respuesta.ms:.0f} ms · entidades: {respuesta.entidades.resumen()}{marcas}]",
                respuesta.texto,
                "",
            ]
        return "\n".join(lineas)

    def conversar(self) -> None:  # pragma: no cover - interactivo
        """Bucle interactivo para la celda de Google Colab (etapas 1 a 7)."""
        print(self.responder("hola").texto)
        print()
        while True:
            try:
                mensaje = input("Tú> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                print(self.responder("gracias").texto)
                return
            if not mensaje:
                continue
            respuesta = self.responder(mensaje)
            print()
            print(respuesta.texto)
            print()
            if respuesta.intencion == "despedida":
                return
