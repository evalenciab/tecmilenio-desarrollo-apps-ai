"""Catalogo de intenciones conversacionales y puntuacion por reglas.

Implementa el componente (2) de la arquitectura (`CLASIFICADOR DE INTENCION`) en su
parte declarativa: el catalogo de las 12 intenciones con sus frases de entrenamiento,
sus claves discriminantes, sus patrones prioritarios y sus slots obligatorios.

La decision final (ajustes por entidades, umbral, continuacion eliptica y fallback)
vive en `src.chatbot`, porque depende del estado del dialogo y no del catalogo.

Fuente de verdad: `.agents/specs/avance-01-diseno-conversacional.md` secciones 1 a 4.

Como se puntua una intencion (Tema 4, 4.2 -- clasificacion por reglas):

1. **Patrones prioritarios** (regex sobre el texto normalizado). Si uno coincide, la
   intencion recibe 1.0. Son las formulaciones inequivocas ("como se calcula X").
2. **Similitud de frase**: la mayor similitud coseno entre el conjunto de stems del
   mensaje y el de una frase de entrenamiento, |interseccion| / raiz(|frase|*|mensaje|)
   (coeficiente de Ochiai). Penaliza en ambos sentidos: una frase que solo cubre parte
   del mensaje baja el score, y un mensaje largo que apenas roza la frase tambien.
   La fraccion simple |interseccion|/|frase| resulto inservible: con ella "cuanto
   cuesta el flete a Monterrey" marcaba 0.50 en `consultar_spend` --por encima del
   umbral-- solo porque comparte una palabra con "cuanto spend tenemos".
3. **Claves discriminantes**: terminos (de una o varias palabras) con peso propio. Una
   clave multipalabra exige que todos sus stems esten presentes, no que sean contiguos.

El score es el maximo de (2) y (3), acotado a 1.0. Es deliberadamente transparente:
`explicacion()` permite mostrar en el documento por que se eligio cada intencion, que
es la ventaja de la IA simbolica sobre un clasificador estadistico (AD-1).

Leccion de la Fase 2 incorporada aqui: el stemmer espanol **no** unifica `compara` /
`comparar`, `alto` / `altos` ni `financiero` / `financiera`, asi que las formas
superficiales se enumeran explicitamente en frases y claves (desviacion D-9).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from functools import lru_cache

from src.nlp_pipeline import normalizar, stems_de

#: Score minimo para aceptar una clasificacion. Por debajo se intenta la continuacion
#: eliptica y, si no procede, se responde con el fallback orientado.
#:
#: El spec conversacional proponia 0.30, pensado para la fraccion |interseccion|/|frase|.
#: Al cambiar a similitud coseno la escala cambio y 0.30 quedo demasiado permisivo: los
#: mensajes fuera de dominio medidos ("cuanto cuesta el flete a Monterrey" -> 0.354 en
#: `consultar_spend`, por compartir "cuanto" con "cuanto spend tenemos") lo superaban.
#: 0.45 los deja fuera y sigue holgado para el peor caso de dominio medido (0.58).
UMBRAL_CONFIANZA: float = 0.45

#: Intentos de slot filling antes de rendirse y caer al fallback.
MAX_INTENTOS_SLOT: int = 2


# ---------------------------------------------------------------------------
# Estructuras
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Slot:
    """Dato sin el cual la intencion no puede responderse.

    `alternativas` son los nombres de entidad que lo satisfacen: cualquiera basta
    (para identificar un proveedor sirve su numero *o* su nombre).
    """

    clave: str
    alternativas: tuple[str, ...]
    pregunta: str
    #: Si es True, el slot puede resolverse con la ultima entidad mencionada en la
    #: sesion ("y el desglose de quality?" hereda el proveedor del turno anterior).
    usa_contexto: bool = True


@dataclass(frozen=True)
class Intencion:
    """Una intencion del catalogo."""

    nombre: str
    descripcion: str
    frases: tuple[str, ...]
    ejemplo: str
    #: (forma superficial, peso). El peso es la confianza que da esa sola clave.
    claves: tuple[tuple[str, float], ...] = ()
    #: Regex sobre texto normalizado que fijan el score en 1.0.
    patrones: tuple[str, ...] = ()
    slots: tuple[Slot, ...] = ()


# ---------------------------------------------------------------------------
# Slots reutilizados
# ---------------------------------------------------------------------------

SLOT_SUJETO = Slot(
    clave="sujeto",
    alternativas=("supplier_number", "supplier_name"),
    pregunta="¿De qué proveedor? Puedes darme el número (por ejemplo 104823) o el nombre.",
)

SLOT_METRICO = Slot(
    clave="metrico",
    alternativas=("metrico",),
    pregunta="¿Qué métrico te interesa: quality, delivery, financial, overall o spend?",
)

SLOT_UNIDAD = Slot(
    clave="unidad",
    alternativas=("unit",),
    pregunta="¿De qué unidad de negocio? Por ejemplo Electronics o U-1010.",
)

SLOT_PAREJA = Slot(
    clave="pareja",
    alternativas=("dos_sujetos",),
    pregunta=(
        "Necesito dos proveedores para comparar. Dímelos así: «compara 104823 con 110455»."
    ),
    usa_contexto=False,
)


# ---------------------------------------------------------------------------
# Catalogo
# ---------------------------------------------------------------------------

INTENCIONES: dict[str, Intencion] = {
    "saludo": Intencion(
        nombre="saludo",
        descripcion="Primer contacto y presentacion de capacidades.",
        frases=(
            "hola",
            "buenos dias",
            "buenas tardes",
            "buenas noches",
            "que tal",
            "buen dia",
            "inicio",
        ),
        ejemplo="hola",
        claves=(
            ("hola", 1.0),
            ("hey", 1.0),
            ("saludos", 1.0),
            ("buenos dias", 1.0),
            ("buen dia", 1.0),
            ("buenas tardes", 1.0),
            ("que tal", 0.9),
        ),
    ),
    "ayuda": Intencion(
        nombre="ayuda",
        descripcion="El usuario no sabe que puede pedir.",
        frases=(
            "ayuda",
            "que puedes hacer",
            "opciones",
            "como funcionas",
            "menu",
            "que sabes hacer",
            "como te uso",
        ),
        ejemplo="que puedes hacer",
        claves=(
            ("ayuda", 1.0),
            ("ayudame", 0.6),
            ("opciones", 1.0),
            ("menu", 1.0),
            ("capacidades", 1.0),
        ),
        # Estas van como patron y no como clave porque el orden de las palabras es lo
        # que las distingue. Como conjunto de stems, «sabes hacer» = {sab, hac} tambien
        # coincide con «saber que hacer», que es una peticion de accion, no de ayuda.
        patrones=(
            r"\bque (mas )?(puedes|sabes) hacer\b",
            r"\bcomo (funcionas|te uso|me ayudas)\b",
            r"\bpara que sirves\b",
        ),
    ),
    "despedida": Intencion(
        nombre="despedida",
        descripcion="Cierre de la conversacion con resumen de la sesion.",
        frases=(
            "gracias",
            "adios",
            "hasta luego",
            "bye",
            "nos vemos",
            "eso es todo",
            "listo gracias",
        ),
        ejemplo="gracias",
        claves=(
            ("gracias", 0.9),
            ("adios", 1.0),
            ("hasta luego", 1.0),
            ("bye", 1.0),
            ("chao", 1.0),
            ("nos vemos", 1.0),
            ("eso es todo", 1.0),
            ("terminamos", 1.0),
        ),
    ),
    "consultar_proveedor": Intencion(
        nombre="consultar_proveedor",
        descripcion="Ficha completa de un proveedor.",
        frases=(
            "dame el proveedor",
            "informacion del proveedor",
            "ficha del proveedor",
            "datos del proveedor",
            "como esta el proveedor",
            "como esta el supplier",
            "muestrame al proveedor",
            "quien es el proveedor",
        ),
        ejemplo="dame el proveedor 104823",
        claves=(
            ("ficha", 0.8),
            ("perfil", 0.8),
            ("informacion", 0.6),
            ("datos", 0.5),
            # "por que esta en rojo" sin metrico nombrado se responde con la ficha
            # completa, que incluye los umbrales que dispararon el flag.
            ("en rojo", 0.5),
            ("en riesgo", 0.4),
            # "como va el 104823" y "como va la unidad de Plastics" comparten esta
            # clave: quien desempata es el ajuste por entidades, no el vocabulario.
            ("como va", 0.4),
            ("quiero ver", 0.4),
        ),
        # Escribir solo el numero es el atajo mas natural del dominio y no tiene
        # vocabulario que puntuar: sin este patron caia al fallback con 0.35.
        patrones=(r"^\d{6}$",),
        slots=(SLOT_SUJETO,),
    ),
    "consultar_metrico": Intencion(
        nombre="consultar_metrico",
        descripcion="Valor y desglose del calculo de un metrico de un proveedor.",
        frases=(
            "como esta el quality del proveedor",
            "por que bajo el delivery",
            "dame el financial del proveedor",
            "detalle de calidad",
            "score de entrega",
            "desglose de quality",
            "por que este proveedor esta en rojo",
            "como se calculo su quality",
        ),
        ejemplo="por que bajo el quality de 104823",
        claves=(
            ("desglose", 0.9),
            ("detalle", 0.8),
            ("componentes", 0.8),
            ("por que bajo", 1.0),
            ("por que", 0.7),
            ("que arrastra", 1.0),
        ),
        slots=(SLOT_METRICO, SLOT_SUJETO),
    ),
    "explicar_metrico": Intencion(
        nombre="explicar_metrico",
        descripcion="Definicion conceptual de un metrico, sin proveedor.",
        frases=(
            "como se calcula el quality",
            "que significa overall performance",
            "que es el risk flag",
            "definicion de delivery",
            "como se obtiene el financial score",
            "que mide el spend",
        ),
        ejemplo="como se calcula el quality",
        claves=(
            ("definicion", 1.0),
            ("significa", 0.9),
            ("se calcula", 1.0),
            ("se obtiene", 1.0),
            ("que mide", 1.0),
            ("concepto", 0.8),
            ("formula", 0.9),
        ),
        patrones=(
            r"\bque (es|son|significa|significan|mide|miden)\b",
            r"\bcomo se (calcula|calculan|obtiene|obtienen|mide|miden)\b",
            r"\bdefinicion de\b",
            r"\bque quiere decir\b",
        ),
        slots=(SLOT_METRICO,),
    ),
    "listar_alto_riesgo": Intencion(
        nombre="listar_alto_riesgo",
        descripcion="Lista priorizada de proveedores en riesgo, ordenada por spend.",
        frases=(
            "proveedores en alto riesgo",
            "top 5 de alto riesgo",
            "quienes estan en rojo",
            "lista de riesgo alto",
            "dame los proveedores criticos",
            "cuales son los peores en riesgo",
            "proveedores con riesgo alto",
        ),
        ejemplo="top 5 de alto riesgo en Electronics",
        claves=(
            ("alto riesgo", 1.0),
            ("riesgo alto", 1.0),
            ("en rojo", 1.0),
            ("criticos", 0.9),
            ("critico", 0.9),
            ("riesgosos", 0.9),
            ("en riesgo", 0.5),
        ),
    ),
    "ranking_desempeno": Intencion(
        nombre="ranking_desempeno",
        descripcion="Mejores o peores proveedores por overall performance.",
        frases=(
            "top 10 mejores proveedores",
            "peores proveedores por desempeno",
            "ranking de performance",
            "cuales tienen mejor overall",
            "los 3 mas bajos de desempeno",
            "los mejores proveedores",
        ),
        ejemplo="top 10 mejores proveedores",
        claves=(
            ("ranking", 1.0),
            ("mejores", 0.8),
            ("peores", 0.7),
            ("mas bajos", 0.8),
            ("mas altos", 0.8),
            ("desempeno", 0.6),
            ("performance", 0.6),
            ("top", 0.4),
        ),
        # "dame el top de proveedores" se parecia mas a "dame el proveedor" que a
        # cualquier frase de ranking, porque "top" solo pesaba 0.4.
        patrones=(r"\b(el |un )?top (de|\d)",),
    ),
    "consultar_spend": Intencion(
        nombre="consultar_spend",
        descripcion="Exposicion economica total, por unidad o por proveedor.",
        frases=(
            "cuanto spend esta en riesgo",
            "spend del proveedor",
            "gasto total de la unidad",
            "cuanto dinero esta expuesto",
            "spend en riesgo por unidad",
            "cuanto spend tenemos",
        ),
        ejemplo="cuánto spend está en riesgo en Metals",
        claves=(
            ("spend", 0.9),
            ("gasto", 0.9),
            ("gastos", 0.9),
            ("cuanto dinero", 1.0),
            ("expuesto", 0.9),
            ("exposicion", 0.9),
            ("facturacion", 0.8),
            ("monto", 0.6),
            # "compras" pesa poco a proposito: aparece en frases ajenas al dominio
            # ("la oficina de compras") y por si sola no debe cruzar el umbral.
            ("compras", 0.4),
        ),
    ),
    "resumen_unidad": Intencion(
        nombre="resumen_unidad",
        descripcion="Vista agregada de una unidad de negocio.",
        frases=(
            "resumen de la unidad",
            "como esta la unidad",
            "panorama de la unidad",
            "dame el estado de la unidad",
            "overview de la unidad",
        ),
        ejemplo="resumen de Electronics",
        claves=(
            ("resumen", 0.9),
            ("resumeme", 0.9),
            ("panorama", 1.0),
            ("overview", 1.0),
            ("estado general", 1.0),
            ("unidad", 0.5),
            ("como va", 0.4),
        ),
        slots=(SLOT_UNIDAD,),
    ),
    "comparar_proveedores": Intencion(
        nombre="comparar_proveedores",
        descripcion="Comparacion lado a lado de dos proveedores.",
        frases=(
            "compara dos proveedores",
            "comparar proveedores",
            "diferencia entre proveedores",
            "cual es mejor entre los dos",
            "ponlos lado a lado",
        ),
        ejemplo="compara 104823 con 110455",
        claves=(
            ("compara", 1.0),
            ("comparar", 1.0),
            ("comparame", 1.0),
            ("comparacion", 1.0),
            ("diferencia", 0.9),
            ("diferencias", 0.9),
            ("lado a lado", 1.0),
            ("vs", 1.0),
            ("versus", 1.0),
        ),
        patrones=(
            r"\bcompar\w*\b",
            r"\b\d{6}\s+(vs|versus|contra)\s+\d{6}\b",
            r"\bdiferencia\w*\s+entre\b",
            r"\bcual es mejor entre\b",
        ),
        slots=(SLOT_PAREJA,),
    ),
    "recomendar_accion": Intencion(
        nombre="recomendar_accion",
        descripcion="Accion sugerida segun la matriz riesgo x spend.",
        frases=(
            "que hago con el proveedor",
            "que accion recomiendas",
            "cual es el siguiente paso",
            "debo escalar este proveedor",
            "recomendacion para el proveedor",
            "que me recomiendas hacer",
        ),
        ejemplo="qué hago con el proveedor 104823",
        claves=(
            ("que hago", 1.0),
            ("que accion", 1.0),
            ("recomiendas", 1.0),
            ("recomendacion", 1.0),
            ("recomiendame", 1.0),
            ("siguiente paso", 1.0),
            ("debo escalar", 1.0),
            ("escalar", 0.8),
            ("accion", 0.7),
            ("acciones", 0.7),
        ),
        # "que hacemos" se resuelve por patron y no por clave: su stem ("hac") es el
        # mismo que el de "hacer", asi que como clave contaminaba "que puedes hacer".
        patrones=(r"\bque (hago|hacemos|hacer|sigue)\b",),
        slots=(SLOT_SUJETO,),
    ),
    "analizar_imagen": Intencion(
        nombre="analizar_imagen",
        descripcion="Dictamen visual (integra / danada) de la foto de una caja recibida.",
        frases=(
            "analiza esta foto de la caja",
            "revisa la imagen del embarque",
            "esta danada esta caja",
            "inspecciona la foto del recibo",
            "evalua la fotografia adjunta",
        ),
        ejemplo="analiza esta foto de la caja del proveedor 104823",
        claves=(
            ("foto", 1.0),
            ("fotografia", 1.0),
            ("imagen", 1.0),
            ("caja danada", 1.0),
            ("inspeccion visual", 1.0),
        ),
        patrones=(r"\b(foto|fotografia|imagen|picture|photo)\b",),
        slots=(),
    ),
}

#: Orden de presentacion y de desempate: ante score identico gana la intencion que
#: aparece primero. Las conversacionales van al frente porque son las mas cortas y
#: por tanto las menos ambiguas; `consultar_metrico` va antes que `consultar_proveedor`
#: porque es la consulta mas especifica de las dos.
ORDEN_INTENCIONES: tuple[str, ...] = (
    "saludo",
    "ayuda",
    "despedida",
    "analizar_imagen",
    "explicar_metrico",
    "comparar_proveedores",
    "recomendar_accion",
    "consultar_metrico",
    "consultar_proveedor",
    "resumen_unidad",
    "listar_alto_riesgo",
    "ranking_desempeno",
    "consultar_spend",
)


# ---------------------------------------------------------------------------
# Indice de stems (se construye una vez)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Indice:
    """Representacion stemmeada del catalogo, lista para comparar."""

    frases: dict[str, tuple[frozenset[str], ...]] = field(default_factory=dict)
    claves: dict[str, tuple[tuple[frozenset[str], float, str], ...]] = field(default_factory=dict)
    patrones: dict[str, tuple[re.Pattern[str], ...]] = field(default_factory=dict)


def _solo_palabras(stems: list[str]) -> frozenset[str]:
    """Descarta los stems puramente numericos de una frase de entrenamiento.

    Una frase como "top 5 de alto riesgo" no debe ensenarle al clasificador que el
    literal "5" identifica la intencion: el numero lo aporta el extractor de `top_n`.
    """
    return frozenset(s for s in stems if not s.isdigit())


@lru_cache(maxsize=1)
def indice() -> _Indice:
    """Construye (una sola vez) el indice stemmeado del catalogo."""
    ix = _Indice()
    for nombre, intencion in INTENCIONES.items():
        frases = tuple(
            conjunto for frase in intencion.frases if (conjunto := _solo_palabras(stems_de(frase)))
        )
        claves = tuple(
            (conjunto, peso, forma)
            for forma, peso in intencion.claves
            if (conjunto := _solo_palabras(stems_de(forma)))
        )
        ix.frases[nombre] = frases
        ix.claves[nombre] = claves
        ix.patrones[nombre] = tuple(re.compile(p) for p in intencion.patrones)
    return ix


# ---------------------------------------------------------------------------
# Puntuacion
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Evidencia:
    """Por que una intencion obtuvo su score. Es lo que hace auditable al motor."""

    intencion: str
    score: float
    similitud: float
    claves_encontradas: tuple[str, ...]
    patron: str | None

    def __str__(self) -> str:
        if self.patron:
            return f"{self.intencion}: patron «{self.patron}» -> 1.00"
        partes = [f"similitud de frase {self.similitud:.2f}"]
        if self.claves_encontradas:
            partes.append("claves " + ", ".join(f"«{c}»" for c in self.claves_encontradas))
        return f"{self.intencion}: {self.score:.2f} ({'; '.join(partes)})"


def puntuar(texto: str, nombre: str, stems: frozenset[str] | None = None) -> Evidencia:
    """Puntua una sola intencion contra el mensaje.

    >>> puntuar("hola", "saludo").score
    1.0
    >>> puntuar("hola", "consultar_spend").score
    0.0
    >>> puntuar("como se calcula el quality", "explicar_metrico").patron is None
    False
    """
    ix = indice()
    normalizado = normalizar(texto)
    conjunto = frozenset(stems_de(texto)) if stems is None else stems

    for patron in ix.patrones[nombre]:
        if patron.search(normalizado):
            return Evidencia(nombre, 1.0, 1.0, (), patron.pattern)

    similitud = 0.0
    if conjunto:
        for frase in ix.frases[nombre]:
            coseno = len(frase & conjunto) / math.sqrt(len(frase) * len(conjunto))
            similitud = max(similitud, coseno)

    encontradas: list[str] = []
    peso_total = 0.0
    for stems_clave, peso, forma in ix.claves[nombre]:
        if stems_clave <= conjunto:
            encontradas.append(forma)
            peso_total += peso

    score = min(1.0, max(similitud, min(1.0, peso_total)))
    return Evidencia(nombre, round(score, 3), round(similitud, 3), tuple(encontradas), None)


def puntuaciones(texto: str) -> list[Evidencia]:
    """Puntua las 12 intenciones y devuelve la evidencia ordenada de mayor a menor.

    El desempate sigue `ORDEN_INTENCIONES`, no el orden del diccionario, para que la
    clasificacion sea determinista.

    >>> [e.intencion for e in puntuaciones("top 5 de alto riesgo")][0]
    'listar_alto_riesgo'
    >>> [e.intencion for e in puntuaciones("gracias")][0]
    'despedida'
    """
    conjunto = frozenset(stems_de(texto))
    evidencias = [puntuar(texto, nombre, conjunto) for nombre in ORDEN_INTENCIONES]
    return sorted(
        evidencias,
        key=lambda e: (-e.score, ORDEN_INTENCIONES.index(e.intencion)),
    )


def vocabulario_funcional() -> frozenset[str]:
    """Palabras del catalogo que **no** pueden ser parte de un nombre de proveedor.

    La usa `src.entities`: para encontrar "Globex Metals" dentro de "dame la ficha de
    Globex Metals" hay que poder descartar primero el andamiaje de la pregunta.
    """
    palabras: set[str] = set()
    for intencion in INTENCIONES.values():
        for frase in intencion.frases:
            palabras.update(normalizar(frase).split())
        for forma, _ in intencion.claves:
            palabras.update(normalizar(forma).split())
        palabras.update(normalizar(intencion.nombre.replace("_", " ")).split())
    return frozenset(palabras)


# ---------------------------------------------------------------------------
# Plantillas estaticas (las de datos se arman en src.chatbot)
# ---------------------------------------------------------------------------

#: Nota de procedencia que cierra toda respuesta con cifras (AD-6).
PLANTILLA_FUENTE = "Fuente: suppliers_risk_sample.csv · evaluación {fecha}"

PLANTILLA_SALUDO = """\
Hola. Soy el asistente de Supplier Risk. Traduzco la tabla de {total} proveedores
({unidades} unidades de negocio) a respuestas accionables.

Prueba con:
  • dame el proveedor 104823
  • por qué bajó el quality de 104823
  • top 5 de alto riesgo en Electronics
  • cuánto spend está en riesgo en Metals
  • qué hago con el proveedor 104823

Escribe «ayuda» para ver las 13 consultas que entiendo."""

PLANTILLA_AYUDA = """\
Esto es lo que puedo responder sobre los {total} proveedores del dataset:

   1. Ficha completa de un proveedor      → «dame el proveedor 104823»
   2. Detalle de un métrico y su cálculo  → «por qué bajó el quality de 104823»
   3. Definición de un métrico            → «cómo se calcula el quality»
   4. Proveedores en alto riesgo          → «top 5 de alto riesgo»
   5. Alto riesgo de una unidad           → «proveedores en alto riesgo en Electronics»
   6. Ranking por desempeño               → «los 3 peores por desempeño»
   7. Spend en riesgo                     → «cuánto spend está en riesgo en Metals»
   8. Spend de un proveedor               → «spend del proveedor 104823»
   9. Resumen de una unidad               → «resumen de Electronics»
  10. Comparar dos proveedores            → «compara 104823 con 110455»
  11. Acción recomendada                  → «qué hago con el proveedor 104823»
  12. Saludo y despedida                  → «hola» / «gracias»
  13. Inspección de foto de una caja      → «analiza esta foto de la caja» (adjunta la imagen)

Las unidades disponibles son: {unidades}."""

PLANTILLA_DESPEDIDA = """\
Gracias a ti. {resumen}

Recuerda que toda cifra que te di sale de suppliers_risk_sample.csv (evaluación {fecha})
y que la decisión sobre el proveedor sigue siendo del analista."""

#: Fallback orientado (Tema 4, 4.4). Prohibido responder "No entendi."
PLANTILLA_FALLBACK = """\
No logré interpretar esa consulta. Puedo ayudarte con:
  • Ficha de un proveedor      → «dame el proveedor 104823»
  • Detalle de un métrico      → «por qué bajó quality de ACME Components»
  • Proveedores en alto riesgo → «top 5 de alto riesgo en Electronics»
  • Spend en riesgo            → «cuánto spend está en riesgo en Metals»
  • Acción recomendada         → «qué hago con el proveedor 104823»

Escribe «ayuda» para la lista completa."""
