"""Evaluacion del chatbot: set etiquetado, metricas y matriz de confusion.

Implementa la seccion 10.2 del spec principal (Tema 4, 4.4). El set etiquetado tiene
54 mensajes, no solo los 20 turnos de la demo, para que la precision sea medible y no
anecdotica:

* 24 mensajes = 2 por cada una de las 12 intenciones,
* 6 con fraseo alterno o coloquial ("oye necesito la ficha del 104823"),
* 3 de seguimiento, que solo se entienden con el contexto del turno anterior,
* 8 con fraseo **no previsto** al escribir el catalogo,
* 9 de sondeo de limites (erratas, abreviaturas, plurales, capacidades inexistentes),
* 4 fuera de dominio, que **deben** caer en el fallback.

El grupo "no previsto" existe porque los otros estan escritos a partir del mismo catalogo
que clasifica: miden cobertura del vocabulario disenado, no generalizacion. El reporte
desglosa la precision por grupo para que esa diferencia quede a la vista.

Se reportan las cinco metricas de la seccion 10.2, la matriz de confusion y la
distincion entre fallback correcto (fuera de dominio) y fallback erroneo (de dominio).

Las metas son objetivos de diseno. Este modulo imprime **los numeros reales obtenidos**:
un resultado bajo con analisis de causa vale mas que una meta cumplida sin evidencia.

Uso:

    python -c "import sys; sys.path.insert(0,'.'); from src import evaluation; evaluation.run()"
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from src.chatbot import Chatbot
from src.entities import Entidades
from src.intents import ORDEN_INTENCIONES

#: Metas de diseno de la seccion 10.2. Se comparan contra lo medido, no lo sustituyen.
METAS: dict[str, float] = {
    "precision_intencion": 0.85,
    "tasa_fallback_dominio": 0.15,
    "exito_tarea": 0.80,
    "precision_entidades": 0.90,
    "ms_por_mensaje": 200.0,
}


# ---------------------------------------------------------------------------
# Set etiquetado
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Caso:
    """Un mensaje etiquetado con la intencion y las entidades que se esperan."""

    mensaje: str
    intencion: str
    entidades: dict[str, object] = field(default_factory=dict)
    #: Mensajes que deben haberse procesado antes (para los casos de seguimiento).
    contexto: tuple[str, ...] = ()
    #: Etiqueta de grupo para el reporte.
    grupo: str = "canonico"
    #: Analisis de causa, cuando el caso se dejo a proposito como fallo conocido.
    nota: str = ""


CASOS: tuple[Caso, ...] = (
    # --- 2 por intencion (24) ------------------------------------------------
    Caso("hola", "saludo"),
    Caso("buenas tardes", "saludo"),
    Caso("que puedes hacer", "ayuda"),
    Caso("ayuda", "ayuda"),
    Caso("gracias", "despedida"),
    Caso("hasta luego", "despedida"),
    Caso("dame el proveedor 104823", "consultar_proveedor", {"sujeto": 104823}),
    Caso("ficha de Globex Metals", "consultar_proveedor", {"sujeto": 110455}),
    Caso(
        "por que bajo el quality de 104823",
        "consultar_metrico",
        {"sujeto": 104823, "metrico": "quality"},
    ),
    Caso(
        "desglose de delivery del 110455",
        "consultar_metrico",
        {"sujeto": 110455, "metrico": "delivery"},
    ),
    Caso("como se calcula el quality", "explicar_metrico", {"metrico": "quality"}),
    Caso("que es el risk flag", "explicar_metrico", {"metrico": "risk_flag"}),
    Caso("top 5 de alto riesgo", "listar_alto_riesgo", {"top_n": 5, "risk_flag": "Alto"}),
    Caso("quienes estan en rojo", "listar_alto_riesgo", {"risk_flag": "Alto"}),
    Caso("top 10 mejores proveedores", "ranking_desempeno", {"top_n": 10, "orden": "mejor"}),
    Caso("los 3 peores por desempeno", "ranking_desempeno", {"top_n": 3, "orden": "peor"}),
    Caso("cuanto spend esta en riesgo en Metals", "consultar_spend", {"unit_code": "U-1020"}),
    Caso("spend del proveedor 104823", "consultar_spend", {"sujeto": 104823}),
    Caso("resumen de Electronics", "resumen_unidad", {"unit_code": "U-1010"}),
    Caso("como esta la unidad U-1040", "resumen_unidad", {"unit_code": "U-1040"}),
    Caso("compara 104823 con 110455", "comparar_proveedores", {"sujetos": (104823, 110455)}),
    Caso("104823 vs 110455", "comparar_proveedores", {"sujetos": (104823, 110455)}),
    Caso("que hago con el proveedor 104823", "recomendar_accion", {"sujeto": 104823}),
    Caso("analiza esta foto de la caja", "analizar_imagen"),
    Caso("revisa la imagen del embarque", "analizar_imagen"),
    Caso("que accion recomiendas para 110455", "recomendar_accion", {"sujeto": 110455}),
    # --- fraseo alterno o coloquial (6) -------------------------------------
    Caso(
        "oye necesito la ficha del 104823",
        "consultar_proveedor",
        {"sujeto": 104823},
        grupo="coloquial",
    ),
    Caso(
        "porfa dime cuales son los peores proveedores de Tooling",
        "ranking_desempeno",
        {"unit_code": "U-1080", "orden": "peor"},
        grupo="coloquial",
    ),
    Caso(
        "cuanto dinero tenemos expuesto en Logistics",
        "consultar_spend",
        {"unit_code": "U-1040"},
        grupo="coloquial",
    ),
    Caso(
        "me urge saber que hacer con el proveedor 951424",
        "recomendar_accion",
        {"sujeto": 951424},
        grupo="coloquial",
    ),
    Caso("panorama de Chemicals", "resumen_unidad", {"unit_code": "U-1050"}, grupo="coloquial"),
    Caso(
        "diferencia entre ACME Components y Globex Metals",
        "comparar_proveedores",
        {"sujetos": (104823, 110455)},
        grupo="coloquial",
    ),
    # --- seguimiento: solo se entienden con contexto (3) --------------------
    Caso(
        "y el desglose de quality?",
        "consultar_metrico",
        {"sujeto": 104823, "metrico": "quality"},
        contexto=("dame el proveedor 104823",),
        grupo="seguimiento",
    ),
    Caso(
        "y con 110455?",
        "recomendar_accion",
        {"sujeto": 110455},
        contexto=("que hago con el proveedor 104823",),
        grupo="seguimiento",
    ),
    Caso(
        "y los 3 peores por desempeno?",
        "ranking_desempeno",
        {"unit_code": "U-1010", "top_n": 3, "orden": "peor"},
        contexto=("proveedores en alto riesgo en Electronics",),
        grupo="seguimiento",
    ),
    # --- fraseo NO previsto al disenar el catalogo (8) ----------------------
    # Escritos sin mirar las frases de entrenamiento, como los diria un analista.
    # Este grupo es el que mide cobertura real y no la de las frases propias.
    Caso("quiero ver como va el 104823", "consultar_proveedor", {"sujeto": 104823}, grupo="no_previsto"),
    Caso(
        "que tan mal esta el delivery del 110455",
        "consultar_metrico",
        {"sujeto": 110455, "metrico": "delivery"},
        grupo="no_previsto",
    ),
    Caso(
        "ensename los proveedores mas riesgosos de Packaging",
        "listar_alto_riesgo",
        {"unit_code": "U-1030"},
        grupo="no_previsto",
    ),
    Caso(
        "cual es el proveedor con peor desempeno",
        "ranking_desempeno",
        {"orden": "peor"},
        grupo="no_previsto",
    ),
    Caso(
        "a cuanto asciende el gasto de Services",
        "consultar_spend",
        {"unit_code": "U-1070"},
        grupo="no_previsto",
    ),
    Caso("explicame que es el PPM", "explicar_metrico", {"metrico": "quality"}, grupo="no_previsto"),
    Caso("como va la unidad de Plastics", "resumen_unidad", {"unit_code": "U-1060"}, grupo="no_previsto"),
    Caso(
        "quien esta peor, 104823 o 110455",
        "comparar_proveedores",
        {"sujetos": (104823, 110455)},
        grupo="no_previsto",
    ),
    # --- sondeo de limites (9) ----------------------------------------------
    # Mensajes con los que se busco deliberadamente el borde del motor: erratas,
    # abreviaturas de chat, preguntas en plural y capacidades que no existen. Se dejan
    # en el set aunque algunos fallen: el reporte los analiza en la seccion 4.
    Caso(
        "necesito el reporte de calidad del provedor 104823",
        "consultar_metrico",
        {"sujeto": 104823, "metrico": "quality"},
        grupo="sondeo",
    ),
    Caso("xq esta en rojo el 104823", "consultar_proveedor", {"sujeto": 104823}, grupo="sondeo"),
    Caso(
        "el 104823 tiene problemas de entrega?",
        "consultar_metrico",
        {"sujeto": 104823, "metrico": "delivery"},
        grupo="sondeo",
    ),
    Caso("hay riesgo en mi base de proveedores?", "listar_alto_riesgo", grupo="sondeo"),
    Caso("dame el top de proveedores", "ranking_desempeno", grupo="sondeo"),
    Caso("104823", "consultar_proveedor", {"sujeto": 104823}, grupo="sondeo"),
    Caso(
        "cuanto perderia si 104823 falla",
        "consultar_spend",
        {"sujeto": 104823},
        grupo="sondeo",
        nota=(
            "Causa: «perderia» y «falla» no estan en el catalogo y la pregunta no nombra "
            "spend ni gasto, asi que no hay nada que puntuar. El ajuste por proveedor sin "
            "metrico deja 0.35, debajo del umbral. Es el comportamiento correcto de un "
            "motor por reglas: preferir el fallback orientado a adivinar la intencion."
        ),
    ),
    Caso(
        "cuales proveedores debo auditar primero",
        "listar_alto_riesgo",
        grupo="sondeo",
        nota=(
            "Causa: «auditar» pertenece al vocabulario de accion y gana recomendar_accion, "
            "que exige un proveedor y acaba preguntando por uno aunque la pregunta sea en "
            "plural. El motor no distingue singular de plural porque el stemmer unifica "
            "«proveedor» y «proveedores» (hallazgo de la Fase 2)."
        ),
    ),
    Caso(
        "cuantos proveedores hay en total",
        "fallback",
        grupo="sondeo",
        nota=(
            "Causa: contar proveedores no es una de las 12 intenciones. Se etiqueto como "
            "fallback porque es la respuesta honesta ante una capacidad inexistente, pero "
            "el mensaje se parece a «dame el proveedor» y termina preguntando cual. "
            "Capacidad candidata para el Avance 02."
        ),
    ),
    # --- fuera de dominio: deben caer en fallback (4) -----------------------
    Caso("cuanto cuesta el flete a Monterrey", "fallback", grupo="fuera_de_dominio"),
    Caso("necesito una pizza grande", "fallback", grupo="fuera_de_dominio"),
    Caso("donde queda la oficina de compras", "fallback", grupo="fuera_de_dominio"),
    Caso("cual es el clima de hoy en Saltillo", "fallback", grupo="fuera_de_dominio"),
)


# ---------------------------------------------------------------------------
# Las 10 conversaciones de la demo (seccion 10.1)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Conversacion:
    """Una conversacion de la demo, con lo que debe cumplir para contar como exito."""

    titulo: str
    mensajes: tuple[str, ...]
    intenciones: tuple[str, ...]
    #: Texto que debe aparecer en la respuesta del turno indicado (indice, subcadena).
    contenido: tuple[tuple[int, str], ...] = ()


CONVERSACIONES: tuple[Conversacion, ...] = (
    Conversacion(
        "01 Alta y descubrimiento de capacidades",
        ("hola", "que puedes hacer", "gracias"),
        ("saludo", "ayuda", "despedida"),
        ((0, "asistente de Supplier Risk"), (1, "Comparar dos proveedores")),
    ),
    Conversacion(
        "02 Ficha de proveedor por numero y desglose",
        ("dame el proveedor 104823", "y el desglose de quality?"),
        ("consultar_proveedor", "consultar_metrico"),
        ((0, "ACME Components S.A."), (0, "Risk flag: Alto"), (1, "PPM de defectos")),
    ),
    Conversacion(
        "03 Ficha de proveedor por nombre",
        ("informacion de ACME Components", "gracias"),
        ("consultar_proveedor", "despedida"),
        ((0, "104823"), (1, "Proveedores revisados")),
    ),
    Conversacion(
        "04 Por que esta en rojo y como se calcula",
        ("por que bajo el quality de 104823", "como se calcula el quality"),
        ("consultar_metrico", "explicar_metrico"),
        ((0, "Lo que más arrastra el score"), (1, "45% PPM de defectos")),
    ),
    Conversacion(
        "05 Top 5 de alto riesgo",
        ("top 5 de alto riesgo",),
        ("listar_alto_riesgo",),
        ((0, "risk flag Alto"),),
    ),
    Conversacion(
        "06 Alto riesgo por unidad y ranking",
        ("proveedores en alto riesgo en Electronics", "y los 3 peores por desempeno?"),
        ("listar_alto_riesgo", "ranking_desempeno"),
        ((0, "U-1010 Electronics"), (1, "ámbito heredado")),
    ),
    Conversacion(
        "07 Spend en riesgo y resumen de unidad",
        ("cuanto spend esta en riesgo en Metals", "dame el resumen de esa unidad"),
        ("consultar_spend", "resumen_unidad"),
        ((0, "En riesgo alto"), (1, "Distribución de riesgo")),
    ),
    Conversacion(
        "08 Comparar dos proveedores",
        ("compara 104823 con 110455",),
        ("comparar_proveedores",),
        ((0, "Veredicto"), (0, "Prioridad")),
    ),
    Conversacion(
        "09 Accion recomendada para dos proveedores",
        ("que hago con el proveedor 104823", "y con 110455?"),
        ("recomendar_accion", "recomendar_accion"),
        ((0, "CRÍTICA"), (1, "ALTA"), (1, "decisión final es del analista")),
    ),
    Conversacion(
        "10 Fuera de dominio y recuperacion",
        ("cuanto cuesta el flete a Monterrey", "ok, spend en riesgo de Logistics"),
        ("fallback", "consultar_spend"),
        ((0, "No logré interpretar"), (1, "U-1040 Logistics")),
    ),
)


# ---------------------------------------------------------------------------
# Resultados
# ---------------------------------------------------------------------------


@dataclass
class ResultadoCaso:
    """Lo que paso con un caso etiquetado."""

    caso: Caso
    obtenida: str
    score: float
    ms: float
    entidades: Entidades
    entidades_ok: int = 0
    entidades_total: int = 0
    entidades_mal: tuple[str, ...] = ()

    @property
    def acierto(self) -> bool:
        return self.obtenida == self.caso.intencion


def _valor_obtenido(entidades: Entidades, clave: str) -> object:
    if clave == "sujeto":
        return entidades.sujeto
    if clave == "sujetos":
        return tuple(entidades.sujetos[:2])
    return getattr(entidades, clave, None)


def evaluar_casos(casos: tuple[Caso, ...] = CASOS, bot: Chatbot | None = None) -> list[ResultadoCaso]:
    """Corre el set etiquetado. Cada caso arranca con una sesion limpia."""
    resultados: list[ResultadoCaso] = []
    bot = bot if bot is not None else Chatbot()
    for caso in casos:
        bot.reiniciar()
        for previo in caso.contexto:
            bot.responder(previo)

        inicio = time.perf_counter()
        respuesta = bot.responder(caso.mensaje)
        ms = (time.perf_counter() - inicio) * 1000

        mal: list[str] = []
        correctas = 0
        for clave, esperado in caso.entidades.items():
            if _valor_obtenido(respuesta.entidades, clave) == esperado:
                correctas += 1
            else:
                mal.append(f"{clave}={_valor_obtenido(respuesta.entidades, clave)!r} (esperado {esperado!r})")

        resultados.append(
            ResultadoCaso(
                caso=caso,
                obtenida=respuesta.intencion,
                score=respuesta.score,
                ms=ms,
                entidades=respuesta.entidades,
                entidades_ok=correctas,
                entidades_total=len(caso.entidades),
                entidades_mal=tuple(mal),
            )
        )
    return resultados


@dataclass
class ResultadoConversacion:
    """Si una conversacion de la demo resolvio su objetivo."""

    conversacion: Conversacion
    intenciones: tuple[str, ...]
    fallos: tuple[str, ...]
    ms: tuple[float, ...]

    @property
    def exito(self) -> bool:
        return not self.fallos


def evaluar_conversaciones(
    conversaciones: tuple[Conversacion, ...] = CONVERSACIONES,
) -> list[ResultadoConversacion]:
    """Corre las 10 conversaciones y verifica intenciones y contenido clave."""
    salida: list[ResultadoConversacion] = []
    bot = Chatbot()
    for conversacion in conversaciones:
        bot.reiniciar()
        respuestas = [bot.responder(mensaje) for mensaje in conversacion.mensajes]
        obtenidas = tuple(r.intencion for r in respuestas)

        fallos: list[str] = []
        if obtenidas != conversacion.intenciones:
            fallos.append(
                f"intenciones: esperado {list(conversacion.intenciones)}, obtenido {list(obtenidas)}"
            )
        for indice, subcadena in conversacion.contenido:
            if subcadena not in respuestas[indice].texto:
                fallos.append(f"turno {indice + 1} sin «{subcadena}»")

        salida.append(
            ResultadoConversacion(
                conversacion=conversacion,
                intenciones=obtenidas,
                fallos=tuple(fallos),
                ms=tuple(r.ms for r in respuestas),
            )
        )
    return salida


# ---------------------------------------------------------------------------
# Metricas
# ---------------------------------------------------------------------------

#: Etiquetas posibles en la matriz de confusion: las 12 intenciones mas el fallback.
ETIQUETAS: tuple[str, ...] = ORDEN_INTENCIONES + ("fallback",)


def matriz_confusion(resultados: list[ResultadoCaso]) -> dict[str, dict[str, int]]:
    """Matriz esperado x obtenido. Es la evidencia de que intenciones se confunden."""
    matriz = {real: {pred: 0 for pred in ETIQUETAS} for real in ETIQUETAS}
    for resultado in resultados:
        matriz[resultado.caso.intencion][resultado.obtenida] += 1
    return matriz


@dataclass
class Metricas:
    """Las cinco metricas de la seccion 10.2, mas el detalle por intencion."""

    total: int
    aciertos: int
    precision_intencion: float
    por_intencion: dict[str, dict[str, float]]
    matriz: dict[str, dict[str, int]]
    entidades_ok: int
    entidades_total: int
    precision_entidades: float
    fallback_dominio: int
    fallback_correcto: int
    casos_dominio: int
    casos_fuera: int
    tasa_fallback_dominio: float
    ms_media: float
    ms_maximo: float
    conversaciones_exitosas: int
    conversaciones_total: int
    #: grupo -> (aciertos, casos). Separa cobertura del vocabulario propio de
    #: generalizacion a fraseo no previsto.
    por_grupo: dict[str, tuple[int, int]] = field(default_factory=dict)

    @property
    def exito_tarea(self) -> float:
        return self.conversaciones_exitosas / self.conversaciones_total


def calcular(
    resultados: list[ResultadoCaso],
    conversaciones: list[ResultadoConversacion],
) -> Metricas:
    """Calcula las metricas a partir de los resultados crudos."""
    total = len(resultados)
    aciertos = sum(1 for r in resultados if r.acierto)
    matriz = matriz_confusion(resultados)

    por_intencion: dict[str, dict[str, float]] = {}
    for etiqueta in ETIQUETAS:
        esperados = sum(matriz[etiqueta].values())
        predichos = sum(matriz[real][etiqueta] for real in ETIQUETAS)
        correctos = matriz[etiqueta][etiqueta]
        if not esperados and not predichos:
            continue
        por_intencion[etiqueta] = {
            "casos": esperados,
            "recall": correctos / esperados if esperados else 0.0,
            "precision": correctos / predichos if predichos else 0.0,
        }

    entidades_ok = sum(r.entidades_ok for r in resultados)
    entidades_total = sum(r.entidades_total for r in resultados)

    dominio = [r for r in resultados if r.caso.intencion != "fallback"]
    fuera = [r for r in resultados if r.caso.intencion == "fallback"]
    fallback_dominio = sum(1 for r in dominio if r.obtenida == "fallback")
    fallback_correcto = sum(1 for r in fuera if r.obtenida == "fallback")

    tiempos = [r.ms for r in resultados]

    por_grupo: dict[str, tuple[int, int]] = {}
    for resultado in resultados:
        aciertos_grupo, casos_grupo = por_grupo.get(resultado.caso.grupo, (0, 0))
        por_grupo[resultado.caso.grupo] = (
            aciertos_grupo + int(resultado.acierto),
            casos_grupo + 1,
        )

    return Metricas(
        total=total,
        aciertos=aciertos,
        precision_intencion=aciertos / total,
        por_intencion=por_intencion,
        matriz=matriz,
        entidades_ok=entidades_ok,
        entidades_total=entidades_total,
        precision_entidades=entidades_ok / entidades_total if entidades_total else 0.0,
        fallback_dominio=fallback_dominio,
        fallback_correcto=fallback_correcto,
        casos_dominio=len(dominio),
        casos_fuera=len(fuera),
        tasa_fallback_dominio=fallback_dominio / len(dominio) if dominio else 0.0,
        ms_media=sum(tiempos) / len(tiempos),
        ms_maximo=max(tiempos),
        conversaciones_exitosas=sum(1 for c in conversaciones if c.exito),
        conversaciones_total=len(conversaciones),
        por_grupo=por_grupo,
    )


# ---------------------------------------------------------------------------
# Reporte
# ---------------------------------------------------------------------------

_ABREVIATURAS = {
    "saludo": "salu",
    "ayuda": "ayud",
    "despedida": "desp",
    "explicar_metrico": "expM",
    "comparar_proveedores": "comp",
    "recomendar_accion": "acci",
    "consultar_metrico": "conM",
    "consultar_proveedor": "conP",
    "resumen_unidad": "resU",
    "listar_alto_riesgo": "lisR",
    "ranking_desempeno": "rank",
    "consultar_spend": "spnd",
    "fallback": "FBCK",
}


def _tabla_confusion(matriz: dict[str, dict[str, int]]) -> str:
    """Matriz de confusion en texto, con las columnas abreviadas."""
    presentes = [e for e in ETIQUETAS if sum(matriz[e].values()) or any(matriz[r][e] for r in ETIQUETAS)]
    encabezado = "  real \\ obtenido  " + "".join(f"{_ABREVIATURAS[e]:>6}" for e in presentes)
    lineas = [encabezado, "  " + "-" * (len(encabezado) - 2)]
    for real in presentes:
        celdas = "".join(
            (f"{matriz[real][pred]:>6}" if matriz[real][pred] else f"{'.':>6}") for pred in presentes
        )
        lineas.append(f"  {_ABREVIATURAS[real]:<17}{celdas}")
    lineas.append("")
    lineas.append("  Abreviaturas: " + ", ".join(f"{v}={k}" for k, v in _ABREVIATURAS.items()))
    return "\n".join(lineas)


def _envolver(texto: str, ancho: int) -> list[str]:
    """Parte un parrafo en lineas, sin dependencias externas."""
    lineas: list[str] = []
    actual = ""
    for palabra in texto.split():
        if len(actual) + len(palabra) + 1 > ancho:
            lineas.append(actual)
            actual = palabra
        else:
            actual = f"{actual} {palabra}".strip()
    if actual:
        lineas.append(actual)
    return lineas


def _marca(valor: float, meta: float, mayor_es_mejor: bool = True) -> str:
    cumple = valor >= meta if mayor_es_mejor else valor <= meta
    return "cumple" if cumple else "NO cumple"


def reporte(
    resultados: list[ResultadoCaso] | None = None,
    conversaciones: list[ResultadoConversacion] | None = None,
) -> str:
    """Genera el reporte completo de evaluacion."""
    resultados = evaluar_casos() if resultados is None else resultados
    conversaciones = evaluar_conversaciones() if conversaciones is None else conversaciones
    m = calcular(resultados, conversaciones)

    lineas = [
        "=" * 78,
        "EVALUACION DEL CHATBOT DE SUPPLIER RISK — Avance 01",
        "=" * 78,
        "",
        f"Set etiquetado: {m.total} mensajes "
        f"({m.casos_dominio} de dominio, {m.casos_fuera} fuera de dominio)",
        f"Conversaciones de la demo: {m.conversaciones_total}",
        "",
        "-" * 78,
        "1. METRICAS DE LA SECCION 10.2",
        "-" * 78,
        "",
        f"  Precision de intencion   {m.precision_intencion:>7.1%}   "
        f"(meta >= {METAS['precision_intencion']:.0%})   "
        f"{_marca(m.precision_intencion, METAS['precision_intencion'])}"
        f"   [{m.aciertos}/{m.total}]",
        f"  Tasa de fallback         {m.tasa_fallback_dominio:>7.1%}   "
        f"(meta <= {METAS['tasa_fallback_dominio']:.0%})   "
        f"{_marca(m.tasa_fallback_dominio, METAS['tasa_fallback_dominio'], False)}"
        f"   [{m.fallback_dominio}/{m.casos_dominio} de dominio]",
        f"  Exito de tarea           {m.exito_tarea:>7.1%}   "
        f"(meta >= {METAS['exito_tarea']:.0%})   "
        f"{_marca(m.exito_tarea, METAS['exito_tarea'])}"
        f"   [{m.conversaciones_exitosas}/{m.conversaciones_total} conversaciones]",
        f"  Precision de entidades   {m.precision_entidades:>7.1%}   "
        f"(meta >= {METAS['precision_entidades']:.0%})   "
        f"{_marca(m.precision_entidades, METAS['precision_entidades'])}"
        f"   [{m.entidades_ok}/{m.entidades_total}]",
        f"  Tiempo por mensaje       {m.ms_media:>7.1f}ms (meta < {METAS['ms_por_mensaje']:.0f}ms)   "
        f"{_marca(m.ms_media, METAS['ms_por_mensaje'], False)}"
        f"   [maximo {m.ms_maximo:.1f}ms]",
        "",
        f"  Fallback correcto: {m.fallback_correcto} de los {m.casos_fuera} mensajes cuya "
        f"etiqueta esperada es fallback",
        "",
        "-" * 78,
        "2. PRECISION POR GRUPO DEL SET",
        "-" * 78,
        "",
        f"  {'Grupo':<20}{'aciertos':>10}{'casos':>7}{'precision':>11}",
    ]
    _GLOSA_GRUPO = {
        "canonico": "2 por intencion, con el fraseo del catalogo",
        "coloquial": "fraseo alterno o coloquial",
        "seguimiento": "solo se entienden con el turno anterior",
        "no_previsto": "escritos sin mirar el catalogo",
        "sondeo": "borde del motor: erratas, plurales, capacidades inexistentes",
        "fuera_de_dominio": "deben caer en fallback",
    }
    for grupo, (ok, casos) in m.por_grupo.items():
        lineas.append(f"  {grupo:<20}{ok:>10}{casos:>7}{ok / casos:>11.0%}")
    lineas += [
        "",
    ] + [f"  {g}: {t}" for g, t in _GLOSA_GRUPO.items() if g in m.por_grupo] + [
        "",
        "-" * 78,
        "3. DETALLE POR INTENCION",
        "-" * 78,
        "",
        f"  {'Intencion':<24}{'casos':>6}{'recall':>9}{'precision':>11}",
    ]
    for etiqueta, datos in m.por_intencion.items():
        lineas.append(
            f"  {etiqueta:<24}{int(datos['casos']):>6}{datos['recall']:>9.0%}{datos['precision']:>11.0%}"
        )
    lineas += [
        "",
        "  recall    = de los mensajes etiquetados con esa intencion, cuantos se acertaron",
        "  precision = de los mensajes clasificados con esa intencion, cuantos correspondian",
        "",
        "-" * 78,
        "4. MATRIZ DE CONFUSION",
        "-" * 78,
        "",
        _tabla_confusion(m.matriz),
        "",
        "-" * 78,
        "5. ERRORES DE CLASIFICACION",
        "-" * 78,
        "",
    ]
    errores = [r for r in resultados if not r.acierto]
    if errores:
        for r in errores:
            lineas.append(
                f"  «{r.caso.mensaje}»\n"
                f"      esperado {r.caso.intencion} · obtenido {r.obtenida} (score {r.score:.2f})"
            )
            if r.caso.nota:
                for linea in _envolver(r.caso.nota, 68):
                    lineas.append(f"      {linea}")
            lineas.append("")
    else:
        lineas.append("  Ninguno.")

    lineas += ["", "-" * 78, "6. ERRORES DE ENTIDADES", "-" * 78, ""]
    fallos_entidad = [r for r in resultados if r.entidades_mal]
    if fallos_entidad:
        for r in fallos_entidad:
            lineas.append(f"  «{r.caso.mensaje}»: " + "; ".join(r.entidades_mal))
    else:
        lineas.append("  Ninguno.")

    lineas += ["", "-" * 78, "7. CONVERSACIONES DE LA DEMO", "-" * 78, ""]
    for c in conversaciones:
        estado = "OK   " if c.exito else "FALLA"
        promedio = sum(c.ms) / len(c.ms)
        lineas.append(
            f"  {estado} {c.conversacion.titulo:<48}"
            f"{len(c.conversacion.mensajes)} turnos · {promedio:.1f} ms/turno"
        )
        for fallo in c.fallos:
            lineas.append(f"        {fallo}")

    lineas += [
        "",
        "-" * 78,
        f"Resumen: {m.aciertos}/{m.total} intenciones correctas · "
        f"{m.entidades_ok}/{m.entidades_total} entidades correctas · "
        f"{m.conversaciones_exitosas}/{m.conversaciones_total} conversaciones exitosas",
        "=" * 78,
    ]
    return "\n".join(lineas)


def transcripciones(conversaciones: tuple[Conversacion, ...] = CONVERSACIONES) -> str:
    """Transcripcion completa de las 10 conversaciones, para `evidencias/`."""
    bot = Chatbot()
    bloques = [
        "TRANSCRIPCIONES DE LAS 10 CONVERSACIONES DE PRUEBA",
        "Avance 01 — Asistente de Supplier Risk Management",
        f"Dataset: suppliers_risk_sample.csv · {bot.kb.total_proveedores} proveedores · "
        f"evaluacion {bot.kb.fecha_evaluacion}",
        "",
    ]
    for conversacion in conversaciones:
        bloques.append(bot.transcribir(list(conversacion.mensajes), conversacion.titulo))
    return "\n".join(bloques)


def run(guardar: bool = False) -> Metricas:
    """Ejecuta la evaluacion, imprime el reporte y lo devuelve.

    Con `guardar=True` escribe el reporte y las transcripciones en `evidencias/`.
    """
    resultados = evaluar_casos()
    conversaciones = evaluar_conversaciones()
    texto = reporte(resultados, conversaciones)
    print(texto)

    if guardar:
        from src.knowledge_base import RAIZ

        carpeta = RAIZ / "evidencias"
        carpeta.mkdir(exist_ok=True)
        (carpeta / "metricas-evaluacion.txt").write_text(texto + "\n", encoding="utf-8")
        (carpeta / "transcripciones.txt").write_text(transcripciones() + "\n", encoding="utf-8")
        bot = Chatbot()
        for indice, conversacion in enumerate(CONVERSACIONES, start=1):
            (carpeta / f"conversacion-{indice:02d}.txt").write_text(
                bot.transcribir(list(conversacion.mensajes), conversacion.titulo) + "\n",
                encoding="utf-8",
            )
        print()
        print(f"Evidencias escritas en {carpeta}")

    return calcular(resultados, conversaciones)


if __name__ == "__main__":  # pragma: no cover
    run(guardar=True)
