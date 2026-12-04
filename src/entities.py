"""Extraccion de entidades del mensaje del usuario.

Implementa el componente (3) de la arquitectura (`EXTRACTOR DE ENTIDADES`): las siete
entidades del catalogo (`.agents/specs/avance-01-diseno-conversacional.md` seccion 2),
con tres tecnicas distintas segun lo que conviene a cada una:

* **regex** para lo que tiene forma fija: `supplier_number` (6 digitos), `unit_code`
  (`U-1010`) y `top_n` (`top 5`, `los 3 peores`).
* **diccionario indexado por stem** para `metrico`, `risk_flag` y `orden`, porque son
  vocabularios cerrados con muchos sinonimos.
* **resolucion contra el catalogo real** para `supplier_name` y `unit_name`: no se
  "adivina" el nombre, se busca en la base de conocimiento.

El caso dificil es `supplier_name`. Hay que localizar el nombre dentro de una pregunta
en lenguaje natural ("dame la ficha de Globex Metals") sin confundirlo con el andamiaje
de la pregunta ni con una unidad de negocio. La estrategia es:

1. Quitar del mensaje el vocabulario funcional del catalogo de intenciones, las
   stopwords, los numeros y las formas societarias (`S.A.`, `GmbH`, ...).
2. Recorrer los tokens restantes probando los tramos mas largos primero (hasta 4
   tokens) contra `BaseConocimiento.buscar_por_nombre`.
3. Un tramo de una sola palabra que coincide con el nombre de una unidad no se toma
   como proveedor: en el dataset "Metals" es a la vez unidad y parte de muchos nombres.

**Hallazgo relevante para el documento:** los nombres del dataset *no* son unicos por
palabra. "ACME" aparece en 9 proveedores y "Logistics" en 19, igual que en una base real
donde el mismo corporativo tiene varias razones sociales. Por eso el extractor distingue
entre *resuelto* (un solo candidato) y *ambiguo* (varios), y el chatbot pide desambiguar
en vez de elegir por su cuenta. Adivinar aqui seria justo el tipo de respuesta no
verificable que AD-6 trata de evitar.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

from src import intents
from src.knowledge_base import BaseConocimiento, Candidato
from src.nlp_pipeline import normalizar, stems_de, stopwords_es

# ---------------------------------------------------------------------------
# Patrones
# ---------------------------------------------------------------------------

#: Un supplier number son exactamente 6 digitos. Esto lo separa de `top_n` sin
#: ambiguedad posible (un top de 6 digitos no existe).
RE_SUPPLIER_NUMBER = re.compile(r"\b(\d{6})\b")

#: Sobre texto normalizado "U-1010" llega como "u 1010".
RE_UNIT_CODE = re.compile(r"\bu\s*(\d{4})\b")

#: Las tres formas en que se pide un tope. Se exigen 1 o 2 digitos para no capturar
#: nunca un supplier number.
RE_TOP_N = (
    re.compile(r"\btop\s*(\d{1,2})\b"),
    re.compile(r"\b(?:los|las|primeros|primeras|dame)\s+(\d{1,2})\b"),
    re.compile(r"\b(\d{1,2})\s+(?:peores|mejores|mas|proveedores|criticos)\b"),
)

#: Limite del tope pedido. Mas de 25 renglones en una celda de Colab deja de ser util.
TOP_N_MAX = 25

#: Numero maximo de candidatos que se ofrecen al desambiguar un nombre.
MAX_CANDIDATOS = 3

#: Tramo minimo (en caracteres) que se acepta como posible nombre de proveedor. Evita
#: que restos como "ok" disparen una busqueda difusa.
MIN_CARACTERES_NOMBRE = 4

#: Tokens de forma societaria: no distinguen a un proveedor de otro.
FORMAS_SOCIETARIAS: frozenset[str] = frozenset(
    {"s", "a", "sa", "de", "c", "v", "cv", "r", "l", "rl", "p", "i", "sapi", "inc", "gmbh", "ltd", "sas"}
)


# ---------------------------------------------------------------------------
# Diccionarios de dominio
# ---------------------------------------------------------------------------

#: Sinonimos por metrico (seccion 3 del spec conversacional). Se enumeran las formas
#: superficiales porque el stemmer no unifica todas sus variantes (hallazgo de la
#: Fase 2): "financiero"/"financiera" dan raices distintas.
SINONIMOS_METRICO: dict[str, tuple[str, ...]] = {
    "quality": (
        "quality",
        "calidad",
        "qualidad",
        "ppm",
        "defectos",
        "no conformidades",
        "nc",
        "auditoria",
    ),
    "delivery": (
        "delivery",
        "entrega",
        "entregas",
        "otd",
        "on time",
        "puntualidad",
        "lead time",
        "backorder",
        "backorders",
    ),
    "financial": (
        "financial",
        "financiero",
        "financiera",
        "finanzas",
        "credito",
        "crediticio",
        "liquidez",
        "solvencia",
        "dias de pago",
    ),
    "overall": (
        "overall",
        "overall performance",
        "general",
        "desempeno",
        "performance",
        "global",
    ),
    # `risk_flag` no es un metrico con desglose, pero si una entidad que el usuario
    # pide que le expliquen ("que es el risk flag"). Se indexa aqui para que llene el
    # slot de `explicar_metrico`; `consultar_metrico` lo redirige porque no hay
    # desglose que mostrar. No se incluye "riesgo" a secas: convertiria cualquier
    # "alto riesgo" en una peticion de definicion.
    "risk_flag": (
        "risk flag",
        "riskflag",
        "flag de riesgo",
        "bandera de riesgo",
        "nivel de riesgo",
        "semaforo",
    ),
    "spend": (
        "spend",
        "gasto",
        "gastos",
        "compra",
        "compras",
        "monto",
        "facturacion",
        "dinero",
        "exposicion",
    ),
}

#: Formas que nombran un nivel de `risk_flag`. Las inequivocas se aceptan solas; las
#: ambiguas ("alto", "bajo") exigen una palabra de contexto, ver `_RIESGO_CONTEXTO`.
SINONIMOS_RIESGO: dict[str, tuple[tuple[str, bool], ...]] = {
    # (forma, requiere_contexto)
    "Alto": (("alto", True), ("altos", True), ("alta", True), ("high", False), ("rojo", False),
             ("rojos", False), ("critico", False), ("criticos", False)),
    "Medio": (("medio", True), ("medios", True), ("media", True), ("medium", False),
              ("amarillo", False), ("amarillos", False)),
    "Bajo": (("bajo", True), ("bajos", True), ("baja", True), ("low", False), ("verde", False),
             ("verdes", False)),
}

#: Palabras que convierten "alto" en un nivel de riesgo y no en un adjetivo cualquiera.
_RIESGO_CONTEXTO: tuple[str, ...] = ("riesgo", "riesgos", "flag", "nivel", "bandera")

#: Sentido del ranking. Igual que arriba, se listan singular y plural porque el stemmer
#: no unifica "bajo" con "bajos".
SINONIMOS_ORDEN: dict[str, tuple[str, ...]] = {
    "mejor": ("mejor", "mejores", "mas alto", "mas altos", "arriba", "top", "buenos"),
    "peor": ("peor", "peores", "mas bajo", "mas bajos", "abajo", "ultimos", "malos"),
}


def _indice_por_stems(mapa: dict[str, tuple[str, ...]]) -> tuple[tuple[frozenset[str], str, str], ...]:
    """Convierte un diccionario de sinonimos en (stems, clave_canonica, forma).

    Se ordena de mas stems a menos para que "overall performance" gane sobre
    "overall" y "lead time" sobre cualquier coincidencia de una sola palabra.
    """
    entradas = [
        (conjunto, clave, forma)
        for clave, formas in mapa.items()
        for forma in formas
        if (conjunto := frozenset(stems_de(forma)))
    ]
    return tuple(sorted(entradas, key=lambda e: -len(e[0])))


@lru_cache(maxsize=1)
def indice_metricos() -> tuple[tuple[frozenset[str], str, str], ...]:
    return _indice_por_stems(SINONIMOS_METRICO)


@lru_cache(maxsize=1)
def indice_orden() -> tuple[tuple[frozenset[str], str, str], ...]:
    return _indice_por_stems(SINONIMOS_ORDEN)


@lru_cache(maxsize=1)
def indice_riesgo() -> tuple[tuple[frozenset[str], str, str, bool], ...]:
    entradas = [
        (conjunto, flag, forma, requiere)
        for flag, formas in SINONIMOS_RIESGO.items()
        for forma, requiere in formas
        if (conjunto := frozenset(stems_de(forma)))
    ]
    return tuple(sorted(entradas, key=lambda e: -len(e[0])))


@lru_cache(maxsize=1)
def vocabulario_descartable() -> frozenset[str]:
    """Palabras que nunca forman parte de un nombre de proveedor.

    Son el andamiaje de la pregunta: stopwords, vocabulario del catalogo de
    intenciones, sinonimos de metricos, niveles de riesgo, palabras de orden y formas
    societarias.
    """
    palabras: set[str] = set(stopwords_es())
    palabras |= set(intents.vocabulario_funcional())
    palabras |= FORMAS_SOCIETARIAS
    palabras |= set(_RIESGO_CONTEXTO)
    for mapa in (SINONIMOS_METRICO, SINONIMOS_ORDEN):
        for formas in mapa.values():
            for forma in formas:
                palabras.update(normalizar(forma).split())
    for formas in SINONIMOS_RIESGO.values():
        for forma, _ in formas:
            palabras.update(normalizar(forma).split())
    # Verbos y muletillas de pregunta que no estan en el catalogo de frases.
    palabras |= {
        "dime", "dam", "dame", "muestra", "muestrame", "ensename", "necesito", "quiero",
        "sobre", "acerca", "respecto", "favor", "porfa", "ok", "okay", "vale", "bien",
        "numero", "num", "id", "codigo", "nombre", "llamado", "llamada", "cliente",
        "pues", "entonces", "ahora", "tambien", "ademas", "entre",
    }
    return frozenset(palabras)


# ---------------------------------------------------------------------------
# Resultado
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Entidades:
    """Lo que el extractor encontro en un mensaje."""

    texto: str
    normalizado: str
    stems: tuple[str, ...] = ()
    #: Proveedores resueltos (por numero o por nombre), en el orden en que aparecen.
    sujetos: tuple[int, ...] = ()
    #: Numeros de 6 digitos que no existen en el dataset.
    numeros_desconocidos: tuple[int, ...] = ()
    #: Tramo de texto que parecia un nombre pero resolvio a varios proveedores.
    nombre_ambiguo: str | None = None
    candidatos: tuple[Candidato, ...] = ()
    #: Cuantos proveedores contienen el tramo ambiguo (puede ser mayor que candidatos).
    total_candidatos: int = 0
    unit_code: str | None = None
    unidad_desconocida: str | None = None
    metrico: str | None = None
    metricos: tuple[str, ...] = ()
    risk_flag: str | None = None
    top_n: int | None = None
    orden: str | None = None
    #: True si `unit_code` no vino en el mensaje sino del turno anterior.
    ambito_heredado: bool = False
    #: Formas superficiales que originaron cada entidad, para auditoria y evidencias.
    evidencia: dict[str, str] = field(default_factory=dict)

    @property
    def sujeto(self) -> int | None:
        """Primer proveedor identificado, que es el sujeto de la consulta."""
        return self.sujetos[0] if self.sujetos else None

    def tiene(self, nombre: str) -> bool:
        """True si la entidad `nombre` (como la nombran los slots) esta presente.

        >>> e = Entidades("x", "x", sujetos=(104823,))
        >>> e.tiene("supplier_number"), e.tiene("metrico")
        (True, False)
        """
        if nombre in ("supplier_number", "supplier_name", "sujeto"):
            return bool(self.sujetos)
        if nombre == "dos_sujetos":
            return len(self.sujetos) >= 2
        if nombre == "unit":
            return self.unit_code is not None
        return getattr(self, nombre, None) is not None

    def hay_algo(self) -> bool:
        """True si el mensaje aporto al menos una entidad utilizable.

        Es la condicion para intentar una continuacion eliptica ("y con 110455?")
        antes de caer al fallback.
        """
        return bool(
            self.sujetos
            or self.unit_code
            or self.metrico
            or self.risk_flag
            or self.top_n
            or self.orden
            or self.candidatos
        )

    def resumen(self) -> str:
        """Una linea con las entidades encontradas (se usa en las evidencias)."""
        partes = []
        if self.sujetos:
            partes.append("proveedor=" + ",".join(str(s) for s in self.sujetos))
        if self.unit_code:
            partes.append(f"unidad={self.unit_code}")
        if self.metrico:
            partes.append(f"metrico={self.metrico}")
        if self.risk_flag:
            partes.append(f"risk_flag={self.risk_flag}")
        if self.top_n:
            partes.append(f"top_n={self.top_n}")
        if self.orden:
            partes.append(f"orden={self.orden}")
        return " · ".join(partes) if partes else "(sin entidades)"


# ---------------------------------------------------------------------------
# Extractor
# ---------------------------------------------------------------------------


class Extractor:
    """Extrae entidades usando la base de conocimiento como catalogo de validacion."""

    def __init__(self, kb: BaseConocimiento) -> None:
        self.kb = kb
        self._unidades = {normalizar(nombre): codigo for codigo, nombre in kb.unidades()}
        self._codigos = {normalizar(codigo): codigo for codigo, _ in kb.unidades()}

    # -- entidades simples --------------------------------------------------

    def _supplier_numbers(self, normalizado: str) -> tuple[tuple[int, ...], tuple[int, ...]]:
        validos: list[int] = []
        desconocidos: list[int] = []
        for match in RE_SUPPLIER_NUMBER.finditer(normalizado):
            numero = int(match.group(1))
            destino = validos if self.kb.existe(numero) else desconocidos
            if numero not in destino:
                destino.append(numero)
        return tuple(validos), tuple(desconocidos)

    def _top_n(self, normalizado: str) -> int | None:
        for patron in RE_TOP_N:
            match = patron.search(normalizado)
            if match:
                return max(1, min(TOP_N_MAX, int(match.group(1))))
        return None

    def _metrico(self, stems: frozenset[str]) -> tuple[str | None, tuple[str, ...], str | None]:
        encontrados: list[str] = []
        forma_principal: str | None = None
        for conjunto, clave, forma in indice_metricos():
            if conjunto <= stems and clave not in encontrados:
                encontrados.append(clave)
                if forma_principal is None:
                    forma_principal = forma
        return (encontrados[0] if encontrados else None), tuple(encontrados), forma_principal

    def _risk_flag(self, stems: frozenset[str]) -> tuple[str | None, str | None]:
        hay_contexto = any(frozenset(stems_de(p)) <= stems for p in _RIESGO_CONTEXTO)
        for conjunto, flag, forma, requiere_contexto in indice_riesgo():
            if conjunto <= stems and (hay_contexto or not requiere_contexto):
                return flag, forma
        return None, None

    def _orden(self, stems: frozenset[str]) -> tuple[str | None, str | None]:
        for conjunto, clave, forma in indice_orden():
            if conjunto <= stems:
                return clave, forma
        return None, None

    # -- nombres de proveedor ----------------------------------------------

    def _tokens_candidatos(self, normalizado: str) -> list[str]:
        """Tokens que podrian pertenecer a un nombre propio, en orden de aparicion."""
        descartables = vocabulario_descartable()
        return [
            token
            for token in normalizado.split()
            if token not in descartables and not token.isdigit() and len(token) > 1
        ]

    def _es_nombre_de_unidad(self, tramo: str) -> bool:
        return tramo in self._unidades or tramo in self._codigos

    def _resolver_nombres(
        self, normalizado: str
    ) -> tuple[list[int], list[str], str | None, tuple[Candidato, ...], int]:
        """Busca nombres de proveedor en el mensaje, en dos pasadas.

        La primera pasada solo acepta coincidencias por subcadena; la segunda admite
        el match difuso sobre lo que quedo sin consumir. El orden importa: con una
        sola pasada permisiva, "diferencia entre ACME Components y Globex Metals"
        hacia que el tramo completo de cuatro palabras coincidiera difusamente con
        *un* proveedor y se perdiera el segundo, que es justo el que hace falta para
        comparar.

        Devuelve (numeros resueltos, tokens consumidos, tramo ambiguo, candidatos,
        total de candidatos del tramo ambiguo).
        """
        tokens = self._tokens_candidatos(normalizado)
        resueltos: list[int] = []
        consumidos: list[str] = []
        ambiguo: str | None = None
        candidatos: tuple[Candidato, ...] = ()
        total = 0

        for solo_subcadena in (True, False):
            pendientes = [t for t in tokens if t not in consumidos]
            i = 0
            while i < len(pendientes):
                avance = 1
                for largo in range(min(4, len(pendientes) - i), 0, -1):
                    piezas = pendientes[i : i + largo]
                    tramo = " ".join(piezas)
                    if len(tramo) < MIN_CARACTERES_NOMBRE:
                        continue
                    if largo == 1 and self._es_nombre_de_unidad(tramo):
                        # "Metals" es unidad y a la vez aparece en muchos nombres: como
                        # palabra sola se trata siempre como unidad.
                        continue
                    if not solo_subcadena and any(
                        self._es_nombre_de_unidad(pieza) for pieza in piezas
                    ):
                        # En la pasada difusa no se adivina sobre un tramo que contiene
                        # el nombre de una unidad: "el gasto de Services" coincidia
                        # difusamente con un proveedor y se comia la unidad.
                        continue
                    hallados = self.kb.buscar_por_nombre(tramo, limite=50)
                    if solo_subcadena:
                        hallados = [c for c in hallados if c.similitud == 1.0]
                    if not hallados:
                        continue
                    if len(hallados) == 1:
                        numero = hallados[0].supplier_number
                        if numero not in resueltos:
                            resueltos.append(numero)
                        consumidos.extend(piezas)
                        avance = largo
                        break
                    if ambiguo is None:
                        ambiguo = tramo
                        candidatos = tuple(hallados[:MAX_CANDIDATOS])
                        total = len(hallados)
                        consumidos.extend(piezas)
                        avance = largo
                        break
                i += avance
            if ambiguo is not None:
                break

        return resueltos, consumidos, ambiguo, candidatos, total

    # -- unidad -------------------------------------------------------------

    def _unidad(self, normalizado: str, consumidos: list[str]) -> tuple[str | None, str | None, str | None]:
        """Resuelve la unidad a partir de lo que no consumio un nombre de proveedor."""
        match = RE_UNIT_CODE.search(normalizado)
        if match:
            codigo = f"U-{match.group(1)}"
            if codigo in self._codigos.values():
                return codigo, None, codigo
            return None, codigo, None

        restantes = [t for t in normalizado.split() if t not in consumidos]
        for token in restantes:
            if token in self._unidades:
                return self._unidades[token], None, token
        # Mencion explicita de unidad con un nombre que no existe ("unidad Robotica").
        if any(t in ("unidad", "unidades", "division", "planta") for t in normalizado.split()):
            sobrantes = [t for t in self._tokens_candidatos(normalizado) if t not in consumidos]
            if sobrantes:
                return None, " ".join(sobrantes), None
        return None, None, None

    # -- api ---------------------------------------------------------------

    def extraer(self, texto: str) -> Entidades:
        """Extrae las siete entidades de un mensaje.

        >>> from src.knowledge_base import BaseConocimiento
        >>> ex = Extractor(BaseConocimiento())
        >>> e = ex.extraer("por que bajo el quality del proveedor 104823")
        >>> e.sujeto, e.metrico
        (104823, 'quality')
        >>> ex.extraer("top 5 de alto riesgo en Electronics").resumen()
        'unidad=U-1010 · risk_flag=Alto · top_n=5 · orden=mejor'
        >>> ex.extraer("compara 104823 con 110455").sujetos
        (104823, 110455)
        """
        normalizado = normalizar(texto)
        stems = frozenset(stems_de(texto))
        evidencia: dict[str, str] = {}

        numeros, desconocidos = self._supplier_numbers(normalizado)
        if numeros:
            evidencia["supplier_number"] = ", ".join(str(n) for n in numeros)

        por_nombre, consumidos, ambiguo, candidatos, total = self._resolver_nombres(normalizado)
        if por_nombre:
            evidencia["supplier_name"] = " ".join(consumidos)

        # Precedencia: el numero gana sobre el nombre (seccion 2 del spec), pero si se
        # nombran dos proveedores distintos se conservan ambos para `comparar`.
        sujetos = list(numeros) + [n for n in por_nombre if n not in numeros]

        unit_code, unidad_desconocida, evidencia_unidad = self._unidad(normalizado, consumidos)
        if evidencia_unidad:
            evidencia["unit"] = evidencia_unidad

        metrico, metricos, forma_metrico = self._metrico(stems)
        if forma_metrico:
            evidencia["metrico"] = forma_metrico

        risk_flag, forma_riesgo = self._risk_flag(stems)
        if forma_riesgo:
            evidencia["risk_flag"] = forma_riesgo

        top_n = self._top_n(normalizado)
        if top_n:
            evidencia["top_n"] = str(top_n)

        orden, forma_orden = self._orden(stems)
        if forma_orden:
            evidencia["orden"] = forma_orden

        return Entidades(
            texto=texto,
            normalizado=normalizado,
            stems=tuple(stems_de(texto)),
            sujetos=tuple(sujetos),
            numeros_desconocidos=desconocidos,
            nombre_ambiguo=ambiguo,
            candidatos=candidatos,
            total_candidatos=total,
            unit_code=unit_code,
            unidad_desconocida=unidad_desconocida,
            metrico=metrico,
            metricos=metricos,
            risk_flag=risk_flag,
            top_n=top_n,
            orden=orden,
            evidencia=evidencia,
        )
