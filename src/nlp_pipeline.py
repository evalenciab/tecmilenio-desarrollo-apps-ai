"""Pipeline de procesamiento de lenguaje natural con NLTK.

Implementa las etapas 1-4 del pipeline descrito en el Tema 3, seccion 3.2:

    normalizacion -> tokenizacion -> eliminacion de stopwords -> stemming

Las etapas 5 y 6 (vectorizacion y embeddings semanticos) quedan fuera del alcance de
este avance: el clasificador de intenciones es simbolico y compara stems, no vectores.
Se implementan en el Avance 02.

Dos detalles que no son evidentes y que condicionan todo lo demas:

1. **La lista de stopwords de NLTK trae acentos** ("más", "también"), pero
   `normalizar()` los elimina. Si no se normaliza tambien la lista, "mas" nunca
   coincidiria con la stopword "más" y la palabra jamas se filtraria. Por eso
   `stopwords_es()` normaliza el corpus antes de usarlo.

2. **Algunas stopwords invierten el sentido de una consulta** en este dominio:
   "no", "sin", "mas", "menos" y "entre" cambian lo que el usuario pide. Se
   preservan de forma explicita en `PALABRAS_PRESERVADAS`.

Referencia: `.agents/specs/avance-01-supplier-risk-assistant.md`, seccion 9.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache

import nltk
from nltk.stem import SnowballStemmer
from nltk.tokenize import RegexpTokenizer

_NO_ALFANUMERICO = re.compile(r"[^a-z0-9\s]+")
_ESPACIOS = re.compile(r"\s+")

#: Recursos de NLTK que el pipeline intenta usar, con su ruta de verificacion.
RECURSOS: tuple[tuple[str, str], ...] = (
    ("punkt", "tokenizers/punkt"),
    ("punkt_tab", "tokenizers/punkt_tab"),
    ("stopwords", "corpora/stopwords"),
)

#: Palabras que NO se eliminan aunque sean stopwords, porque cambian el sentido.
#:
#: De estas, solo "no", "sin", "mas" y "entre" estan hoy en la lista de NLTK; el resto
#: se declara de forma defensiva por si la lista cambia de version. Cada una tiene un
#: caso concreto en este dominio:
#:
#:   "no"     -> "proveedores que no cumplen la meta"
#:   "sin"    -> "unidades sin proveedores en riesgo"
#:   "mas"    -> "los proveedores con mas spend"
#:   "menos"  -> "quien tiene menos backorders"
#:   "entre"  -> "diferencia entre ACME y Globex"  (intencion comparar_proveedores)
#:   "mayor" / "menor" / "arriba" / "abajo" -> comparaciones contra umbral
PALABRAS_PRESERVADAS: frozenset[str] = frozenset(
    {"no", "sin", "mas", "menos", "mayor", "menor", "arriba", "abajo", "entre"}
)

#: Lista minima de respaldo si el corpus de stopwords de NLTK no esta disponible.
#: No pretende ser exhaustiva: cubre los determinantes y preposiciones que mas
#: ruido introducen en las consultas de este dominio.
STOPWORDS_RESPALDO: frozenset[str] = frozenset(
    """
    a al algo alguna algunas alguno algunos ante antes como con contra cual cuales
    cuando de del desde donde dos e el ella ellas ellos en era eres es esa esas ese
    eso esos esta estan estas este esto estos fue fueron ha hace hacia han hasta hay
    la las le les lo los me mi mis mucho muy nada ni nos nuestra nuestro o os otra
    otras otro otros para pero poco por porque que quien quienes se sea ser si solo
    somos son soy su sus tambien tan tanto te tiene tienen todo todos tu tus un una
    uno unas unos ya yo
    """.split()
)

_IDIOMA = "spanish"


# ---------------------------------------------------------------------------
# Etapa 1 — Normalizacion
# ---------------------------------------------------------------------------


def normalizar(texto: str) -> str:
    """Etapa 1: limpia y estandariza el texto.

    Pasa a minusculas, quita acentos y diacriticos, elimina puntuacion y colapsa
    espacios. El objetivo es que "¿Cuál es el QUALITY de ACME?" y
    "cual es el quality de acme" lleguen identicos al clasificador.

    >>> normalizar("¿Cuál es el QUALITY de ACME Components S.A.?")
    'cual es el quality de acme components s a'
    """
    if not texto:
        return ""
    texto = texto.lower()
    descompuesto = unicodedata.normalize("NFD", texto)
    sin_acentos = "".join(c for c in descompuesto if unicodedata.category(c) != "Mn")
    limpio = _NO_ALFANUMERICO.sub(" ", sin_acentos)
    return _ESPACIOS.sub(" ", limpio).strip()


# ---------------------------------------------------------------------------
# Disponibilidad de recursos NLTK
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def asegurar_recursos(descargar: bool = True) -> dict[str, bool]:
    """Verifica (y si hace falta descarga) los recursos de NLTK que usa el pipeline.

    Nunca lanza excepcion: devuelve un mapa recurso -> disponible. El pipeline degrada
    a alternativas locales si algo falta, para que una falla de red en Google Colab no
    rompa la demo (decision AD-7 del spec).

    Returns:
        Diccionario con la disponibilidad final de cada recurso.
    """
    estado: dict[str, bool] = {}
    for nombre, ruta in RECURSOS:
        try:
            nltk.data.find(ruta)
            estado[nombre] = True
            continue
        except LookupError:
            pass
        if not descargar:
            estado[nombre] = False
            continue
        try:
            nltk.download(nombre, quiet=True)
            nltk.data.find(ruta)
            estado[nombre] = True
        except Exception:  # red caida, sin permisos de escritura, mirror fuera, etc.
            estado[nombre] = False
    return estado


def diagnostico() -> str:
    """Resumen legible del estado del pipeline, para imprimir al inicio del notebook."""
    estado = asegurar_recursos()
    lineas = ["Estado del pipeline NLP:"]
    for nombre, disponible in estado.items():
        lineas.append(f"  {nombre:<12} {'disponible' if disponible else 'NO disponible (se usa respaldo)'}")
    lineas.append(f"  tokenizador  {'punkt (NLTK)' if estado.get('punkt') else 'RegexpTokenizer (respaldo)'}")
    lineas.append(
        f"  stopwords    {len(stopwords_es())} palabras "
        f"({'corpus NLTK' if estado.get('stopwords') else 'lista de respaldo'}, "
        f"{len(PALABRAS_PRESERVADAS)} preservadas)"
    )
    lineas.append(f"  stemmer      SnowballStemmer('{_IDIOMA}')")
    return "\n".join(lineas)


# ---------------------------------------------------------------------------
# Etapa 2 — Tokenizacion
# ---------------------------------------------------------------------------

_tokenizador_respaldo = RegexpTokenizer(r"\w+")


def tokenizar(texto: str) -> list[str]:
    """Etapa 2: divide el texto normalizado en tokens.

    Usa `word_tokenize` de NLTK si `punkt` esta disponible; si no, recurre a un
    `RegexpTokenizer`. Sobre texto ya normalizado ambos coinciden casi siempre, asi
    que el respaldo es seguro: el texto no trae puntuacion que desambiguar.

    Acepta texto crudo o normalizado; normaliza por su cuenta para ser idempotente.

    >>> tokenizar("top 5 de alto riesgo")
    ['top', '5', 'de', 'alto', 'riesgo']
    """
    limpio = normalizar(texto)
    if not limpio:
        return []
    if asegurar_recursos().get("punkt"):
        try:
            return nltk.word_tokenize(limpio, language=_IDIOMA)
        except LookupError:
            pass
    return _tokenizador_respaldo.tokenize(limpio)


# ---------------------------------------------------------------------------
# Etapa 3 — Eliminacion de stopwords
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def stopwords_es() -> frozenset[str]:
    """Conjunto de stopwords **normalizadas**, ya sin las palabras preservadas.

    La normalizacion es imprescindible: el corpus de NLTK trae "más" con acento y el
    texto del usuario llega sin acentos, por lo que sin este paso la palabra nunca se
    filtraria.
    """
    if asegurar_recursos().get("stopwords"):
        try:
            from nltk.corpus import stopwords

            crudas: set[str] = set(stopwords.words(_IDIOMA))
        except (LookupError, OSError):
            crudas = set(STOPWORDS_RESPALDO)
    else:
        crudas = set(STOPWORDS_RESPALDO)

    normalizadas = {normalizar(p) for p in crudas}
    normalizadas.discard("")
    return frozenset(normalizadas - PALABRAS_PRESERVADAS)


def quitar_stopwords(tokens: list[str]) -> list[str]:
    """Etapa 3: elimina las palabras sin carga semantica, preservando las que invierten
    el sentido de la consulta.

    Descarta tambien los tokens de una sola letra que no son digitos: al normalizar,
    "ACME Components S.A." produce el token suelto "s", que es ruido para el
    clasificador. Los digitos de un caracter si se conservan, porque "top 5" los
    necesita.

    >>> quitar_stopwords(["cual", "es", "el", "quality", "de", "acme"])
    ['quality', 'acme']
    >>> quitar_stopwords(["diferencia", "entre", "acme", "y", "globex"])
    ['diferencia', 'entre', 'acme', 'globex']
    >>> quitar_stopwords(["acme", "components", "s", "a"])
    ['acme', 'components']
    >>> quitar_stopwords(["top", "5"])
    ['top', '5']
    """
    vacias = stopwords_es()
    return [
        t
        for t in tokens
        if t not in vacias and (len(t) > 1 or t.isdigit())
    ]


# ---------------------------------------------------------------------------
# Etapa 4 — Stemming
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _stemmer() -> SnowballStemmer:
    """SnowballStemmer en espanol. Es codigo puro: no requiere descargar datos."""
    return SnowballStemmer(_IDIOMA)


def stem(tokens: list[str]) -> list[str]:
    """Etapa 4: reduce cada token a su raiz.

    Unifica variantes morfologicas del mismo concepto, que es lo que permite que el
    diccionario de sinonimos de la Fase 3 se indexe por raiz y no por palabra literal:
    "entrega", "entregas" y "entregar" colapsan a la misma raiz.

    Los numeros pasan sin cambio, de modo que un numero de proveedor sobrevive intacto.

    >>> stem(["entregas", "proveedores", "104823"])
    ['entreg', 'proveedor', '104823']
    """
    s = _stemmer()
    return [s.stem(t) for t in tokens]


# ---------------------------------------------------------------------------
# Pipeline completo
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Procesado:
    """Resultado del pipeline, con la salida de cada etapa conservada.

    Guardar las etapas intermedias no es un lujo: el documento del avance debe mostrar
    como se transforma el mensaje paso a paso (Tema 3, figura 5), y al depurar una
    clasificacion incorrecta lo primero que se revisa es en que etapa se perdio la
    palabra clave.
    """

    original: str
    normalizado: str
    tokens: tuple[str, ...]
    sin_stopwords: tuple[str, ...]
    stems: tuple[str, ...]

    @property
    def conjunto_stems(self) -> frozenset[str]:
        """Stems unicos, que es lo que compara el clasificador de intenciones."""
        return frozenset(self.stems)

    def tabla(self) -> str:
        """Representacion legible de las cuatro etapas, para evidencias y documento."""
        filas = [
            ("Entrada", self.original),
            ("1. Normalizacion", self.normalizado),
            ("2. Tokenizacion", " | ".join(self.tokens)),
            ("3. Sin stopwords", " | ".join(self.sin_stopwords)),
            ("4. Stemming", " | ".join(self.stems)),
        ]
        ancho = max(len(e) for e, _ in filas)
        return "\n".join(f"{etapa:<{ancho}}  {valor}" for etapa, valor in filas)


def procesar(texto: str) -> Procesado:
    """Ejecuta las cuatro etapas y devuelve todas las salidas intermedias.

    El stemmer en espanol no altera los terminos en ingles del dominio ("quality",
    "delivery") porque no coinciden con sufijos del espanol: eso es conveniente, los
    deja estables como claves.

    >>> procesar("¿Cuál es el QUALITY de ACME?").stems
    ('quality', 'acme')
    """
    normalizado = normalizar(texto)
    tokens = tokenizar(normalizado)
    sin_vacias = quitar_stopwords(tokens)
    raices = stem(sin_vacias)
    return Procesado(
        original=texto,
        normalizado=normalizado,
        tokens=tuple(tokens),
        sin_stopwords=tuple(sin_vacias),
        stems=tuple(raices),
    )


def stems_de(texto: str) -> list[str]:
    """Atajo: del texto crudo a la lista de stems. Lo que consume el clasificador."""
    return list(procesar(texto).stems)
