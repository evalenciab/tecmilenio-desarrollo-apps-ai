"""Base de conocimiento del asistente: datos de proveedores + definiciones de dominio.

Esta capa devuelve **datos**, no prosa. El formato de las respuestas conversacionales
es responsabilidad de las plantillas en `src/intents.py` (Fase 3). Aqui solo se
consulta, se agrega y se valida.

Dos fuentes:

* `data/suppliers_risk_sample.csv`      -> metricos y desglose por proveedor
* `data/metric_definitions.json`        -> que significa cada metrico y que hacer

Los numeros de las formulas (pesos, metas, umbrales) no se leen del JSON: vienen de
`src.rules`, que es la fuente unica de verdad. `validar()` comprueba que las tres
piezas sigan siendo consistentes entre si.

Referencia: `.agents/specs/avance-01-supplier-risk-assistant.md`, secciones 7 y 8.
"""

from __future__ import annotations

import difflib
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src import rules
from src.nlp_pipeline import normalizar

#: Mapeo de la clave canonica de cada metrico a su columna en el CSV. Unica fuente de
#: este mapeo: lo consumen las consultas de agregacion y el generador de respuestas.
COLUMNA_METRICO: dict[str, str] = {
    "quality": "quality_score",
    "delivery": "delivery_score",
    "financial": "financial_score",
    "overall": "overall_performance",
    "spend": "spend_usd",
}

RAIZ = Path(__file__).resolve().parent.parent
CSV_DEFAULT = RAIZ / "data" / "suppliers_risk_sample.csv"
DEFINICIONES_DEFAULT = RAIZ / "data" / "metric_definitions.json"


class ProveedorNoEncontrado(LookupError):
    """El numero de proveedor solicitado no existe en el dataset."""


class UnidadNoEncontrada(LookupError):
    """La unidad de negocio solicitada no existe en el dataset."""


@dataclass(frozen=True)
class CampoDesglose:
    """Un renglon del desglose de un metrico, listo para presentar."""

    etiqueta: str
    valor: float
    meta_texto: str
    cumple_meta: bool
    peso: float
    aporte: float  # puntos que este componente aporta al score final
    puntos_posibles: float  # maximo que podria aportar si estuviera perfecto

    @property
    def puntos_perdidos(self) -> float:
        """Puntos que este componente le quita al score por no estar en 100.

        Es la medida correcta de "que arrastra el score": un componente mediocre con
        peso alto dana mas que uno malo con peso bajo.
        """
        return round(self.puntos_posibles - self.aporte, 1)


@dataclass(frozen=True)
class Candidato:
    """Coincidencia de busqueda por nombre."""

    supplier_number: int
    supplier_name: str
    similitud: float


class BaseConocimiento:
    """Acceso de consulta al dataset de proveedores y a las definiciones de dominio."""

    def __init__(
        self,
        csv: str | Path = CSV_DEFAULT,
        definiciones: str | Path = DEFINICIONES_DEFAULT,
    ) -> None:
        self.df = pd.read_csv(csv)
        with open(definiciones, encoding="utf-8") as fh:
            self.definiciones = json.load(fh)
        self._nombres_normalizados = {
            normalizar(nombre): int(numero)
            for nombre, numero in zip(self.df["supplier_name"], self.df["supplier_number"])
        }

    # ------------------------------------------------------------------
    # Metadatos
    # ------------------------------------------------------------------

    @property
    def fecha_evaluacion(self) -> str:
        """Fecha del ciclo de evaluacion del dataset, para citar como fuente."""
        return str(self.df["fecha_evaluacion"].iloc[0])

    @property
    def total_proveedores(self) -> int:
        return len(self.df)

    @property
    def spend_total(self) -> float:
        return float(self.df["spend_usd"].sum())

    def unidades(self) -> list[tuple[str, str]]:
        """Lista de (unit_code, unit_name) ordenada por codigo."""
        pares = self.df[["unit_code", "unit_name"]].drop_duplicates().sort_values("unit_code")
        return [(str(c), str(n)) for c, n in pares.itertuples(index=False)]

    def resolver_unidad(self, texto: str) -> str | None:
        """Resuelve un codigo ("U-1010") o nombre ("Electronics") a su unit_code."""
        objetivo = normalizar(texto)
        for codigo, nombre in self.unidades():
            if objetivo in (normalizar(codigo), normalizar(nombre)):
                return codigo
        return None

    # ------------------------------------------------------------------
    # Proveedor individual
    # ------------------------------------------------------------------

    def proveedor(self, supplier_number: int) -> pd.Series:
        """Devuelve la fila completa de un proveedor.

        Raises:
            ProveedorNoEncontrado: si el numero no existe.
        """
        fila = self.df.loc[self.df["supplier_number"] == int(supplier_number)]
        if fila.empty:
            raise ProveedorNoEncontrado(str(supplier_number))
        return fila.iloc[0]

    def existe(self, supplier_number: int) -> bool:
        return bool((self.df["supplier_number"] == int(supplier_number)).any())

    def buscar_por_nombre(self, texto: str, limite: int = 3) -> list[Candidato]:
        """Busca proveedores por nombre con coincidencia parcial y difusa.

        Primero intenta subcadena (escribir "acme" debe encontrar "ACME Components S.A.");
        si no hay, recurre a similitud difusa para tolerar variaciones de escritura.
        """
        objetivo = normalizar(texto)
        if not objetivo:
            return []

        por_subcadena = [
            Candidato(numero, self.proveedor(numero)["supplier_name"], 1.0)
            for nombre, numero in self._nombres_normalizados.items()
            if objetivo in nombre
        ]
        if por_subcadena:
            return sorted(por_subcadena, key=lambda c: len(c.supplier_name))[:limite]

        cercanos = difflib.get_close_matches(
            objetivo, list(self._nombres_normalizados), n=limite, cutoff=0.6
        )
        resultado = []
        for nombre in cercanos:
            numero = self._nombres_normalizados[nombre]
            similitud = difflib.SequenceMatcher(None, objetivo, nombre).ratio()
            resultado.append(Candidato(numero, self.proveedor(numero)["supplier_name"], round(similitud, 2)))
        return resultado

    def desglose(self, supplier_number: int, metrico: str) -> list[CampoDesglose]:
        """Devuelve los campos que explican como se calculo un metrico.

        Es la consulta que responde "por que este proveedor esta en rojo", el dolor
        central que la tabla original no resuelve.
        """
        fila = self.proveedor(supplier_number)
        if metrico == "overall":
            campos = []
            for nombre_metrico, peso in rules.PESOS_OVERALL.items():
                valor = float(fila[f"{nombre_metrico}_score"])
                piso = rules.RANGO_SALUDABLE[nombre_metrico]
                campos.append(
                    CampoDesglose(
                        etiqueta=self.definiciones["metricos"][nombre_metrico]["nombre"],
                        valor=valor,
                        meta_texto=f"rango saludable >{piso:g}",
                        cumple_meta=valor >= piso,
                        peso=peso,
                        aporte=round(peso * valor, 1),
                        puntos_posibles=round(peso * 100, 1),
                    )
                )
            return campos

        if metrico not in rules.COMPONENTES:
            return []

        campos = []
        for componente in rules.COMPONENTES[metrico]:
            valor = float(fila[componente.campo])
            campos.append(
                CampoDesglose(
                    etiqueta=componente.etiqueta,
                    valor=valor,
                    meta_texto=componente.meta_texto(),
                    cumple_meta=componente.cumple_meta(valor),
                    peso=componente.peso,
                    aporte=round(componente.peso * componente.normalizar(valor), 1),
                    puntos_posibles=round(componente.peso * 100, 1),
                )
            )
        return campos

    def componente_mas_debil(self, supplier_number: int, metrico: str) -> CampoDesglose | None:
        """El componente que mas arrastra el score, medido en puntos perdidos.

        No es el de peor valor relativo, sino el que mas puntos le resta al score: eso
        es lo que el analista necesita para saber donde atacar primero.
        """
        campos = self.desglose(supplier_number, metrico)
        if not campos:
            return None
        return max(campos, key=lambda c: c.puntos_perdidos)

    def prioridad(self, supplier_number: int) -> rules.Prioridad:
        """Prioridad de accion segun la matriz riesgo x spend."""
        fila = self.proveedor(supplier_number)
        return rules.prioridad(str(fila["risk_flag"]), float(fila["spend_usd"]))

    def razones_de_riesgo(self, supplier_number: int) -> list[str]:
        """Umbrales que dispararon el riesgo alto de un proveedor."""
        f = self.proveedor(supplier_number)
        return rules.razones_de_riesgo(
            float(f["quality_score"]),
            float(f["delivery_score"]),
            float(f["financial_score"]),
            float(f["overall_performance"]),
        )

    # ------------------------------------------------------------------
    # Consultas de conjunto
    # ------------------------------------------------------------------

    def _filtrar(self, unit_code: str | None = None, risk_flag: str | None = None) -> pd.DataFrame:
        df = self.df
        if unit_code:
            df = df.loc[df["unit_code"] == unit_code]
            if df.empty:
                raise UnidadNoEncontrada(unit_code)
        if risk_flag:
            df = df.loc[df["risk_flag"] == risk_flag]
        return df

    def alto_riesgo(
        self,
        top_n: int = 5,
        unit_code: str | None = None,
        risk_flag: str = "Alto",
    ) -> pd.DataFrame:
        """Proveedores en riesgo, **ordenados por spend descendente**.

        El orden por spend y no por score es deliberado: diez proveedores en rojo con
        gasto menor importan menos que uno en rojo que concentra millones.
        """
        df = self._filtrar(unit_code, risk_flag)
        return df.sort_values("spend_usd", ascending=False).head(top_n)

    def ranking(
        self,
        top_n: int = 10,
        orden: str = "peor",
        unit_code: str | None = None,
    ) -> pd.DataFrame:
        """Ranking por `overall_performance`. `orden` es "peor" o "mejor"."""
        df = self._filtrar(unit_code)
        ascendente = orden == "peor"
        return df.sort_values("overall_performance", ascending=ascendente).head(top_n)

    def resumen_spend(
        self,
        unit_code: str | None = None,
        risk_flag: str | None = None,
    ) -> dict:
        """Exposicion economica, total o filtrada, con desglose por risk_flag."""
        df = self._filtrar(unit_code, risk_flag)
        total = float(df["spend_usd"].sum())
        por_flag = {
            flag: float(df.loc[df["risk_flag"] == flag, "spend_usd"].sum())
            for flag in ("Alto", "Medio", "Bajo")
        }
        return {
            "proveedores": int(len(df)),
            "spend": total,
            "pct_del_total": round(total / self.spend_total * 100, 1) if self.spend_total else 0.0,
            "spend_por_flag": por_flag,
            "spend_en_riesgo": por_flag["Alto"],
            "pct_en_riesgo": round(por_flag["Alto"] / total * 100, 1) if total else 0.0,
        }

    def resumen_unidad(self, unit_code: str) -> dict:
        """Vista agregada de una unidad de negocio."""
        df = self._filtrar(unit_code)
        conteo = df["risk_flag"].value_counts()
        n = len(df)
        return {
            "unit_code": unit_code,
            "unit_name": str(df["unit_name"].iloc[0]),
            "proveedores": n,
            "promedios": {
                metrico: round(float(df[COLUMNA_METRICO[metrico]].mean()), 1)
                for metrico in ("quality", "delivery", "financial", "overall")
            },
            "conteo_por_flag": {flag: int(conteo.get(flag, 0)) for flag in ("Alto", "Medio", "Bajo")},
            "pct_por_flag": {
                flag: round(int(conteo.get(flag, 0)) / n * 100, 1) for flag in ("Alto", "Medio", "Bajo")
            },
            "spend": float(df["spend_usd"].sum()),
            "spend_en_riesgo": float(df.loc[df["risk_flag"] == "Alto", "spend_usd"].sum()),
            "top_criticos": self.alto_riesgo(3, unit_code=unit_code),
        }

    def comparar(self, numero_a: int, numero_b: int) -> dict:
        """Comparacion metrico por metrico de dos proveedores."""
        a = self.proveedor(numero_a)
        b = self.proveedor(numero_b)
        filas = []
        for metrico in ("quality", "delivery", "financial", "overall"):
            columna = COLUMNA_METRICO[metrico]
            va, vb = float(a[columna]), float(b[columna])
            filas.append(
                {
                    "metrico": metrico,
                    "valor_a": va,
                    "valor_b": vb,
                    "diferencia": round(va - vb, 1),
                    "gana": "a" if va > vb else ("b" if vb > va else "empate"),
                }
            )
        ventajas_a = sum(1 for f in filas if f["gana"] == "a")
        ventajas_b = sum(1 for f in filas if f["gana"] == "b")
        return {
            "a": a,
            "b": b,
            "metricos": filas,
            "ventajas_a": ventajas_a,
            "ventajas_b": ventajas_b,
            "mejor_global": "a" if ventajas_a > ventajas_b else ("b" if ventajas_b > ventajas_a else "empate"),
        }

    # ------------------------------------------------------------------
    # Definiciones de dominio
    # ------------------------------------------------------------------

    def definicion_metrico(self, metrico: str) -> dict | None:
        """Definicion de un metrico, con la formula renderizada desde `src.rules`.

        La prosa viene del JSON; los pesos y metas vienen de rules.py. Asi la
        explicacion de "como se calcula" nunca se desincroniza del calculo real.
        """
        definicion = self.definiciones["metricos"].get(metrico)
        if definicion is None:
            return None

        if metrico == "overall":
            partes = [
                f"{peso:.0%} {self.definiciones['metricos'][m]['nombre']}"
                for m, peso in rules.PESOS_OVERALL.items()
            ]
        else:
            partes = [
                f"{c.peso:.0%} {c.etiqueta} ({c.meta_texto()})" for c in rules.COMPONENTES.get(metrico, ())
            ]

        return {
            **definicion,
            "formula_renderizada": " + ".join(partes) if partes else None,
            "rango_saludable": rules.RANGO_SALUDABLE.get(metrico),
        }

    def definicion_risk_flag(self) -> dict:
        """Definicion del risk_flag con los umbrales reales de `src.rules`."""
        return {
            **self.definiciones["risk_flag"],
            "umbrales_alto": dict(rules.UMBRALES_RIESGO_ALTO),
            "umbral_bajo": rules.UMBRAL_RIESGO_BAJO,
            "spend_material": rules.SPEND_MATERIAL,
        }

    def glosario(self, termino: str | None = None) -> dict | str | None:
        if termino is None:
            return self.definiciones["glosario"]
        objetivo = normalizar(termino)
        for clave, valor in self.definiciones["glosario"].items():
            if normalizar(clave) == objetivo:
                return valor
        return None

    # ------------------------------------------------------------------
    # Validacion de consistencia
    # ------------------------------------------------------------------

    def validar(self) -> list[str]:
        """Comprueba que CSV, definiciones y reglas sigan siendo consistentes.

        Devuelve la lista de problemas encontrados; vacia significa todo en orden.
        Se ejecuta en las pruebas y al inicio del notebook: si alguien cambia un peso
        en rules.py sin regenerar el CSV, el fallo aparece aqui y no en una respuesta
        incorrecta al usuario.
        """
        problemas: list[str] = []

        faltantes = [c for c in self._columnas_esperadas() if c not in self.df.columns]
        if faltantes:
            problemas.append(f"Columnas ausentes en el CSV: {faltantes}")
            return problemas

        if self.df["supplier_number"].duplicated().any():
            problemas.append("Hay supplier_number duplicados")
        if int(self.df.isna().sum().sum()):
            problemas.append("Hay valores nulos en el CSV")

        # Las claves de componentes del JSON deben coincidir con las de rules.py
        for metrico, componentes in rules.COMPONENTES.items():
            esperadas = {c.campo for c in componentes}
            declaradas = set(self.definiciones["metricos"][metrico]["componentes"])
            if esperadas != declaradas:
                problemas.append(
                    f"Componentes de {metrico} desalineados: rules={sorted(esperadas)} "
                    f"json={sorted(declaradas)}"
                )

        # Los scores del CSV deben poder recalcularse desde el desglose
        for fila in self.df.to_dict("records"):
            for metrico in rules.METRICOS_BASE:
                recalculado = rules.score_metrico(metrico, fila)
                if abs(recalculado - fila[f"{metrico}_score"]) > 0.05:
                    problemas.append(
                        f"Proveedor {fila['supplier_number']}: {metrico}_score "
                        f"{fila[f'{metrico}_score']} no coincide con el recalculo {recalculado}"
                    )
            overall = rules.score_overall(
                fila["quality_score"], fila["delivery_score"], fila["financial_score"]
            )
            if abs(overall - fila["overall_performance"]) > 0.05:
                problemas.append(
                    f"Proveedor {fila['supplier_number']}: overall_performance "
                    f"{fila['overall_performance']} no coincide con el recalculo {overall}"
                )
            flag = rules.clasificar_riesgo(
                fila["quality_score"],
                fila["delivery_score"],
                fila["financial_score"],
                fila["overall_performance"],
            )
            if flag != fila["risk_flag"]:
                problemas.append(
                    f"Proveedor {fila['supplier_number']}: risk_flag {fila['risk_flag']} "
                    f"no coincide con la regla ({flag})"
                )
        return problemas

    @staticmethod
    def _columnas_esperadas() -> tuple[str, ...]:
        base = (
            "supplier_number",
            "supplier_name",
            "unit_code",
            "unit_name",
            "quality_score",
            "delivery_score",
            "financial_score",
            "overall_performance",
            "risk_flag",
            "spend_usd",
            "fecha_evaluacion",
        )
        desglose = tuple(c.campo for comps in rules.COMPONENTES.values() for c in comps)
        return base + desglose
