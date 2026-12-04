"""Reglas de negocio del asistente de Supplier Risk Management.

Este modulo es la **fuente unica de verdad** de:

  1. Como se calcula cada metrico a partir de su desglose.
  2. Como se derivan `overall_performance` y `risk_flag`.
  3. Como se prioriza la accion segun la matriz riesgo x spend.

Tanto el generador del dataset (`data/generate_dataset.py`) como el chatbot importan
de aqui. Esto garantiza que la explicacion que da el asistente sobre *como se calculo*
un metrico corresponda exactamente a como fue calculado en los datos.

Referencia: `.agents/specs/avance-01-supplier-risk-assistant.md`, seccion 7.3.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

# ---------------------------------------------------------------------------
# Normalizacion de componentes a escala 0-100
# ---------------------------------------------------------------------------


def _clip100(valor: float) -> float:
    """Acota cualquier componente a la escala 0-100."""
    return max(0.0, min(100.0, float(valor)))


def _score_ppm_defectos(ppm: float) -> float:
    """Partes por millon de defectos. Menor es mejor; 0 ppm = 100, 5000 ppm = 0."""
    return _clip100(100.0 - ppm / 50.0)


def _score_nc_abiertas(nc: float) -> float:
    """No conformidades abiertas. Menor es mejor; cada NC cuesta 8 puntos."""
    return _clip100(100.0 - nc * 8.0)


def _score_auditoria(valor: float) -> float:
    """Score de auditoria de calidad. Ya viene en escala 0-100."""
    return _clip100(valor)


def _score_otd(pct: float) -> float:
    """On-time delivery en porcentaje. Ya viene en escala 0-100."""
    return _clip100(pct)


def _score_lead_time(dias: float) -> float:
    """Lead time en dias. Menor es mejor; 7 dias = 100, 74 dias = 0."""
    return _clip100(100.0 - (dias - 7.0) * 1.5)


def _score_backorders(n: float) -> float:
    """Ordenes en backorder. Menor es mejor; cada backorder cuesta 4 puntos."""
    return _clip100(100.0 - n * 4.0)


def _score_liquidez(ratio: float) -> float:
    """Ratio de liquidez. Mayor es mejor; ratio 2.0 o superior = 100."""
    return _clip100(ratio / 2.0 * 100.0)


def _score_dias_pago(dias: float) -> float:
    """Dias de pago del proveedor a su propia cadena. Menor es mejor; 30 dias = 100."""
    return _clip100(100.0 - (dias - 30.0) * 0.6)


def _score_crediticio(valor: float) -> float:
    """Score crediticio en escala 300-850, normalizado a 0-100."""
    return _clip100((valor - 300.0) / 5.5)


# ---------------------------------------------------------------------------
# Composicion de los metricos
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Componente:
    """Un campo del desglose que alimenta el score de un metrico."""

    campo: str
    etiqueta: str
    peso: float
    meta: float
    direccion: str  # "menor_mejor" | "mayor_mejor"
    unidad: str
    normalizar: Callable[[float], float]

    def cumple_meta(self, valor: float) -> bool:
        if self.direccion == "menor_mejor":
            return valor <= self.meta
        return valor >= self.meta

    def meta_texto(self) -> str:
        """Meta legible, con el mismo operador que usa `cumple_meta`.

        Una meta de cero no se escribe "<0" (seria imposible de cumplir): se escribe
        "meta 0", que es lo que un analista espera leer para NC abiertas o backorders.
        """
        meta = f"{self.meta:g}{self.unidad}"
        if self.meta == 0:
            return f"meta {meta}"
        signo = "<=" if self.direccion == "menor_mejor" else ">="
        return f"meta {signo}{meta}"


COMPONENTES: dict[str, tuple[Componente, ...]] = {
    "quality": (
        Componente("quality_ppm_defectos", "PPM de defectos", 0.45, 500, "menor_mejor", "", _score_ppm_defectos),
        Componente("quality_nc_abiertas", "NC abiertas", 0.25, 0, "menor_mejor", "", _score_nc_abiertas),
        Componente("quality_auditoria_score", "Score de auditoría", 0.30, 80, "mayor_mejor", "", _score_auditoria),
    ),
    "delivery": (
        Componente("delivery_otd_pct", "On-time delivery", 0.50, 95, "mayor_mejor", "%", _score_otd),
        Componente("delivery_lead_time_dias", "Lead time", 0.25, 21, "menor_mejor", " días", _score_lead_time),
        Componente("delivery_backorders", "Backorders", 0.25, 0, "menor_mejor", "", _score_backorders),
    ),
    "financial": (
        Componente("financial_ratio_liquidez", "Ratio de liquidez", 0.35, 1.5, "mayor_mejor", "", _score_liquidez),
        Componente("financial_dias_pago", "Días de pago", 0.20, 45, "menor_mejor", " días", _score_dias_pago),
        Componente("financial_score_crediticio", "Score crediticio", 0.45, 650, "mayor_mejor", "", _score_crediticio),
    ),
}

#: Pesos con los que los tres metricos forman `overall_performance`.
PESOS_OVERALL: dict[str, float] = {"quality": 0.40, "delivery": 0.35, "financial": 0.25}

#: Valor minimo considerado saludable para cada metrico (escala 0-100).
RANGO_SALUDABLE: dict[str, float] = {
    "quality": 70.0,
    "delivery": 85.0,
    "financial": 60.0,
    "overall": 75.0,
}

METRICOS_BASE: tuple[str, ...] = ("quality", "delivery", "financial")


def score_metrico(metrico: str, detalle: dict[str, float]) -> float:
    """Calcula el score 0-100 de un metrico a partir de los campos de su desglose.

    Args:
        metrico: "quality", "delivery" o "financial".
        detalle: diccionario que contiene al menos los campos del desglose.

    Returns:
        Score redondeado a un decimal.
    """
    if metrico not in COMPONENTES:
        raise ValueError(f"Metrico sin desglose definido: {metrico!r}")
    total = sum(c.peso * c.normalizar(detalle[c.campo]) for c in COMPONENTES[metrico])
    return round(total, 1)


def score_overall(quality: float, delivery: float, financial: float) -> float:
    """Calcula `overall_performance` como promedio ponderado de los tres metricos."""
    total = (
        PESOS_OVERALL["quality"] * quality
        + PESOS_OVERALL["delivery"] * delivery
        + PESOS_OVERALL["financial"] * financial
    )
    return round(total, 1)


# ---------------------------------------------------------------------------
# Clasificacion de riesgo
# ---------------------------------------------------------------------------

#: Umbrales que disparan `risk_flag = "Alto"` de forma independiente.
UMBRALES_RIESGO_ALTO: dict[str, float] = {
    "overall": 60.0,
    "financial": 50.0,
    "quality": 55.0,
}

#: Piso de `overall_performance` para considerar riesgo bajo.
UMBRAL_RIESGO_BAJO: float = 75.0


def clasificar_riesgo(quality: float, delivery: float, financial: float, overall: float) -> str:
    """Deriva el `risk_flag` a partir de los cuatro scores.

    Un solo metrico critico basta para marcar riesgo alto: un proveedor puede entregar
    a tiempo y con calidad aceptable, y seguir siendo un riesgo si su situacion
    financiera lo pone en peligro de quiebra.
    """
    if (
        overall < UMBRALES_RIESGO_ALTO["overall"]
        or financial < UMBRALES_RIESGO_ALTO["financial"]
        or quality < UMBRALES_RIESGO_ALTO["quality"]
    ):
        return "Alto"
    if overall >= UMBRAL_RIESGO_BAJO:
        return "Bajo"
    return "Medio"


def razones_de_riesgo(quality: float, delivery: float, financial: float, overall: float) -> list[str]:
    """Enumera que umbral(es) dispararon el riesgo alto. Vacio si no hay riesgo alto."""
    razones: list[str] = []
    if overall < UMBRALES_RIESGO_ALTO["overall"]:
        razones.append(f"overall performance {overall} por debajo de {UMBRALES_RIESGO_ALTO['overall']:g}")
    if financial < UMBRALES_RIESGO_ALTO["financial"]:
        razones.append(f"financial {financial} por debajo de {UMBRALES_RIESGO_ALTO['financial']:g}")
    if quality < UMBRALES_RIESGO_ALTO["quality"]:
        razones.append(f"quality {quality} por debajo de {UMBRALES_RIESGO_ALTO['quality']:g}")
    return razones


# ---------------------------------------------------------------------------
# Matriz riesgo x spend
# ---------------------------------------------------------------------------

#: Spend anual desde el cual un proveedor se considera de exposicion material.
SPEND_MATERIAL: float = 5_000_000.0


@dataclass(frozen=True)
class Prioridad:
    """Resultado de la matriz riesgo x spend."""

    nivel: str
    accion: str
    justificacion: str


def prioridad(risk_flag: str, spend_usd: float) -> Prioridad:
    """Cruza `risk_flag` con `spend_usd` para decidir que tan urgente es actuar.

    El orden importa: diez proveedores en rojo con spend menor pesan menos que uno en
    rojo que concentra millones. Esta es la regla que la tabla actual no expresa.
    """
    material = spend_usd >= SPEND_MATERIAL
    spend_txt = f"USD {spend_usd:,.0f}"
    umbral_txt = f"USD {SPEND_MATERIAL:,.0f}"

    if risk_flag == "Alto" and material:
        return Prioridad(
            "CRÍTICA",
            "Escalar a dirección de Supply Chain y activar plan de contingencia / segunda fuente.",
            f"riesgo alto con spend de {spend_txt}, por encima del umbral material de {umbral_txt}",
        )
    if risk_flag == "Medio" and material:
        return Prioridad(
            "ALTA",
            "Abrir plan de mejora con el proveedor y dar seguimiento mensual.",
            f"riesgo medio pero spend de {spend_txt} hace material cualquier deterioro",
        )
    if risk_flag == "Alto":
        return Prioridad(
            "MEDIA",
            "Programar auditoría y solicitar plan correctivo con fecha compromiso.",
            f"riesgo alto con spend de {spend_txt}, por debajo del umbral material",
        )
    return Prioridad(
        "RUTINARIA",
        "Mantener monitoreo trimestral; sin acción inmediata requerida.",
        f"riesgo {risk_flag.lower()} con spend de {spend_txt}",
    )


def esta_bajo_rango_saludable(metrico: str, valor: float) -> bool:
    """True si el metrico esta por debajo de su rango saludable."""
    piso = RANGO_SALUDABLE.get(metrico)
    return piso is not None and valor < piso
