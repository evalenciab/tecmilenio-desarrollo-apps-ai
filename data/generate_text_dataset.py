"""Genera el conjunto de datos textual para entrenar el clasificador de intenciones.

Cada intencion tiene ~20 *plantillas* escritas a mano (fraseos distintos, con registro
formal, coloquial, telegrafico y mezcla espanol-ingles, como escribe un analista real).
Las plantillas con huecos {prov}, {metrico}, {unidad}, {n} se instancian con entidades
tomadas del dataset de proveedores (semilla fija -> reproducible).

IMPORTANTE (fuga de datos, Tema 8 §8.4): una plantilla instanciada 3 veces produce 3
mensajes casi identicos. Si unos cayeran en entrenamiento y otros en prueba, las metricas
serian optimistas. Por eso cada fila lleva `plantilla_id` y `src/text_classifier.py`
divide por plantilla (GroupShuffleSplit): ninguna plantilla aparece en ambos lados.

Uso:  python data/generate_text_dataset.py   ->  data/intenciones_dataset.csv
"""
from __future__ import annotations

import random
from pathlib import Path

import pandas as pd

SEMILLA = 42
RAIZ = Path(__file__).resolve().parent

PLANTILLAS: dict[str, list[str]] = {
    "saludo": [
        "hola", "buenos días", "buenas tardes", "buenas noches", "qué tal",
        "hola, ¿cómo estás?", "hey", "buen día, ¿me puedes ayudar?", "saludos",
        "hola asistente", "qué onda", "hola buenas", "muy buenos días",
        "hello", "hi there", "buenas, ¿estás disponible?", "hola, necesito apoyo",
        "ey hola", "qué gusto saludarte", "hola de nuevo",
    ],
    "ayuda": [
        "ayuda", "¿qué puedes hacer?", "opciones", "¿cómo funcionas?", "menú",
        "¿qué sabes hacer?", "no sé qué preguntarte", "¿qué te puedo preguntar?",
        "muéstrame tus funciones", "help", "¿en qué me puedes apoyar?",
        "dime qué comandos entiendes", "¿cómo se usa este asistente?",
        "necesito ayuda para empezar", "¿qué consultas acepta el bot?",
        "explícame cómo usarte", "¿para qué sirves?", "lista de capacidades",
        "qué tipo de preguntas respondes", "no entiendo cómo usar esto",
    ],
    "despedida": [
        "gracias", "adiós", "hasta luego", "bye", "nos vemos", "eso es todo",
        "muchas gracias por la ayuda", "ya terminé, gracias", "chao",
        "hasta pronto", "listo, es todo por hoy", "te agradezco", "goodbye",
        "con eso es suficiente", "me despido", "gracias, excelente día",
        "perfecto, gracias", "nada más por ahora", "cierro la sesión", "cuídate",
    ],
    "consultar_proveedor": [
        "dame el proveedor {prov}", "información del proveedor {prov}",
        "ficha del proveedor {prov}", "datos del supplier {prov}",
        "¿cómo está el proveedor {prov}?", "muéstrame todo sobre {prov}",
        "quiero ver al proveedor {prov}", "perfil de {prov}",
        "dime cómo va {prov}", "busca el supplier {prov}",
        "necesito la ficha de {prov}", "estado general de {prov}",
        "abre el expediente de {prov}", "¿qué tal anda {prov}?",
        "resumen del proveedor {prov}", "supplier {prov} por favor",
        "consulta el proveedor {prov}", "todo lo que tengas de {prov}",
        "ver detalle de {prov}", "cuéntame del proveedor {prov}",
    ],
    "consultar_metrico": [
        "¿por qué bajó el {metrico} de {prov}?", "desglose del {metrico} de {prov}",
        "¿cómo está el {metrico} del proveedor {prov}?",
        "dame el {metrico} de {prov}", "detalle de {metrico} para {prov}",
        "score de {metrico} de {prov}", "¿qué pasó con el {metrico} de {prov}?",
        "quiero ver el {metrico} de {prov} paso a paso",
        "muéstrame el cálculo del {metrico} de {prov}",
        "{metrico} de {prov}", "¿de dónde sale el {metrico} de {prov}?",
        "por qué {prov} tiene mal {metrico}", "explica el {metrico} de {prov}",
        "qué componentes arrastran el {metrico} de {prov}",
        "¿cuál es el {metrico} actual de {prov}?", "revisa el {metrico} de {prov}",
        "necesito el {metrico} del supplier {prov}",
        "cómo salió el {metrico} de {prov}", "{prov}: ¿cómo va el {metrico}?",
        "analiza el {metrico} del proveedor {prov}",
    ],
    "explicar_metrico": [
        "¿cómo se calcula el {metrico}?", "¿qué significa {metrico}?",
        "¿qué es el {metrico}?", "definición de {metrico}",
        "¿cómo se obtiene el {metrico}?", "¿qué mide el {metrico}?",
        "explícame el {metrico}", "¿qué fórmula usa el {metrico}?",
        "¿en qué consiste el {metrico}?", "what does {metrico} mean",
        "¿cuál es el rango sano del {metrico}?", "¿cómo interpreto el {metrico}?",
        "dime qué es {metrico} en general", "¿de qué se compone el {metrico}?",
        "concepto de {metrico}", "no entiendo qué es {metrico}",
        "¿qué pesos tiene el {metrico}?", "¿cuándo es bueno el {metrico}?",
        "¿cómo se determina el {metrico}?", "aclárame el término {metrico}",
    ],
    "listar_alto_riesgo": [
        "proveedores en alto riesgo", "top {n} de alto riesgo",
        "¿quiénes están en rojo?", "lista de riesgo alto",
        "dame los proveedores críticos", "¿cuáles son los peores en riesgo?",
        "muéstrame el riesgo alto en {unidad}", "los {n} proveedores más riesgosos",
        "¿dónde está el riesgo material?", "red flags en {unidad}",
        "qué proveedores debo vigilar por riesgo", "críticos de {unidad}",
        "ver los de riesgo alto ordenados por spend", "alertas de riesgo",
        "enséñame los proveedores marcados en alto", "quiénes tienen flag alto",
        "high risk suppliers", "prioriza los riesgosos de {unidad}",
        "¿cuáles proveedores están en peligro?", "listado de riesgo crítico",
    ],
    "ranking_desempeno": [
        "top {n} mejores proveedores", "peores proveedores por desempeño",
        "ranking de performance", "¿cuáles tienen mejor overall?",
        "los {n} más bajos de desempeño", "los mejores proveedores",
        "ordena por desempeño general", "mejores {n} en {unidad}",
        "quién rinde mejor", "los más débiles en performance",
        "clasificación de proveedores por overall", "top performers",
        "dime los {n} últimos del ranking", "mejor proveedor de {unidad}",
        "los que peor desempeño tienen", "ranking de {unidad}",
        "podio de proveedores", "quiénes lideran el desempeño",
        "lista de mejor a peor desempeño", "bottom {n} suppliers",
    ],
    "consultar_spend": [
        "¿cuánto spend está en riesgo?", "spend del proveedor {prov}",
        "gasto total de {unidad}", "¿cuánto dinero está expuesto?",
        "spend en riesgo por unidad", "¿cuánto spend tenemos?",
        "monto gastado con {prov}", "exposición económica en {unidad}",
        "¿cuánto gastamos en {unidad}?", "dinero en riesgo alto",
        "cuánto vale lo que compramos a {prov}", "total de spend",
        "inversión en proveedores de {unidad}", "importe en riesgo",
        "cuánta plata está comprometida", "spend por unidad de negocio",
        "¿qué porcentaje del gasto está en rojo?", "volumen de compra de {prov}",
        "dime el spend de {unidad}", "how much spend is at risk",
    ],
    "resumen_unidad": [
        "resumen de {unidad}", "¿cómo está la unidad {unidad}?",
        "panorama de {unidad}", "dame el estado de {unidad}",
        "overview de {unidad}", "situación de la unidad {unidad}",
        "quiero ver {unidad} completa", "reporte ejecutivo de {unidad}",
        "cómo va {unidad} este mes", "vista general de {unidad}",
        "dashboard de la unidad {unidad}", "indicadores de {unidad}",
        "resúmeme {unidad}", "estatus de {unidad}", "foto actual de {unidad}",
        "¿qué tal está {unidad}?", "unit summary {unidad}",
        "dame un vistazo a {unidad}", "balance de la unidad {unidad}",
        "cuéntame cómo anda {unidad}",
    ],
    "comparar_proveedores": [
        "compara {prov} con {prov2}", "comparar proveedores {prov} y {prov2}",
        "diferencia entre {prov} y {prov2}", "¿cuál es mejor, {prov} o {prov2}?",
        "ponlos lado a lado: {prov} y {prov2}", "{prov} vs {prov2}",
        "contrasta {prov} contra {prov2}", "quién está mejor, {prov} o {prov2}",
        "hazme una comparativa de {prov} y {prov2}",
        "cómo se comparan {prov} y {prov2}", "versus entre {prov} y {prov2}",
        "pon frente a frente a {prov} y {prov2}", "compare {prov} and {prov2}",
        "necesito ver {prov} junto a {prov2}", "cuál de los dos conviene, {prov} o {prov2}",
        "midamos a {prov} contra {prov2}", "diferencias de desempeño {prov} {prov2}",
        "cotejar {prov} con {prov2}", "analiza en paralelo {prov} y {prov2}",
        "qué proveedor es más sólido: {prov} o {prov2}",
    ],
    "recomendar_accion": [
        "¿qué hago con el proveedor {prov}?", "¿qué acción recomiendas para {prov}?",
        "¿cuál es el siguiente paso con {prov}?", "¿debo escalar a {prov}?",
        "recomendación para el proveedor {prov}", "¿qué me recomiendas hacer con {prov}?",
        "¿lo audito o lo dejo así? {prov}", "cómo actúo con {prov}",
        "sugiere una acción para {prov}", "¿hay que cambiar de proveedor a {prov}?",
        "¿qué sigue con {prov}?", "plan de acción para {prov}",
        "¿conviene re-sourcing de {prov}?", "dime cómo proceder con {prov}",
        "next step for supplier {prov}", "qué decisión tomo sobre {prov}",
        "¿pongo a {prov} en observación?", "aconséjame sobre {prov}",
        "¿qué medida aplico a {prov}?", "estrategia recomendada con {prov}",
    ],
    "analizar_imagen": [
        "analiza esta foto de la caja", "revisa la imagen del embarque",
        "tengo una foto de un paquete recibido", "¿está dañada esta caja?",
        "clasifica la imagen que subí", "inspecciona la foto del recibo",
        "checa si el empaque llegó bien", "mira esta imagen de la mercancía",
        "te mando la foto de la caja del proveedor", "evalúa la fotografía adjunta",
        "¿la caja de la foto tiene daño?", "verifica el estado del empaque en la imagen",
        "quiero que veas una foto del almacén", "dictamina la caja de esta imagen",
        "inspección visual de la caja recibida", "adjunto imagen del producto, ¿está bien?",
        "analyze this picture of the box", "revisa si el paquete llegó golpeado",
        "esta foto es de la entrega de {prov}, ¿qué opinas?", "valida visualmente este embarque",
    ],
}


# Segunda tanda de plantillas: otros registros (formal, telegrafico, quejoso, en spanglish).
EXTRA: dict[str, list[str]] = {
    "saludo": ["hola, buen día equipo", "qué hubo", "buenas, ¿alguien por ahí?", "hola, soy analista de compras",
               "saludos cordiales", "hi, buenos días", "epa, hola", "hola hola", "buenas tardes, ¿me atiendes?",
               "buen inicio de semana", "hola, empecemos", "qué tal, asistente", "un gusto, hola", "ola"],
    "ayuda": ["¿qué cosas sabes responder?", "dame ejemplos de preguntas", "necesito una guía de uso",
              "¿qué información puedo pedirte?", "muestra el menú de opciones", "¿cuáles son tus comandos?",
              "no sé cómo preguntarte", "instrucciones por favor", "¿cómo empiezo?", "qué funciones tienes",
              "¿con qué me puedes ayudar hoy?", "tutorial rápido", "qué se puede consultar aquí", "how do I use you"],
    "despedida": ["muchas gracias, fue útil", "ok gracias, ya no necesito más", "hasta mañana", "me retiro, gracias",
                  "termino por hoy", "gracias por tu tiempo", "perfecto, nos vemos luego", "ya quedó, gracias",
                  "listo, cierro", "thanks, that is all", "te dejo, saludos", "fin de la consulta", "agradezco el apoyo", "ahí nos vemos"],
    "consultar_proveedor": ["necesito conocer al proveedor {prov}", "qué me puedes decir de {prov}", "ficha técnica del supplier {prov}",
                            "dame el panorama del proveedor {prov}", "info de {prov}, por favor", "muéstrame la tarjeta de {prov}",
                            "quiero saber quién es {prov} y cómo está", "reporte individual de {prov}", "supplier profile {prov}",
                            "cómo se ve el proveedor {prov} hoy", "revisemos al proveedor {prov}", "expón los datos de {prov}",
                            "detalles generales del proveedor {prov}", "enséñame a {prov}"],
    "consultar_metrico": ["¿por qué está tan bajo el {metrico} de {prov}?", "necesito entender el {metrico} del proveedor {prov}",
                          "qué hay detrás del {metrico} de {prov}", "descompón el {metrico} de {prov}", "el {metrico} de {prov} se cayó, ¿por qué?",
                          "cifras del {metrico} para {prov}", "cómo se armó el {metrico} del supplier {prov}", "{metrico} {prov} detalle",
                          "quiero auditar el {metrico} de {prov}", "explícame el {metrico} que tiene {prov}", "valor actual del {metrico} de {prov}",
                          "por qué {prov} sale en rojo en {metrico}", "cuánto sacó {prov} en {metrico}", "revisión del {metrico} de {prov}"],
    "explicar_metrico": ["qué quiere decir {metrico}", "no sé qué es {metrico}, ¿me lo explicas?", "cómo se mide el {metrico} en general",
                         "significado de {metrico}", "describe el {metrico}", "¿qué elementos entran en el {metrico}?",
                         "dame la definición del {metrico}", "para qué sirve el {metrico}", "metodología del {metrico}",
                         "qué umbral se considera bueno en {metrico}", "cómo debo leer el {metrico}", "what is the {metrico}",
                         "explica la fórmula de {metrico}", "de qué depende el {metrico}"],
    "listar_alto_riesgo": ["enséñame los proveedores con mayor riesgo", "muéstrame los {n} más críticos", "¿qué proveedores están en estado crítico?",
                           "dónde se concentra el riesgo en {unidad}", "los de bandera roja", "quiénes tienen riesgo alto y mucho gasto",
                           "lista de proveedores problemáticos", "dame los {n} con riesgo más alto", "sácame los riesgosos",
                           "necesito el listado de alto riesgo de {unidad}", "a quién tengo que atender primero por riesgo",
                           "suppliers flagged as high risk", "los más preocupantes en {unidad}", "proveedores con flag rojo"],
    "ranking_desempeno": ["cuáles son los {n} proveedores con mejor puntaje", "los de mayor overall performance", "quién tiene el peor desempeño",
                          "ordena a los proveedores de {unidad} por performance", "tabla de posiciones de proveedores", "los {n} de mejor calificación",
                          "mejores y peores del overall", "muéstrame el top {n} por desempeño", "los de menor puntuación general",
                          "cuál proveedor tiene el mejor score global", "ranking general de desempeño", "peores {n} en {unidad}",
                          "best suppliers", "dame los más sobresalientes"],
    "consultar_spend": ["cuánto se ha gastado con {prov}", "monto total comprado en {unidad}", "¿cuántos dólares están en riesgo?",
                        "gasto expuesto a proveedores riesgosos", "total de compras", "cuánto representa el gasto de {prov}",
                        "dame el importe de spend de {unidad}", "exposición financiera total", "cuánto dinero tenemos con {prov}",
                        "spend acumulado por unidad", "qué monto está en juego en alto riesgo", "gasto en {unidad}",
                        "total spend at risk", "cuánto invertimos en {prov}"],
    "resumen_unidad": ["cómo van los números de {unidad}", "dame un reporte de la unidad {unidad}", "necesito el estado de {unidad}",
                       "resumen ejecutivo para {unidad}", "qué tal le va a {unidad}", "indicadores generales de {unidad}",
                       "muéstrame el tablero de {unidad}", "panorama general: {unidad}", "situación actual de {unidad}",
                       "quiero un vistazo rápido de {unidad}", "unidad {unidad}: resumen", "cómo está la parte de {unidad}",
                       "estado de los proveedores de {unidad}", "overview {unidad}"],
    "comparar_proveedores": ["confronta a {prov} con {prov2}", "quiero comparar {prov} contra {prov2}", "cuál rinde más, {prov} o {prov2}",
                             "diferencias clave entre {prov} y {prov2}", "pon en una tabla a {prov} y {prov2}", "{prov} frente a {prov2}",
                             "cuál es más riesgoso entre {prov} y {prov2}", "compárame los proveedores {prov} y {prov2}",
                             "lado a lado {prov} {prov2}", "evalúa a {prov} versus {prov2}", "entre {prov} y {prov2} quién conviene",
                             "comparison of {prov} and {prov2}", "hazlos competir: {prov} y {prov2}", "mide a {prov} contra {prov2}"],
    "recomendar_accion": ["qué le hago al proveedor {prov}", "dame una recomendación sobre {prov}", "debería auditar a {prov}",
                          "cuál es la acción sugerida para {prov}", "me conviene escalar con {prov}", "propón qué hacer con {prov}",
                          "qué procede con {prov}", "sugerencia de acción para el supplier {prov}", "y ahora qué hago con {prov}",
                          "recomienda un siguiente paso para {prov}", "tomo alguna medida con {prov}", "action plan for {prov}",
                          "cómo manejo el caso de {prov}", "dime si hay que intervenir a {prov}"],
    "analizar_imagen": ["te comparto una imagen de la caja que llegó", "mira esta foto del paquete", "revisa si esta caja está en buen estado",
                        "clasifica esta fotografía", "¿puedes evaluar la imagen que adjunté?", "inspecciona visualmente este embarque",
                        "subí la foto del recibo, ¿está dañado?", "analiza la imagen de la mercancía recibida",
                        "dime si el empaque de la foto es aceptable", "diagnostica la foto de esta caja", "check this photo of the package",
                        "evalúa el daño en la caja de la imagen", "la caja llegó golpeada, revisa la foto", "valida esta imagen del almacén"],
}
for _k, _v in EXTRA.items():
    PLANTILLAS[_k].extend(_v)

METRICOS = ["quality", "delivery", "financial", "overall performance", "risk flag", "spend",
            "calidad", "entrega", "riesgo financiero", "desempeño general"]
UNIDADES = ["Electronics", "Metals", "Tooling", "Packaging", "Plastics", "Chemicals",
            "Logistics", "Services"]
INSTANCIAS_POR_PLANTILLA = 3


def _entidades(rng: random.Random, provs: list[int]) -> dict[str, str]:
    p1, p2 = rng.sample(provs, 2)
    return {"prov": str(p1), "prov2": str(p2), "metrico": rng.choice(METRICOS),
            "unidad": rng.choice(UNIDADES), "n": str(rng.choice([3, 5, 10, 20]))}


def generar() -> pd.DataFrame:
    rng = random.Random(SEMILLA)
    provs = pd.read_csv(RAIZ / "suppliers_risk_sample.csv")["supplier_number"].tolist()
    filas, vistos = [], set()
    for intencion, plantillas in PLANTILLAS.items():
        for i, plantilla in enumerate(plantillas):
            tid = f"{intencion}:{i:02d}"
            sin_huecos = "{" not in plantilla
            for _ in range(1 if sin_huecos else INSTANCIAS_POR_PLANTILLA):
                texto = plantilla.format(**_entidades(rng, provs))
                if texto in vistos:
                    continue
                vistos.add(texto)
                filas.append({"texto": texto, "intencion": intencion, "plantilla_id": tid})
    return pd.DataFrame(filas)


if __name__ == "__main__":
    df = generar()
    df.to_csv(RAIZ / "intenciones_dataset.csv", index=False)
    print(f"{len(df)} mensajes, {df.intencion.nunique()} intenciones, "
          f"{df.plantilla_id.nunique()} plantillas")
    print(df.intencion.value_counts().to_string())
