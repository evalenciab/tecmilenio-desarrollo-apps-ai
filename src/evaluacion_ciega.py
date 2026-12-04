"""Comparacion de los tres modos de clasificacion sobre un conjunto *ciego*.

Por que existe: el set de 54 mensajes del Avance 1 se uso para **afinar las reglas**
(seis defectos corregidos con el, ver README del Avance 1), asi que compararlas contra un
modelo entrenado aparte es injusto para el modelo. Este conjunto se escribio despues de
fijar todos los hiperparametros y **no se uso para ajustar nada**: se corre una sola vez.

    python -m src.evaluacion_ciega
"""
from __future__ import annotations

import json
from pathlib import Path

from src import evaluation as ev
from src import text_classifier as tc
from src.evaluation import Caso
from src.multimodal import ChatbotMultimodal

MODOS = [("Reglas (Avance 1)", "reglas", 0.0, 0.45),
         ("ML (TF-IDF + SVM)", "ml", 1.0, 0.40),
         ("Híbrido", "hibrido", 0.5, 0.40)]
C = Caso
CASOS_CIEGOS: tuple[Caso, ...] = (
    C("buen día, ¿hay alguien?", "saludo"), C("qué hubo, asistente", "saludo"),
    C("¿me explicas qué cosas puedo consultarte?", "ayuda"), C("no sé por dónde empezar", "ayuda"),
    C("ya me voy, mil gracias", "despedida"), C("eso sería todo por ahora", "despedida"),
    C("cuéntame sobre el proveedor 104823", "consultar_proveedor"),
    C("quiero la ficha de Globex Metals", "consultar_proveedor"),
    C("¿cómo salió el delivery de 110455?", "consultar_metrico"),
    C("necesito entender por qué el financial de 104823 está bajo", "consultar_metrico"),
    C("¿qué significa overall performance?", "explicar_metrico"),
    C("dime cómo se obtiene el financial", "explicar_metrico"),
    C("¿quiénes son los proveedores más riesgosos en Electronics?", "listar_alto_riesgo"),
    C("sácame los 5 críticos", "listar_alto_riesgo"),
    C("¿cuáles son los 3 mejores proveedores?", "ranking_desempeno"),
    C("muéstrame quién tiene el peor overall", "ranking_desempeno"),
    C("¿cuánto gasto tenemos expuesto en Metals?", "consultar_spend"),
    C("dime el spend total de Packaging", "consultar_spend"),
    C("¿cómo anda la unidad Tooling?", "resumen_unidad"),
    C("dame un panorama de Plastics", "resumen_unidad"),
    C("pon a 104823 frente a 110455", "comparar_proveedores"),
    C("¿entre 104823 y 110455 cuál es mejor?", "comparar_proveedores"),
    C("¿qué procede con el proveedor 104823?", "recomendar_accion"),
    C("dime si debo auditar a 110455", "recomendar_accion"),
    C("revisa esta foto de la caja que llegó", "analizar_imagen"),
    C("te paso una imagen del embarque, ¿está golpeado?", "analizar_imagen"),
    C("inspecciona visualmente la caja de la fotografía", "analizar_imagen"),
    C("analyze the picture of the delivered box", "analizar_imagen"),
    C("¿cuánto cuesta el flete a Monterrey?", "fallback"),
    C("recomiéndame una película", "fallback"),
    C("¿qué clima hace hoy?", "fallback"),
    C("escríbeme un poema", "fallback"),
)


def correr_set_avance1() -> dict:
    """Los 54 mensajes del Avance 1 (con los que se afinaron las reglas) en los tres modos."""
    pipe = tc.entrenar_final()
    casos = tuple(c for c in ev.CASOS if c.intencion != "analizar_imagen")
    out = {}
    for nombre, modo, w, u in MODOS:
        bot = ChatbotMultimodal(modo=modo, modelo_texto=pipe, modelo_vision=None, peso_ml=w, umbral=u)
        r = ev.evaluar_casos(casos, bot=bot)
        grupos = {}
        for x in r:
            a, n = grupos.get(x.caso.grupo, (0, 0)); grupos[x.caso.grupo] = (a + x.acierto, n + 1)
        out[nombre] = {"aciertos": sum(x.acierto for x in r), "total": len(r), "grupos": grupos}
    return out


def correr() -> dict:
    pipe = tc.entrenar_final()
    salida = {}
    for nombre, modo, w, u in MODOS:
        bot = ChatbotMultimodal(modo=modo, modelo_texto=pipe, modelo_vision=None, peso_ml=w, umbral=u)
        r = ev.evaluar_casos(CASOS_CIEGOS, bot=bot)
        fallos = [(x.caso.mensaje, x.caso.intencion, x.obtenida) for x in r if not x.acierto]
        dom = [x for x in r if x.caso.intencion != "fallback"]
        salida[nombre] = {"aciertos": sum(x.acierto for x in r), "total": len(r),
                          "en_dominio": f"{sum(x.acierto for x in dom)}/{len(dom)}",
                          "fuera_dominio": f"{sum(x.acierto for x in r if x.caso.intencion == 'fallback')}/"
                                           f"{len(r) - len(dom)}",
                          "fallos": fallos}
    return salida


if __name__ == "__main__":
    a1 = correr_set_avance1()
    for k, x in a1.items():
        print(f"[set Avance 1] {k:<20} {x['aciertos']}/{x['total']}  {x['grupos']}")
    res = correr()
    res["_set_avance1"] = a1
    for k, v in ((k, v) for k, v in res.items() if not k.startswith("_")):
        print(f"{k:<20} {v['aciertos']}/{v['total']}  dominio {v['en_dominio']}  fuera {v['fuera_dominio']}")
        for f in v["fallos"]:
            print(f"     ✗ «{f[0]}»  esperado={f[1]}  obtenido={f[2]}")
    (Path(__file__).resolve().parents[1] / "evidencias" / "evaluacion-ciega.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2))
