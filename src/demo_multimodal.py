"""Diez conversaciones multimodales de demostracion (evidencia de ejecucion).

Las fotos salen del conjunto de PRUEBA (cajas que el modelo no vio). La eleccion es
determinista: primera foto de cada tipo (acierto `bad`, acierto `good`, confianza baja,
error de vision), para que el documento muestre tambien un fallo y no solo exitos.

    python -m src.demo_multimodal      # escribe evidencias/conversaciones-multimodales.txt
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src import vision_classifier as v
from src.multimodal import ChatbotMultimodal

EV = v.RAIZ / "evidencias"


def elegir_fotos(modelo) -> dict[str, str]:
    df = v.dividir_por_caja(v.inventario())
    te = df[df.split == "test"].copy()
    te["p_good"] = modelo.predict(v.dataset(te, False), verbose=0).ravel()
    u = v.umbral_guardado()
    te["pred"] = np.where(te.p_good >= u, "good", "bad")
    te["p_dano"] = 1 - te.p_good
    te = te.sort_values("ruta")
    def primera(mask):
        sub = te[mask]
        return sub.iloc[0]["ruta"] if len(sub) else None
    return {
        "bad_ok": primera((te.clase == "bad") & (te.pred == "bad") & (te.p_dano > 0.95)),
        "good_ok": primera((te.clase == "good") & (te.pred == "good") & (te.p_good > 0.97)),
        "bad_ok2": te[(te.clase == "bad") & (te.pred == "bad") & (te.p_dano > 0.95)].iloc[3]["ruta"],
        "baja_conf": primera(((te.pred == "bad") & (te.p_dano < 0.5)) | ((te.pred == "good") & (te.p_dano > 0.10))),
        "error": primera(te.clase != te.pred),
    }


def conversaciones(f: dict[str, str]) -> list[tuple[str, list[tuple[str, str | None]]]]:
    return [
        ("Saludo y descubrimiento de la capacidad visual", [("hola", None), ("qué puedes hacer", None)]),
        ("Foto con daño y proveedor en el mensaje",
         [("revisa esta foto de la caja que recibí del proveedor 104823", f["bad_ok"])]),
        ("Foto íntegra vinculada a otro proveedor",
         [("te paso la imagen del embarque de 110455, ¿está bien?", f["good_ok"])]),
        ("Pide inspección sin adjuntar y luego la envía",
         [("quiero que analices una foto de una caja del proveedor 104823", None),
          ("aquí está", f["bad_ok2"])]),
        ("Flujo completo: ficha → foto → acción",
         [("dame el proveedor 104823", None), ("inspecciona esta imagen de su caja", f["bad_ok"]),
          ("qué hago con el proveedor 104823", None)]),
        ("Consulta de métrico con fraseo libre (clasificador ML)",
         [("necesito entender por qué el quality de 104823 está bajo", None),
          ("y cómo se calcula el quality", None)]),
        ("Riesgo por unidad y comparación",
         [("¿quiénes son los más riesgosos en Electronics?", None), ("pon a 104823 frente a 110455", None)]),
        ("Foto con confianza baja → revisión humana",
         [("analiza esta foto de la caja", f["baja_conf"])] if f["baja_conf"] else []),
        ("Error de visión (se muestra a propósito)",
         [("revisa esta fotografía del proveedor 110455", f["error"])] if f["error"] else []),
        ("Fuera de dominio y cierre",
         [("¿qué clima hace hoy en Monterrey?", None), ("gracias, es todo", None)]),
    ]


def correr() -> str:
    modelo = v.cargar_modelo()
    fotos = elegir_fotos(modelo)
    bot = ChatbotMultimodal(modelo_vision=modelo)
    salida = []
    for i, (titulo, turnos) in enumerate(conversaciones(fotos), 1):
        bot.reiniciar()
        salida.append(f"{'=' * 78}\nConversación {i:02d}: {titulo}\n{'=' * 78}")
        for mensaje, foto in turnos:
            etiqueta = f"  📎 {Path(foto).parent.name}/{Path(foto).name}" if foto else ""
            r = bot.responder(mensaje, imagen=foto)
            salida.append(f"\nTú> {mensaje}{etiqueta}\n[intención={r.intencion} score={r.score:.2f} {r.ms:.0f} ms]\n{r.texto}")
        salida.append("")
    return "\n".join(salida)


if __name__ == "__main__":
    texto = correr()
    (EV / "conversaciones-multimodales.txt").write_text(texto)
    print(texto)
