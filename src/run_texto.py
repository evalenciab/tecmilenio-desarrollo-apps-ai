"""Evidencias del clasificador de intenciones: comparacion, reporte y matriz de confusion.

    python -m src.run_texto
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import text_classifier as tc

EV = tc.RAIZ / "evidencias"


def main() -> None:
    EV.mkdir(exist_ok=True)
    df = tc.cargar()
    tr, te = tc.dividir(df)
    comp = tc.comparar(df)
    comp.to_csv(EV / "texto-comparacion.csv", index=False)

    pipe = tc.construir("tfidf", "svm").fit(tr["texto"], tr["intencion"])
    rep, cm, etiquetas = tc.informe(pipe, te)
    vocab = len(pipe.named_steps["vec"].vocabulary_)
    resumen = (f"Dataset: {len(df)} mensajes, {df.intencion.nunique()} intenciones, "
               f"{df.plantilla_id.nunique()} plantillas\nEntrenamiento: {len(tr)} · Prueba: {len(te)} "
               f"(division por plantilla, sin solapamiento)\nVocabulario TF-IDF (1-2 gramas): {vocab} terminos\n\n")
    (EV / "texto-reporte-clasificacion.txt").write_text(
        resumen + "TF-IDF + SVM lineal, preprocesamiento completo\n\n" + rep + "\n\nComparacion:\n" +
        comp.round(3).to_string(index=False))

    fig, ax = plt.subplots(figsize=(7.4, 6.4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(etiquetas)), etiquetas, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(len(etiquetas)), etiquetas, fontsize=7)
    for i in range(len(etiquetas)):
        for j in range(len(etiquetas)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Intención predicha"); ax.set_ylabel("Intención real")
    ax.set_title("Matriz de confusión · TF-IDF + SVM (prueba)")
    fig.tight_layout(); fig.savefig(EV / "matriz-confusion-texto.png", dpi=150); plt.close(fig)

    # Errores concretos para el analisis cualitativo
    pred = pipe.predict(te["texto"])
    err = te.assign(predicha=pred)[pred != te["intencion"].to_numpy()]
    err[["texto", "intencion", "predicha"]].to_csv(EV / "texto-errores.csv", index=False)

    # Terminos mas pesados por intencion (interpretabilidad)
    vec, clf = pipe.named_steps["vec"], pipe.named_steps["clf"]
    nombres = np.array(vec.get_feature_names_out())
    top = {c: nombres[np.argsort(clf.coef_[i])[-6:][::-1]].tolist() for i, c in enumerate(clf.classes_)}
    (EV / "texto-terminos-top.json").write_text(json.dumps(top, ensure_ascii=False, indent=1))

    # Ejemplo del pipeline etapa por etapa
    from src.nlp_pipeline import procesar
    ej = "¿Por qué bajó el Quality de 104823 en Metals?"
    (EV / "texto-pipeline-ejemplo.txt").write_text(
        procesar(ej).tabla() + f"\n5. Enmascarado + preproc. final: {tc.preprocesar_stems(ej)}\n")
    tc.entrenar_final()
    print(rep); print(comp.round(3).to_string(index=False)); print(len(err), "errores")


if __name__ == "__main__":
    main()
