"""Clasificador estadistico de intenciones (Avance 2, Temas 5 y 6).

Reemplaza el puntaje por reglas del Avance 1 por un modelo supervisado:

    texto -> preprocesamiento (src.nlp_pipeline: normalizar, tokenizar, stopwords, stemming)
          -> vectorizacion (TF-IDF o Bag of Words, unigramas+bigramas)
          -> Naive Bayes multinomial o SVM lineal

Protocolo de evaluacion: la division entrenamiento/prueba se hace **por plantilla**
(GroupShuffleSplit), no por mensaje, porque cada plantilla genera varias instancias casi
identicas; separarlas entre ambos lados inflaria las metricas (fuga de datos, Tema 8).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.nlp_pipeline import normalizar, quitar_stopwords, stem, tokenizar

RAIZ = Path(__file__).resolve().parents[1]
DATASET = RAIZ / "data" / "intenciones_dataset.csv"
MODELO = RAIZ / "modelos" / "clasificador_intenciones.joblib"
SEMILLA = 42


_UNIDADES = re.compile(r"\b(electronics|metals|tooling|packaging|plastics|chemicals|logistics|services)\b")
_NUMEROS = re.compile(r"\b\d+\b")


def enmascarar(texto: str) -> str:
    """Normaliza y sustituye entidades por marcas: '104823' -> 'numx', 'Metals' -> 'unidadx'.

    Los identificadores concretos no dicen *que* quiere el usuario, solo *de quien*; si el
    modelo los ve como palabras, aprende ruido (cada numero es un termino nuevo).
    """
    t = _NUMEROS.sub("numx", normalizar(texto))
    return _UNIDADES.sub("unidadx", t)


def preprocesar_stems(texto: str) -> str:
    """Pipeline completo: normalizar+enmascarar, tokenizar, quitar stopwords, stemming."""
    return " ".join(stem(quitar_stopwords(tokenizar(enmascarar(texto)))))


def preprocesar_sin_stopwords(texto: str) -> str:
    """Ablacion: conserva stopwords (palabras como 'que', 'como', 'por que' orientan la intencion)."""
    return " ".join(stem(tokenizar(enmascarar(texto))))


def preprocesar_sin_stemming(texto: str) -> str:
    """Ablacion: sin stemming."""
    return " ".join(quitar_stopwords(tokenizar(enmascarar(texto))))


def preprocesar_minimo(texto: str) -> str:
    """Linea base: solo normalizacion y enmascarado."""
    return enmascarar(texto)


PREPROCESADORES = {
    "completo (norm+tok+stop+stem)": preprocesar_stems,
    "sin stopwords removidas": preprocesar_sin_stopwords,
    "sin stemming": preprocesar_sin_stemming,
    "solo normalizacion": preprocesar_minimo,
}


def construir(vectorizador: str, modelo: str, preprocesador=preprocesar_stems) -> Pipeline:
    """Arma un Pipeline sklearn. vectorizador: 'tfidf'|'bow'; modelo: 'nb'|'svm'."""
    kw = dict(preprocessor=preprocesador, tokenizer=str.split, token_pattern=None,
              lowercase=False, ngram_range=(1, 2))
    vec = TfidfVectorizer(sublinear_tf=True, **kw) if vectorizador == "tfidf" \
        else CountVectorizer(**kw)
    clf = MultinomialNB(alpha=0.5) if modelo == "nb" else LinearSVC(C=1.0, random_state=SEMILLA)
    return Pipeline([("vec", vec), ("clf", clf)])


def cargar() -> pd.DataFrame:
    return pd.read_csv(DATASET)


def dividir(df: pd.DataFrame, prueba: float = 0.25):
    """Division 75/25 agrupada por plantilla_id."""
    gss = GroupShuffleSplit(n_splits=1, test_size=prueba, random_state=SEMILLA)
    i_tr, i_te = next(gss.split(df, df["intencion"], groups=df["plantilla_id"]))
    return df.iloc[i_tr], df.iloc[i_te]


@dataclass
class Resultado:
    nombre: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    cv_f1_media: float
    cv_f1_desv: float


def _macro(y, p):
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average="macro", zero_division=0)
    return pr, rc, f1


def comparar(df: pd.DataFrame) -> pd.DataFrame:
    """Experimentos: {BoW, TF-IDF} x {NB, SVM} y ablacion del preprocesamiento."""
    tr, te = dividir(df)
    filas = []
    configs = [(v, m, "completo (norm+tok+stop+stem)") for v in ("bow", "tfidf") for m in ("nb", "svm")]
    for m in ("svm", "nb"):
        configs += [("tfidf", m, k) for k in PREPROCESADORES if not k.startswith("completo")]
    for vec, mod, prep in configs:
        pipe = construir(vec, mod, PREPROCESADORES[prep]).fit(tr["texto"], tr["intencion"])
        pred = pipe.predict(te["texto"])
        pr, rc, f1 = _macro(te["intencion"], pred)
        cv = []
        for a, b in GroupKFold(n_splits=5).split(df, df["intencion"], groups=df["plantilla_id"]):
            p = construir(vec, mod, PREPROCESADORES[prep]).fit(df.iloc[a]["texto"], df.iloc[a]["intencion"])
            cv.append(_macro(df.iloc[b]["intencion"], p.predict(df.iloc[b]["texto"]))[2])
        filas.append({"vectorizacion": vec.upper() if vec == "bow" else "TF-IDF",
                      "modelo": "Naive Bayes" if mod == "nb" else "SVM lineal",
                      "preprocesamiento": prep,
                      "accuracy": accuracy_score(te["intencion"], pred),
                      "precision_macro": pr, "recall_macro": rc, "f1_macro": f1,
                      "cv5_f1_media": float(np.mean(cv)), "cv5_f1_desv": float(np.std(cv))})
    return pd.DataFrame(filas)


def entrenar_final(df: pd.DataFrame | None = None, vec: str = "tfidf", mod: str = "svm") -> Pipeline:
    """Entrena con TODO el dataset para uso en el chatbot y lo guarda en disco."""
    df = cargar() if df is None else df
    pipe = construir(vec, mod).fit(df["texto"], df["intencion"])
    MODELO.parent.mkdir(exist_ok=True)
    joblib.dump(pipe, MODELO)
    return pipe


def cargar_modelo() -> Pipeline:
    if MODELO.exists():
        return joblib.load(MODELO)
    return entrenar_final()


def predecir(pipe: Pipeline, texto: str) -> tuple[str, float]:
    """Devuelve (intencion, confianza). Confianza = softmax del margen (SVM) o proba (NB)."""
    if hasattr(pipe, "predict_proba"):
        pr = pipe.predict_proba([texto])[0]
    else:
        d = pipe.decision_function([texto])[0]
        e = np.exp(2.0 * (d - d.max()))
        pr = e / e.sum()
    i = int(np.argmax(pr))
    return str(pipe.classes_[i]), float(pr[i])


def informe(pipe: Pipeline, te: pd.DataFrame) -> tuple[str, np.ndarray, list[str]]:
    pred = pipe.predict(te["texto"])
    etiquetas = sorted(te["intencion"].unique().tolist() + [c for c in pipe.classes_ if c not in set(te["intencion"])])
    etiquetas = list(pipe.classes_)
    rep = classification_report(te["intencion"], pred, labels=etiquetas, zero_division=0, digits=3)
    return rep, confusion_matrix(te["intencion"], pred, labels=etiquetas), etiquetas
