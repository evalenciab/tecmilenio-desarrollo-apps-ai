"""Clasificador visual de cajas de carton: ResNet50 con transfer learning (Temas 7 a 10).

Contexto del dominio: la foto de una caja recibida alimenta el metrico *quality* del
proveedor (no conformidades abiertas). El modelo dictamina `good` (empaque integro) o
`bad` (anomalia/dano) para que el asistente lo comunique y lo relacione con el proveedor.

Decisiones metodologicas (cada una cita su tema):
  * Division **por caja**, no por foto (Tema 8 §8.4): cada caja tiene ~13 fotos desde
    distintos angulos/lugares; si fotos de una misma caja cayeran en entrenamiento y
    prueba habria fuga de datos y las metricas serian falsamente altas.
  * Aumento de datos **solo en entrenamiento** (Tema 8 §8.2); validacion/prueba solo
    reciben transformaciones deterministas (redimensionar + preprocess_input).
  * Desbalance 30 cajas `bad` vs 13 `good` -> `class_weight` (Tema 10 §10.2).
  * Transfer learning en dos fases (Tema 9 §9.3): (1) backbone congelado, se entrena la
    cabeza; (2) fine-tuning parcial de `conv5_block*` con learning rate bajo.
  * Metricas: accuracy, precision, recall, F1, matriz de confusion y ROC-AUC (Tema 10).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
IMAGENES = RAIZ / "data" / "imagenes"
MODELO = RAIZ / "modelos" / "resnet50_cajas.keras"
UMBRAL_JSON = RAIZ / "modelos" / "umbral.json"
METRICAS_JSON = RAIZ / "evidencias" / "metricas-vision.json"
CLASES = ["bad", "good"]  # indice 0 = bad (positiva: dano), 1 = good
TAM = 224
SEMILLA = 42
_PATRON = re.compile(r"cam(\d)_box(\d+)_pos(\d+)_ver(\d+)_loc-(\w+)\.jpg")


def inventario() -> pd.DataFrame:
    """Tabla con una fila por imagen: ruta, clase, caja, camara, posicion, lugar."""
    filas = []
    for p in sorted(IMAGENES.glob("*/*.jpg")):
        m = _PATRON.match(p.name)
        if not m:
            continue
        filas.append({"ruta": str(p), "clase": p.parent.name, "camara": int(m[1]),
                      "caja": int(m[2]), "posicion": int(m[3]), "lugar": m[5]})
    return pd.DataFrame(filas)


def dividir_por_caja(df: pd.DataFrame, semilla: int = SEMILLA) -> pd.DataFrame:
    """Asigna cada CAJA a train/val/test (~60/20/20) estratificando por clase.

    Devuelve df con la columna `split`. Garantiza que ninguna caja aparece en dos splits.
    """
    rng = np.random.default_rng(semilla)
    cajas = df.groupby("caja")["clase"].agg(lambda s: s.mode()[0]).reset_index()
    asignacion = {}
    for clase, grupo in cajas.groupby("clase"):
        ids = grupo["caja"].to_numpy().copy()
        rng.shuffle(ids)
        n = len(ids)
        n_te, n_va = max(1, round(n * 0.2)), max(1, round(n * 0.2))
        for i, c in enumerate(ids):
            asignacion[c] = "test" if i < n_te else "val" if i < n_te + n_va else "train"
    out = df.copy()
    out["split"] = out["caja"].map(asignacion)
    return out


def resumen_split(df: pd.DataFrame) -> pd.DataFrame:
    """Imagenes y cajas por split y clase (para el documento)."""
    t = df.groupby(["split", "clase"]).agg(imagenes=("ruta", "size"), cajas=("caja", "nunique"))
    return t.unstack("clase").reindex(["train", "val", "test"])


# ---------------------------------------------------------------------------
# TensorFlow (se importa aqui dentro para que el chatbot cargue rapido sin TF)
# ---------------------------------------------------------------------------


def _tf():
    import os
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    return tf


def dataset(df: pd.DataFrame, entrenamiento: bool, lote: int = 16):
    """tf.data: carga, redimensiona a 224x224 y aplica preprocess_input de ResNet50.

    El aumento aleatorio NO va aqui sino como capas dentro del modelo (activas solo en
    entrenamiento), asi validacion y prueba quedan deterministas por construccion.
    """
    tf = _tf()
    rutas = df["ruta"].tolist()
    y = (df["clase"] == "good").astype("float32").to_numpy()  # 1 = good

    def cargar(ruta, etiqueta):
        img = tf.io.decode_jpeg(tf.io.read_file(ruta), channels=3)
        img = tf.image.resize(img, (TAM, TAM))
        return img, etiqueta

    ds = tf.data.Dataset.from_tensor_slices((rutas, y)).map(cargar, num_parallel_calls=tf.data.AUTOTUNE)
    if entrenamiento:
        ds = ds.shuffle(len(rutas), seed=SEMILLA)
    return ds.batch(lote).prefetch(tf.data.AUTOTUNE)


def construir_modelo():
    """ResNet50 (ImageNet) congelada + aumento + cabeza binaria (sigmoide, P(good))."""
    tf = _tf()
    from tensorflow import keras
    from tensorflow.keras import layers
    keras.utils.set_random_seed(SEMILLA)
    base = keras.applications.ResNet50(include_top=False, weights="imagenet",
                                       input_shape=(TAM, TAM, 3), name="resnet50")
    base.trainable = False
    aumento = keras.Sequential([
        layers.RandomFlip("horizontal"), layers.RandomRotation(0.08),
        layers.RandomZoom(0.15), layers.RandomBrightness(0.2), layers.RandomContrast(0.2),
    ], name="aumento")
    entrada = keras.Input((TAM, TAM, 3))
    x = aumento(entrada)                                   # activo solo con training=True
    x = keras.applications.resnet50.preprocess_input(x)
    x = base(x, training=False)                            # BatchNorm en modo inferencia
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    salida = layers.Dense(1, activation="sigmoid", name="p_good")(x)
    return keras.Model(entrada, salida, name="resnet50_cajas")


def pesos_de_clase(df_train: pd.DataFrame) -> dict[int, float]:
    """class_weight balanceado: n / (2 * n_clase). Indice 0 = bad, 1 = good."""
    n = len(df_train)
    n_good = int((df_train["clase"] == "good").sum())
    return {0: n / (2 * (n - n_good)), 1: n / (2 * n_good)}


def entrenar(epocas_cabeza: int = 12, epocas_ft: int = 12, verbose: int = 2):
    """Flujo completo. Devuelve (modelo, historia, df_con_split)."""
    tf = _tf()
    from tensorflow import keras
    df = dividir_por_caja(inventario())
    tr, va = df[df.split == "train"], df[df.split == "val"]
    ds_tr, ds_va = dataset(tr, True), dataset(va, False)
    pesos = pesos_de_clase(tr)
    modelo = construir_modelo()
    metricas = ["accuracy", keras.metrics.AUC(name="auc")]
    cb = lambda: [keras.callbacks.EarlyStopping("val_auc", mode="max", patience=5, restore_best_weights=True)]

    modelo.compile(keras.optimizers.Adam(1e-3), "binary_crossentropy", metrics=metricas)
    h1 = modelo.fit(ds_tr, validation_data=ds_va, epochs=epocas_cabeza, class_weight=pesos,
                    callbacks=cb(), verbose=verbose)

    base = modelo.get_layer("resnet50")
    base.trainable = True
    for capa in base.layers:                       # solo el ultimo bloque; BN siempre congelada
        capa.trainable = capa.name.startswith("conv5_block") and not isinstance(
            capa, keras.layers.BatchNormalization)
    modelo.compile(keras.optimizers.Adam(1e-5), "binary_crossentropy", metrics=metricas)
    h2 = modelo.fit(ds_tr, validation_data=ds_va, epochs=epocas_ft, class_weight=pesos,
                    callbacks=cb(), verbose=verbose)
    historia = {k: h1.history[k] + h2.history[k] for k in h1.history}
    historia["fase1_epocas"] = len(h1.history["loss"])
    MODELO.parent.mkdir(exist_ok=True)
    modelo.save(MODELO)
    return modelo, historia, df


def cargar_modelo():
    from tensorflow import keras
    return keras.models.load_model(MODELO)


def umbral_guardado() -> float:
    """Umbral de P(good) elegido en validacion (0.5 si no existe)."""
    try:
        return float(json.loads(UMBRAL_JSON.read_text())["umbral_good"])
    except (OSError, KeyError, ValueError):
        return 0.5


def elegir_umbral(modelo, df_val: pd.DataFrame, recall_bad_min: float = 0.90) -> float:
    """Umbral de P(good) en VALIDACION: el mas alto que aun detecta >= 90 % de las `bad`.

    Criterio de negocio (Tema 10 §10.1): dejar pasar una caja danada (falso negativo)
    cuesta mas que revisar una caja sana de mas. Se elige con validacion, nunca con prueba.
    """
    p_good = modelo.predict(dataset(df_val, False), verbose=0).ravel()
    y_bad = (df_val["clase"] == "bad").to_numpy()
    mejor = 0.5
    for u in np.arange(0.5, 1.0, 0.01):
        pred_bad = p_good < u
        recall = (pred_bad & y_bad).sum() / max(1, y_bad.sum())
        if recall >= recall_bad_min:
            mejor = float(round(u, 2))
            break
    UMBRAL_JSON.write_text(json.dumps({"umbral_good": mejor, "criterio": f"recall_bad>={recall_bad_min} en validacion"}))
    return mejor


def p_good_imagen(modelo, ruta: str | Path) -> float:
    """P(caja integra) segun el modelo para una sola foto."""
    tf = _tf()
    img = tf.io.decode_jpeg(tf.io.read_file(str(ruta)), channels=3)
    img = tf.image.resize(img, (TAM, TAM))[None]
    return float(modelo.predict(img, verbose=0)[0][0])


def predecir_imagen(modelo, ruta: str | Path) -> tuple[str, float]:
    """(clase, confianza de esa clase) para una foto. Clase 'good' o 'bad'."""
    tf = _tf()
    img = tf.io.decode_jpeg(tf.io.read_file(str(ruta)), channels=3)
    img = tf.image.resize(img, (TAM, TAM))[None]
    p_good = float(modelo.predict(img, verbose=0)[0][0])
    u = umbral_guardado()
    if p_good >= u:
        return "good", p_good
    return "bad", 1 - p_good


def evaluar(modelo, df_test: pd.DataFrame, umbral: float = 0.5) -> dict:
    """Metricas sobre el conjunto de prueba. La clase positiva es `bad` (dano)."""
    from sklearn.metrics import (accuracy_score, confusion_matrix, precision_recall_fscore_support,
                                 roc_auc_score)
    p_good = modelo.predict(dataset(df_test, False), verbose=0).ravel()
    y_good = (df_test["clase"] == "good").astype(int).to_numpy()
    pred_good = (p_good >= umbral).astype(int)
    # clase positiva = bad: lo que importa es no dejar pasar una caja danada
    y_bad, pred_bad = 1 - y_good, 1 - pred_good
    pr, rc, f1, _ = precision_recall_fscore_support(y_bad, pred_bad, average="binary", zero_division=0)
    pr_m, rc_m, f1_m, _ = precision_recall_fscore_support(y_good, pred_good, average="macro", zero_division=0)
    return {
        "n_test": int(len(df_test)), "umbral_good": float(umbral),
        "accuracy": float(accuracy_score(y_good, pred_good)),
        "precision_bad": float(pr), "recall_bad": float(rc), "f1_bad": float(f1),
        "precision_macro": float(pr_m), "recall_macro": float(rc_m), "f1_macro": float(f1_m),
        "roc_auc": float(roc_auc_score(y_good, p_good)),
        "matriz_confusion": confusion_matrix(y_bad, pred_bad, labels=[1, 0]).tolist(),
        "matriz_etiquetas": ["bad", "good"],
        "p_good": p_good.tolist(),
    }


def guardar_metricas(m: dict) -> None:
    METRICAS_JSON.parent.mkdir(exist_ok=True)
    METRICAS_JSON.write_text(json.dumps(m, indent=2, ensure_ascii=False))
