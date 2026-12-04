"""Entrena y evalua el clasificador visual y deja las evidencias en evidencias/.

    python -m src.run_vision            # entrena (~10-20 min en CPU) y evalua
    python -m src.run_vision --evaluar  # solo evalua el modelo guardado
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

from src import vision_classifier as v

EV = v.RAIZ / "evidencias"


def fig_curvas(h: dict) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for a, k, t in zip(ax, ("loss", "accuracy"), ("Pérdida", "Exactitud")):
        a.plot(h[k], label="entrenamiento"); a.plot(h["val_" + k], label="validación")
        a.axvline(h["fase1_epocas"] - 0.5, color="gray", ls="--", lw=1)
        a.set_title(t); a.set_xlabel("época"); a.legend()
    ax[0].text(h["fase1_epocas"], ax[0].get_ylim()[1] * 0.9, " fine-tuning →", fontsize=8, color="gray")
    fig.tight_layout(); fig.savefig(EV / "curvas-entrenamiento.png", dpi=150); plt.close(fig)


def fig_matriz(m: dict) -> None:
    cm = np.array(m["matriz_confusion"])
    fig, ax = plt.subplots(figsize=(3.8, 3.4))
    ax.imshow(cm, cmap="Blues")
    et = ["bad (dañada)", "good (íntegra)"]
    ax.set_xticks([0, 1], et); ax.set_yticks([0, 1], et)
    ax.set_xlabel("Predicción"); ax.set_ylabel("Real"); ax.set_title("Matriz de confusión (prueba)")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14)
    fig.tight_layout(); fig.savefig(EV / "matriz-confusion-vision.png", dpi=150); plt.close(fig)


def fig_roc(df_te, m: dict) -> None:
    y = (df_te["clase"] == "good").astype(int).to_numpy()
    fpr, tpr, _ = roc_curve(y, m["p_good"])
    fig, ax = plt.subplots(figsize=(3.8, 3.4))
    ax.plot(fpr, tpr, label=f"AUC = {m['roc_auc']:.3f}"); ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("Tasa de falsos positivos"); ax.set_ylabel("Tasa de verdaderos positivos")
    ax.set_title("Curva ROC (prueba)"); ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(EV / "roc-vision.png", dpi=150); plt.close(fig)


def gradcam(modelo, ruta: str):
    """Mapa Grad-CAM sobre la ultima capa convolucional de ResNet50 (Tema 10 §10.4)."""
    tf = v._tf()
    img = tf.image.resize(tf.io.decode_jpeg(tf.io.read_file(ruta), channels=3), (v.TAM, v.TAM))[None]
    base = modelo.get_layer("resnet50")
    # submodelo: preprocesado -> mapas conv5 -> cabeza
    x = tf.keras.applications.resnet50.preprocess_input(tf.identity(img))
    with tf.GradientTape() as tape:
        mapas = base(x, training=False)
        tape.watch(mapas)
        y = mapas
        for capa in modelo.layers[modelo.layers.index(base) + 1:]:
            y = capa(y, training=False)
        score = y[:, 0]
    g = tape.gradient(score, mapas)
    w = tf.reduce_mean(g, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(w * mapas, axis=-1))[0].numpy()
    cam = cam / (cam.max() + 1e-8)
    return img[0].numpy().astype("uint8"), cam


def fig_gradcam(modelo, df_te) -> None:
    import PIL.Image as Image
    muestras = []
    for clase in ("bad", "good"):
        sub = df_te[df_te.clase == clase].sample(3, random_state=7)
        muestras += sub["ruta"].tolist()
    fig, ax = plt.subplots(2, 6, figsize=(12, 4.4))
    for k, ruta in enumerate(muestras):
        img, cam = gradcam(modelo, ruta)
        cls, conf = v.predecir_imagen(modelo, ruta)
        real = Path(ruta).parent.name
        a, b = ax[0, k], ax[1, k]
        a.imshow(img); a.axis("off"); a.set_title(f"real: {real}\npred: {cls} ({conf:.0%})", fontsize=8)
        cam_r = np.array(Image.fromarray((cam * 255).astype("uint8")).resize((v.TAM, v.TAM), Image.BILINEAR)) / 255
        b.imshow(img); b.imshow(cam_r, cmap="jet", alpha=0.45); b.axis("off")
    fig.suptitle("Grad-CAM: regiones que más influyen en la decisión (fila inferior)", fontsize=10)
    fig.tight_layout(); fig.savefig(EV / "gradcam-vision.png", dpi=150); plt.close(fig)


def fig_muestras(df) -> None:
    import PIL.Image as Image
    fig, ax = plt.subplots(2, 5, figsize=(11, 4.6))
    for i, clase in enumerate(("good", "bad")):
        sub = df[df.clase == clase].sample(5, random_state=3)
        for j, ruta in enumerate(sub["ruta"]):
            ax[i, j].imshow(Image.open(ruta)); ax[i, j].axis("off")
            ax[i, j].set_title(f"{clase} · caja {Path(ruta).name.split('_')[1][3:]}", fontsize=8)
    fig.tight_layout(); fig.savefig(EV / "muestras-dataset.png", dpi=130); plt.close(fig)


def main() -> None:
    EV.mkdir(exist_ok=True)
    if "--evaluar" in sys.argv:
        modelo, historia = v.cargar_modelo(), None
        df = v.dividir_por_caja(v.inventario())
    else:
        modelo, historia, df = v.entrenar()
    te = df[df.split == "test"]
    m05 = v.evaluar(modelo, te, 0.5)                       # umbral por defecto
    u = v.elegir_umbral(modelo, df[df.split == "val"])      # elegido SOLO con validacion
    m = v.evaluar(modelo, te, u)
    m["con_umbral_0.5"] = {k: x for k, x in m05.items() if k != "p_good"}
    v.guardar_metricas({**m, "split": v.resumen_split(df).to_dict() and {
        s: {c: int((df[(df.split == s) & (df.clase == c)]).shape[0]) for c in v.CLASES}
        for s in ("train", "val", "test")}})
    fig_muestras(df); fig_matriz(m); fig_roc(te, m); fig_gradcam(modelo, te)
    if historia:
        fig_curvas(historia)
    print({k: round(x, 3) for k, x in m.items() if isinstance(x, float)}, m["matriz_confusion"])


if __name__ == "__main__":
    main()
