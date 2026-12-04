"""Evalua el modelo TFLite en el MISMO conjunto de prueba del Avance 2 (cajas no vistas)."""
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, precision_recall_fscore_support,
                             roc_auc_score)

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from src import vision_classifier as v
from src import vision_lite as vl

df = v.dividir_por_caja(v.inventario())
te = df[df.split == "test"]
clf = vl.ClasificadorCajas()
p, ms = [], []
for ruta in te.ruta:
    t0 = time.perf_counter()
    p.append(clf.p_good(ruta))
    ms.append((time.perf_counter() - t0) * 1000)
p = np.array(p)
u = vl.umbral()
y = (te.clase == "bad").astype(int).to_numpy()      # positiva = dano
pred = (p < u).astype(int)
pr, rc, f1, _ = precision_recall_fscore_support(y, pred, average="binary")
prm, rcm, f1m, _ = precision_recall_fscore_support(y, pred, average="macro")
original = json.loads((RAIZ / "evidencias" / "metricas-vision.json").read_text())
m = {
    "n_test": len(te), "umbral_good": u, "accuracy": accuracy_score(y, pred),
    "precision_bad": pr, "recall_bad": rc, "f1_bad": f1,
    "precision_macro": prm, "recall_macro": rcm, "f1_macro": f1m,
    "roc_auc": roc_auc_score(1 - y, p),
    "matriz_confusion": confusion_matrix(y, pred, labels=[1, 0]).tolist(),
    "acuerdo_con_keras": float(np.mean((np.array(original["p_good"]) >= u) == (p >= u))),
    "latencia_ms_media": float(np.mean(ms)), "latencia_ms_p95": float(np.percentile(ms, 95)),
    "tamano_mb": round(vl.MODELO.stat().st_size / 1e6, 1),
}
(RAIZ / "evidencias" / "metricas-vision-tflite.json").write_text(json.dumps(m, indent=2))
print(json.dumps(m, indent=2))
