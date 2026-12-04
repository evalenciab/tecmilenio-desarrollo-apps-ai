"""Convierte el ResNet50 entrenado (.keras) a TFLite con cuantizacion de rango dinamico.

Requiere TensorFlow (solo en la maquina de desarrollo):
    python scripts/convertir_tflite.py ../Avance-02/modelos/resnet50_cajas.keras
"""
import sys
import tempfile
from pathlib import Path

import tensorflow as tf

RAIZ = Path(__file__).resolve().parents[1]


def main(origen: str) -> None:
    modelo = tf.keras.models.load_model(origen)
    # Grafo de inferencia: mismas capas y pesos, sin el aumento aleatorio (no convertible
    # a TFLite y solo activo en entrenamiento).
    keras = tf.keras
    base = modelo.get_layer("resnet50")
    gap = next(c for c in modelo.layers if isinstance(c, keras.layers.GlobalAveragePooling2D))
    entrada = keras.Input((224, 224, 3))
    x = keras.applications.resnet50.preprocess_input(entrada)
    x = gap(base(x, training=False))
    modelo = keras.Model(entrada, modelo.get_layer("p_good")(x))
    with tempfile.TemporaryDirectory() as tmp:
        modelo.export(tmp, verbose=False)
        conv = tf.lite.TFLiteConverter.from_saved_model(tmp)
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        destino = RAIZ / "modelos" / "resnet50_cajas_q.tflite"
        destino.write_bytes(conv.convert())
    print(destino, f"{destino.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main(sys.argv[1])
