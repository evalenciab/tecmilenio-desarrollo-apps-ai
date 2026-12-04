"""Descarga el dataset publico de cajas de carton y deja copias reducidas a 224 px.

Fuente: Gabriel8/cardboard-box-anomaly-detection (Hugging Face), CC BY-NC-SA 4.0.
Las fotos originales pesan ~2 GB; se descargan a data/raw_imagenes (ignorado por git) y
se reducen a data/imagenes/{good,bad}/ (lado mayor 256 px) que si se versiona.
"""
from pathlib import Path
from huggingface_hub import snapshot_download
from PIL import Image

RAIZ = Path(__file__).resolve().parent
RAW, OUT = RAIZ / "raw_imagenes", RAIZ / "imagenes"

def main() -> None:
    snapshot_download("Gabriel8/cardboard-box-anomaly-detection", repo_type="dataset",
                      local_dir=RAW, allow_patterns=["test/*/*.jpg", "train/*/*.jpg"])
    n = 0
    for p in sorted(RAW.glob("*/*/*.jpg")):
        clase = p.parent.name
        dst = OUT / clase / p.name
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        im = Image.open(p).convert("RGB")
        im.thumbnail((256, 256))
        im.save(dst, quality=90)
        n += 1
    print(f"{n} imagenes reducidas ->", OUT)

if __name__ == "__main__":
    main()
