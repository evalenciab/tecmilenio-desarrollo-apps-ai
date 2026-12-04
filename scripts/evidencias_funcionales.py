"""Pruebas funcionales y de carga contra la API real (python -m api.server en marcha).

    python scripts/evidencias_funcionales.py [URL]
"""
import csv
import json
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

RAIZ = Path(__file__).resolve().parents[1]
URL = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else "http://127.0.0.1:5001"
EJ = RAIZ / "data" / "ejemplos"
SID = uuid.uuid4().hex


def foto(nombre):
    return {"image": (nombre, (EJ / nombre).read_bytes())}


def agente(mensaje, imagen=None):
    return requests.post(f"{URL}/agent", data={"message": mensaje, "session_id": SID},
                         files=foto(imagen) if imagen else None, timeout=30)


# (id, descripcion, llamada, estado esperado, fragmento esperado en el JSON)
CASOS = [
    ("F01", "Estado del servicio", lambda: requests.get(f"{URL}/health"), 200, '"estado":"ok"'),
    ("F02", "Saludo", lambda: agente("hola"), 200, '"intencion":"saludo"'),
    ("F03", "Consulta de proveedor", lambda: agente("dame el proveedor 110455"), 200, "Globex"),
    ("F04", "Contexto conversacional", lambda: agente("y el desglose de quality?"), 200, "consultar_metrico"),
    ("F05", "Fuera de dominio", lambda: agente("cuánto cuesta el flete a Monterrey"), 200, '"intencion":"fallback"'),
    ("F06", "Clasificación visual", lambda: requests.post(f"{URL}/predict-image", files=foto("caja_dano.jpg")), 200, '"clase":"bad"'),
    ("F07", "Caja dañada sin proveedor", lambda: requests.post(f"{URL}/agent", files=foto("caja_dano.jpg"), data={"message": "revisa"}), 200, "PEDIR_PROVEEDOR"),
    ("F08", "Caja dañada de proveedor en riesgo alto", lambda: agente("revisa esta caja del proveedor 104823", "caja_dano.jpg"), 200, "RETENER_ESCALAR"),
    ("F09", "Confirmación humana", lambda: agente("confirmar"), 200, "NC-SESIÓN-001"),
    ("F10", "Caja dudosa", lambda: agente("caja del proveedor 110455", "caja_duda.jpg"), 200, "REVISION_HUMANA"),
    ("F11", "Caja íntegra", lambda: agente("caja del proveedor 110455", "caja_integra.jpg"), 200, '"accion":"ACEPTAR"'),
    ("E01", "Archivo que no es imagen", lambda: requests.post(f"{URL}/predict-image", files={"image": ("a.jpg", b"texto")}), 415, "error"),
    ("E02", "Archivo de 6 MB", lambda: requests.post(f"{URL}/predict-image", files={"image": ("a.jpg", b"0" * 6_000_000)}), 413, "5 MB"),
    ("E03", "Mensaje demasiado largo", lambda: requests.post(f"{URL}/chat", json={"message": "x" * 600}), 400, "excede"),
    ("E04", "Cuerpo sin JSON", lambda: requests.post(f"{URL}/chat", data="hola"), 400, "JSON"),
    ("E05", "Ruta inexistente", lambda: requests.get(f"{URL}/nada"), 404, "no encontrada"),
]


def main():
    filas = []
    for cid, desc, llamada, estado, frag in CASOS:
        t0 = time.perf_counter()
        r = llamada()
        ms = (time.perf_counter() - t0) * 1000
        cuerpo = json.dumps(r.json(), ensure_ascii=False, separators=(",", ":"))
        ok = r.status_code == estado and frag in cuerpo
        filas.append({"id": cid, "caso": desc, "http_esperado": estado, "http_obtenido": r.status_code,
                      "ms": round(ms), "resultado": "OK" if ok else "FALLA"})
        print(filas[-1])
    with (RAIZ / "evidencias" / "pruebas-funcionales.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=filas[0])
        w.writeheader()
        w.writerows(filas)

    # Carga: N usuarios simultaneos. El limite por minuto es por sesion, se usan muchas.
    carga = []
    imagen = (EJ / "caja_dano.jpg").read_bytes()
    for ruta in ("/chat", "/predict-image"):
        for usuarios in (1, 5, 10, 20):
            def una(i):
                h = {"X-Session-Id": uuid.uuid4().hex}
                t0 = time.perf_counter()
                if ruta == "/chat":
                    r = requests.post(URL + ruta, json={"message": "top 5 de alto riesgo"}, headers=h, timeout=60)
                else:
                    r = requests.post(URL + ruta, files={"image": ("c.jpg", imagen)}, headers=h, timeout=60)
                return r.status_code, (time.perf_counter() - t0) * 1000
            t0 = time.perf_counter()
            with ThreadPoolExecutor(usuarios) as ex:
                res = list(ex.map(una, range(100)))
            seg = time.perf_counter() - t0
            ms = [m for _, m in res]
            carga.append({"ruta": ruta, "concurrencia": usuarios, "peticiones": 100,
                          "errores": sum(s != 200 for s, _ in res), "rps": round(100 / seg, 1),
                          "p50_ms": round(float(np.percentile(ms, 50)), 1),
                          "p95_ms": round(float(np.percentile(ms, 95)), 1)})
            print(carga[-1])
    (RAIZ / "evidencias" / "carga.json").write_text(json.dumps(carga, indent=2))


if __name__ == "__main__":
    main()
