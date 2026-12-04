"""Capturas de la interfaz con Playwright.  python scripts/capturas.py URL [carpeta]"""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

RAIZ = Path(__file__).resolve().parents[1]
URL = sys.argv[1]
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else RAIZ / "evidencias" / "capturas"
OUT.mkdir(parents=True, exist_ok=True)


def listo(p):
    p.wait_for_timeout(2500)


with sync_playwright() as pw:
    nav = pw.chromium.launch()
    p = nav.new_page(viewport={"width": 1280, "height": 1100})
    p.goto(URL)
    p.get_by_text("Asistente de Supplier Risk").first.wait_for(timeout=90000)
    listo(p)
    p.screenshot(path=OUT / "01-inicio.png")
    p.get_by_role("button", name="dame el proveedor 104823").click()
    listo(p)
    p.screenshot(path=OUT / "02-chat.png")
    p.get_by_role("button", name="Borrar mi sesión").click()
    listo(p)
    p.get_by_role("button", name="Caja dañada").click()
    listo(p)
    p.get_by_text("¿Por qué?").click()
    p.wait_for_timeout(800)
    p.screenshot(path=OUT / "03-inspeccion.png")
    p.get_by_role("button", name="Confirmar acción").click()
    listo(p)
    p.screenshot(path=OUT / "04-confirmacion.png")
    p.get_by_role("button", name="Borrar mi sesión").click()
    listo(p)
    p.get_by_role("button", name="Caja íntegra").click()
    listo(p)
    p.screenshot(path=OUT / "05-caja-integra.png")
    p.get_by_role("tab", name="Monitoreo").click()
    p.get_by_role("button", name="Actualizar").click()
    listo(p)
    p.screenshot(path=OUT / "06-monitoreo.png")
    p.get_by_role("tab", name="Acerca y limitaciones").click()
    p.wait_for_timeout(800)
    p.screenshot(path=OUT / "07-acerca.png")
    nav.close()
print(*sorted(OUT.glob("*.png")), sep="\n")
