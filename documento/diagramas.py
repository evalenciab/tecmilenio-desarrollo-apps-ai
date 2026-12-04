"""Genera los diagramas de arquitectura (SVG -> PNG con Playwright)."""
from html import escape
from pathlib import Path

from playwright.sync_api import sync_playwright

FIG = Path(__file__).resolve().parent / "figuras"
AZUL, VERDE, NARANJA, GRIS, LILA = "#dbeafe", "#dcfce7", "#ffedd5", "#f1f5f9", "#ede9fe"


def caja(x, y, w, h, titulo, lineas=(), color=GRIS):
    s = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{color}" stroke="#334155" stroke-width="1.4"/>'
    cy = y + h / 2 - len(lineas) * 9 + 5
    s += f'<text x="{x + w / 2}" y="{cy}" text-anchor="middle" font-weight="700" font-size="16">{escape(titulo)}</text>'
    for i, t in enumerate(lineas, 1):
        s += f'<text x="{x + w / 2}" y="{cy + i * 19}" text-anchor="middle" font-size="13">{escape(t)}</text>'
    return s


def flecha(puntos, etiqueta="", ex=0, ey=0, punteada=False):
    d = "M" + " L".join(f"{x},{y}" for x, y in puntos)
    dash = ' stroke-dasharray="6 4"' if punteada else ""
    s = f'<path d="{d}" fill="none" stroke="#334155" stroke-width="1.6" marker-end="url(#f)"{dash}/>'
    if etiqueta:
        s += f'<text x="{ex}" y="{ey}" font-size="12" fill="#475569" text-anchor="middle">{escape(etiqueta)}</text>'
    return s


def guardar(nombre, w, h, cuerpo, pagina):
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" font-family="Helvetica,Arial" fill="#0f172a">'
           '<defs><marker id="f" markerWidth="10" markerHeight="8" refX="8" refY="4" orient="auto">'
           f'<path d="M0,0 L9,4 L0,8z" fill="#334155"/></marker></defs><rect width="100%" height="100%" fill="white"/>{cuerpo}</svg>')
    FIG.mkdir(exist_ok=True)
    (FIG / f"{nombre}.svg").write_text(svg, encoding="utf-8")
    pagina.set_viewport_size({"width": w, "height": h})
    pagina.set_content(f"<body style='margin:0'>{svg}</body>")
    pagina.screenshot(path=FIG / f"{nombre}.png")


def arquitectura():
    c = caja(360, 15, 280, 60, "Usuario", ["analista / inspector de recibo"])
    c += caja(300, 120, 400, 75, "Interfaz web · Streamlit", ["chat, foto, confirmación, monitoreo"], AZUL)
    c += caja(300, 250, 400, 85, "API REST · Flask", ["/chat  /predict-image  /agent", "validación, sesiones, límite de peticiones"], VERDE)
    c += caja(300, 390, 400, 75, "Agente híbrido", ["capa reactiva + capa deliberativa"], NARANJA)
    c += caja(20, 520, 300, 85, "NLP", ["TF-IDF + SVM + reglas", "entidades y contexto"], LILA)
    c += caja(350, 520, 300, 85, "Visión", ["ResNet50 (TFLite, 23.9 MB)", "P(daño), umbral 0.82"], LILA)
    c += caja(680, 520, 300, 85, "Conocimiento y política", ["400 proveedores sintéticos", "matriz riesgo × spend"], LILA)
    c += caja(740, 250, 240, 85, "Monitoreo", ["/metrics, /health", "bitácora sin contenido"])
    c += caja(20, 120, 220, 75, "Despliegue", ["GitHub →", "Streamlit Community Cloud"])
    c += caja(20, 250, 220, 85, "Cloudflare Tunnel", ["URL temporal para", "consumir la API"])
    c += flecha([(500, 75), (500, 118)]) + flecha([(500, 195), (500, 248)], "HTTP (JSON / multipart)", 600, 227)
    c += flecha([(500, 335), (500, 388)])
    for x in (170, 500, 830):
        c += flecha([(500, 465), (500, 492), (x, 492), (x, 518)])
    c += flecha([(700, 292), (738, 292)]) + flecha([(240, 292), (298, 292)], punteada=True)
    c += flecha([(240, 157), (298, 157)], punteada=True)
    return 1000, 625, c


def agente():
    c = caja(330, 10, 300, 55, "Percepción", ["texto, foto, memoria de sesión"], AZUL)
    c += caja(330, 105, 300, 65, "¿Requiere decidir?", ["foto, o seguimiento de una foto"])
    c += caja(20, 220, 320, 120, "Capa reactiva", ["entrada vacía o muy larga", "confirmar / cancelar", "consultas → chatbot"], VERDE)
    c += caja(620, 220, 320, 55, "1. Percibir (ResNet50)", [], NARANJA)
    c += caja(620, 300, 320, 55, "2. Identificar proveedor", [], NARANJA)
    c += caja(620, 380, 320, 55, "3. Consultar riesgo", [], NARANJA)
    c += caja(620, 460, 320, 55, "4. Revisar memoria", [], NARANJA)
    c += caja(620, 540, 320, 65, "5. Decidir (política π)", ["capa deliberativa"], NARANJA)
    c += caja(250, 540, 300, 65, "6. Proponer", ["confirmación humana si retiene"], LILA)
    c += caja(250, 660, 300, 55, "Respuesta + traza", ["actualiza la memoria"], AZUL)
    c += flecha([(480, 65), (480, 103)])
    c += flecha([(330, 137), (180, 137), (180, 218)], "no", 250, 130)
    c += flecha([(630, 137), (780, 137), (780, 218)], "sí", 710, 130)
    for y in (275, 355, 435, 515):
        c += flecha([(780, y), (780, y + 23)])
    c += flecha([(620, 572), (552, 572)]) + flecha([(400, 605), (400, 658)])
    c += flecha([(180, 340), (180, 687), (248, 687)])
    return 960, 730, c


with sync_playwright() as pw:
    nav = pw.chromium.launch()
    pag = nav.new_page(device_scale_factor=2)
    for nombre, fn in (("arquitectura-final", arquitectura), ("flujo-agente", agente)):
        guardar(nombre, *fn(), pag)
    nav.close()
