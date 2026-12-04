"""Genera el documento Word final sobre la plantilla de Tecmilenio.

    python documento/construir.py

Los enlaces salen de documento/despliegue.json y las capturas del despliegue de
evidencias/despliegue/*.png (el nombre del archivo se usa como pie de figura).
"""
import json
import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

DOC = Path(__file__).resolve().parent
RAIZ = DOC.parent
SALIDA = RAIZ.parent / "Proyecto Final - Entrega.docx"
FUENTE = "Arial"
VERDE = RGBColor(0x00, 0x66, 0x4F)


def reemplazar(raiz, viejo, nuevo):
    for t in raiz.iter(qn("w:t")):
        if t.text and viejo in t.text:
            t.text = t.text.replace(viejo, nuevo)
            return True
    return False


def portada(d):
    """Cambia actividad y fecha; borra el contenido que sigue a la portada."""
    cuerpo = d.element.body
    for p in list(cuerpo.iter(qn("w:p"))):
        textos = list(p.iter(qn("w:t")))
        junto = "".join(t.text or "" for t in textos)
        for viejo, nuevo in (("Avance de Proyecto 2", "Proyecto Final"),
                             ("15 de noviembre de 2026", "3 de diciembre de 2026")):
            if viejo in junto and textos:
                textos[0].text = junto.replace(viejo, nuevo)
                for t in textos[1:]:
                    t.text = ""
                textos[0].set(qn("xml:space"), "preserve")
    intro = next(p for p in d.paragraphs if p.text.strip() == "Introducción")
    borrar, activo = [], False
    for hijo in cuerpo.iterchildren():
        activo = activo or hijo is intro._p
        if activo and hijo.tag != qn("w:sectPr"):
            borrar.append(hijo)
    for h in borrar:
        cuerpo.remove(h)


def estilos(d):
    normal = d.styles["Normal"]
    normal.font.name, normal.font.size = FUENTE, Pt(11)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), FUENTE)
    from docx.enum.style import WD_STYLE_TYPE
    for nivel, tam in ((1, 14), (2, 12)):
        nombre = f"Heading {nivel}"
        try:
            s = d.styles[nombre]
        except KeyError:
            s = d.styles.add_style(nombre, WD_STYLE_TYPE.PARAGRAPH)
            s.base_style = normal
            ppr = s.element.get_or_add_pPr()
            o = OxmlElement("w:outlineLvl")
            o.set(qn("w:val"), str(nivel - 1))
            ppr.append(o)
        s.font.name, s.font.size, s.font.bold = FUENTE, Pt(tam), True
        s.font.color.rgb = VERDE
        s.paragraph_format.space_before = Pt(12)
        s.paragraph_format.space_after = Pt(6)
        s.paragraph_format.keep_with_next = True


def parrafo(d, texto="", antes=0, despues=6, interlinea=1.15, alinear=WD_ALIGN_PARAGRAPH.JUSTIFY):
    p = d.add_paragraph()
    f = p.paragraph_format
    f.space_before, f.space_after, f.line_spacing = Pt(antes), Pt(despues), interlinea
    p.alignment = alinear
    for i, trozo in enumerate(re.split(r"\*\*(.+?)\*\*", texto)):
        if trozo:
            r = p.add_run(trozo)
            r.bold = bool(i % 2)
    return p


def sombrear(celda, color):
    s = OxmlElement("w:shd")
    s.set(qn("w:val"), "clear")
    s.set(qn("w:fill"), color)
    celda._tc.get_or_add_tcPr().append(s)


def tabla(d, filas):
    t = d.add_table(rows=len(filas), cols=len(filas[0]))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    bordes = OxmlElement("w:tblBorders")
    for lado in ("top", "left", "bottom", "right", "insideH", "insideV"):
        b = OxmlElement(f"w:{lado}")
        b.set(qn("w:val"), "single")
        b.set(qn("w:sz"), "4")
        b.set(qn("w:color"), "A0AEC0")
        bordes.append(b)
    t._tbl.tblPr.append(bordes)
    for i, fila in enumerate(filas):
        for j, valor in enumerate(fila):
            c = t.cell(i, j)
            c.text = ""
            p = c.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(valor)
            r.font.size, r.bold = Pt(9), i == 0
            if i == 0:
                sombrear(c, "DCEFE8")
    marca = OxmlElement("w:tblHeader")
    t.rows[0]._tr.get_or_add_trPr().append(marca)


def imagen(d, ruta, ancho=13.0, alto=8.0):
    from PIL import Image
    with Image.open(ruta) as im:
        w, h = im.size
    cm = min(ancho, alto * w / h)
    p = d.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(ruta), width=Cm(cm))


def capturas_despliegue(d):
    fotos = sorted((RAIZ / "evidencias" / "despliegue").glob("*.png"))
    if not fotos:
        p = parrafo(d, "**[PENDIENTE: insertar capturas del despliegue en evidencias/despliegue/ "
                       "y volver a ejecutar documento/construir.py]**")
        p.runs[0].font.color.rgb = RGBColor(0xC0, 0, 0)
    for i, f in enumerate(fotos, 1):
        imagen(d, f, alto=7)
        parrafo(d, f"**Captura {i}.** {f.stem.lstrip('0123456789-_ ').replace('-', ' ').capitalize()}.",
                alinear=WD_ALIGN_PARAGRAPH.CENTER)


def construir():
    d = Document(DOC / "plantilla.docx")
    portada(d)
    estilos(d)
    d.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
    enlaces = json.loads((DOC / "despliegue.json").read_text())
    md = (DOC / "proyecto-final.md").read_text(encoding="utf-8")
    for k, v in enlaces.items():
        md = md.replace("{{%s}}" % k, v or "[PENDIENTE]")
    lineas = md.split("\n")
    i = 0
    while i < len(lineas):
        x = lineas[i]
        if x.startswith("```"):
            bloque = []
            i += 1
            while not lineas[i].startswith("```"):
                bloque.append(lineas[i])
                i += 1
            p = parrafo(d, interlinea=1.0, alinear=WD_ALIGN_PARAGRAPH.LEFT)
            p.clear()
            r = p.add_run("\n".join(bloque))
            r.font.name, r.font.size = "Courier New", Pt(9)
        elif x.startswith("|"):
            filas = []
            while i < len(lineas) and lineas[i].startswith("|"):
                if not set(lineas[i]) <= set("|-: "):
                    filas.append([c.strip() for c in lineas[i].strip("|").split("|")])
                i += 1
            tabla(d, filas)
            continue
        elif x.startswith("## "):
            d.add_paragraph(x[3:], style="Heading 2")
        elif x.startswith("# "):
            d.add_paragraph(x[2:], style="Heading 1")
        elif x.startswith("!["):
            imagen(d, (DOC / re.search(r"\((.+)\)", x)[1]).resolve())
        elif x == "{{capturas_despliegue}}":
            capturas_despliegue(d)
        elif re.match(r"^(- |\d+\. )", x):
            marca = "•" if x.startswith("- ") else x.split(" ")[0]
            p = parrafo(d, f"{marca}\t{x.split(' ', 1)[1]}", despues=2)
            p.paragraph_format.left_indent = Cm(1.25)
            p.paragraph_format.first_line_indent = Cm(-0.6)
            p.paragraph_format.tab_stops.add_tab_stop(Cm(1.25))
        elif re.match(r"^\*\*(Tabla|Figura) \d+", x):
            p = parrafo(d, x, antes=4, despues=10, interlinea=1.0, alinear=WD_ALIGN_PARAGRAPH.CENTER)
            for r in p.runs:
                r.font.size = Pt(9)
        elif x.strip():
            p = parrafo(d, x)
            if md.index("# Referencias") < md.find(x):
                p.paragraph_format.left_indent = Cm(1.25)
                p.paragraph_format.first_line_indent = Cm(-1.25)
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        i += 1
    d.save(SALIDA)
    print(SALIDA)


if __name__ == "__main__":
    construir()
