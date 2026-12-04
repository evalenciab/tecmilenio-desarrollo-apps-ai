"""Interfaz Streamlit del asistente de Supplier Risk. Consume la API REST de Flask.

    streamlit run app.py

Si no se define API_URL (variable de entorno o secreto), la API se levanta en un hilo del
mismo proceso, en localhost: asi funciona en Streamlit Community Cloud con un solo
despliegue y la interfaz sigue hablando HTTP con el servicio de inferencia.
"""
from __future__ import annotations

import os
import threading
import uuid
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

RAIZ = Path(__file__).resolve().parent
EJEMPLOS = {"Caja dañada": "caja_dano.jpg", "Caja dudosa": "caja_duda.jpg",
            "Caja íntegra": "caja_integra.jpg"}
NIVELES = {"dano": ("Daño detectado", st.error), "duda": ("Zona de incertidumbre", st.warning),
           "integra": ("Sin daño visible", st.success)}

st.set_page_config(page_title="Supplier Risk · Recibo inteligente", page_icon="📦", layout="wide")


@st.cache_resource(show_spinner="Cargando modelos…")
def api_url() -> str:
    url = os.environ.get("API_URL")
    if not url:
        try:
            url = st.secrets.get("API_URL")
        except Exception:  # no hay archivo de secretos
            url = None
    if url:
        return url.rstrip("/")
    from werkzeug.serving import make_server

    from api.server import create_app

    servidor = make_server("127.0.0.1", 0, create_app(), threaded=True)
    threading.Thread(target=servidor.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{servidor.server_port}"


def llamar(metodo: str, ruta: str, **kw) -> dict | None:
    """Toda falla de red o de la API se muestra como mensaje comprensible."""
    try:
        r = requests.request(metodo, api_url() + ruta, timeout=30,
                             headers={"X-Session-Id": st.session_state.sid}, **kw)
        datos = r.json()
    except requests.Timeout:
        st.error("El servicio tardó demasiado. Intenta de nuevo.")
        return None
    except (requests.RequestException, ValueError):
        st.error("No se pudo contactar al servicio de inferencia.")
        return None
    if not r.ok:
        st.error(f"{datos.get('error', 'Error')} (id {datos.get('request_id', '-')})")
        return None
    return datos


def enviar(texto: str, foto: tuple[str, bytes] | None = None) -> None:
    archivos = {"image": foto} if foto else None
    d = llamar("POST", "/agent", data={"message": texto, "session_id": st.session_state.sid},
               files=archivos)
    if d is None:
        return
    st.session_state.chat.append({"rol": "user", "texto": texto, "foto": foto[1] if foto else None})
    st.session_state.chat.append({"rol": "assistant", **d})
    st.session_state.pendiente = d["requiere_confirmacion"]


def reiniciar() -> None:
    llamar("DELETE", f"/session/{st.session_state.sid}")
    st.session_state.sid = uuid.uuid4().hex
    st.session_state.chat = []
    st.session_state.pendiente = False


st.session_state.setdefault("sid", uuid.uuid4().hex)
st.session_state.setdefault("chat", [])
st.session_state.setdefault("pendiente", False)
api_url()

with st.sidebar:
    st.header("📦 Recibo inteligente")
    st.caption("Supply Chain Solutions (empresa ficticia, datos sintéticos)")
    proveedor = st.text_input("Proveedor para las fotos de ejemplo", "104823", max_chars=6)
    st.subheader("Probar con una foto de ejemplo")
    for etiqueta, archivo in EJEMPLOS.items():
        if st.button(etiqueta, use_container_width=True):
            sufijo = f" del proveedor {proveedor}" if proveedor.strip() else ""
            enviar(f"revisa esta caja{sufijo}", (archivo, (RAIZ / "data" / "ejemplos" / archivo).read_bytes()))
    st.subheader("Consultas de ejemplo")
    for q in ("ayuda", "dame el proveedor 104823", "top 5 de alto riesgo", "como se calcula quality"):
        if st.button(q, use_container_width=True):
            enviar(q)
    st.divider()
    st.button("Borrar mi sesión", on_click=reiniciar, use_container_width=True)

st.title("Asistente de Supplier Risk e inspección de recibo")
st.info("Eres atendido por un sistema de IA. Sus dictámenes son probabilísticos y no sustituyen "
        "al inspector de calidad. No subas fotos con personas, etiquetas con datos personales ni "
        "información confidencial.")

t_chat, t_monitor, t_acerca = st.tabs(["Asistente", "Monitoreo", "Acerca y limitaciones"])

with t_chat:
    if not st.session_state.chat:
        st.write("Pregunta por un proveedor o adjunta la foto de una caja con el clip del cuadro de texto.")
    for m in st.session_state.chat:
        with st.chat_message(m["rol"]):
            if m["rol"] == "user":
                st.write(m["texto"] or "(foto)")
                if m["foto"]:
                    st.image(m["foto"], width=240)
                continue
            if m.get("dictamen"):
                titulo, caja = NIVELES[m["dictamen"]["nivel"]]
                caja(f"{titulo} · probabilidad de daño {m['dictamen']['p_dano']:.0%}")
                st.progress(min(1.0, m["dictamen"]["p_dano"]))
            st.code(m["respuesta"], language=None, wrap_lines=True)
            if m.get("plan"):
                with st.expander("¿Por qué? Plan seguido por el agente"):
                    for i, paso in enumerate(m["plan"], 1):
                        st.markdown(f"**{i}. {paso['nombre']}** — {paso['detalle']}")
            st.caption(f"capa {m['capa']} · intención {m['intencion']} · {m['ms']:.0f} ms")
    if st.session_state.pendiente:
        c1, c2 = st.columns(2)
        if c1.button("✅ Confirmar acción", use_container_width=True):
            enviar("confirmar")
            st.rerun()
        if c2.button("✖️ Cancelar", use_container_width=True):
            enviar("cancelar")
            st.rerun()
    entrada = st.chat_input("Escribe tu consulta o adjunta una foto", max_chars=500,
                            accept_file=True, file_type=["jpg", "jpeg", "png"])
    if entrada:
        foto = None
        if entrada.files:
            f = entrada.files[0]
            foto = (f.name, f.getvalue())
        antes = len(st.session_state.chat)
        enviar(entrada.text or "", foto)
        if len(st.session_state.chat) > antes:  # si hubo error, se queda visible
            st.rerun()

with t_monitor:
    st.button("Actualizar")
    m = llamar("GET", "/metrics")
    if m:
        c = st.columns(5)
        c[0].metric("Peticiones", m["peticiones"])
        c[1].metric("Latencia media", f"{m['latencia_ms_media']:.0f} ms")
        c[2].metric("Latencia p95", f"{m['latencia_ms_p95']:.0f} ms")
        c[3].metric("Errores 4xx / 5xx", f"{m['errores_4xx']} / {m['errores_5xx']}")
        c[4].metric("Tasa de fallback", f"{m['tasa_fallback']:.0%}")
        a, b = st.columns(2)
        for col, titulo, clave in ((a, "Intenciones", "por_intencion"), (b, "Acciones del agente", "por_accion")):
            col.subheader(titulo)
            col.dataframe(pd.DataFrame(m[clave].items(), columns=["nombre", "veces"]),
                          hide_index=True, use_container_width=True)
        if m["ultimos_errores"]:
            st.subheader("Últimos errores")
            st.dataframe(pd.DataFrame(m["ultimos_errores"]), hide_index=True, use_container_width=True)
        st.caption("Métricas desde el último arranque. No se guardan mensajes ni imágenes.")

with t_acerca:
    st.markdown("""
**Componentes**: clasificador de intenciones TF-IDF + SVM, ResNet50 con transferencia de
aprendizaje (cuantizado a TFLite) y un agente híbrido que coordina ambos.

**Límites conocidos**
- El clasificador visual solo se entrenó con **cajas de cartón** de un dataset público; ante
  cualquier otra imagen responderá igualmente «dañada» o «íntegra».
- La prueba incluyó solo 3 cajas íntegras distintas: la capacidad de reconocerlas está poco
  respaldada.
- El asistente entiende español y un conjunto cerrado de consultas.

**Privacidad**: las fotos se procesan en memoria y no se guardan. La sesión expira tras 30
minutos sin uso y puedes borrarla en el panel lateral.

**Datos**: proveedores sintéticos. Imágenes: *Cardboard Box Anomaly Detection* (Gabriel8,
Hugging Face), licencia CC BY-NC-SA 4.0, uso académico no comercial.
""")
