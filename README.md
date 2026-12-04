# Asistente inteligente de Supplier Risk e inspección de recibo

Aplicación web que integra un chatbot (NLP), un clasificador visual de cajas (ResNet50) y un
agente híbrido, con interfaz en Streamlit y API REST en Flask. Proyecto final de *Desarrollo
de aplicaciones con inteligencia artificial*. Supply Chain Solutions es una empresa ficticia y
todos los datos de proveedores son sintéticos.

**App:** [https://elias-valencia-tecmilenio-desarrollo-apps-ai.streamlit.app/](https://elias-valencia-tecmilenio-desarrollo-apps-ai.streamlit.app/)

![Arquitectura](documento/figuras/arquitectura-final.png)

## Ejecutar en local (Python 3.12)

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py                    # interfaz + API embebida
.venv/bin/python -m api.server                    # solo la API, http://127.0.0.1:5001
.venv/bin/python -m unittest discover -s tests    # 51 pruebas
```

## API

| Método y ruta | Entrada |
|---|---|
| `GET /health`, `GET /metrics` | — |
| `POST /chat` | JSON `{"message", "session_id"?}` |
| `POST /predict-image` | multipart `image` (JPG/PNG, ≤ 5 MB) |
| `POST /agent` | multipart `message`, `image`, `session_id` |
| `DELETE /session/<id>` | — |

```bash
curl -F "image=@data/ejemplos/caja_dano.jpg" http://127.0.0.1:5001/predict-image
```

## Despliegue

**Streamlit Community Cloud:** *Create app* → este repositorio, rama `main`, archivo `app.py` →
*Advanced settings* → **Python 3.12**. No necesita secretos. (Opcional: secreto `API_URL` para
usar una API externa.)

**Cloudflare Tunnel** (API pública temporal desde tu equipo):

```bash
brew install cloudflared
bash scripts/tunel.sh          # imprime https://<algo>.trycloudflare.com
curl https://<algo>.trycloudflare.com/health
```

La URL cambia en cada arranque y deja de funcionar al cerrar el script. La API no tiene
autenticación: ciérrala al terminar.

## Estructura

```
app.py            interfaz Streamlit
api/server.py     API Flask
src/agent.py      agente híbrido (reactivo + deliberativo)
src/              NLP, visión, reglas de negocio, monitoreo
modelos/          clasificador de intenciones y ResNet50 cuantizado (23.9 MB)
data/             datos sintéticos, intenciones, imágenes y ejemplos
tests/            pruebas funcionales
evidencias/       métricas, capturas, pruebas de carga
scripts/          conversión y evaluación del modelo, evidencias, túnel
```

Para entrenar o convertir el modelo: `pip install -r requirements-dev.txt`.

## Resultados

| Componente | Métrica |
|---|---|
| Intenciones (221 mensajes de plantillas no vistas) | exactitud 79.2 %, F1 macro 0.787 |
| Visión, TFLite (112 fotos de 9 cajas no vistas) | exactitud 86.6 %, *recall* de daño 87.1 %, ROC-AUC 0.957 |
| Pruebas contra la API en marcha | 15/16 (falla conocida: una pregunta ajena cercana al dominio) |

## Datos y licencia

Imágenes: [Cardboard Box Anomaly Detection](https://huggingface.co/datasets/Gabriel8/cardboard-box-anomaly-detection)
(Gabriel8), **CC BY-NC-SA 4.0**: uso no comercial, con atribución. Las copias de
`data/imagenes/` y `data/ejemplos/` conservan esa licencia.
