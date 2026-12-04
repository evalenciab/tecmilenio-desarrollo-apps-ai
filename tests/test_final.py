"""Pruebas funcionales de la aplicacion integrada: agente y API REST."""
import io
import sys
import unittest
from pathlib import Path

from PIL import Image

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from api.server import create_app
from src.agent import Agente, politica
from src.monitoring import Monitor

DANADA = (RAIZ / "data" / "ejemplos" / "caja_dano.jpg").read_bytes()
INTEGRA = (RAIZ / "data" / "ejemplos" / "caja_integra.jpg").read_bytes()


class TestPolitica(unittest.TestCase):
    def test_tabla_de_decision(self):
        casos = [(("integra", True, "Alto", "CRÍTICA", 3), "ACEPTAR"),
                 (("duda", True, "Alto", "CRÍTICA", 0), "REVISION_HUMANA"),
                 (("dano", False, None, None, 0), "PEDIR_PROVEEDOR"),
                 (("dano", True, "Bajo", "BAJA", 0), "RETENER_NC"),
                 (("dano", True, "Bajo", "BAJA", 1), "RETENER_ESCALAR"),
                 (("dano", True, "Alto", "MEDIA", 0), "RETENER_ESCALAR")]
        for entrada, esperado in casos:
            self.assertEqual(politica(*entrada)[0], esperado, entrada)


class TestAgente(unittest.TestCase):
    def setUp(self):
        self.a = Agente()

    def test_consulta_es_reactiva(self):
        d = self.a.procesar("dame el proveedor 104823")
        self.assertEqual((d.capa, d.intencion), ("reactiva", "consultar_proveedor"))

    def test_foto_danada_delibera_y_pide_confirmacion(self):
        d = self.a.procesar("revisa esta caja del proveedor 104823", DANADA, "c.jpg")
        self.assertEqual((d.capa, d.accion), ("deliberativa", "RETENER_ESCALAR"))
        self.assertTrue(d.requiere_confirmacion)
        self.assertEqual([p.nombre for p in d.plan],
                         ["percibir", "identificar proveedor", "consultar riesgo", "revisar memoria", "decidir"])
        self.assertIn("NC-SESIÓN-001", self.a.procesar("confirmar").respuesta)
        self.assertEqual(self.a.procesar("confirmar").intencion, "sin_pendiente")

    def test_sin_proveedor_lo_pide_y_completa_el_plan(self):
        d = self.a.procesar("revisa esta caja", DANADA, "c.jpg")
        self.assertEqual(d.accion, "PEDIR_PROVEEDOR")
        self.assertFalse(d.requiere_confirmacion)
        d = self.a.procesar("es del proveedor 104823")
        self.assertEqual(d.accion, "RETENER_ESCALAR")
        self.assertTrue(d.requiere_confirmacion)

    def test_cancelar(self):
        self.a.procesar("caja del proveedor 104823", DANADA, "c.jpg")
        self.assertEqual(self.a.procesar("cancelar").intencion, "cancelar")
        self.assertIsNone(self.a.pendiente)

    def test_integra_se_acepta(self):
        d = self.a.procesar("revisa la caja del proveedor 104823", INTEGRA, "c.jpg")
        self.assertEqual(d.accion, "ACEPTAR")

    def test_memoria_no_se_comparte(self):
        self.a.procesar("dame el proveedor 104823")
        self.assertIsNone(Agente().bot.contexto.ultimo_proveedor)

    def test_degradacion_sin_modelo_visual(self):
        d = Agente(modelo_vision=None).procesar("revisa", DANADA, "c.jpg")
        self.assertEqual(d.intencion, "vision_no_disponible")


class TestAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_app(Monitor(bitacora=None), limite_por_minuto=1000)

    def setUp(self):
        self.c = self.app.test_client()

    def foto(self, datos=DANADA, nombre="c.jpg"):
        return (io.BytesIO(datos), nombre)

    def test_health(self):
        self.assertEqual(self.c.get("/health").json["estado"], "ok")

    def test_chat_conserva_contexto_por_sesion(self):
        sid = self.c.post("/chat", json={"message": "dame el proveedor 104823"}).json["session_id"]
        r = self.c.post("/chat", json={"message": "y el desglose de quality?", "session_id": sid})
        self.assertEqual(r.json["intencion"], "consultar_metrico")

    def test_predict_image(self):
        r = self.c.post("/predict-image", data={"image": self.foto()})
        self.assertEqual((r.status_code, r.json["clase"]), (200, "bad"))

    def test_agent(self):
        r = self.c.post("/agent", data={"message": "proveedor 104823", "image": self.foto()})
        self.assertEqual(r.json["accion"], "RETENER_ESCALAR")

    def test_errores_de_entrada(self):
        gif = io.BytesIO()
        Image.new("RGB", (8, 8)).save(gif, "GIF")
        casos = [
            (self.c.post("/chat", data="hola"), 400),
            (self.c.post("/chat", json={"message": "   "}), 400),
            (self.c.post("/chat", json={"message": "x" * 501}), 400),
            (self.c.post("/chat", json={"message": "hola", "session_id": "../x"}), 400),
            (self.c.post("/predict-image", data={}), 400),
            (self.c.post("/predict-image", data={"image": self.foto(b"no soy foto")}), 415),
            (self.c.post("/predict-image", data={"image": self.foto(gif.getvalue(), "a.jpg")}), 415),
            (self.c.post("/predict-image", data={"image": self.foto(DANADA[:500])}), 415),
            (self.c.post("/predict-image", data={"image": self.foto(b"0" * (6 * 1024 * 1024))}), 413),
            (self.c.get("/no-existe"), 404),
            (self.c.get("/chat"), 405),
        ]
        for i, (r, estado) in enumerate(casos):
            self.assertEqual(r.status_code, estado, f"caso {i}: {r.get_data(as_text=True)}")
            self.assertIn("error", r.json)

    def test_limite_de_solicitudes(self):
        c = create_app(Monitor(bitacora=None), limite_por_minuto=2).test_client()
        estados = [c.post("/chat", json={"message": "hola"}).status_code for _ in range(3)]
        self.assertEqual(estados, [200, 200, 429])

    def test_metricas(self):
        self.c.post("/chat", json={"message": "hola"})
        self.assertGreater(self.c.get("/metrics").json["peticiones"], 0)


if __name__ == "__main__":
    unittest.main()
