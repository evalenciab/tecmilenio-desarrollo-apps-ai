"""Pruebas del Avance 2: datos, clasificador de texto, division de imagenes e integracion."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import text_classifier as tc
from src import vision_classifier as v
from src import vision_lite
from src.multimodal import ChatbotMultimodal


class TestDatasetTexto(unittest.TestCase):
    def test_trece_intenciones_y_tamano(self):
        df = tc.cargar()
        self.assertEqual(df.intencion.nunique(), 13)
        self.assertGreaterEqual(len(df), 800)
        self.assertEqual(df.texto.duplicated().sum(), 0)

    def test_division_sin_fuga_de_plantillas(self):
        tr, te = tc.dividir(tc.cargar())
        self.assertFalse(set(tr.plantilla_id) & set(te.plantilla_id))


class TestPreprocesamiento(unittest.TestCase):
    def test_enmascara_numeros_y_unidades(self):
        self.assertEqual(tc.enmascarar("¿Cómo está 104823 en Metals?"), "como esta numx en unidadx")

    def test_pipeline_completo(self):
        self.assertEqual(tc.preprocesar_stems("¿Cuál es el QUALITY de 104823?"), "quality numx")


class TestClasificadorTexto(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        df = tc.cargar()
        tr, cls.te = tc.dividir(df)
        cls.pipe = tc.construir("tfidf", "svm").fit(tr.texto, tr.intencion)

    def test_accuracy_en_plantillas_no_vistas(self):
        acc = (self.pipe.predict(self.te.texto) == self.te.intencion).mean()
        self.assertGreaterEqual(acc, 0.70)

    def test_ejemplos(self):
        for texto, esperado in [("hola buenas", "saludo"), ("top 5 de alto riesgo", "listar_alto_riesgo"),
                                ("compara 104823 con 110455", "comparar_proveedores")]:
            self.assertEqual(tc.predecir(self.pipe, texto)[0], esperado, texto)


@unittest.skipUnless(v.IMAGENES.exists(), "sin imagenes")
class TestDivisionImagenes(unittest.TestCase):
    def test_ninguna_caja_en_dos_splits(self):
        df = v.dividir_por_caja(v.inventario())
        self.assertEqual(df.groupby("caja")["split"].nunique().max(), 1)
        self.assertEqual(set(df.split), {"train", "val", "test"})
        self.assertEqual(len(df), 553)


class TestIntegracion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bot = ChatbotMultimodal(modelo_vision="auto")

    def setUp(self):
        self.bot.reiniciar()

    def test_texto(self):
        self.assertEqual(self.bot.responder("dame el proveedor 104823").intencion, "consultar_proveedor")

    def test_pide_foto_si_no_hay_adjunto(self):
        r = self.bot.responder("analiza esta foto de la caja")
        self.assertEqual(r.intencion, "analizar_imagen")
        self.assertIn("adj", r.texto.lower())

    @unittest.skipUnless(vision_lite.MODELO.exists() and v.IMAGENES.exists(), "sin modelo visual")
    def test_foto_adjunta_comunica_dictamen_y_proveedor(self):
        foto = next((v.IMAGENES / "bad").glob("*.jpg"))
        r = self.bot.responder("revisa esta foto del proveedor 104823", imagen=foto)
        self.assertEqual(r.intencion, "analizar_imagen")
        for frag in ("Dictamen", "Probabilidad de daño", "ACME Components", "Quality actual"):
            self.assertIn(frag, r.texto)


if __name__ == "__main__":
    unittest.main()
