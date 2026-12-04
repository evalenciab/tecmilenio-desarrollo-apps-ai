"""Las 10 conversaciones de prueba y las metricas minimas, como asserts.

Usa `unittest` de la biblioteca estandar para no agregar dependencias al proyecto
(el notebook de Colab solo instala nltk, pandas y numpy).

    python -m unittest discover -s tests -v

Las conversaciones y el set etiquetado **no se duplican aqui**: viven en
`src.evaluation`, que es lo que tambien consume el reporte del documento. Si una
conversacion cambia, cambia en un solo lugar.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
if str(RAIZ) not in sys.path:  # permite correr las pruebas desde cualquier directorio
    sys.path.insert(0, str(RAIZ))

from src import evaluation  # noqa: E402
from src.chatbot import Chatbot  # noqa: E402
from src.intents import INTENCIONES, UMBRAL_CONFIANZA  # noqa: E402
from src.knowledge_base import BaseConocimiento  # noqa: E402


class TestBaseDeConocimiento(unittest.TestCase):
    """La capa de datos debe seguir siendo consistente con las reglas."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.kb = BaseConocimiento()

    def test_dataset_consistente(self) -> None:
        self.assertEqual(self.kb.validar(), [], "el CSV dejo de cuadrar con src/rules.py")

    def test_fixtures_fijos(self) -> None:
        """104823 y 110455 estan citados por numero en el documento y las pruebas."""
        acme = self.kb.proveedor(104823)
        self.assertEqual(acme["supplier_name"], "ACME Components S.A.")
        self.assertEqual(acme["risk_flag"], "Alto")
        self.assertAlmostEqual(float(acme["quality_score"]), 56.8, places=1)
        self.assertEqual(self.kb.prioridad(104823).nivel, "CRÍTICA")

        globex = self.kb.proveedor(110455)
        self.assertEqual(globex["supplier_name"], "Globex Metals S. de R.L.")
        self.assertEqual(globex["risk_flag"], "Medio")
        self.assertEqual(self.kb.prioridad(110455).nivel, "ALTA")


class TestConversaciones(unittest.TestCase):
    """Las 10 conversaciones de la seccion 10.1 del spec."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.resultados = evaluation.evaluar_conversaciones()

    def test_son_diez(self) -> None:
        self.assertEqual(len(evaluation.CONVERSACIONES), 10)

    def test_cada_conversacion(self) -> None:
        for resultado in self.resultados:
            with self.subTest(conversacion=resultado.conversacion.titulo):
                self.assertEqual(resultado.fallos, (), "\n".join(resultado.fallos))

    def test_tasa_de_exito(self) -> None:
        exitosas = sum(1 for r in self.resultados if r.exito)
        self.assertGreaterEqual(
            exitosas / len(self.resultados), evaluation.METAS["exito_tarea"]
        )


class TestContratoDeRespuesta(unittest.TestCase):
    """AD-6: toda respuesta con datos lleva cifra, fuente y siguiente paso."""

    CONVERSACIONALES = {"saludo", "ayuda", "despedida", "fallback", "analizar_imagen"}

    @classmethod
    def setUpClass(cls) -> None:
        cls.bot = Chatbot()

    def test_cifra_y_fuente_en_respuestas_de_datos(self) -> None:
        """El contrato aplica a lo que el bot responde, no a lo que se esperaba.

        El filtro va sobre la intencion **obtenida**: si un mensaje se clasifico mal y
        cayo al fallback, eso lo mide `TestMetricas.test_precision_de_intencion`; aqui
        solo interesa que ninguna respuesta con datos salga sin cifra ni fuente.
        """
        revisadas = 0
        for caso in evaluation.CASOS:
            self.bot.reiniciar()
            for previo in caso.contexto:
                self.bot.responder(previo)
            respuesta = self.bot.responder(caso.mensaje)
            if respuesta.intencion in self.CONVERSACIONALES or respuesta.slot_pendiente:
                continue
            with self.subTest(mensaje=caso.mensaje):
                revisadas += 1
                self.assertIn("Fuente", respuesta.texto)
                self.assertRegex(respuesta.texto, r"\d")
                self.assertTrue(
                    "?" in respuesta.texto or "decisión final" in respuesta.texto,
                    "toda respuesta de datos ofrece el siguiente paso",
                )
        self.assertGreaterEqual(revisadas, 30)

    def test_fallback_nunca_es_no_entendi(self) -> None:
        self.bot.reiniciar()
        texto = self.bot.responder("cuanto cuesta el flete a Monterrey").texto
        self.assertNotIn("No entendí", texto)
        self.assertIn("dame el proveedor 104823", texto)


class TestMetricas(unittest.TestCase):
    """Las metricas de la seccion 10.2 sobre el set etiquetado."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.metricas = evaluation.calcular(
            evaluation.evaluar_casos(), evaluation.evaluar_conversaciones()
        )

    def test_set_etiquetado_minimo(self) -> None:
        self.assertGreaterEqual(len(evaluation.CASOS), 30)

    def test_cobertura_del_catalogo(self) -> None:
        """Cada una de las 12 intenciones debe tener al menos 2 casos etiquetados."""
        for nombre in INTENCIONES:
            casos = sum(1 for c in evaluation.CASOS if c.intencion == nombre)
            with self.subTest(intencion=nombre):
                self.assertGreaterEqual(casos, 2)

    def test_precision_de_intencion(self) -> None:
        self.assertGreaterEqual(
            self.metricas.precision_intencion, evaluation.METAS["precision_intencion"]
        )

    def test_precision_de_entidades(self) -> None:
        self.assertGreaterEqual(
            self.metricas.precision_entidades, evaluation.METAS["precision_entidades"]
        )

    def test_tasa_de_fallback(self) -> None:
        self.assertLessEqual(
            self.metricas.tasa_fallback_dominio, evaluation.METAS["tasa_fallback_dominio"]
        )

    def test_tiempo_de_respuesta(self) -> None:
        self.assertLess(self.metricas.ms_media, evaluation.METAS["ms_por_mensaje"])

    def test_fuera_de_dominio_cae_en_fallback(self) -> None:
        for caso in evaluation.CASOS:
            if caso.grupo != "fuera_de_dominio":
                continue
            with self.subTest(mensaje=caso.mensaje):
                bot = Chatbot()
                respuesta = bot.responder(caso.mensaje)
                self.assertEqual(respuesta.intencion, "fallback")
                self.assertLess(respuesta.score, UMBRAL_CONFIANZA)


class TestGestionDeDialogo(unittest.TestCase):
    """Slot filling, herencia de contexto y recuperacion (seccion 9.ter)."""

    def setUp(self) -> None:
        self.bot = Chatbot()

    def test_pregunta_por_el_proveedor_faltante(self) -> None:
        respuesta = self.bot.responder("dame la ficha del proveedor")
        self.assertEqual(respuesta.slot_pendiente, "sujeto")
        self.assertIn("¿De qué proveedor?", respuesta.texto)
        self.assertIn("ACME Components S.A.", self.bot.responder("104823").texto)

    def test_se_rinde_tras_dos_intentos(self) -> None:
        self.bot.responder("dame la ficha del proveedor")
        self.bot.responder("mmm")
        self.assertEqual(self.bot.responder("no se").intencion, "fallback")

    def test_abandona_el_slot_si_cambia_el_tema(self) -> None:
        self.bot.responder("dame la ficha del proveedor")
        self.assertEqual(self.bot.responder("top 5 de alto riesgo").intencion, "listar_alto_riesgo")

    def test_rellenar_el_slot_no_es_cambio_de_tema(self) -> None:
        """Responder «delivery» puntua alto en explicar_metrico, pero llena el slot."""
        self.bot.responder("dame el desglose del 110455")
        respuesta = self.bot.responder("delivery")
        self.assertEqual(respuesta.intencion, "consultar_metrico")
        self.assertIn("Globex Metals", respuesta.texto)

    def test_continuacion_eliptica(self) -> None:
        self.bot.responder("que hago con el proveedor 104823")
        respuesta = self.bot.responder("y con 110455?")
        self.assertTrue(respuesta.eliptica)
        self.assertEqual(respuesta.intencion, "recomendar_accion")
        self.assertIn("Globex Metals", respuesta.texto)

    def test_herencia_de_ambito_se_declara(self) -> None:
        self.bot.responder("proveedores en alto riesgo en Electronics")
        respuesta = self.bot.responder("y los 3 peores por desempeno?")
        self.assertIn("U-1010", respuesta.texto)
        self.assertIn("ámbito heredado", respuesta.texto)

    def test_ambito_global_cancela_la_herencia(self) -> None:
        self.bot.responder("proveedores en alto riesgo en Electronics")
        respuesta = self.bot.responder("ahora los 3 peores en todo el dataset")
        self.assertNotIn("ámbito heredado", respuesta.texto)

    def test_nombre_ambiguo_pide_desambiguar(self) -> None:
        respuesta = self.bot.responder("informacion de ACME")
        self.assertEqual(respuesta.slot_pendiente, "sujeto")
        self.assertIn("ACME Components S.A.", respuesta.texto)
        self.assertIn("¿Cuál de ellos?", respuesta.texto)

    def test_proveedor_inexistente(self) -> None:
        respuesta = self.bot.responder("dame el proveedor 999999")
        self.assertIn("No encontré el proveedor 999999", respuesta.texto)
        self.assertIn("ACME Components S.A.", self.bot.responder("104823").texto)

    def test_unidad_inexistente_lista_las_validas(self) -> None:
        respuesta = self.bot.responder("resumen de la unidad Robotica")
        self.assertIn("U-1010 Electronics", respuesta.texto)
        self.assertIn("U-1080 Tooling", respuesta.texto)

    def test_redirige_el_desglose_de_spend(self) -> None:
        """`spend` no tiene desglose de calculo: la consulta util es otra."""
        self.assertEqual(
            self.bot.responder("desglose del spend de 104823").intencion, "consultar_spend"
        )

    def test_despedida_resume_la_sesion(self) -> None:
        self.bot.responder("dame el proveedor 104823")
        self.bot.responder("resumen de Electronics")
        texto = self.bot.responder("gracias").texto
        self.assertIn("ACME Components S.A.", texto)
        self.assertIn("U-1010", texto)


if __name__ == "__main__":  # pragma: no cover
    unittest.main(verbosity=2)
