"""Pruebas de tools/hub.py: levanta una central real en un puerto libre con datos temporales.

Correr:  python -m unittest discover -s tools -v
"""
import json
import shutil
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import hub as central  # noqa: E402
from test_machine_from_issue import equipo_ejemplo  # noqa: E402

DATOS = AQUI.parent / "data"
EQUIPOS = sorted(p.stem for p in (DATOS / "machines").glob("*.json"))   # los del repo: cambian al sumar una PC


class ConCentral(unittest.TestCase):
    TOKEN = None
    COPIAR_DATOS = True

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.datos = self.tmp / "data"
        if self.COPIAR_DATOS == "solo_equipos":
            shutil.copytree(DATOS / "machines", self.datos / "machines")
        elif self.COPIAR_DATOS:
            shutil.copytree(DATOS, self.datos)
        self.srv = central.Central(("127.0.0.1", 0), self.datos, self.TOKEN, silencioso=True)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"
        self.hilo = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.hilo.start()

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def get(self, ruta):
        try:
            with urllib.request.urlopen(self.url + ruta, timeout=10) as r:
                return r.status, r.read(), r.headers.get("Content-Type", "")
        except urllib.error.HTTPError as e:
            return e.code, e.read(), e.headers.get("Content-Type", "")


class Pagina(ConCentral):
    def test_sirve_la_pagina_y_los_datos(self):
        codigo, cuerpo, tipo = self.get("/")
        self.assertEqual(codigo, 200)
        self.assertIn("text/html", tipo)
        self.assertIn(b"Local LLM Bench", cuerpo)
        codigo, cuerpo, _ = self.get("/data/index.json")
        self.assertEqual(codigo, 200)
        self.assertIn("7800X3D-32GB-RTX3090", [e["id"] for e in json.loads(cuerpo)["machines"]])
        self.assertEqual(self.get("/data/translations.json")[0], 200)
        self.assertEqual(self.get("/data/machines/HP-805G9-780M.json")[0], 200)

    def test_no_sirve_otros_archivos(self):
        for ruta in ("/LICENSE", "/data/../LICENSE", "/data/machines/..%2F..%2FLICENSE.json",
                     "/tools/hub.py", "/data/schema.json", "/../../etc/passwd"):
            self.assertEqual(self.get(ruta)[0], 404, ruta)

    def test_api(self):
        estado = json.loads(self.get("/api/status")[1])
        self.assertEqual((estado["machines"], estado["requires_token"]), (len(EQUIPOS), False))
        ids = [e["id"] for e in json.loads(self.get("/api/machines")[1])["machines"]]
        self.assertEqual(sorted(ids), EQUIPOS)


class Subir(ConCentral):
    def test_equipo_nuevo_aparece_en_la_pagina(self):
        codigo, res = central.subir_doc(equipo_ejemplo(eq="otra-PC"), self.url)
        self.assertEqual(codigo, 200, res)
        self.assertEqual(res["added"], 2)
        indice = json.loads(self.get("/data/index.json")[1])
        self.assertIn("otra-PC", [e["id"] for e in indice["machines"]])
        self.assertTrue((self.datos / "machines" / "otra-PC.json").exists())

    def test_reenvio_no_duplica(self):
        central.subir_doc(equipo_ejemplo(eq="otra-PC"), self.url)
        codigo, res = central.subir_doc(equipo_ejemplo(eq="otra-PC"), self.url)
        self.assertEqual(codigo, 422)
        self.assertTrue(central.informar("otra-PC", codigo, res))   # "sin cambios" no es un error

    def test_datos_invalidos(self):
        doc = equipo_ejemplo(eq="otra-PC")
        doc["measurements"][0]["tg_tps"] = "rapido"
        codigo, res = central.subir_doc(doc, self.url)
        self.assertEqual(codigo, 422)
        self.assertFalse(res["ok"])
        self.assertFalse((self.datos / "machines" / "otra-PC.json").exists())

    def test_no_json_y_ruta_invalida(self):
        req = urllib.request.Request(self.url + "/api/machines", data=b"no es json", method="POST")
        with self.assertRaises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req, timeout=10)
        self.assertEqual(e.exception.code, 400)
        req = urllib.request.Request(self.url + "/otra", data=b"{}", method="POST")
        with self.assertRaises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req, timeout=10)
        self.assertEqual(e.exception.code, 404)

    def test_envios_simultaneos(self):
        resultados = []
        hilos = [threading.Thread(target=lambda i=i: resultados.append(
            central.subir_doc(equipo_ejemplo(eq=f"pc-{i}"), self.url)[0])) for i in range(6)]
        for h in hilos:
            h.start()
        for h in hilos:
            h.join()
        self.assertEqual(resultados, [200] * 6)
        indice = json.loads(self.get("/data/index.json")[1])
        self.assertEqual(len(indice["machines"]), len(EQUIPOS) + 6)

    def test_hub_caida(self):
        codigo, res = central.subir_doc(equipo_ejemplo(), "http://127.0.0.1:1", timeout=3)
        self.assertEqual(codigo, 0)
        self.assertFalse(res["ok"])


class Token(ConCentral):
    TOKEN = "secreto-123"

    def test_pide_token(self):
        codigo, res = central.subir_doc(equipo_ejemplo(eq="otra-PC"), self.url)
        self.assertEqual(codigo, 401)
        codigo, res = central.subir_doc(equipo_ejemplo(eq="otra-PC"), self.url, token="otro")
        self.assertEqual(codigo, 401)
        codigo, res = central.subir_doc(equipo_ejemplo(eq="otra-PC"), self.url, token=self.TOKEN)
        self.assertEqual(codigo, 200, res)
        # leer no pide token
        self.assertEqual(self.get("/data/index.json")[0], 200)


class CentralVacia(ConCentral):
    COPIAR_DATOS = False

    def test_sin_datos_y_primer_equipo(self):
        indice = json.loads(self.get("/data/index.json")[1])
        self.assertEqual(indice["machines"], [])
        self.assertEqual(self.get("/data/translations.json")[0], 200)   # usa las del repo
        codigo, res = central.subir_doc(equipo_ejemplo(eq="primera-PC"), self.url)
        self.assertEqual(codigo, 200, res)
        self.assertEqual([e["id"] for e in json.loads(self.get("/data/index.json")[1])["machines"]], ["primera-PC"])


class SinIndice(ConCentral):
    COPIAR_DATOS = "solo_equipos"   # archivos de equipo copiados a mano, sin index.json

    def test_regenera_el_indice_al_arrancar(self):
        indice = json.loads(self.get("/data/index.json")[1])
        self.assertEqual(sorted(e["id"] for e in indice["machines"]), EQUIPOS)


class Url(unittest.TestCase):
    def test_normalizar(self):
        self.assertEqual(central.normalizar_url("192.168.0.10:8000/"), "http://192.168.0.10:8000")
        self.assertEqual(central.normalizar_url("https://x.local"), "https://x.local")


if __name__ == "__main__":
    unittest.main()
