"""Pruebas de tools/bench_server.py: el servidor publico de resultados."""
import copy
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
import bench_server as bs  # noqa: E402
from test_machine_from_issue import equipo_ejemplo  # noqa: E402

U1 = "11111111-1111-4111-8111-111111111111"
U2 = "22222222-2222-4222-8222-222222222222"


def doc_de(uid, eq="prueba-PC", run=1, tg=100.0):
    d = copy.deepcopy(equipo_ejemplo(eq, run, tg))
    m = d["machine"]
    d["machine"] = {"id": m["id"], "uid": uid, **{k: v for k, v in m.items() if k != "id"}}
    return d


class ConBase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.base = bs.Base(self.tmp / "bench.sqlite3")


class Subidas(ConBase):
    def test_token_de_cada_pc(self):
        r1 = self.base.subir(doc_de(U1))
        self.assertTrue(bs.PATRON_ID.match(r1["id"]) and r1["token"])
        # Otra subida de la misma PC: sin token o con uno equivocado no entra
        for token in (None, "otro"):
            with self.assertRaises(bs.ErrorSubida) as e:
                self.base.subir(doc_de(U1, run=2), token)
            self.assertEqual(e.exception.codigo, 401)
        r2 = self.base.subir(doc_de(U1, run=2), r1["token"])
        self.assertIsNone(r2["token"])              # el token solo se entrega la primera vez
        self.assertNotEqual(r1["id"], r2["id"])

    def test_rechazos(self):
        sin_uid = equipo_ejemplo()
        malo = doc_de("serial-123")
        mezcla = doc_de(U1)
        mezcla["measurements"][0]["machine"] = "otra-PC"
        vacio = doc_de(U1)
        vacio["measurements"] = []
        for d, codigo in ((sin_uid, 422), (malo, 422), (mezcla, 422), (vacio, 422), ([1, 2], 400)):
            with self.assertRaises(bs.ErrorSubida) as e:
                self.base.subir(d)
            self.assertEqual(e.exception.codigo, codigo, d if isinstance(d, list) else d["machine"])

    def test_lectura_y_ocultar(self):
        r = self.base.subir(doc_de(U1))
        c = self.base.corrida(r["id"])
        self.assertEqual((c["uid"], c["machine"]["id"], len(c["measurements"])), (U1, "prueba-PC", 2))
        e = self.base.equipo(U1)
        self.assertEqual([x["id"] for x in e["runs"]], [r["id"]])
        self.assertEqual(e["runs"][0]["models"], ["LFM2.5-8B-A1B"])
        self.assertIsNone(self.base.corrida("../../etc"))
        self.assertIsNone(self.base.equipo("no-es-un-uid"))
        self.assertTrue(self.base.ocultar(r["id"]))
        self.assertIsNone(self.base.corrida(r["id"]))
        self.assertIsNone(self.base.equipo(U1))
        self.assertEqual(self.base.indice()["measurements"], [])
        self.assertTrue(self.base.ocultar(r["id"], False))
        self.assertIsNotNone(self.base.corrida(r["id"]))

    def test_indice_con_dos_pcs_del_mismo_hardware(self):
        t1 = self.base.subir(doc_de(U1, tg=100.0))["token"]
        self.base.subir(doc_de(U2, tg=50.0))
        self.base.subir(doc_de(U1, run=2, tg=101.0), t1)
        self.base.subir(doc_de(U1, run=2, tg=101.0), t1)     # la misma corrida dos veces: no duplica filas
        ind = self.base.indice()
        self.assertEqual([m["id"] for m in ind["machines"]], ["prueba-PC", "prueba-PC-222222"])
        por_eq = {}
        for m in ind["measurements"]:
            por_eq.setdefault(m["machine"], []).append(m)
        self.assertEqual({k: len(v) for k, v in por_eq.items()}, {"prueba-PC": 4, "prueba-PC-222222": 2})
        self.assertTrue(all(m["id"].startswith("prueba-PC-222222:") for m in por_eq["prueba-PC-222222"]))
        ids = [m["id"] for m in ind["measurements"]]
        self.assertEqual(len(ids), len(set(ids)))

    def test_importar_los_datos_del_repo(self):
        archivos = sorted((AQUI.parent / "data" / "machines").glob("*.json"))
        if not archivos:
            self.skipTest("no hay datos")
        res = bs.importar(self.base, archivos)
        self.assertEqual(len(res), len(archivos))
        self.assertTrue(all(bs.PATRON_ID.match(rid) for _, rid, _, _ in res))
        n = sum(len(json.loads(a.read_text(encoding="utf-8"))["measurements"]) for a in archivos)
        self.assertEqual(len(self.base.indice()["measurements"]), n)


class Http(ConBase):
    def setUp(self):
        super().setUp()
        self.srv = bs.Servidor(("127.0.0.1", 0), self.base, "https://bench.example.org")
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.addCleanup(self.srv.server_close)
        self.addCleanup(self.srv.shutdown)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"

    def pedir(self, ruta, cuerpo=None, token=None, crudo=None):
        datos = crudo if crudo is not None else (json.dumps(cuerpo).encode() if cuerpo is not None else None)
        req = urllib.request.Request(self.url + ruta, data=datos, method="POST" if datos is not None else "GET")
        if token:
            req.add_header("Authorization", "Bearer " + token)
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    def test_subir_y_leer(self):
        codigo, txt = self.pedir("/api/runs", doc_de(U1))
        self.assertEqual(codigo, 201)
        r = json.loads(txt)
        self.assertEqual(r["url"], f"https://bench.example.org/r/{r['id']}")
        self.assertEqual(r["machine_url"], f"https://bench.example.org/m/{U1}")
        self.assertEqual(self.pedir("/api/runs", doc_de(U1, run=2))[0], 401)
        self.assertEqual(self.pedir("/api/runs", doc_de(U1, run=2), r["token"])[0], 201)
        codigo, txt = self.pedir(f"/api/runs/{r['id']}")
        self.assertEqual((codigo, json.loads(txt)["uid"]), (200, U1))
        self.assertEqual(len(json.loads(self.pedir(f"/api/machines/{U1}")[1])["runs"]), 2)
        self.assertEqual(len(json.loads(self.pedir("/data/index.json")[1])["measurements"]), 4)
        for pagina in ("/", f"/r/{r['id']}", f"/m/{U1}"):
            codigo, txt = self.pedir(pagina)
            self.assertEqual(codigo, 200)
            self.assertIn(b"<html", txt[:500].lower())
        self.assertEqual(self.pedir("/api/runs/zzzzzzzz")[0], 404)
        self.assertEqual(self.pedir("/../tools/bench_server.py")[0], 404)

    def test_limites(self):
        self.assertEqual(self.pedir("/api/runs", crudo=b"no es json")[0], 400)
        self.srv.limitador = bs.Limitador(1, 60)
        self.assertEqual(self.pedir("/api/runs", doc_de(U1))[0], 201)
        self.assertEqual(self.pedir("/api/runs", doc_de(U2))[0], 429)       # 2a subida del mismo lugar
        req = urllib.request.Request(self.url + "/api/runs", data=b"x", method="POST",
                                     headers={"Content-Length": str(bs.MAX_ENVIO + 1)})
        try:
            urllib.request.urlopen(req, timeout=10)
            codigo = 200
        except urllib.error.HTTPError as e:
            codigo = e.code
        except (urllib.error.URLError, ConnectionError):
            codigo = 413                                # el servidor corta la conexion: tambien vale
        self.assertEqual(codigo, 413)


if __name__ == "__main__":
    unittest.main()
