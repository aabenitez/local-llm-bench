"""Pruebas de tools/publish.py y de la publicacion opcional desde measure.py y el panel."""
import argparse
import base64
import io
import json
import os
import shutil
import ssl
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import measure as medir  # noqa: E402
import publish as pub  # noqa: E402
from test_machine_from_issue import equipo_ejemplo  # noqa: E402

UID = "11111111-1111-4111-8111-111111111111"


def doc_con_uid():
    d = equipo_ejemplo()
    m = d["machine"]
    d["machine"] = {"id": m["id"], "uid": UID, **{k: v for k, v in m.items() if k != "id"}}
    return d


class FalsoServidor(BaseHTTPRequestHandler):
    """Imita POST /api/runs: token en la primera subida de un uid, 401 sin el token despues."""
    tokens, pedidos = {}, []

    def log_message(self, *a):
        pass

    def do_POST(self):
        doc = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        cls = type(self)
        cls.pedidos.append((doc, self.headers.get("Authorization")))
        uid = doc["machine"]["uid"]
        if uid in cls.tokens and self.headers.get("Authorization") != "Bearer " + cls.tokens[uid]:
            codigo, res = 401, {"ok": False, "errors": ["token"]}
        else:
            res = {"ok": True, "id": f"run{len(cls.pedidos):05d}", "url": f"https://x/r/run{len(cls.pedidos):05d}",
                   "machine_url": f"https://x/m/{uid}"}
            if uid not in cls.tokens:
                cls.tokens[uid] = "secreto-" + uid[:4]
                res["token"] = cls.tokens[uid]
            codigo = 201
        b = json.dumps(res).encode()
        self.send_response(codigo)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)


# Dos certificados de prueba (la clave no se guardo): uno vencio en 2001 y el otro vence en 2126
VENCIDO = base64.b64decode(
    "MIIBZjCCAQygAwIBAgIUC/AAagc+w2/OM7nTcBHClRzMz0kwCgYIKoZIzj0EAwIwGTEXMBUGA1UEAwwOUHJ1ZWJhIHZlbmNpZGEwHhcNMDAwMTAx"
    "MDAwMDAwWhcNMDEwMTAxMDAwMDAwWjAZMRcwFQYDVQQDDA5QcnVlYmEgdmVuY2lkYTBZMBMGByqGSM49AgEGCCqGSM49AwEHA0IABIT42LT4zgr3"
    "iOvOsgQUcZ23++c/G0B3m4OpMfopYNCfcTHdgiLfOWrBe9nhNM+RwXwQq9Osnw7UTkufGU0w5aijMjAwMB0GA1UdDgQWBBQDoJJ+clB5VtJIIXjv"
    "+hmPGfr5fzAPBgNVHRMBAf8EBTADAQH/MAoGCCqGSM49BAMCA0gAMEUCIHyMkroUfgnQYCCPUHrObwn3yRCyNOJ8dVOl2tMJksiUAiEA0Pdw2Ka1"
    "Y4v2FebYs3kTJ3UeuGkkgnAgOfm/jLfcCZQ=")
VIGENTE = base64.b64decode(
    "MIIBZzCCAQ6gAwIBAgIUZoBY+eAmXJxYU9ApI0PHYR7Ac6wwCgYIKoZIzj0EAwIwGTEXMBUGA1UEAwwOUHJ1ZWJhIHZpZ2VudGUwIBcNMjYwMTAx"
    "MDAwMDAwWhgPMjEyNjAxMDEwMDAwMDBaMBkxFzAVBgNVBAMMDlBydWViYSB2aWdlbnRlMFkwEwYHKoZIzj0CAQYIKoZIzj0DAQcDQgAEbgND2mjb"
    "l8kW/mMcF2o2eIqS4aKIdu/a4x/irrzyfFZeS13Dd4c+eMwBSWQaSuQFydId4qPT2++dbxoYSb9bqqMyMDAwHQYDVR0OBBYEFI6+k5Smgc45GAXw"
    "MNswPHeIF4GzMA8GA1UdEwEB/wQFMAMBAf8wCgYIKoZIzj0EAwIDRwAwRAIgbWE6lSDHJpf4J+oagsjLnnUrO7ZNnO4mWBqejChU6kUCIEcAu65l"
    "2K6CXc0SG2YFywZVJKTjySdm/Pc6PJx+Ip1o")


class Certificados(unittest.TestCase):
    """El almacen de Windows puede guardar intermedios vencidos: no se usan, y la verificacion sigue completa."""

    @staticmethod
    def nombres(ctx):
        return {v for c in ctx.get_ca_certs() for rdn in c["subject"] for k, v in rdn if k == "commonName"}

    def test_descarta_los_vencidos(self):
        almacen = {"CA": [(VENCIDO, "x509_asn", True), (b"roto", "x509_asn", True), (VIGENTE, "pkcs_7_asn", True)],
                   "ROOT": [(VIGENTE, "x509_asn", {ssl.Purpose.SERVER_AUTH.oid})]}
        ctx = pub.contexto_tls(almacen.__getitem__)
        self.assertIn("Prueba vigente", self.nombres(ctx))
        self.assertNotIn("Prueba vencida", self.nombres(ctx))
        self.assertEqual(ctx.verify_mode, ssl.CERT_REQUIRED)
        self.assertTrue(ctx.check_hostname)
        self.assertEqual(ctx.verify_flags, ssl.create_default_context().verify_flags)

    def test_respeta_los_usos_del_certificado(self):
        ctx = pub.contexto_tls({"CA": [], "ROOT": [(VIGENTE, "x509_asn", {ssl.Purpose.CLIENT_AUTH.oid})]}.__getitem__)
        self.assertNotIn("Prueba vigente", self.nombres(ctx))        # solo sirve para clientes: no avala a un sitio

    def test_sin_almacen_queda_el_contexto_normal(self):
        for enumerar in (None, lambda almacen: []):                  # Linux y macOS; o un almacen vacio
            ctx = pub.contexto_tls(enumerar)
            self.assertEqual(ctx.verify_mode, ssl.CERT_REQUIRED)
            self.assertTrue(ctx.check_hostname)

    def test_vencido(self):
        self.assertTrue(pub.vencido(VENCIDO))
        self.assertFalse(pub.vencido(VIGENTE))
        self.assertFalse(pub.vencido(b"roto"))


class ConServidor(unittest.TestCase):
    def setUp(self):
        FalsoServidor.tokens, FalsoServidor.pedidos = {}, []
        self.http = ThreadingHTTPServer(("127.0.0.1", 0), FalsoServidor)
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        self.addCleanup(self.http.server_close)
        self.addCleanup(self.http.shutdown)
        self.url = f"http://127.0.0.1:{self.http.server_address[1]}"
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.tokens = self.tmp / "tokens.json"
        p = mock.patch.dict(os.environ, {pub.VAR_TOKENS: str(self.tokens)})
        p.start()
        self.addCleanup(p.stop)


class Publicar(ConServidor):
    def test_token_se_guarda_y_se_reusa(self):
        ok, res = pub.publicar(doc_con_uid(), self.url)
        self.assertTrue(ok)
        self.assertEqual(json.loads(self.tokens.read_text(encoding="utf-8")), {self.url: "secreto-1111"})
        ok, res = pub.publicar(doc_con_uid(), self.url)
        self.assertTrue(ok, res)
        self.assertEqual(FalsoServidor.pedidos[1][1], "Bearer secreto-1111")

    def test_sin_token_explica(self):
        FalsoServidor.tokens[UID] = "otro"
        ok, msg = pub.publicar(doc_con_uid(), self.url)
        self.assertFalse(ok)
        self.assertIn("reinstalled", msg)

    def test_sin_conexion(self):
        ok, msg = pub.publicar(doc_con_uid(), "http://127.0.0.1:9")
        self.assertFalse(ok)
        self.assertIn("Could not connect", msg)

    def test_pregunta_solo_si_es_si(self):
        salida = []
        for respuesta, esperado in (("", False), ("n", False), ("no", False), ("y", True), ("S", True), ("sí", True)):
            self.assertEqual(pub.preguntar(doc_con_uid(), self.url, entrada=lambda _: respuesta, salida=salida.append),
                             esperado, respuesta)
        self.assertTrue(any("Models (1): LFM2.5-8B-A1B" in s for s in salida))

        def corta(_):
            raise EOFError
        self.assertFalse(pub.preguntar(doc_con_uid(), self.url, entrada=corta, salida=salida.append))


class DesdeMeasure(ConServidor):
    def args(self, **kw):
        base = {"results_server": self.url, "publish": False, "no_publish": False, "events": False}
        base.update(kw)
        return argparse.Namespace(**base)

    def compartir(self):
        ruta = self.tmp / "EQ.share.json"
        ruta.write_text(json.dumps(doc_con_uid()), encoding="utf-8")
        return [{"machine": "prueba-PC", "path": str(ruta), "chars": 100, "fits": True}]

    def correr(self, a, entrada=lambda _: "", interactivo=True):
        with mock.patch("sys.stdout", io.StringIO()) as out:
            hechos = medir.ofrecer_publicar(a, self.compartir(), entrada=entrada, interactivo=interactivo)
        return hechos, out.getvalue()

    def test_por_defecto_no_publica(self):
        hechos, out = self.correr(self.args())                       # Enter = no
        self.assertEqual((hechos, FalsoServidor.pedidos), ([], []))
        self.assertIn("Not published", out)

    def test_sin_consola_no_pregunta_ni_publica(self):
        hechos, out = self.correr(self.args(), entrada=lambda _: "y", interactivo=False)
        self.assertEqual((hechos, FalsoServidor.pedidos), ([], []))
        self.assertIn("python tools/publish.py", out)

    def test_no_publish_y_sin_servidor(self):
        for a in (self.args(no_publish=True), self.args(results_server=None)):
            hechos, out = self.correr(a, entrada=lambda _: "y")
            self.assertEqual((hechos, out), ([], ""))
        self.assertEqual(FalsoServidor.pedidos, [])

    def test_si_publica_y_muestra_enlaces(self):
        hechos, out = self.correr(self.args(), entrada=lambda _: "y")
        self.assertEqual(len(hechos), 1)
        self.assertIn("https://x/r/run00001", out)

    def test_publish_sin_preguntar(self):
        def no_preguntes(_):
            raise AssertionError("no tenia que preguntar")
        hechos, _ = self.correr(self.args(publish=True), entrada=no_preguntes, interactivo=False)
        self.assertEqual(len(hechos), 1)


class PorDefecto(unittest.TestCase):
    def test_servidor_oficial_salvo_variable(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(pub.VAR_SERVIDOR, None)
            self.assertEqual(pub.servidor_por_defecto(), "https://localllmbench.io")
        with mock.patch.dict(os.environ, {pub.VAR_SERVIDOR: " https://otro.example "}):
            self.assertEqual(pub.servidor_por_defecto(), "https://otro.example")
        for v in ("off", "OFF", "none", "no", "0"):
            with mock.patch.dict(os.environ, {pub.VAR_SERVIDOR: v}):
                self.assertIsNone(pub.servidor_por_defecto(), v)

    def test_tokens_con_bom(self):
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        f = d / "tokens.json"
        f.write_bytes(b"\xef\xbb\xbf" + json.dumps({"https://a.example": "t1"}).encode())
        self.assertEqual(pub.leer_tokens(f), {"https://a.example": "t1"})
        pub.guardar_token("a.example", "t2", f)
        self.assertEqual(pub.leer_tokens(f), {"https://a.example": "t2"})


class Opciones(unittest.TestCase):
    def test_las_opciones_no_chocan(self):
        # measure.py ya tenia --server (llama-server): el del servidor publico es --results-server
        import subprocess
        for script in ("measure.py", "panel.py", "publish.py"):
            r = subprocess.run([sys.executable, str(AQUI / script), "--help"], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, script + ": " + r.stderr[-300:])
            self.assertIn("--results-server", r.stdout, script)


class DesdeElPanel(ConServidor):
    def pedir(self, srv, cuerpo):
        import urllib.request
        req = urllib.request.Request(f"http://127.0.0.1:{srv.server_address[1]}/api/publish", method="POST",
                                     data=json.dumps(cuerpo).encode(), headers={"X-Panel": "1", "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())

    def panel(self, servidor):
        import panel
        srv = panel.Panel(("127.0.0.1", 0), self.tmp, AQUI.parent / "models.txt", None, leer_hw=False, servidor=servidor)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        carpeta = self.tmp / "corrida"
        carpeta.mkdir()
        (carpeta / "EQ.share.json").write_text(json.dumps(doc_con_uid()), encoding="utf-8")
        srv.corrida.estado["done"] = {"ok": 1, "output": str(carpeta), "form": "https://github.com/x",
                                      "share": [{"machine": "EQ", "path": str(carpeta / "EQ.share.json"), "fits": True}]}
        return srv

    def test_sin_servidor_no_publica(self):
        import urllib.error
        with self.assertRaises(urllib.error.HTTPError) as e:
            self.pedir(self.panel(None), {"i": 0})
        self.assertEqual(e.exception.code, 409)
        self.assertEqual(FalsoServidor.pedidos, [])

    def test_publica_el_archivo_de_la_corrida(self):
        codigo, r = self.pedir(self.panel(self.url), {"i": 0})
        self.assertEqual((codigo, r["ok"], r["url"]), (200, True, "https://x/r/run00001"))
        self.assertEqual(FalsoServidor.pedidos[0][0]["machine"]["uid"], UID)


if __name__ == "__main__":
    unittest.main()
