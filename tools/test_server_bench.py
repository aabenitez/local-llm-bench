"""Pruebas de tools/server_bench.py (carga, TTFT y concurrencia con llama-server).

Usan un llama-server falso (http.server) que responde /health, /tokenize, /props y /completion
con streaming, asi corren en cualquier lado sin GPU ni modelos.
Correr:  python -m unittest discover -s tools -v
"""
import copy
import json
import shutil
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import build_index as gi  # noqa: E402
import machine_from_issue as edi  # noqa: E402
import server_bench as sb  # noqa: E402
from test_machine_from_issue import equipo_ejemplo  # noqa: E402


class FalsoServidor(BaseHTTPRequestHandler):
    """Imita la API de llama-server que usa server_bench."""
    pedidos = []
    activos = 0
    max_activos = 0
    candado = threading.Lock()

    def log_message(self, *a):
        pass

    def _json(self, obj):
        b = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/health":
            return self._json({"status": "ok"})
        if self.path == "/props":
            return self._json({"model_path": "/cache/LFM2.5-8B-A1B-Q4_K_M.gguf"})
        self.send_error(404)

    def do_POST(self):
        cuerpo = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize":
            return self._json({"tokens": list(range(100, 150))})
        if self.path == "/v1/chat/completions":
            type(self).pedidos.append(cuerpo)
            texto = cuerpo["messages"][0]["content"]
            t = {"predicted_n": cuerpo["max_tokens"], "predicted_per_second": 80.0 if "whole file" in texto else 40.0}
            if "whole file" in texto:  # el pedido de editar: el borrador acierta la mitad
                t.update(draft_n=100, draft_n_accepted=50)
            return self._json({"choices": [{"message": {"content": "x"}}], "timings": t})
        if self.path != "/completion":
            return self.send_error(404)
        cls = type(self)
        with cls.candado:
            cls.pedidos.append(cuerpo)
            cls.activos += 1
            cls.max_activos = max(cls.max_activos, cls.activos)
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            time.sleep(0.02)   # "lectura del prompt"
            n = cuerpo["n_predict"]
            for i in range(n):
                self.wfile.write(b"data: " + json.dumps({"content": "x", "stop": False}).encode() + b"\n\n")
            fin = {"content": "", "stop": True, "tokens_predicted": n, "tokens_evaluated": len(cuerpo["prompt"]),
                   "timings": {"prompt_per_second": 1000.0, "predicted_per_second": 50.0}}
            self.wfile.write(b"data: " + json.dumps(fin).encode() + b"\n\n")
        finally:
            with cls.candado:
                cls.activos -= 1


class ConServidorFalso(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.http = ThreadingHTTPServer(("127.0.0.1", 0), FalsoServidor)
        threading.Thread(target=cls.http.serve_forever, daemon=True).start()
        cls.srv = sb.Servidor("llama-server", [], None, url=f"http://127.0.0.1:{cls.http.server_address[1]}")

    @classmethod
    def tearDownClass(cls):
        cls.http.shutdown()
        cls.http.server_close()

    def setUp(self):
        FalsoServidor.pedidos.clear()
        FalsoServidor.max_activos = 0

    def test_listo_y_tokens(self):
        self.assertTrue(self.srv.listo())
        self.assertEqual(len(self.srv.tokens_base()), 50)

    def test_ttft(self):
        r = sb.medir_ttft(self.srv, self.srv.tokens_base(), prompts=(512, 4096), reps=2, aviso=lambda s: None)
        self.assertEqual([x["prompt_tokens"] for x in r], [512, 4096])
        self.assertTrue(all(x["ttft_ms"] > 0 and x["pp_tps"] == 1000.0 for x in r))
        # prompts de largo exacto, sin cache y sin cortar en el fin de texto
        p = FalsoServidor.pedidos
        self.assertEqual([len(x["prompt"]) for x in p], [512, 512, 4096, 4096])
        self.assertTrue(all(x["cache_prompt"] is False and x["ignore_eos"] is True and x["stream"] for x in p))
        self.assertNotEqual(p[0]["prompt"], p[1]["prompt"])

    def test_especulativa(self):
        r = sb.medir_spec(self.srv, reps=2, aviso=lambda s: None)
        self.assertEqual([x["prompt_kind"] for x in r], ["code", "edit", "chat"])
        self.assertEqual((r[1]["tg_tps"], r[1]["accept_pct"]), (80.0, 50.0))
        self.assertIsNone(r[0]["accept_pct"])          # sin especulacion no hay aceptacion
        p = FalsoServidor.pedidos
        self.assertEqual(len(p), 6)
        self.assertTrue(all(x["temperature"] == 0 and x["max_tokens"] == sb.GEN_SPEC for x in p))

    def test_concurrencia(self):
        r = sb.medir_concurrencia(self.srv, self.srv.tokens_base(), usuarios=(1, 4), reps=1, aviso=lambda s: None)
        self.assertEqual([x["users"] for x in r], [1, 4])
        self.assertEqual(r[1]["user_tps"], 50.0)
        self.assertTrue(r[1]["total_tps"] > 0 and r[1]["ttft_ms"] > 0)
        self.assertEqual(len(FalsoServidor.pedidos), 5)
        self.assertGreaterEqual(FalsoServidor.max_activos, 2)   # los 4 pedidos se solapan


class Funciones(unittest.TestCase):
    def test_armar_prompt(self):
        base = [1, 2, 3]
        self.assertEqual(sb.armar_prompt(base, 7), [1, 2, 3, 1, 2, 3, 1])
        self.assertEqual(sb.armar_prompt(base, 4, desplazamiento=2), [3, 1, 2, 3])
        with self.assertRaises(sb.ErrorServidor):
            sb.armar_prompt([], 5)

    def test_version(self):
        self.assertEqual(sb.version_de("version: 1.1.1-dev (build 13132, commit 756aea708)"), "756aea708 (13132)")
        self.assertEqual(sb.version_de("version: 6123 (abc1234)\nbuilt with clang"), "abc1234 (6123)")
        self.assertEqual(sb.version_de("nada"), "?")

    def test_args(self):
        a = sb.args_servidor("x/y:Q4", "--no-mmproj --jinja -", ["-dev", "CUDA0"], 16896, 8)
        self.assertEqual(a, ["-hf", "x/y:Q4", "-dev", "CUDA0", "-ngl", "99", "-fa", "on", "-c", "16896", "-np", "8",
                             "-kvu", "--no-jinja", "--no-mmproj"])


def filas_ejemplo(previas=()):
    ttft = [{"prompt_tokens": 512, "gen_tokens": 16, "ttft_ms": 40.5, "ttft_sd": 1.0, "pp_tps": 12000.0}]
    conc = [{"users": 4, "prompt_tokens": 512, "gen_tokens": 128, "total_tps": 900.0, "user_tps": 240.0, "ttft_ms": 80.0}]
    return sb.filas_servidor("prueba-PC", "lfm2.5-8b-q4", "LFM2.5-8B-A1B", "Q4_K_M", "abc (1)", "", "1gpu",
                             3.456, ttft, conc, list(previas), "2026-12-14")


class Especulativa(unittest.TestCase):
    def test_args(self):
        self.assertEqual(sb.args_spec("none"), [])
        self.assertIn("ngram-simple", sb.args_spec("ngram"))
        a = sb.args_spec("draft", "Qwen/Qwen3-0.6B-GGUF:Q8_0")
        self.assertEqual(a[a.index("-hfd") + 1], "Qwen/Qwen3-0.6B-GGUF:Q8_0")
        self.assertIn("draft-simple", a)
        with self.assertRaises(ValueError):
            sb.args_spec("draft")                      # sin borrador
        with self.assertRaises(ValueError):
            sb.args_spec("otro")

    def test_filas_y_validacion(self):
        medidas = [{"prompt_kind": "code", "gen_tokens": 256, "tg_tps": 40.0, "accept_pct": None},
                   {"prompt_kind": "edit", "gen_tokens": 256, "tg_tps": 80.0, "accept_pct": 50.0}]
        f1 = sb.filas_spec("EQ", "m", "M", "Q4", "b1", "", "1gpu", "none", None, medidas, [], "2026-12-27")
        f2 = sb.filas_spec("EQ", "m", "M", "Q4", "b1", "", "1gpu", "draft", "Qwen/Qwen3-0.6B-GGUF:Q8_0", medidas, f1,
                           "2026-12-27")
        f3 = sb.filas_spec("EQ", "m", "M", "Q4", "b1", "", "1gpu", "none", None, medidas, f1 + f2, "2026-12-27")
        self.assertNotIn("accept_pct", f1[0])
        self.assertEqual(f2[0]["draft_model"], "Qwen/Qwen3-0.6B-GGUF:Q8_0")
        self.assertEqual([f["run"] for f in f3], [2, 2])                 # otra corrida de la misma variante
        ids = [f["id"] for f in f1 + f2 + f3]
        self.assertEqual(len(ids), len(set(ids)))
        doc = copy.deepcopy(equipo_ejemplo())
        doc["server_measurements"] = [dict(f, machine=doc["machine"]["id"]) for f in f1 + f2]
        errores = []
        gi.validar_basico(doc, errores, "x")
        self.assertEqual(errores, [])
        doc["server_measurements"][0]["spec"] = "magia"
        gi.validar_basico(doc, errores, "x")
        self.assertTrue(any("spec must be" in e for e in errores))


class Filas(unittest.TestCase):
    def test_filas_y_runs(self):
        f = filas_ejemplo()
        self.assertEqual([x["id"] for x in f], ["prueba-PC:lfm2.5-8b-q4-load-1", "prueba-PC:lfm2.5-8b-q4-ttft-512-1",
                                                "prueba-PC:lfm2.5-8b-q4-users-4-1"])
        self.assertEqual([x["test"] for x in f], ["load", "ttft", "concurrency"])
        self.assertEqual(f[0]["load_s"], 3.46)
        otra = filas_ejemplo(previas=f)
        self.assertEqual([x["run"] for x in otra], [2, 2, 2])
        self.assertTrue(otra[2]["id"].endswith("users-4-2"))

    def test_volcar_y_validar(self):
        doc = equipo_ejemplo()
        doc["server_measurements"] = filas_ejemplo()
        errores = []
        gi.validar_basico(doc, errores, "prueba")
        self.assertEqual(errores, [])
        self.assertEqual(json.loads(gi.volcar_equipo(doc)), doc)
        sin = equipo_ejemplo()
        self.assertNotIn("server_measurements", gi.volcar_equipo(sin))

    def test_validar_detecta_errores(self):
        doc = equipo_ejemplo()
        doc["server_measurements"] = filas_ejemplo()
        doc["server_measurements"][0]["test"] = "otro"
        doc["server_measurements"][1]["ttft_ms"] = "rapido"
        errores = []
        gi.validar_basico(doc, errores, "prueba")
        self.assertEqual(len(errores), 2)


class Fusionar(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        shutil.copytree(AQUI.parent / "data", self.tmp / "data")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_suma_y_renumera(self):
        existente = equipo_ejemplo()
        existente["server_measurements"] = filas_ejemplo()
        nuevo = copy.deepcopy(existente)
        nuevo["server_measurements"][2]["total_tps"] = 950.0   # mismo id, otro valor
        doc, agregadas, repetidas = edi.fusionar(existente, nuevo)
        self.assertEqual((len(agregadas), repetidas), (1, 4))
        self.assertEqual(doc["server_measurements"][-1]["id"], "prueba-PC:lfm2.5-8b-q4-users-4-2")
        self.assertEqual(doc["server_measurements"][-1]["run"], 2)

    def test_solo_servidor_se_acepta(self):
        doc = equipo_ejemplo()
        doc["measurements"] = []
        doc["server_measurements"] = filas_ejemplo()
        res = edi.procesar_doc(doc, self.tmp / "data")
        self.assertTrue(res["ok"], res["errors"])
        self.assertEqual(res["added"], 3)
        indice = json.loads((self.tmp / "data" / "index.json").read_text(encoding="utf-8"))
        self.assertEqual(len([m for m in indice["server_measurements"] if m["machine"] == "prueba-PC"]), 3)


if __name__ == "__main__":
    unittest.main()
