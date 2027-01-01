"""Pruebas de tools/panel.py (panel de control en el navegador).

Correr:  python -m unittest discover -s tools -v
"""
import json
import shutil
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import panel  # noqa: E402

HW_3090 = {"vram_gib": 24.0, "gpus": 1, "ram_gib": 31.2}


def modelo(nombre="gpt-oss-20b", ram_min=16, extra="", gpus_min=1, extra_2gpu=""):
    return {"nombre": nombre, "repo": "x/y-GGUF:Q4_K_M", "ram_min": ram_min, "extra": extra,
            "gpus_min": gpus_min, "extra_2gpu": extra_2gpu}


class Sugerir(unittest.TestCase):
    def test_referencia_que_entra(self):
        s = panel.sugerir(modelo("gpt-oss-20b"), 11.27, HW_3090)
        self.assertEqual((s["fit"], s["suggested"]), ("vram", True))

    def test_no_referencia_entra_pero_no_se_sugiere(self):
        s = panel.sugerir(modelo("qwen3-14b-q4"), 8.38, HW_3090)
        self.assertEqual((s["fit"], s["suggested"]), ("vram", False))

    def test_justo(self):
        s = panel.sugerir(modelo("nemotron3.5-lightning-q4", ram_min=32), 23.52, HW_3090)
        self.assertEqual((s["fit"], s["suggested"]), ("tight", False))

    def test_no_entra_en_vram(self):
        s = panel.sugerir(modelo("gemma4-26b-q4", ram_min=32), 15.77, {"vram_gib": 12.0, "gpus": 1, "ram_gib": 31.2})
        self.assertEqual(s["fit"], "no")
        self.assertIn("does not fit in 12 GB of VRAM", s["reason"])

    def test_moe_en_ram(self):
        s = panel.sugerir(modelo("qwen3-30b-a3b-q8", ram_min=32, extra="--n-cpu-moe 20"), 30.25, HW_3090)
        self.assertEqual((s["fit"], s["suggested"]), ("vram+ram", False))

    def test_falta_ram_o_gpus(self):
        self.assertEqual(panel.sugerir(modelo("gpt-oss-120b", ram_min=64, extra="--n-cpu-moe 26"), 59, HW_3090)["reason"],
                         "needs 64 GB of RAM")
        self.assertEqual(panel.sugerir(modelo("gemma3-27b-q8", ram_min=32, gpus_min=2), 26.7, HW_3090)["reason"],
                         "needs 2 GPUs")

    def test_dos_gpus(self):
        s = panel.sugerir(modelo("gemma3-27b-q8", ram_min=32, gpus_min=2), 26.74, dict(HW_3090, gpus=2))
        self.assertEqual(s["fit"], "vram")

    def test_solo_cpu(self):
        hw = {"vram_gib": None, "gpus": 0, "ram_gib": 31.2}
        self.assertEqual(panel.sugerir(modelo("qwen2.5-1.5b-q4"), 1.04, hw)["suggested"], True)      # el del perfil liviano
        self.assertEqual(panel.sugerir(modelo("gemma4-e2b-q4"), 3.12, hw), {"fit": "ram", "suggested": False, "reason": "CPU only"})
        self.assertEqual(panel.sugerir(modelo("gemma4-e4b-q4"), 4.62, hw), {"fit": "ram", "suggested": False, "reason": "CPU only"})
        self.assertEqual(panel.sugerir(modelo("gpt-oss-20b"), 11.27, hw)["suggested"], False)
        self.assertEqual(panel.sugerir(modelo("qwen3-32b-q8", ram_min=16), 32.4, hw)["fit"], "no")

    def test_liviano_segun_la_memoria(self):
        """LFM2.5-8B se elige solo sin placa y con 16 GB de RAM (en una notebook se ven unos 15,7)."""
        ms = {m["nombre"]: m for m in panel.med.leer_modelos(panel.RAIZ / "models.txt")}
        for ram, esperado in ((31.2, True), (15.7, True), (7.8, False)):
            hw = {"vram_gib": None, "gpus": 0, "ram_gib": ram}
            self.assertEqual(panel.sugerir(ms["lfm2.5-8b-q4"], 4.79, hw)["suggested"], esperado, ram)
            self.assertTrue(panel.sugerir(ms["qwen2.5-1.5b-q4"], 1.04, hw)["suggested"], ram)

    def test_sin_tamano(self):
        self.assertEqual(panel.sugerir(modelo(), None, HW_3090)["fit"], "unknown")


class ListaModelos(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        (self.tmp / "models.txt").write_text(
            "# comentario\n"
            "gpt-oss-20b | ggml-org/gpt-oss-20b-GGUF | openai/gpt-oss-20b | 32768 | 16 |\n"
            "nemotron3.5-lightning-q4 | a/b-GGUF:UD-Q4_K_M | c | 32768 | 32 | | 1 | -\n"
            "qwen3-14b-q4 | unsloth/Qwen3-14B-GGUF:Q4_K_M | Qwen/Qwen3-14B | 32768 | 16 |\n"
            "otro | z/otro-GGUF:Q4_K_M | z | 32768 | 16 |\n", encoding="utf-8")
        snap = self.tmp / "cache" / "models--unsloth--Qwen3-14B-GGUF" / "snapshots" / "abc"
        snap.mkdir(parents=True)
        (snap / "Qwen3-14B-Q4_K_M.gguf").write_bytes(b"\0" * 2048)
        self.indice = {"measurements": [
            {"machine": "EQ", "model": "gpt-oss-20b", "size_gib": 11.27, "depth": 0, "flash_attn": "on",
             "tg_tps": 190.0, "pp_tps": 6000.0, "date": "2026-12-10"},
            {"machine": "EQ", "model": "gpt-oss-20b", "size_gib": 11.27, "depth": 0, "flash_attn": "on",
             "tg_tps": 213.0, "pp_tps": 6400.0, "date": "2026-12-14"},
            {"machine": "EQ", "model": "gpt-oss-20b", "size_gib": 11.27, "depth": 4096, "flash_attn": "on",
             "tg_tps": 180.0, "pp_tps": 5000.0, "date": "2026-12-14"},
            {"machine": "OTRO", "model": "Nemotron-3.5-Lightning-30B-A3B", "size_gib": 23.52, "depth": 0,
             "tg_tps": 30.0, "pp_tps": 700.0, "date": "2026-12-01"},
        ]}

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def lista(self, equipo="EQ"):
        return {m["name"]: m for m in panel.lista_modelos(self.tmp / "models.txt", self.indice, HW_3090, equipo,
                                                          cache=self.tmp / "cache")}

    def test_campos(self):
        self.indice["server_measurements"] = [{"machine": e, "model": "gpt-oss-20b", "test": "concurrency", "users": n, "total_tps": v}
                                              for e, n, v in (("EQ", 8, 332.0), ("EQ", 1, 190.0), ("OTRO", 8, 50.0))]
        ms = self.lista()
        g = ms["gpt-oss-20b"]
        self.assertEqual((g["tps_8"], ms["otro"]["tps_8"]), (332.0, None))
        self.assertEqual(g["size_gib"], 11.27)
        self.assertEqual(g["last"], {"tg_tps": 213.0, "pp_tps": 6400.0, "date": "2026-12-14"})
        self.assertTrue(g["suggested"])
        self.assertFalse(g["downloaded"])
        q = ms["qwen3-14b-q4"]
        self.assertTrue(q["downloaded"])
        self.assertEqual(q["quant"], "Q4_K_M")
        self.assertEqual(q["size_gib"], 8.38)          # tabla: la cache de la prueba tiene 2 KB
        self.assertEqual(ms["otro"]["fit"], "unknown")

    def test_tamanos_del_repo_con_los_datos_en_otra_carpeta(self):
        ms = {m["name"]: m for m in panel.lista_modelos(self.tmp / "models.txt", {}, HW_3090, "EQ", cache=self.tmp / "cache", referencia=self.indice)}
        self.assertEqual((ms["gpt-oss-20b"]["size_gib"], ms["gpt-oss-20b"]["suggested"], ms["gpt-oss-20b"]["last"]), (11.27, True, None))

    def test_justo_pero_ya_medido_en_el_equipo(self):
        self.assertEqual(self.lista("EQ")["nemotron3.5-lightning-q4"]["fit"], "tight")
        self.indice["measurements"][3]["machine"] = "EQ"
        n = self.lista("EQ")["nemotron3.5-lightning-q4"]
        self.assertEqual((n["fit"], n["suggested"]), ("vram", True))

    def test_tamano_en_cache(self):
        self.assertEqual(panel.tamano_en_cache("unsloth/Qwen3-14B-GGUF:Q4_K_M", self.tmp / "cache"), 0.0)
        self.assertIsNone(panel.tamano_en_cache("no/existe:Q4_K_M", self.tmp / "cache"))


class ArmarComando(unittest.TestCase):
    NOMBRES = {"gpt-oss-20b", "gemma4-e4b-q4"}

    def test_ok(self):
        argv, err = panel.armar_comando({"models": ["gpt-oss-20b", "gemma4-e4b-q4"], "suite": "all", "reps": 3,
                                         "modes": ["1gpu"], "no_save": True}, self.NOMBRES, ["1gpu"], "data")
        self.assertIsNone(err)
        self.assertIn("--events", argv)
        self.assertEqual(argv[argv.index("--only") + 1], "gpt-oss-20b,gemma4-e4b-q4")
        self.assertEqual(argv[argv.index("--suite") + 1], "all")
        self.assertEqual(argv[argv.index("--reps") + 1], "3")
        self.assertIn("--no-save", argv)
        self.assertNotIn("--mmlu-pro", argv)                        # la prueba larga, solo si se elige
        argv, _ = panel.armar_comando({"models": ["gpt-oss-20b"], "reps": None, "light": True}, self.NOMBRES, ["1gpu"], "data")
        self.assertNotIn("--reps", argv)                            # las de siempre, que dependen del contexto
        self.assertIn("--light", argv)
        argv, _ = panel.armar_comando({"models": ["gpt-oss-20b"], "mmlu_pro": "full"}, self.NOMBRES, ["1gpu"], "data")
        self.assertEqual(argv[argv.index("--mmlu-pro") + 1], "full")

    def test_rechazos(self):
        casos = [{"models": []}, {"models": ["gpt-oss-20b; rm -rf /"]}, {"models": ["gpt-oss-20b"], "suite": "x"},
                 {"models": ["gpt-oss-20b"], "modes": ["2gpu-layer"]}, {"models": ["gpt-oss-20b"], "reps": 50},
                 {"models": ["gpt-oss-20b"], "reps": "a"}, {"models": ["gpt-oss-20b"], "mmlu_pro": "x"}, {"models": "gpt-oss-20b"}]
        for c in casos:
            argv, err = panel.armar_comando(c, self.NOMBRES, ["1gpu"], "data")
            self.assertIsNone(argv, c)
            self.assertTrue(err, c)


class CorridaEventos(unittest.TestCase):
    def test_procesar(self):
        c = panel.Corrida()
        for l in ["[10:00:00] Machine: EQ\n",
                  '@@{"type": "plan", "models": [{"name": "a", "visible": "A"}], "modes": ["1gpu"]}\n',
                  '@@{"type": "model", "index": 1, "total": 1, "name": "a", "visible": "A"}\n',
                  '@@{"type": "bench", "name": "a", "mode": "1gpu"}\n',
                  '@@{"type": "live", "seconds": 3, "temp_c": 60, "power_w": 300}\n',
                  "\r    live: 00:03  60 C\r[10:00:05] OK A\n",
                  '@@{"type": "result", "name": "a", "rows": [{"depth": 0, "tg_tps": 100.0}]}\n',
                  "@@no es json\n",
                  '@@{"type": "done", "ok": 1, "failed": 0, "skipped": 0, "saved": true}\n']:
            c.procesar(l)
        e = c.foto()
        self.assertEqual(e["plan"]["models"][0]["visible"], "A")
        self.assertEqual(e["current"]["index"], 1)
        self.assertIsNone(e["live"])            # el resultado limpia el estado en vivo
        self.assertEqual(len(e["results"]), 1)
        self.assertEqual(e["done"]["ok"], 1)
        self.assertEqual([l["text"] for l in e["lines"]], ["[10:00:00] Machine: EQ", "[10:00:05] OK A", "@@no es json"])
        self.assertEqual([l["text"] for l in c.foto(desde=2)["lines"]], ["@@no es json"])

    def test_mmlu_pro(self):
        c = panel.Corrida()
        for l in ['@@{"type": "model", "index": 1, "total": 1, "name": "a", "visible": "A"}\n',
                  '@@{"type": "done", "ok": 1, "failed": 0, "skipped": 0, "saved": true}\n',
                  '@@{"type": "mmlu", "index": 1, "total": 1, "name": "a", "visible": "A", "done": 25, "questions": 500}\n',
                  '@@{"type": "mmlu_result", "name": "a", "visible": "A", "score": 61.2, "margin": 4.3, "questions": 500}\n',
                  '@@{"type": "mmlu_fail", "name": "b", "visible": "B", "reason": "incomplete"}\n']:
            c.procesar(l)
        e = c.foto()
        self.assertEqual((e["done"]["ok"], e["current"], e["mmlu"]["done"]), (1, None, 25))
        self.assertEqual((len(e["mmlu_results"]), e["mmlu_fails"][0]["reason"]), (1, "incomplete"))

    def test_compartir(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        corrida = tmp / "20261227_120000_EQ"
        corrida.mkdir()
        (corrida / "EQ.share.json").write_text('{"schema_version": 2}', encoding="utf-8")
        (tmp / "otro.share.json").write_text("secreto", encoding="utf-8")
        c = panel.Corrida()
        self.assertEqual(c.para_compartir("i=0")[0], 404)          # todavia no termino ninguna corrida

        def done(path):
            c.estado["done"] = {"ok": 1, "output": str(corrida), "form": "https://github.com/x/y/issues/new",
                                "share": [{"machine": "EQ", "path": str(path), "chars": 20, "fits": True}]}
        done(corrida / "EQ.share.json")
        codigo, r = c.para_compartir("i=0")
        self.assertEqual((codigo, r["content"], r["machine"]), (200, '{"schema_version": 2}', "EQ"))
        self.assertEqual(c.para_compartir("i=1")[0], 404)
        done(tmp / "otro.share.json")                               # fuera de la carpeta de la corrida
        self.assertEqual(c.para_compartir("i=0")[0], 403)
        done(corrida / ".." / "otro.share.json")
        self.assertEqual(c.para_compartir("i=0")[0], 403)

    def test_comando_escribe_el_archivo_para_compartir(self):
        argv, _ = panel.armar_comando({"models": ["gpt-oss-20b"]}, {"gpt-oss-20b"}, ["1gpu"], "data")
        self.assertNotIn("--no-share", argv)

    def test_proceso_real_y_detener(self):
        c = panel.Corrida()
        script = ("import time\nprint('@@{\"type\": \"plan\", \"models\": []}', flush=True)\n"
                  "print('hola', flush=True)\ntime.sleep(30)\n")
        self.assertTrue(c.iniciar([sys.executable, "-c", script]))
        self.assertFalse(c.iniciar([sys.executable, "-c", "pass"]))   # no se lanzan dos a la vez
        for _ in range(100):
            if c.foto()["plan"] is not None and c.foto()["lines"]:
                break
            time.sleep(0.1)
        self.assertEqual(c.foto()["lines"][0]["text"], "hola")
        self.assertTrue(c.detener())
        for _ in range(100):
            if not c.foto()["running"]:
                break
            time.sleep(0.1)
        e = c.foto()
        self.assertFalse(e["running"])
        self.assertTrue(e["stopped"])


class Servidor(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        (self.tmp / "models.txt").write_text("gemma4-e4b-q4 | a/b-GGUF:Q4_K_M | c | 32768 | 16 |\n", encoding="utf-8")
        (self.tmp / "data").mkdir()
        (self.tmp / "data" / "index.json").write_text(json.dumps({"measurements": []}), encoding="utf-8")
        self.srv = panel.Panel(("127.0.0.1", 0), self.tmp / "data", self.tmp / "models.txt", None, leer_hw=False)
        self.srv.hw = {"machine": "EQ", "cpu": "CPU", "os": "SO", "ram_gb": 32, "ram_usable_gb": 31.2, "ram_mts": None,
                       "backend": "CUDA", "gpus": [{"id": "CUDA0", "name": "GPU", "vram_gib": 24.0, "backend": "CUDA"}],
                       "same_backend": 1, "modes": ["1gpu"], "bench": None, "server": False, "_devs": []}
        self.puerto = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def pedir(self, ruta, cuerpo=None, host=None, cabecera=True):
        req = urllib.request.Request(f"http://127.0.0.1:{self.puerto}{ruta}",
                                     data=None if cuerpo is None else json.dumps(cuerpo).encode())
        if cuerpo is not None and cabecera:
            req.add_header("X-Panel", "1")
        if host:
            req.add_header("Host", host)
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read() or b"null") if "json" in r.headers.get("Content-Type", "") else r.read()
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def test_info_y_pagina(self):
        codigo, d = self.pedir("/api/info")
        self.assertEqual(codigo, 200)
        self.assertTrue(d["ready"])
        self.assertNotIn("_devs", d["hardware"])
        self.assertEqual(d["models"][0]["name"], "gemma4-e4b-q4")
        codigo, html = self.pedir("/")
        self.assertEqual(codigo, 200)
        self.assertIn(b"Local LLM Bench", html)

    def test_protecciones(self):
        self.assertEqual(self.pedir("/api/info", host="evil.example")[0], 403)
        self.assertEqual(self.pedir("/api/run", {"models": ["gemma4-e4b-q4"]}, cabecera=False)[0], 403)
        codigo, d = self.pedir("/api/run", {"models": ["gemma4-e4b-q4"]})
        self.assertEqual(codigo, 409)                     # sin llama-bench no mide
        self.assertIn("llama-bench", d["error"])
        self.assertEqual(self.pedir("/api/stop", {})[1], {"ok": False})
        self.assertEqual(self.pedir("/../models.txt")[0], 404)


if __name__ == "__main__":
    unittest.main()
