"""Pruebas de tools/runlock.py (una sola medicion a la vez) y de su uso en el panel.

Correr:  python -m unittest discover -s tools -v
"""
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import panel  # noqa: E402
import runlock as rl  # noqa: E402

# Proceso aparte que toma el candado, avisa por stdout y lo tiene hasta que lo maten (o N segundos)
TENEDOR = ("import sys, time; sys.path.insert(0, sys.argv[1]); import runlock as rl\n"
           "c = rl.Candado(sys.argv[2])\n"
           "ok = c.tomar({'source': 'console', 'models': ['m1', 'm2']})\n"
           "print('ok' if ok else 'no', flush=True)\n"
           "time.sleep(float(sys.argv[3]))\n"
           "c.soltar()\n")


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.ruta = self.tmp / "m.lock"
        self.procs = []

    def tearDown(self):
        for p in self.procs:
            if p.poll() is None:
                p.kill()
            p.wait()
            p.stdout.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def tenedor(self, segundos=30):
        p = subprocess.Popen([sys.executable, "-c", TENEDOR, str(AQUI), str(self.ruta), str(segundos)],
                             stdout=subprocess.PIPE, text=True)
        self.procs.append(p)
        self.assertEqual(p.stdout.readline().strip(), "ok")
        return p


class Candado(Base):
    def test_mismo_proceso(self):
        a, b = rl.Candado(self.ruta), rl.Candado(self.ruta)
        self.assertIsNone(rl.quien(self.ruta))
        self.assertTrue(a.tomar({"source": "panel", "models": ["x"]}))
        self.assertFalse(b.tomar())
        d = rl.quien(self.ruta)
        self.assertEqual((d["source"], d["models"], d["pid"]), ("panel", ["x"], os.getpid()))
        a.soltar()
        self.assertIsNone(rl.quien(self.ruta))
        self.assertFalse(rl.ruta_info(self.ruta).exists())
        self.assertTrue(b.tomar())
        b.soltar()

    def test_otro_proceso_y_sin_candados_huerfanos(self):
        p = self.tenedor()
        d = rl.quien(self.ruta)
        self.assertEqual(d["pid"], p.pid)
        self.assertEqual(d["models"], ["m1", "m2"])
        self.assertFalse(rl.Candado(self.ruta).tomar())
        p.kill()                      # muere sin soltarlo: el sistema lo libera igual
        p.wait()
        self.assertIsNone(rl.quien(self.ruta))
        c = rl.Candado(self.ruta)
        self.assertTrue(c.tomar())
        c.soltar()

    def test_no_esperar_y_esperar(self):
        self.tenedor(1.5)
        avisos = []
        self.assertIsNone(rl.tomar_o_esperar({}, False, avisos.append, ruta=self.ruta))
        vistos = []
        t0 = time.time()
        c = rl.tomar_o_esperar({"source": "console"}, True, avisos.append, cada=0.2, ruta=self.ruta,
                               al_esperar=vistos.append)
        self.assertIsNotNone(c)
        self.assertGreater(time.time() - t0, 0.5)
        self.assertIn("waiting until it ends", avisos[0])
        self.assertEqual(vistos[0]["models"], ["m1", "m2"])
        c.soltar()

    def test_heredado(self):
        self.tenedor()
        with mock.patch.dict(os.environ, {rl.VAR_HEREDADO: "1"}):
            c = rl.tomar_o_esperar({}, False, print, ruta=self.ruta)
        self.assertIsNotNone(c)          # measure.ps1 ya lo tiene: measure.py sigue
        c.soltar()                       # no tenia nada: no rompe

    def test_describir(self):
        self.assertEqual(rl.describir(None), "nobody")
        txt = rl.describir({"source": "measure_ps1", "started": "2026-12-16T05:53:10", "pid": 12,
                            "models": [f"m{i}" for i in range(8)]})
        self.assertEqual(txt, "from measure.ps1, since 2026-12-16 05:53, pid 12, "
                              "models: m0, m1, m2, m3, m4, m5 and 2 more")
        self.assertEqual(rl.describir({"pid": None}), "from the console")


class PanelYCandado(Base):
    def test_comando_con_wait(self):
        argv, err = panel.armar_comando({"models": ["a"], "wait": True}, {"a"}, ["1gpu"], "data")
        self.assertIsNone(err)
        self.assertIn("--wait", argv)

    def test_eventos_espera_y_ocupado(self):
        c = panel.Corrida(self.ruta)
        c.procesar('@@{"type": "waiting", "holder": {"pid": 5, "source": "console"}}\n')
        self.assertEqual(c.foto()["waiting"]["pid"], 5)
        c.procesar('@@{"type": "checks", "items": []}\n')
        self.assertIsNone(c.foto()["waiting"])
        c.procesar('@@{"type": "busy", "holder": {"pid": 7}}\n')
        self.assertEqual(c.foto()["busy"]["pid"], 7)

    def test_ve_y_detiene_la_otra(self):
        c = panel.Corrida(self.ruta)
        self.assertIsNone(c.foto()["other"])
        p = self.tenedor()
        self.assertEqual(c.foto()["other"]["pid"], p.pid)
        self.assertFalse(c.detener_otra(p.pid + 1))       # solo la que tiene el candado
        self.assertFalse(c.detener_otra(os.getpid()))
        self.assertTrue(c.detener_otra(p.pid))
        p.wait(timeout=10)
        for _ in range(50):
            if c.foto()["other"] is None:
                break
            time.sleep(0.1)
        self.assertIsNone(c.foto()["other"])


if __name__ == "__main__":
    unittest.main()
