"""Pruebas de tools/checks.py (controles del equipo antes de medir).

Correr:  python -m unittest discover -s tools -v
"""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import checks as chk  # noqa: E402

SMI = ("0, NVIDIA GeForce RTX 3090, 44, 350.00, 350.00, 254, 24576, 0, 16, 16\n"
       "1, NVIDIA GeForce RTX 3090, 71, 280.00, 350.00, 3100, 24576, 40, 4, 16\n")
TRANQUILO = {"cpu_pct": 3, "ram_free_gb": 24.4, "ram_total_gb": 31.2, "on_battery": False,
             "power_plan": "381b4222-f694-41f0-9685-ff5bb260df2e", "power_plan_name": "Balanced",
             "procesos": ["explorer.exe", "claude"]}


def avisos(res):
    return [t for n, t in res if n == chk.AVISO]


class ParsearGpus(unittest.TestCase):
    def test_dos_gpus(self):
        g = chk.parsear_gpus(SMI)
        self.assertEqual([x["index"] for x in g], [0, 1])
        self.assertEqual(g[1]["temp_c"], 71)
        self.assertEqual(g[1]["power_limit_w"], 280)
        self.assertEqual(g[1]["pcie_width"], 4)

    def test_valores_no_disponibles(self):
        g = chk.parsear_gpus("0, GPU, [N/A], [N/A], [N/A], 100, 8192, [N/A], [N/A], [N/A]\nbasura\n")
        self.assertEqual(len(g), 1)
        self.assertIsNone(g[0]["temp_c"])
        self.assertEqual(avisos(chk.evaluar({}, g)), [])


class Evaluar(unittest.TestCase):
    def test_todo_bien(self):
        res = chk.evaluar(TRANQUILO, chk.parsear_gpus(SMI)[:1], 6000, 6000)
        self.assertEqual(avisos(res), [])
        self.assertIn("RAM at 6000 MT/s (same as the saved results)", [t for _, t in res])
        self.assertTrue(any(t.startswith("GPU 0 (RTX 3090): 44 C, 350 W limit") for _, t in res))

    def test_ram_sin_expo(self):
        a = avisos(chk.evaluar(TRANQUILO, [], 4800, 6000))
        self.assertEqual(len(a), 1)
        self.assertIn("4800 MT/s", a[0])
        self.assertIn("6000 MT/s", a[0])
        self.assertIn("EXPO/XMP", a[0])

    def test_ram_un_poco_distinta_no_avisa(self):
        self.assertEqual(avisos(chk.evaluar(TRANQUILO, [], 5900, 6000)), [])
        self.assertEqual(avisos(chk.evaluar(TRANQUILO, [], 6400, 6000)), [])

    def test_gpu_con_problemas(self):
        a = avisos(chk.evaluar(TRANQUILO, chk.parsear_gpus(SMI)))
        texto = " ".join(a)
        self.assertEqual(len(a), 5)
        for frag in ("71 C", "280 W", "3.0 GiB", "40 %", "PCIe x4"):
            self.assertIn(frag, texto)
        self.assertTrue(all("GPU 1" in t for t in a))

    def test_sistema(self):
        est = dict(TRANQUILO, cpu_pct=60, ram_free_gb=2.0, on_battery=True,
                   power_plan=chk.PLAN_AHORRO, power_plan_name="Economizador",
                   procesos=["C:\\Program Files\\Ollama\\ollama.exe", "llama-server.exe", "ollama"])
        a = avisos(chk.evaluar(est, []))
        self.assertEqual(len(a), 5)
        self.assertTrue(any("battery" in t for t in a))
        self.assertTrue(any("Economizador" in t for t in a))
        self.assertTrue(any("60 %" in t for t in a))
        self.assertTrue(any("2 GB of 31.2 GB" in t for t in a))
        self.assertTrue(any("ollama, llama-server" in t for t in a))

    def test_perfil_ahorro_linux(self):
        a = avisos(chk.evaluar({"power_plan": "power-saver", "power_plan_name": "power-saver"}, []))
        self.assertEqual(len(a), 1)

    def test_proceso_propio_no_cuenta(self):
        self.assertEqual(chk.otros_llm(["llama-server.exe", "ollama"], propio=("llama-server",)), ["ollama"])

    def test_sin_datos(self):
        self.assertEqual(chk.evaluar({}, []), [])


class Archivos(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_ram_guardada(self):
        (self.tmp / "EQ.json").write_text(json.dumps({"machine": {"hardware": {"ram_mts": 6000}}}), encoding="utf-8")
        (self.tmp / "SIN.json").write_text(json.dumps({"machine": {"hardware": {}}}), encoding="utf-8")
        self.assertEqual(chk.ram_guardada(self.tmp, "EQ"), 6000)
        self.assertIsNone(chk.ram_guardada(self.tmp, "SIN"))
        self.assertIsNone(chk.ram_guardada(self.tmp, "NO-EXISTE"))

    def test_guardar_y_mostrar(self):
        res = [(chk.OK, "RAM at 6000 MT/s"), (chk.AVISO, "GPU 0 is hot")]
        chk.guardar(res, self.tmp / "checks.json")
        d = json.loads((self.tmp / "checks.json").read_text(encoding="utf-8"))
        self.assertEqual(d[1], {"level": "warning", "text": "GPU 0 is hot"})
        vistos, avs = [], []
        n = chk.mostrar(res, vistos.append, avs.append)
        self.assertEqual(n, 1)
        self.assertIn("  ok  RAM at 6000 MT/s", vistos)
        self.assertEqual(avs[0], "GPU 0 is hot")


if __name__ == "__main__":
    unittest.main()
