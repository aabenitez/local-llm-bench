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


def sysfs_falso(raiz, tarjetas):
    """Arma un /sys/class/drm de prueba. tarjetas: {nombre: (pci, vendor, archivos de device, archivos de hwmon)}."""
    for card, (pci, vendor, dev_arch, hw_arch) in tarjetas.items():
        dev = Path(raiz) / "pci" / pci
        (dev / "hwmon" / "hwmon3").mkdir(parents=True)
        (dev / "vendor").write_text(vendor + "\n")
        for k, v in dev_arch.items():
            (dev / k).write_text(f"{v}\n")
        for k, v in hw_arch.items():
            (dev / "hwmon" / "hwmon3" / k).write_text(f"{v}\n")
        (Path(raiz) / "drm" / card).mkdir(parents=True)
        (Path(raiz) / "drm" / card / "device").symlink_to(dev)
    (Path(raiz) / "drm" / "card1-DP-1").mkdir(parents=True, exist_ok=True)   # conector: se ignora
    return Path(raiz) / "drm"


IGPU = {"mem_info_vram_used": 512 * 2**20, "mem_info_gtt_used": 1024 * 2**20, "mem_info_vram_total": 2048 * 2**20,
        "mem_info_gtt_total": 24 * 2**30, "gpu_busy_percent": 3}
IGPU_HW = {"temp1_input": 41000, "power1_input": 12500000}


@unittest.skipIf(sys.platform == "win32", "los enlaces simbolicos piden permisos en Windows")
class Amd(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.drm = sysfs_falso(self.tmp, {
            "card0": ("0000:01:00.0", "0x10de", {}, {}),                       # NVIDIA T400: no es amdgpu
            "card1": ("0000:c5:00.0", "0x1002", IGPU, IGPU_HW),               # Radeon 780M
        })

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_solo_tarjetas_amdgpu(self):
        t = chk.tarjetas_amd(self.drm)
        self.assertEqual([x.parent.name for x in t], ["card1"])
        self.assertEqual(chk.tarjetas_amd(self.tmp / "no-existe"), [])

    def test_lectura(self):
        r = chk.leer_amd(chk.tarjetas_amd(self.drm)[0])
        self.assertEqual(r, {"temp_c": 41.0, "power_w": 12.5, "mem_used_mib": 1536.0,
                             "mem_total_mib": 2048.0 + 24 * 1024, "util_pct": 3.0})

    def test_potencia_media_y_faltantes(self):
        dev = chk.tarjetas_amd(self.drm)[0]
        hw = dev / "hwmon" / "hwmon3"
        (hw / "power1_input").unlink()
        (hw / "power1_average").write_text("9000000\n")
        (dev / "gpu_busy_percent").unlink()
        r = chk.leer_amd(dev)
        self.assertEqual(r["power_w"], 9.0)
        self.assertIsNone(r["util_pct"])

    def test_emparejar_con_llama(self):
        t = chk.tarjetas_amd(self.drm)
        devs = [{"id": "Vulkan0", "backend": "Vulkan", "desc": "NVIDIA T400 4GB"},
                {"id": "Vulkan1", "backend": "Vulkan", "desc": "AMD Radeon 780M Graphics (RADV PHOENIX)"}]
        self.assertEqual(chk.tarjeta_amd(devs, devs[1], t), t[0])
        self.assertIsNone(chk.tarjeta_amd(devs, devs[0], t))          # la T400 no es AMD
        # Dos AMD de llama.cpp y dos tarjetas: en orden
        dos = [{"id": "ROCm0", "backend": "ROCm", "desc": "AMD Radeon RX 7900 XTX"},
               {"id": "ROCm1", "backend": "ROCm", "desc": "AMD Radeon RX 7900 XTX"}]
        self.assertEqual(chk.tarjeta_amd(dos, dos[1], ["a", "b"]), "b")
        self.assertIsNone(chk.tarjeta_amd(dos, dos[1], ["a", "b", "c"]))   # no se sabe cual es

    def test_controles(self):
        g = chk.estado_amd(chk.tarjetas_amd(self.drm), {})
        self.assertEqual(g[0]["index"], "card1")
        res = chk.evaluar({}, g)
        self.assertEqual(avisos(res), [])
        self.assertIn("GPU card1 (AMD): 41 C, 1.5 GiB GPU memory in use", [t for n, t in res])
        dev = chk.tarjetas_amd(self.drm)[0]
        (dev / "hwmon" / "hwmon3" / "temp1_input").write_text("72000\n")
        (dev / "mem_info_gtt_used").write_text(f"{3 * 2**30}\n")
        res = chk.evaluar({}, chk.estado_amd([dev], {str(dev): "Radeon 780M"}))
        a = avisos(res)
        self.assertEqual(len(a), 2)
        self.assertIn("GPU card1 (Radeon 780M) is at 72 C", a[0])
        self.assertIn("GiB of GPU memory (VRAM + GTT) in use", a[1])


if __name__ == "__main__":
    unittest.main()
