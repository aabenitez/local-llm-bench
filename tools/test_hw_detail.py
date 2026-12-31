"""Pruebas de tools/hw_detail.py con salidas de ejemplo (no hace falta el hardware)."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import build_index as gi  # noqa: E402
import hw_detail as hd  # noqa: E402
import measure as medir  # noqa: E402
from test_measure import LISTAS, ctx_base  # noqa: E402

DMI = """# dmidecode 3.6
Handle 0x0010, DMI type 16, 23 bytes
Physical Memory Array
\tNumber Of Devices: 4

Handle 0x0011, DMI type 17, 92 bytes
Memory Device
\tSize: 32 GB
\tType: DDR5
\tType Detail: Synchronous
\tSerial Number: 12345678

Handle 0x0012, DMI type 17, 92 bytes
Memory Device
\tSize: No Module Installed
\tType: Unknown
"""
SISTEMA = {"cpu_cores": 8, "cpu_threads": 16, "cpu_l3_mb": 96, "ram_type": "DDR5", "ram_modules": 2}
PLACA = {"power_limit_w": 350, "pcie_gen": 4, "pcie_width": 16, "mem_bus_bits": 384}


class Lectura(unittest.TestCase):
    def test_windows(self):
        t = json.dumps({"cpu": [{"NumberOfCores": 8, "NumberOfLogicalProcessors": 16, "L3CacheSize": 98304}],
                        "ram": [{"SMBIOSMemoryType": 34}, {"SMBIOSMemoryType": 34}]})
        self.assertEqual(hd.parsear_windows(t), SISTEMA)

    def test_windows_sin_datos(self):
        self.assertEqual(hd.parsear_windows(""), {})
        t = json.dumps({"cpu": [{"NumberOfCores": 4, "NumberOfLogicalProcessors": 4, "L3CacheSize": 0}],
                        "ram": [{"SMBIOSMemoryType": 0}]})     # maquina virtual
        self.assertEqual(hd.parsear_windows(t), {"cpu_cores": 4, "cpu_threads": 4, "ram_modules": 1})

    def test_linux_dos_ccd(self):
        """2 CCD de 2 nucleos con 2 hilos: la L3 compartida se cuenta una vez por CCD."""
        with tempfile.TemporaryDirectory() as d:
            for n in range(8):
                c = Path(d) / f"cpu{n}"
                nucleo = n % 4
                for ruta, v in (("topology/core_id", nucleo), ("topology/physical_package_id", 0), ("topology/die_id", 0),
                                ("cache/index2/level", 2), ("cache/index2/size", "1024K"),
                                ("cache/index3/level", 3), ("cache/index3/size", "32768K"),
                                ("cache/index3/shared_cpu_list", "0-1,4-5" if nucleo < 2 else "2-3,6-7")):
                    (c / ruta).parent.mkdir(parents=True, exist_ok=True)
                    (c / ruta).write_text(f"{v}\n")
            (Path(d) / "cpufreq").mkdir()
            self.assertEqual(hd.cpu_linux(d), {"cpu_cores": 4, "cpu_threads": 8, "cpu_l3_mb": 64})
            self.assertEqual(hd.cpu_linux(Path(d) / "no-existe"), {})

    def test_dmidecode(self):
        self.assertEqual(hd.parsear_dmidecode(DMI), {"ram_type": "DDR5", "ram_modules": 1})
        self.assertEqual(hd.parsear_dmidecode(""), {})         # sin root

    def test_nvidia(self):
        t = "0, 350.00, 4, 16\n1, [N/A], 4, 8\n"
        self.assertEqual(hd.parsear_nvidia(t), {0: {"power_limit_w": 350, "pcie_gen": 4, "pcie_width": 16},
                                                1: {"pcie_gen": 4, "pcie_width": 8}})
        self.assertEqual(hd.parsear_nvidia(""), {})

    def test_amd(self):
        with tempfile.TemporaryDirectory() as d:
            h = Path(d) / "hwmon" / "hwmon3"
            h.mkdir(parents=True)
            self.assertEqual(hd.detalle_amd(Path(d)), {})
            (h / "power1_cap").write_text("327000000\n")
            self.assertEqual(hd.detalle_amd(Path(d)), {"power_limit_w": 327})
        self.assertEqual(hd.detalle_amd(None), {})


class Ficha(unittest.TestCase):
    def ficha(self, previo=None, **extra):
        dev = medir.parsear_dispositivos(LISTAS["cuda2"])[0]
        f = medir.armar_ficha(ctx_base([dev], **extra), "1gpu", "abc (1)", previo)
        doc = {"schema_version": gi.VERSION, "machine": f, "measurements": []}
        esquema = json.loads((AQUI.parent / "data" / "schema.json").read_text(encoding="utf-8"))
        permitidos = esquema["$defs"]["hardware"]["properties"]
        self.assertLessEqual(set(f["hardware"]), set(permitidos))
        self.assertLessEqual(set(f["hardware"]["gpus"][0]), set(permitidos["gpus"]["items"]["properties"]))
        return doc["machine"]

    def test_se_guardan_y_se_conservan(self):
        f = self.ficha(detalle=SISTEMA, detalle_gpus=[PLACA])
        self.assertEqual({k: f["hardware"][k] for k in SISTEMA}, SISTEMA)
        self.assertEqual(f["hardware"]["gpus"][0], {"name": "NVIDIA GeForce RTX 3090", "vram_gb": 24, **PLACA})
        # Si otra vez no se pueden leer, quedan los de antes; si cambian, gana lo nuevo
        self.assertEqual(self.ficha(previo=f)["hardware"], f["hardware"])
        g = self.ficha(previo=f, detalle_gpus=[{"power_limit_w": 280}])["hardware"]["gpus"][0]
        self.assertEqual((g["power_limit_w"], g["mem_bus_bits"]), (280, 384))

    def test_otra_placa_no_hereda(self):
        f = self.ficha(detalle_gpus=[PLACA])
        f["hardware"]["gpus"][0]["name"] = "NVIDIA GeForce RTX 4090"
        self.assertNotIn("power_limit_w", self.ficha(previo=f)["hardware"]["gpus"][0])

    def test_integrada_sin_detalle_de_placa(self):
        hw = hd.completar({"gpus": [{"name": "AMD Radeon 780M", "vram_gb": None, "integrated": True}]}, {}, [{"power_limit_w": 65}])
        self.assertNotIn("power_limit_w", hw["gpus"][0])


class Actualizar(unittest.TestCase):
    def correr(self, cpu):
        fila = {"id": "x"}
        doc = {"schema_version": gi.VERSION, "machine": {"id": "EQ", "name": "EQ", "hardware": {
            "cpu": "CPU A", "gpus": [{"name": "GPU 1", "vram_gb": 24}, {"name": "GPU 1", "vram_gb": 24}], "ram_channels": 2}},
            "measurements": [fila]}
        with tempfile.TemporaryDirectory() as d:
            ruta = Path(d) / "EQ.json"
            ruta.write_text(json.dumps(doc), encoding="utf-8")
            nv = {0: PLACA, 1: {**PLACA, "pcie_width": 8}}
            with mock.patch.object(hd, "detalle_sistema", return_value=SISTEMA), mock.patch.object(hd, "detalle_nvidia", return_value=nv), \
                    mock.patch.object(hd.chk, "tarjetas_amd", return_value=[]), mock.patch.object(medir, "info_cpu", return_value=cpu), \
                    mock.patch.object(medir, "info_nvidia", return_value={0: {"nombre": "GPU 1"}, 1: {"nombre": "GPU 1"}}), \
                    mock.patch.dict(sys.modules, {"measure": medir}), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                r = hd.main(["--update", str(ruta)])
            return r, doc, json.loads(ruta.read_text(encoding="utf-8"))

    def test_completa_sin_tocar_las_mediciones(self):
        r, antes, nuevo = self.correr("CPU A")
        self.assertEqual((r, nuevo["measurements"]), (0, antes["measurements"]))
        hw = nuevo["machine"]["hardware"]
        self.assertEqual((hw["cpu_l3_mb"], hw["ram_channels"]), (96, 2))
        self.assertEqual([g["pcie_width"] for g in hw["gpus"]], [16, 8])

    def test_otra_pc(self):
        r, antes, nuevo = self.correr("CPU B")
        self.assertEqual((r, nuevo), (1, antes))


if __name__ == "__main__":
    unittest.main()
