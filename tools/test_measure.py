"""Pruebas de tools/measure.py sin GPU ni llama-bench.

Usan salidas de ejemplo de 'llama-bench --list-devices', de 'nvidia-smi topo -m'
y del JSON de llama-bench, para cubrir plataformas que no se pueden correr en
cada maquina (CUDA, Vulkan, ROCm, Metal, SYCL, 2 GPUs, solo CPU).

Correr:  python -m unittest discover -s tools -v
"""
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import build_index as gi  # noqa: E402
import measure as medir  # noqa: E402

class Repeticiones(unittest.TestCase):
    def test_segun_el_contexto(self):
        self.assertEqual(medir.tandas([0, 4096, 16384], None), [([0], 3), ([4096, 16384], 1)])
        self.assertEqual(medir.tandas([0, 4096], None), [([0], 3), ([4096], 1)])
        self.assertEqual(medir.tandas([4096], None), [([4096], 1)])
        self.assertEqual(medir.tandas([0, 4096, 16384], 5), [([0, 4096, 16384], 5)])         # --reps: todo junto, como siempre

    def test_perfil_liviano_en_la_lista(self):
        nombres = {m["nombre"] for m in medir.leer_modelos(medir.RAIZ / "models.txt")}
        self.assertLessEqual(set(medir.GRUPO_LIVIANO), nombres)
        self.assertLessEqual(set(medir.GRUPO_LIVIANO), set(medir.NOMBRE_VISIBLE))


class BuscarBench(unittest.TestCase):
    def test_en_la_carpeta_del_kit(self):
        """llama.cpp descomprimido dentro del repo, suelto o con su propia carpeta adentro, sin nada en el PATH."""
        exe = "llama-bench.exe" if os.name == "nt" else "llama-bench"
        with tempfile.TemporaryDirectory() as d, mock.patch.object(medir, "RAIZ", Path(d)), \
                mock.patch.object(medir.shutil, "which", return_value=None), mock.patch.dict(os.environ):
            for v in ("LLAMA_BENCH", "LLAMA_DIR"):
                os.environ.pop(v, None)
            self.assertIsNone(medir.buscar_bench())
            for carpeta in (Path(d) / "llama.cpp" / "llama-b13805-bin", Path(d) / "llama.cpp"):       # la suelta tiene prioridad
                carpeta.mkdir(parents=True, exist_ok=True)
                (carpeta / exe).write_bytes(b"")
                self.assertEqual(Path(medir.buscar_bench()), (carpeta / exe).resolve())


CABECERA = """ggml_cuda_init: found 2 CUDA devices:
load_backend: loaded CPU backend from libggml-cpu.so
Available devices:
"""
LISTAS = {
    "cuda2": CABECERA + "  CUDA0: NVIDIA GeForce RTX 3090 (24575 MiB, 23332 MiB free)\n"
                        "  CUDA1: NVIDIA GeForce RTX 3090 (24575 MiB, 24000 MiB free)\n",
    "vulkan_igpu": "Available devices:\n  Vulkan0: AMD Radeon 780M Graphics (RADV PHOENIX) (24576 MiB, 24000 MiB free)\n",
    "metal": "Available devices:\n  MTL0: Apple M2 Max (49152 MiB, 49151 MiB free)\n",
    "rocm": "Available devices:\n  ROCm0: AMD Radeon RX 7900 XTX (24560 MiB, 24000 MiB free)\n",
    "sycl": "Available devices:\n  SYCL0: Intel(R) Arc(TM) A770 Graphics (16225 MiB, 16000 MiB free)\n",
    "ninguna": "load_backend: loaded CPU backend\nAvailable devices:\n",
}


def ctx_base(devs, **extra):
    c = {"cpu": "AMD Ryzen 7 7800X3D", "so": "Windows 11 Pro", "nvidia": {}, "ram_inst": 32, "ram_mts": 6000,
         "devs_modo": devs, "nvlink": "n/a", "topo": "-", "sin_p2p": False, "equipo_modo": "X",
         "args_modo": ["-dev", devs[0]["id"] if devs[0] else "none"], "fas": ["on"], "pp": 512, "tg": 128,
         "depths": [0, 4096, 16384], "reps": 5}
    c.update(extra)
    return c


class Dispositivos(unittest.TestCase):
    def test_cuda_dos_gpus(self):
        d = medir.parsear_dispositivos(LISTAS["cuda2"])
        self.assertEqual([x["id"] for x in d], ["CUDA0", "CUDA1"])
        self.assertEqual(d[0]["backend"], "CUDA")
        self.assertEqual(d[0]["mem_mib"], 24575)
        self.assertFalse(medir.es_integrada(d[0]))

    def test_vulkan_igpu(self):
        d = medir.parsear_dispositivos(LISTAS["vulkan_igpu"])[0]
        self.assertEqual(d["backend"], "Vulkan")
        self.assertEqual(medir.nombre_gpu(d), "AMD Radeon 780M Graphics")
        self.assertEqual(medir.detalle_driver(d), "RADV PHOENIX")
        self.assertTrue(medir.es_integrada(d))

    def test_otros_backends(self):
        self.assertEqual(medir.parsear_dispositivos(LISTAS["metal"])[0]["backend"], "Metal")
        self.assertEqual(medir.parsear_dispositivos(LISTAS["rocm"])[0]["backend"], "ROCm")
        self.assertEqual(medir.parsear_dispositivos(LISTAS["sycl"])[0]["backend"], "SYCL")
        self.assertEqual(medir.parsear_dispositivos(LISTAS["ninguna"]), [])

    def test_ignora_lineas_antes_de_la_lista(self):
        texto = "  CUDA0: algo (10 MiB, 5 MiB free)\nAvailable devices:\n  CUDA0: NVIDIA X (100 MiB, 50 MiB free)\n"
        self.assertEqual(len(medir.parsear_dispositivos(texto)), 1)


class Equipo(unittest.TestCase):
    def dev(self, clave):
        return medir.parsear_dispositivos(LISTAS[clave])[0]

    def test_ids(self):
        self.assertEqual(medir.equipo_base("AMD Ryzen 7 7800X3D", 32, self.dev("cuda2")), "7800X3D-32GB-RTX3090")
        self.assertEqual(medir.equipo_base("AMD Ryzen 7 8700G", 32, self.dev("vulkan_igpu")), "8700G-32GB-780M")
        self.assertEqual(medir.equipo_base("Apple M2 Max", 64, self.dev("metal")), "M2Max-64GB-Metal")
        self.assertEqual(medir.equipo_base("AMD Ryzen 9 9950X3D", 96, self.dev("rocm")), "9950X3D-96GB-RX7900XTX")
        self.assertEqual(medir.equipo_base("Intel Core i7-12700K", 32, self.dev("sycl")), "i7-12700K-32GB-ArcA770")
        self.assertEqual(medir.equipo_base("AMD Ryzen 5 5600X", 16, None), "5600X-16GB-CPU")

    def test_modos(self):
        self.assertEqual(medir.equipo_de("B", "1gpu", "CUDA", "no"), "B")
        self.assertEqual(medir.equipo_de("B", "2gpu-layer", "CUDA", "yes"), "B-2gpu-layer-NVLink")
        self.assertEqual(medir.equipo_de("B", "2gpu-tensor", "CUDA", "no"), "B-2gpu-tensor-PCIe")
        self.assertEqual(medir.equipo_de("B", "2gpu-layer", "Vulkan", "n/a"), "B-2gpu-layer-Vulkan")

    def test_limpiar_cpu(self):
        self.assertEqual(medir.limpiar_cpu("AMD Ryzen 7 7800X3D 8-Core Processor"), "AMD Ryzen 7 7800X3D")
        self.assertEqual(medir.limpiar_cpu("Intel(R) Core(TM) i7-12700K"), "Intel Core i7-12700K")
        self.assertEqual(medir.limpiar_cpu("AMD Ryzen 7 8700G w/ Radeon 780M Graphics"), "AMD Ryzen 7 8700G")

    def test_redondear_ram(self):
        self.assertEqual(medir.redondear_ram(31.1), 32)
        self.assertEqual(medir.redondear_ram(62.7), 64)
        self.assertEqual(medir.redondear_ram(15.4), 16)

    def test_topo(self):
        topo = ("\x1b[4mGPU0\tGPU1\tCPU Affinity\x1b[0m\n"
                "GPU0\t X \tNV4\t0-31\n"
                "GPU1\tNV4\t X \t0-31\n")
        self.assertEqual(medir.celda_topo(topo, 0, 1), "NV4")
        self.assertEqual(medir.celda_topo("", 0, 1), "-")


class Argumentos(unittest.TestCase):
    def test_args_bench(self):
        self.assertEqual(medir.args_bench("--n-cpu-moe 6 --no-mmproj -ctk q8_0 -ctv q8_0"),
                         ["-ncmoe", "6", "-ctk", "q8_0", "-ctv", "q8_0"])
        self.assertEqual(medir.args_bench("-"), [])
        self.assertEqual(medir.sin_kv_cuant(["-ncmoe", "6", "-ctk", "q8_0", "-ctv", "q8_0"]), ["-ncmoe", "6"])

    def test_cuantizacion(self):
        self.assertEqual(medir.cuantizacion("NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_M.gguf", "x:UD-Q4_K_M"), "UD-Q4_K_M")
        self.assertEqual(medir.cuantizacion("gpt-oss-20b-mxfp4.gguf", "ggml-org/gpt-oss-20b-GGUF"), "MXFP4")
        self.assertEqual(medir.cuantizacion("Qwen3.6-35B-A3B-IQ4_XS-00001-of-00002.gguf", "x"), "IQ4_XS")
        self.assertEqual(medir.cuantizacion("", "x:Q8_0"), "Q8_0")


class Resultados(unittest.TestCase):
    RES = [
        {"model_filename": "LFM2.5-8B-A1B-Q4_K_M.gguf", "model_size": 5143000000, "model_n_params": 8470000000,
         "build_commit": "756aea708", "build_number": 13132, "test_time": "2026-12-11T20:00:00Z", "flash_attn": True,
         "n_prompt": 512, "n_gen": 0, "n_depth": 0, "avg_ts": 15000.123, "stddev_ts": 10.5},
        {"model_filename": "LFM2.5-8B-A1B-Q4_K_M.gguf", "model_size": 5143000000, "model_n_params": 8470000000,
         "build_commit": "756aea708", "build_number": 13132, "test_time": "2026-12-11T20:00:00Z", "flash_attn": True,
         "n_prompt": 0, "n_gen": 128, "n_depth": 0, "avg_ts": 420.456, "stddev_ts": 1.2},
    ]

    def test_filas(self):
        previas = [{"machine": "E", "model": "LFM2.5-8B-A1B", "flash_attn": "on", "depth": 0}]
        filas, build, cuant = medir.filas_de_resultado(self.RES, "E", "lfm2.5-8b-q4", "LFM2.5-8B-A1B", "x:Q4_K_M",
                                                       ["on"], [0], previas, "", "1gpu", "n/a")
        self.assertEqual(len(filas), 1)
        f = filas[0]
        self.assertEqual(f["id"], "E:lfm2.5-8b-q4-on-0-2")
        self.assertEqual((f["run"], f["pp_tps"], f["tg_tps"], f["date"]), (2, 15000.12, 420.46, "2026-12-11"))
        self.assertEqual((build, cuant, f["size_gib"]), ("756aea708 (13132)", "Q4_K_M", 4.79))
        # orden fijo de campos (el de data/machines)
        self.assertEqual(list(f), ["id", "machine", "model", "quant", "size_gib", "params_b", "flash_attn", "depth", "run",
                                   "pp_tps", "pp_sd", "tg_tps", "tg_sd", "date", "build", "args", "gpu_mode", "nvlink"])

    def test_filas_con_telemetria(self):
        # (benchmark, fase, vram_mib, watts, temp): el 1 es la lectura (pp) y el 2 la generacion (tg)
        muestras = [(0, None, 1000, 20, 40)] + [(1, None, 6000, 100, 50)] + [(1, "prompt", 6100, 300, 55)] * 3 \
            + [(2, "generation", 6200, 350, 60)] * 4 + [(0, None, 9000, 30, 90)]
        filas, _, _ = medir.filas_de_resultado(self.RES, "E", "lfm2.5-8b-q4", "LFM2.5-8B-A1B", "x:Q4_K_M",
                                               ["on"], [0], [], "", "1gpu", "n/a", (muestras, 1000))
        f = filas[0]
        self.assertEqual((f["vram_gib"], f["pp_power_w"], f["tg_power_w"], f["temp_max_c"]),
                         (round(5200 / 1024, 2), 300.0, 350.0, 60))


class Telemetria(unittest.TestCase):
    def test_fase_de_linea(self):
        self.assertEqual(medir.fase_de_linea("llama-bench: benchmark 3/6: starting\n"), (3, None))
        self.assertEqual(medir.fase_de_linea("llama-bench: benchmark 3/6: warmup prompt run"), (3, None))
        self.assertEqual(medir.fase_de_linea("llama-bench: benchmark 3/6: depth run 1/5"), (3, None))
        self.assertEqual(medir.fase_de_linea("llama-bench: benchmark 3/6: prompt run 2/5"), (3, "prompt"))
        self.assertEqual(medir.fase_de_linea("llama-bench: benchmark 12/12: generation run 5/5"), (12, "generation"))
        self.assertIsNone(medir.fase_de_linea("load_tensors: offloaded 49/49 layers to GPU"))

    def test_pocas_muestras_no_guarda_potencia(self):
        muestras = [(1, "prompt", 5000, 300, 50)] * 2 + [(2, "generation", 5000, 350, 55)] * 3
        r = medir.resumir_telemetria(muestras, 1000, 1, 2)
        self.assertNotIn("pp_power_w", r)
        self.assertEqual(r["tg_power_w"], 350.0)

    def test_sin_muestras(self):
        self.assertEqual(medir.resumir_telemetria([], 1000, 1, 2), {})
        self.assertEqual(medir.resumir_telemetria([(1, "prompt", None, None, None)] * 5, 1000, 1, 2), {})

    def test_solo_tg(self):
        # Fila sin lectura (n_pp = 0): no toma las muestras de fuera de los benchmarks
        muestras = [(0, None, 20000, 50, 99)] + [(2, "generation", 3048, 200, 50)] * 3
        self.assertEqual(medir.resumir_telemetria(muestras, 1000, 0, 2),
                         {"vram_gib": 2.0, "tg_power_w": 200.0, "temp_max_c": 50})

    def test_rondas_de_dos_gpus(self):
        t = medir.Telemetria([0, 1])
        t.fase = (2, "generation")
        t._guardar({0: (1000.0, 200.0, 60.0, 0x4), 1: (3000.0, 150.0, 70.0, 0x20)})
        t._guardar({0: (1000.0, None, 60.0, None), 1: (3000.0, 150.0, None, None)})
        self.assertEqual(t.muestras, [(2, "generation", 4000.0, 350.0, 70.0, None, 0x24),
                                      (2, "generation", 4000.0, None, 60.0, None, None)])

    def test_motivos_de_frecuencia(self):
        # 4 muestras medidas: 1 con calor (0x40), 2 en el limite de potencia (0x4); el llenado del contexto no cuenta
        muestras = [(1, None, 5000, 300, 80, None, 0x40)] * 5 + [
            (1, "prompt", 5000, 340, 80, None, 0x40), (1, "prompt", 5000, 350, 78, None, 0x4),
            (2, "generation", 5000, 340, 76, None, 0x4), (2, "generation", 5000, 300, 75, None, 0x0)]
        r = medir.resumir_telemetria(muestras, 1000, 1, 2)
        self.assertEqual((r["thermal_throttle_pct"], r["power_cap_pct"]), (25, 50))
        # Sin motivos (driver viejo o AMD) o con muy pocas muestras: no se guarda
        self.assertNotIn("thermal_throttle_pct", medir.resumir_telemetria([(1, "prompt", 5000, 300, 70)] * 5, 1000, 1, 0))
        self.assertNotIn("power_cap_pct", medir.resumir_telemetria(muestras[5:7], 1000, 1, 0))

    def test_limitada(self):
        self.assertEqual(medir.limitada((1, "prompt", 1, 1, 1, None, 0x40)), "temp")
        self.assertEqual(medir.limitada((1, "prompt", 1, 1, 1, None, 0x44)), "temp")
        self.assertEqual(medir.limitada((1, "prompt", 1, 1, 1, None, 0x4)), "power")
        self.assertIsNone(medir.limitada((1, "prompt", 1, 1, 1, None, 0x1)))
        self.assertIsNone(medir.limitada((1, "prompt", 1, 1, 1)))
        self.assertIn("THROTTLING", medir.texto_estado((1, "prompt", 2000, 300, 85, None, 0x20), 1000, 5))

    def test_lee_motivos_de_nvidia_smi(self):
        import io
        t = medir.Telemetria([0])
        t._motivos = True
        t.fase = (1, "prompt")
        t._p = type("P", (), {"stdout": io.StringIO("0, 5000, 300.5, 70, 0x0000000000000004\n0, 5000, 310, 71, [N/A]\n")})()
        t._leer()
        self.assertEqual([m[6] for m in t.muestras], [4, None])

    def test_avisa_por_calor(self):
        import io
        from unittest import mock
        salida = io.StringIO()
        with mock.patch("sys.stdout", salida):
            medir.avisar_termico([{"thermal_throttle_pct": 2}], "X")
            self.assertEqual(salida.getvalue(), "")
            medir.avisar_termico([{"thermal_throttle_pct": 0}, {"thermal_throttle_pct": 12}], "X")
        self.assertIn("12 %", salida.getvalue())


class TelemetriaAmd(unittest.TestCase):
    def test_suma_y_fase(self):
        t = medir.TelemetriaAMD([])
        self.assertFalse(t.iniciar())                              # sin tarjetas no arranca
        l1 = {"temp_c": 60.0, "power_w": 20.0, "mem_used_mib": 1000.0, "mem_total_mib": 0, "util_pct": 99.0}
        l2 = {"temp_c": None, "power_w": None, "mem_used_mib": 500.0, "mem_total_mib": 0, "util_pct": None}
        self.assertEqual(t._sumar([l1], (3, "prompt")), (3, "prompt", 1000.0, 20.0, 60.0, 99.0))
        self.assertEqual(t._sumar([l1, l2], (0, None)), (0, None, 1500.0, None, 60.0, 99.0))

    def test_muestrea_sysfs(self):
        import tempfile
        import shutil
        import time
        tmp = Path(tempfile.mkdtemp())
        try:
            dev = tmp / "device"
            (dev / "hwmon" / "hwmon0").mkdir(parents=True)
            for k, v in {"mem_info_vram_used": 2**29, "mem_info_gtt_used": 2**30, "gpu_busy_percent": 0}.items():
                (dev / k).write_text(str(v))
            (dev / "hwmon" / "hwmon0" / "temp1_input").write_text("45000")
            t = medir.TelemetriaAMD([dev], intervalo_ms=20)
            self.assertTrue(t.iniciar())
            self.assertEqual(t.base_mib, 1536.0)
            t.fase = (2, "generation")
            (dev / "mem_info_gtt_used").write_text(str(9 * 2**30))   # el modelo se carga en la GTT
            (dev / "gpu_busy_percent").write_text("97")
            time.sleep(0.2)
            t.detener()
            ult = t.muestras[-1]
            self.assertEqual(ult, (2, "generation", 9728.0, None, 45.0, 97.0))
            r = medir.resumir_telemetria(t.muestras, t.base_mib, 1, 2)
            self.assertEqual(r, {"vram_gib": 8.0, "temp_max_c": 45})
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class EnVivo(unittest.TestCase):
    def test_texto_amd(self):
        self.assertEqual(medir.texto_estado((5, "generation", 9728.0, 31.2, 58.0, 97.0), 1536.0, 130),
                         "    live: 02:10  58 C  31 W  GPU 97 %  VRAM 8.0 GiB  benchmark 5 tg")

    def test_texto(self):
        self.assertEqual(medir.texto_estado((3, "prompt", 18000.0, 341.4, 64.0), 1000.0, 75),
                         "    live: 01:15  64 C  341 W  VRAM 16.6 GiB  benchmark 3 pp")
        self.assertEqual(medir.texto_estado((0, None, None, None, None), None, 5), "    live: 00:05")

    def test_linea_y_borrado(self):
        import io
        from unittest import mock

        class Tel:
            muestras = [(2, "generation", 6000.0, 300.0, 60.0)]
            base_mib = 1000.0
        salida = io.StringIO()
        with mock.patch("sys.stdout", salida):
            estado = medir.EstadoEnVivo(Tel(), True)
            self.assertFalse(estado.activo)          # sin consola interactiva no se muestra
            estado.activo = estado.consola = True
            with estado:
                import time
                time.sleep(1.3)
                estado.imprimir("    llama-bench: benchmark 3/6: starting")
        import re
        txt = salida.getvalue()
        m = re.search(r"\r(    live: \d\d:\d\d  60 C  300 W  VRAM 4\.9 GiB  benchmark 2 tg)", txt)
        self.assertTrue(m, txt)
        # La linea normal sale entera, despues de borrar la de estado
        self.assertIn("\r" + " " * len(m.group(1)) + "\r    llama-bench: benchmark 3/6: starting\n", txt)

    def test_eventos(self):
        """Con --events (sin consola) imprime lineas @@{json} "live" y ninguna linea con \\r."""
        import io
        import json
        import time
        from unittest import mock

        class Tel:
            muestras = [(2, "generation", 6000.0, 300.4, 60.0)]
            base_mib = 1000.0
        salida = io.StringIO()
        with mock.patch("sys.stdout", salida), mock.patch.object(medir, "EVENTOS", True):
            estado = medir.EstadoEnVivo(Tel(), True, eventos=True)
            self.assertTrue(estado.activo)
            self.assertFalse(estado.consola)
            with estado:
                time.sleep(1.3)
        txt = salida.getvalue()
        self.assertNotIn("\r", txt)
        ev = json.loads(txt.splitlines()[0][2:])
        self.assertEqual(ev, {"type": "live", "seconds": 1, "temp_c": 60.0, "power_w": 300, "gpu_pct": None,
                              "vram_gib": 4.88, "benchmark": 2, "phase": "tg", "limited": None})

    def test_evento_apagado(self):
        import io
        from unittest import mock
        salida = io.StringIO()
        with mock.patch("sys.stdout", salida):
            medir.evento("done", ok=1)
        self.assertEqual(salida.getvalue(), "")
        with mock.patch("sys.stdout", salida), mock.patch.object(medir, "EVENTOS", True):
            medir.evento("done", ok=1)
        self.assertEqual(salida.getvalue(), '@@{"ok": 1, "type": "done"}\n')


class Compartir(unittest.TestCase):
    """El archivo <equipo>.share.json: solo la ultima corrida, para pegar en el formulario de GitHub."""

    def setUp(self):
        import shutil
        import tempfile
        self.tmp = Path(tempfile.mkdtemp())
        shutil.copytree(AQUI.parent / "data", self.tmp / "data")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.real = json.loads((AQUI.parent / "data" / "machines" / "7800X3D-32GB-RTX3090.json").read_text(encoding="utf-8"))

    def ultima_corrida(self):
        """Las filas de la ultima corrida del archivo real: la de mayor 'run' de llama-bench y todas las del servidor."""
        ult = max(m["run"] for m in self.real["measurements"])
        return ([m for m in self.real["measurements"] if m["run"] == ult],
                [m for m in self.real.get("server_measurements", []) if m["run"] == 1])

    def test_solo_las_filas_nuevas(self):
        filas, srv = self.ultima_corrida()
        ruta, largo = medir.archivo_para_compartir(self.tmp, self.real["machine"], filas, srv)
        self.assertEqual(ruta.name, "7800X3D-32GB-RTX3090.share.json")
        doc = json.loads(ruta.read_text(encoding="utf-8"))
        self.assertEqual((len(doc["measurements"]), len(doc["server_measurements"])), (len(filas), len(srv)))
        self.assertEqual(largo, len(ruta.read_text(encoding="utf-8")))
        # Una corrida de 14 modelos con el servidor entra en un issue; el archivo completo ya no
        self.assertLess(largo, medir.LIMITE_ISSUE - medir.MARGEN_ISSUE)
        self.assertGreater(len(gi.volcar_equipo(self.real)), medir.LIMITE_ISSUE)
        sin_srv = json.loads(medir.archivo_para_compartir(self.tmp, self.real["machine"], filas, [])[0].read_text(encoding="utf-8"))
        self.assertNotIn("server_measurements", sin_srv)

    def test_el_formulario_lo_suma(self):
        import machine_from_issue as edi
        from test_machine_from_issue import cuerpo_issue
        filas, srv = self.ultima_corrida()
        # El repo todavia no tiene esa corrida: se la saca del archivo de la copia
        ruta_eq = self.tmp / "data" / "machines" / "7800X3D-32GB-RTX3090.json"
        viejo = json.loads(ruta_eq.read_text(encoding="utf-8"))
        ids = {m["id"] for m in filas + srv}
        viejo["measurements"] = [m for m in viejo["measurements"] if m["id"] not in ids]
        viejo["server_measurements"] = [m for m in viejo.get("server_measurements", []) if m["id"] not in ids]
        ruta_eq.write_text(gi.volcar_equipo(viejo), encoding="utf-8", newline="\n")
        ruta, _ = medir.archivo_para_compartir(self.tmp, self.real["machine"], filas, srv)
        cuerpo = cuerpo_issue(json.loads(ruta.read_text(encoding="utf-8")))
        self.assertLess(len(cuerpo), medir.LIMITE_ISSUE)
        res = edi.procesar(cuerpo, self.tmp / "data")
        self.assertTrue(res["ok"], res["errors"])
        self.assertEqual((res["added"], res["duplicates"]), (len(filas) + len(srv), 0))
        # Volver a mandarlo no agrega nada
        self.assertFalse(edi.procesar(cuerpo, self.tmp / "data")["ok"])


class Fichas(unittest.TestCase):
    def valida(self, ficha):
        errores = []
        gi.validar_basico({"schema_version": 2, "machine": ficha, "measurements": []}, errores, "prueba")
        self.assertEqual(errores, [])

    def test_reproduce_la_ficha_de_la_3090(self):
        """Con los datos de esta PC, measure.py tiene que generar la misma ficha que ya esta en data/machines."""
        archivo = AQUI.parent / "data" / "machines" / "7800X3D-32GB-RTX3090.json"
        if not archivo.exists():
            self.skipTest("no esta el archivo de la 3090")
        actual = json.loads(archivo.read_text(encoding="utf-8"))["machine"]
        dev = medir.parsear_dispositivos(LISTAS["cuda2"])[0]
        ctx = ctx_base([dev], equipo_modo=actual["id"],
                       nvidia={0: {"nombre": "NVIDIA GeForce RTX 3090", "vram_gb": 24, "driver": actual["hardware"]["driver"]}})
        nueva = medir.armar_ficha(ctx, "1gpu", actual["hardware"]["llama_cpp"], actual)
        self.assertEqual(nueva, actual)
        sin_previo = medir.armar_ficha(ctx, "1gpu", actual["hardware"]["llama_cpp"], None)
        self.assertEqual(sin_previo["chips"], actual["chips"])
        self.assertEqual(sin_previo["name"], actual["name"])
        self.valida(sin_previo)

    def test_igpu_vulkan(self):
        dev = medir.parsear_dispositivos(LISTAS["vulkan_igpu"])[0]
        f = medir.armar_ficha(ctx_base([dev], cpu="AMD Ryzen 7 8700G", so="Debian 13", ram_mts=5200,
                                       equipo_modo="8700G-32GB-780M"), "1gpu", "abc (1)", None)
        self.assertIn("iGPU AMD Radeon 780M Graphics · Vulkan", f["chips"])
        self.assertIn("Vulkan (RADV PHOENIX)", f["chips"])
        self.assertEqual(f["hardware"]["gpus"], [{"name": "AMD Radeon 780M Graphics", "vram_gb": None, "integrated": True}])
        self.assertEqual(f["hardware"]["backend"], "Vulkan")
        self.valida(f)

    def test_metal_y_cpu(self):
        dev = medir.parsear_dispositivos(LISTAS["metal"])[0]
        f = medir.armar_ficha(ctx_base([dev], cpu="Apple M2 Max", so="macOS 15.1", ram_mts=None, ram_inst=64,
                                       equipo_modo="M2Max-64GB-Metal"), "1gpu", "abc (1)", None)
        self.assertEqual(f["name"], "Apple M2 Max (Metal)")
        self.assertIn("64 GB RAM", f["chips"])
        self.assertNotIn("ram_mts", f["hardware"])
        self.valida(f)
        c = medir.armar_ficha(ctx_base([None], equipo_modo="5600X-16GB-CPU"), "1gpu", "abc (1)", None)
        self.assertEqual(c["hardware"]["backend"], "CPU")
        self.assertEqual(c["hardware"]["gpu_mode"], "cpu")
        self.assertIn("solo CPU", c["chips"])
        self.valida(c)

    def test_dos_gpus_nvlink(self):
        d = medir.parsear_dispositivos(LISTAS["cuda2"])
        f = medir.armar_ficha(ctx_base(d, nvlink="yes", topo="NV4", equipo_modo="B-2gpu-layer-NVLink",
                                       args_modo=["-dev", "CUDA0/CUDA1", "-sm", "layer", "-ts", "1/1"]),
                              "2gpu-layer", "abc (1)", None)
        self.assertIn("NVLink (NV4)", f["chips"])
        self.assertEqual(f["hardware"]["gpu_link"], "NVLink (NV4)")
        self.assertEqual(len(f["hardware"]["gpus"]), 2)
        self.assertIn("-sm layer", f["command"])
        self.valida(f)


class SinPlaca(unittest.TestCase):
    """measure.py completo en una PC sin placa de video, con un llama-bench simulado."""

    def correr(self, suite):
        """Devuelve (codigo de main, [(contexto, cache KV)] medidos, salida)."""
        medidos = []

        def bench(cmd, crudo, ruta_log, *resto, **k):
            d = int(cmd[cmd.index("-d") + 1])
            medidos.append((d, medir.kv_de(cmd)))
            self.assertEqual(cmd[cmd.index("-dev") + 1], "none")
            comun = {"model_filename": "Qwen3-8B-Q4_K_M.gguf", "model_size": 5e9, "model_n_params": 8e9, "flash_attn": True,
                     "n_depth": d, "stddev_ts": 0.1, "samples_ts": [5.0], "build_commit": "abc", "build_number": 1,
                     "test_time": "2026-01-01T00:00:00Z"}
            Path(crudo).write_text(json.dumps([{**comun, "n_prompt": 512, "n_gen": 0, "avg_ts": 20.0},
                                               {**comun, "n_prompt": 0, "n_gen": 128, "avg_ts": 5.0}]), encoding="utf-8")
            Path(ruta_log).write_text("", encoding="utf-8")
            return 0

        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / ("llama-bench.exe" if os.name == "nt" else "llama-bench")
            exe.write_bytes(b"")
            argv = ["measure.py", "--suite", suite, "--only", "qwen3-8b-q4", "--bench", str(exe), "--no-save", "--no-checks",
                    "--models", str(medir.RAIZ / "models.txt"), "--data", str(Path(tmp) / "data")]
            salida = io.StringIO()
            with mock.patch.object(sys, "argv", argv), mock.patch("sys.stdout", salida), \
                    mock.patch.object(medir, "RAIZ", Path(tmp)), \
                    mock.patch.object(medir, "_salida_completa", return_value="Available devices:\n"), \
                    mock.patch.object(medir, "correr_bench", side_effect=bench), \
                    mock.patch.object(medir, "ya_descargado", return_value=True), \
                    mock.patch.object(medir, "archivo_gguf", return_value=Path("m.gguf")), \
                    mock.patch.object(medir.gm, "contexto_entrenado", return_value=40960), \
                    mock.patch.object(medir.mu, "leer_o_crear", return_value=("0" * 8, False)), \
                    mock.patch.object(medir.rl, "tomar_o_esperar", return_value=mock.Mock()):
                codigo = medir.main()
        return codigo, medidos, salida.getvalue()

    def test_contextos_largos(self):
        codigo, medidos, txt = self.correr("long")
        self.assertEqual(codigo, 0, txt)
        self.assertEqual(medidos, [(32768, "f16")])          # 64k y 128k pasan el contexto entrenado
        self.assertIn("Done: 1 ok, 0 failed", txt)

    def test_cache_kv(self):
        codigo, medidos, txt = self.correr("kv")
        self.assertEqual(codigo, 0, txt)
        self.assertEqual(medidos, [(d, kv) for kv in medir.KV_TIPOS for d in medir.PROF_KV])
        self.assertIn("Done: 1 ok, 0 failed", txt)


class Fallo(unittest.TestCase):
    """Un llama-bench que crashea no deja un .json roto: su stdout pasa al log."""

    def test_archivar_fallo(self):
        import tempfile
        tmp = Path(tempfile.mkdtemp())
        crudo, log = tmp / "m.json", tmp / "m.log"
        crudo.write_text('[\n  {"avg_ts": 12.7},\n[New LWP 1]\n#0 ggml_print_backtrace ()\n', encoding="utf-8")
        log.write_text("ggml_vulkan: device lost on Vulkan0\n", encoding="utf-8")
        medir.archivar_fallo(crudo, log)
        self.assertFalse(crudo.exists())
        txt = log.read_text(encoding="utf-8")
        self.assertTrue(txt.startswith("ggml_vulkan: device lost"))
        self.assertIn("ggml_print_backtrace", txt)
        self.assertIn('"avg_ts": 12.7', txt)

    def test_archivar_fallo_sin_salida(self):
        import tempfile
        tmp = Path(tempfile.mkdtemp())
        crudo, log = tmp / "m.json", tmp / "m.log"
        crudo.write_text("", encoding="utf-8")
        log.write_text("error\n", encoding="utf-8")
        medir.archivar_fallo(crudo, log)
        self.assertFalse(crudo.exists())
        self.assertEqual(log.read_text(encoding="utf-8"), "error\n")
        medir.archivar_fallo(crudo, log)   # sin .json: no falla


if __name__ == "__main__":
    unittest.main()
