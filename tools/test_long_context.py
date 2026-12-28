"""Tests for the long-context suite (measure.py --suite long) and gguf_meta.py."""
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gguf_meta as gm  # noqa: E402
import measure as med  # noqa: E402
import panel  # noqa: E402


def _texto(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def gguf_de_prueba(ruta, kv, version=3):
    """Un GGUF minimo: cabecera y metadatos, sin tensores. kv: [(clave, tipo, valor)]."""
    datos = b"GGUF" + struct.pack("<IQQ", version, 0, len(kv))
    for clave, tipo, valor in kv:
        datos += _texto(clave) + struct.pack("<I", tipo)
        if tipo == 8:
            datos += _texto(valor)
        elif tipo == 4:
            datos += struct.pack("<I", valor)
        elif tipo == 9:                       # array: (subtipo, elementos)
            sub, elems = valor
            datos += struct.pack("<IQ", sub, len(elems))
            for e in elems:
                datos += _texto(e) if sub == 8 else struct.pack("<i", e)
    Path(ruta).write_bytes(datos)


class GGUF(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.ruta = Path(self.dir.name) / "m.gguf"

    def test_contexto(self):
        gguf_de_prueba(self.ruta, [
            ("general.architecture", 8, "qwen3"),
            ("tokenizer.ggml.tokens", 9, (8, ["<a>", "b", "ccc"])),    # arrays de texto: se saltan
            ("tokenizer.ggml.token_type", 9, (5, [1, 2, 3])),          # arrays fijos: se saltan con seek
            ("qwen3.context_length", 4, 40960),
        ])
        self.assertEqual(gm.contexto_entrenado(self.ruta), 40960)

    def test_clave_antes_que_la_arquitectura(self):
        gguf_de_prueba(self.ruta, [("llama.context_length", 4, 131072), ("general.architecture", 8, "llama")])
        self.assertEqual(gm.contexto_entrenado(self.ruta), 131072)

    def test_sin_dato_o_archivo_invalido(self):
        gguf_de_prueba(self.ruta, [("general.architecture", 8, "llama")])
        self.assertIsNone(gm.contexto_entrenado(self.ruta))
        self.ruta.write_bytes(b"no es un gguf")
        self.assertIsNone(gm.contexto_entrenado(self.ruta))
        self.ruta.write_bytes(b"GGUF\x03\x00")                       # cortado
        self.assertIsNone(gm.contexto_entrenado(self.ruta))
        self.assertIsNone(gm.contexto_entrenado(Path(self.dir.name) / "no-existe.gguf"))


class Profundidades(unittest.TestCase):
    def test_hasta_el_contexto_entrenado(self):
        self.assertEqual(med.profundidades_largas(40960), [32768])
        self.assertEqual(med.profundidades_largas(131072), [32768, 65536, 131072])
        self.assertEqual(med.profundidades_largas(128000), [32768, 65536])
        self.assertEqual(med.profundidades_largas(None), list(med.LARGOS))
        self.assertEqual(med.profundidades_largas(16384), [])

    def test_kv(self):
        self.assertEqual(med.kv_de(["-ncmoe", "16"]), "f16")
        self.assertEqual(med.kv_de(["-ncmoe", "16"] + med.KV_Q8), "q8_0")
        self.assertEqual(med.kv_de([]), "f16")


class ArchivoGGUF(unittest.TestCase):
    def test_busca_en_la_cache(self):
        with tempfile.TemporaryDirectory() as d:
            snap = Path(d) / "models--org--Modelo-GGUF" / "snapshots" / "abc"
            snap.mkdir(parents=True)
            for n in ("Modelo-Q8_0-00002-of-00002.gguf", "Modelo-Q8_0-00001-of-00002.gguf",
                      "Modelo-Q4_K_M.gguf", "mmproj-Modelo-Q8_0.gguf"):
                (snap / n).write_bytes(b"")
            self.assertEqual(med.archivo_gguf("org/Modelo-GGUF:Q8_0", Path(d)).name, "Modelo-Q8_0-00001-of-00002.gguf")
            self.assertEqual(med.archivo_gguf("org/Modelo-GGUF:Q4_K_M", Path(d)).name, "Modelo-Q4_K_M.gguf")
            self.assertIsNone(med.archivo_gguf("org/Otro-GGUF:Q8_0", Path(d)))


class TelFalsa:
    """Telemetria de mentira: devuelve las muestras que se le cargan."""
    def __init__(self, vram):
        self.muestras = [(1, "prompt", vram, 300.0, 60)]
        self.fase = (0, None)
        self.base_mib = 1000.0


class CorteVRAM(unittest.TestCase):
    """correr_bench corta la corrida apenas la VRAM pasa el limite (Windows: memoria compartida)."""
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        d = Path(self.dir.name)
        self.crudo, self.log = d / "x.json", d / "x.log"
        self.cmd = [sys.executable, "-c", "import time; time.sleep(20)"]

    def test_corta_si_pasa_el_limite(self):
        import time
        t0 = time.time()
        codigo = med.correr_bench(self.cmd, self.crudo, self.log, None, TelFalsa(24000.0), False, limite_mib=23552)
        self.assertEqual(codigo, med.CODIGO_VRAM)
        self.assertLess(time.time() - t0, 10)

    def test_no_corta_debajo_del_limite(self):
        cmd = [sys.executable, "-c", "import time; time.sleep(1)"]
        codigo = med.correr_bench(cmd, self.crudo, self.log, None, TelFalsa(20000.0), False, limite_mib=23552)
        self.assertEqual(codigo, 0)


class Panel(unittest.TestCase):
    def test_suite_long(self):
        argv, err = panel.armar_comando({"models": ["a"], "suite": "long", "reps": 3}, {"a"}, {"1gpu"}, Path("data"))
        self.assertIsNone(err)
        self.assertEqual(argv[argv.index("--suite") + 1], "long")
        self.assertEqual(argv[argv.index("--reps") + 1], "3")

    def test_suite_kv(self):
        argv, err = panel.armar_comando({"models": ["a"], "suite": "kv", "reps": 3}, {"a"}, {"1gpu"}, Path("data"))
        self.assertIsNone(err)
        self.assertEqual(argv[argv.index("--suite") + 1], "kv")

    def test_suite_spec(self):
        argv, err = panel.armar_comando({"models": ["a"], "suite": "spec"}, {"a"}, {"1gpu"}, Path("data"))
        self.assertIsNone(err)
        self.assertEqual(argv[argv.index("--suite") + 1], "spec")

    def test_ultimo_resultado_sin_filas_de_kv(self):
        # Las filas de la comparacion de cache KV no cuentan como "último tg" del modelo
        indice = {"measurements": [
            {"machine": "EQ", "model": "A", "depth": 0, "flash_attn": "on", "tg_tps": 100.0, "pp_tps": 1.0, "date": "2026-12-01"},
            {"machine": "EQ", "model": "A", "depth": 0, "flash_attn": "on", "tg_tps": 90.0, "pp_tps": 1.0, "date": "2026-12-20",
             "test": "kv", "args": "-ctk q4_0 -ctv q4_0"}]}
        self.assertEqual(panel.ultimos_resultados(indice, "EQ")["A"]["tg_tps"], 100.0)


class FilasKv(unittest.TestCase):
    def test_constantes(self):
        self.assertEqual(med.KV_TIPOS, ("f16", "q8_0", "q4_0"))
        self.assertEqual(med.PROF_KV[0], 0)
        # Quita la cache del modelo antes de poner la de cada prueba
        self.assertEqual(med.sin_kv_cuant(["-ncmoe", "16", "-ctk", "q8_0", "-ctv", "q8_0"]), ["-ncmoe", "16"])

    def test_validador(self):
        import build_index as gi
        fila = {"id": "EQ:a-on-0-1", "machine": "EQ", "model": "A", "quant": "Q4", "flash_attn": "on", "depth": 0,
                "run": 1, "pp_tps": 1.0, "tg_tps": 1.0, "date": "2026-12-27", "test": "kv"}
        ficha = {"id": "EQ", "name": "EQ", "chips": ["EQ"], "command": "", "notes": []}
        for test, n in (("kv", 0), ("otro", 1)):
            errores = []
            gi.validar_basico({"schema_version": 2, "machine": ficha, "measurements": [dict(fila, test=test)]}, errores, "x")
            self.assertEqual(len([e for e in errores if "'test'" in e]), n, errores)


if __name__ == "__main__":
    unittest.main()
