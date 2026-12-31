"""Pruebas de tools/start.py y de LocalLLMBench.bat, sin red y sin placa.

Correr:  python -m unittest discover -s tools -v
"""
import contextlib
import hashlib
import io
import re
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import start as s  # noqa: E402


class Elegir(unittest.TestCase):
    def test_placas(self):
        casos = [("NVIDIA GeForce RTX 3090", 13, [], "cuda"), ("NVIDIA GeForce GTX 1060", 12, [], "vulkan"),
                 (None, None, ["AMD Radeon RX 7900 XTX"], "vulkan"), (None, None, ["Intel(R) Arc(TM) A770 Graphics"], "vulkan"),
                 (None, None, ["Intel(R) UHD Graphics", "AMD Radeon(TM) Graphics"], "vulkan"),
                 (None, None, ["Intel(R) UHD Graphics"], "cpu"), (None, None, ["Microsoft Basic Display Adapter"], "cpu"), (None, None, [], "cpu")]
        for nv, cuda, otras, esperado in casos:
            variante, mensajes = s.elegir(nv, cuda, otras)
            self.assertEqual(variante, esperado, (nv, otras))
            self.assertTrue(mensajes)

    def test_lee_la_version_de_cuda(self):
        for tabla, v in (("| CUDA Version: 12.4  |", 12), ("| CUDA UMD Version: 13.3 |", 13), ("nada", 0)):
            r = [mock.Mock(returncode=0, stdout="NVIDIA GeForce RTX 3090\n"), mock.Mock(returncode=0, stdout=tabla)]
            with mock.patch.object(s.shutil, "which", return_value="nvidia-smi"), mock.patch.object(s.subprocess, "run", side_effect=r):
                self.assertEqual(s.nvidia(), ("NVIDIA GeForce RTX 3090", v))
        with mock.patch.object(s.shutil, "which", return_value=None):
            self.assertEqual(s.nvidia(), (None, None))

    def test_mismos_textos_en_los_dos_idiomas(self):
        self.assertEqual(s.TEXTOS["es"].keys(), s.TEXTOS["en"].keys())


class Preparar(unittest.TestCase):
    def preparar(self, d, contenido=b"exe", falla=False):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("llama-bench.exe", contenido)
        self.bajadas = 0

        def bajar(url, destino):
            self.bajadas += 1
            self.assertTrue(url.startswith(f"https://github.com/ggml-org/llama.cpp/releases/download/{s.LLAMA}/"))
            if not falla:
                destino.write_bytes(buf.getvalue())
            return not falla
        sha = hashlib.sha256(buf.getvalue()).hexdigest() if contenido != b"otro" else "0" * 64
        with mock.patch.object(s, "ARCHIVOS", {"cpu": [("a.zip", 1, sha)]}), contextlib.redirect_stdout(io.StringIO()):
            return s.preparar_llama(d, "cpu", bajar)

    def test_baja_una_sola_vez(self):
        with tempfile.TemporaryDirectory() as d:
            exe = self.preparar(d)
            self.assertEqual((exe.read_bytes(), self.bajadas), (b"exe", 1))
            self.assertFalse(list(exe.parent.glob("*.zip")))
            self.preparar(d)
            self.assertEqual(self.bajadas, 0)
            (exe.parent / "ok.txt").unlink()                         # quedo a medias: de nuevo
            self.preparar(d)
            self.assertEqual(self.bajadas, 1)

    def test_archivo_cambiado_o_sin_red(self):
        with tempfile.TemporaryDirectory() as d:
            for k in ({"contenido": b"otro"}, {"falla": True}):
                with self.assertRaises(RuntimeError):
                    self.preparar(d, **k)
                self.assertFalse(list(Path(d).rglob("*.exe")) + list(Path(d).rglob("ok.txt")))


class Archivos(unittest.TestCase):
    def test_misma_version_que_la_pagina(self):
        html = (AQUI.parent / "index.html").read_text(encoding="utf-8")
        self.assertIn(f"const LLAMA = '{s.LLAMA}'", html)
        for nombre in (n for v in s.ARCHIVOS.values() for n, _, _ in v):
            self.assertTrue(nombre.startswith(f"llama-{s.LLAMA}-bin-win-") or nombre.startswith("cudart-llama-bin-win-"), nombre)
            self.assertIn(nombre.split("bin-win-")[1], html)
        for _, _, sha in (x for v in s.ARCHIVOS.values() for x in v):
            self.assertRegex(sha, r"^[0-9a-f]{64}$")

    def test_bat(self):
        bat = (AQUI.parent / "LocalLLMBench.bat").read_bytes().decode("ascii")          # solo ASCII: cmd no asume UTF-8
        etiquetas = set(re.findall(r"^:(\w+)", bat, re.M))
        self.assertEqual(set(re.findall(r"goto (\w+)", bat)) - etiquetas, set())
        self.assertRegex(bat, r'PYSHA=[0-9a-f]{64}"')
        self.assertIn(r"kit\tools\start.py", bat)
        self.assertNotIn("http://", bat)


if __name__ == "__main__":
    unittest.main()
