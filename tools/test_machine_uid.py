"""Pruebas de tools/machine_uid.py: el uid aleatorio de cada PC."""
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_index as gi  # noqa: E402
import machine_uid as mu  # noqa: E402


class MachineUid(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def test_crea_una_vez_y_despues_lo_lee(self):
        ruta = self.tmp / "sub" / "machine_id"
        uid, creado = mu.leer_o_crear(ruta)
        self.assertTrue(creado and mu.es_valido(uid))
        self.assertEqual(mu.leer_o_crear(ruta), (uid, False))

    def test_archivo_roto_se_reemplaza(self):
        ruta = self.tmp / "machine_id"
        ruta.write_text("no es un uuid", encoding="utf-8")
        uid, creado = mu.leer_o_crear(ruta)
        self.assertTrue(creado and mu.es_valido(uid))

    def test_mayusculas_y_espacios(self):
        ruta = self.tmp / "machine_id"
        ruta.write_text("  AAAAAAAA-AAAA-4AAA-8AAA-AAAAAAAAAAAA\n", encoding="utf-8")
        self.assertEqual(mu.leer_o_crear(ruta), ("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa", False))

    def test_id_propio(self):
        u = "abcdef12-3456-4789-8abc-def012345678"
        self.assertEqual(mu.id_propio("EQ", u, None), "EQ")                        # equipo nuevo
        self.assertEqual(mu.id_propio("EQ", u, {"id": "EQ"}), "EQ")                # ficha sin uid: se adopta
        self.assertEqual(mu.id_propio("EQ", u, {"id": "EQ", "uid": u}), "EQ")      # es suya
        self.assertEqual(mu.id_propio("EQ", u, {"id": "EQ", "uid": "x"}), "EQ-abcdef")
        self.assertEqual(mu.id_propio("EQ", None, {"id": "EQ", "uid": "x"}), "EQ")  # sin uid propio: como antes

    def test_renombrar_equipo(self):
        doc = {"schema_version": 2, "machine": {"id": "EQ", "name": "x"},
               "measurements": [{"id": "EQ:a-on-0-1", "machine": "EQ"}],
               "server_measurements": [{"id": "EQ:a-load-1", "machine": "EQ"}]}
        r = gi.renombrar_equipo(doc, "EQ-abcdef")
        self.assertEqual(r["machine"]["id"], "EQ-abcdef")
        self.assertEqual(r["measurements"][0], {"id": "EQ-abcdef:a-on-0-1", "machine": "EQ-abcdef"})
        self.assertEqual(r["server_measurements"][0]["id"], "EQ-abcdef:a-load-1")
        self.assertEqual(doc["machine"]["id"], "EQ")                               # no toca el original


if __name__ == "__main__":
    unittest.main()
