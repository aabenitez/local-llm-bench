"""Tests for moe_tune.py (the --n-cpu-moe search of measure.py --tune-moe)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import moe_tune as moe  # noqa: E402
import panel  # noqa: E402


class Flags(unittest.TestCase):
    def test_valor(self):
        self.assertEqual(moe.valor(["-ncmoe", "20"]), 20)
        self.assertEqual(moe.valor(["-ctk", "q8_0", "--n-cpu-moe", "7"]), 7)
        self.assertIsNone(moe.valor(["-ctk", "q8_0"]))
        self.assertIsNone(moe.valor(["-ncmoe"]))
        self.assertIsNone(moe.valor([]))

    def test_con_valor(self):
        self.assertEqual(moe.con_valor(["-ctk", "q8_0", "-ncmoe", "20"], 14), ["-ctk", "q8_0", "-ncmoe", "14"])
        self.assertEqual(moe.con_valor_txt("--n-cpu-moe 26", 18), "--n-cpu-moe 18")
        original = ["-ncmoe", "20"]
        moe.con_valor(original, 3)
        self.assertEqual(original, ["-ncmoe", "20"])     # no toca la lista original


class Cabe(unittest.TestCase):
    def test_codigo(self):
        self.assertFalse(moe.cabe(1, 1000, 24576))
        self.assertTrue(moe.cabe(0, None, None))         # sin telemetria: solo el codigo

    def test_margen(self):
        self.assertTrue(moe.cabe(0, 24576 - 512, 24576))
        self.assertFalse(moe.cabe(0, 24576 - 100, 24576))   # Windows: se paso a la memoria compartida
        self.assertTrue(moe.cabe(0, 49152 - 1024, 49152, n_gpus=2))
        self.assertFalse(moe.cabe(0, 49152 - 1000, 49152, n_gpus=2))


class Buscar(unittest.TestCase):
    def correr(self, minimo, inicial, tope=moe.TOPE):
        llamadas = []

        def probar(n):
            llamadas.append(n)
            return n >= minimo
        mejor, hechas = moe.buscar(probar, inicial, tope)
        self.assertEqual(len(llamadas), len(set(llamadas)), "no repite pruebas")
        self.assertEqual(list(hechas), llamadas)
        return mejor, llamadas

    def test_baja_desde_el_inicial(self):
        mejor, llamadas = self.correr(minimo=13, inicial=20)
        self.assertEqual(mejor, 13)
        self.assertEqual(llamadas[0], 20)
        self.assertLessEqual(len(llamadas), 6)

    def test_inicial_justo(self):
        self.assertEqual(self.correr(minimo=20, inicial=20)[0], 20)

    def test_entra_todo_en_la_gpu(self):
        self.assertEqual(self.correr(minimo=0, inicial=20)[0], 0)

    def test_sube_si_no_entra(self):
        mejor, llamadas = self.correr(minimo=33, inicial=20)
        self.assertEqual(mejor, 33)
        self.assertEqual(llamadas[:2], [20, 40])

    def test_inicial_cero_que_no_entra(self):
        self.assertEqual(self.correr(minimo=5, inicial=0)[0], 5)

    def test_no_entra_nunca(self):
        mejor, llamadas = self.correr(minimo=999, inicial=20, tope=64)
        self.assertIsNone(mejor)
        self.assertEqual(llamadas, [20, 40, 64])

    def test_piso_del_contexto_anterior(self):
        # --suite long: el N del contexto anterior es el piso; no prueba nada por debajo
        llamadas = []

        def probar(n):
            llamadas.append(n)
            return n >= 23
        mejor, _ = moe.buscar(probar, 16, minimo=16)
        self.assertEqual(mejor, 23)
        self.assertTrue(all(n >= 16 for n in llamadas))
        self.assertEqual(llamadas[:2], [16, 32])

    def test_piso_que_ya_entra(self):
        llamadas = []
        mejor, _ = moe.buscar(lambda n: llamadas.append(n) or True, 16, minimo=16)
        self.assertEqual((mejor, llamadas), (16, [16]))

    def test_inicial_menor_que_el_piso(self):
        self.assertEqual(moe.buscar(lambda n: n >= 30, 10, minimo=24)[0], 30)

    def test_todos_los_casos_con_piso(self):
        for real in range(0, 60):
            for piso in (0, 8, 20, 40):
                if piso > real:
                    continue
                for inicial in (piso, 26, 50):
                    self.assertEqual(moe.buscar(lambda n: n >= real, inicial, 64, minimo=piso)[0], real,
                                     (real, piso, inicial))

    def test_todos_los_casos(self):
        for minimo in range(0, 50):
            for inicial in (0, 1, 12, 20, 26, 49):
                self.assertEqual(self.correr(minimo, inicial, tope=64)[0], minimo, (minimo, inicial))


class Panel(unittest.TestCase):
    def test_comando(self):
        argv, err = panel.armar_comando({"models": ["a"], "tune_moe": True}, {"a"}, {"1gpu"}, Path("data"))
        self.assertIsNone(err)
        self.assertIn("--tune-moe", argv)
        argv, _ = panel.armar_comando({"models": ["a"]}, {"a"}, {"1gpu"}, Path("data"))
        self.assertNotIn("--tune-moe", argv)


if __name__ == "__main__":
    unittest.main()
