"""Pruebas de tools/machine_from_issue.py (formulario de issue -> archivo de equipo).

Correr:  python -m unittest discover -s tools -v
"""
import copy
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import machine_from_issue as edi  # noqa: E402

DATOS = AQUI.parent / "data"


def equipo_ejemplo(eq="prueba-PC", run=1, tg=100.0):
    filas = [{"id": f"{eq}:lfm2.5-8b-q4-on-{d}-{run}", "machine": eq, "model": "LFM2.5-8B-A1B", "quant": "Q4_K_M",
              "size_gib": 4.79, "params_b": 8.47, "flash_attn": "on", "depth": d, "run": run, "pp_tps": 1000.0 + d,
              "pp_sd": 1.0, "tg_tps": tg - d / 1000, "tg_sd": 0.5, "date": "2026-12-12", "build": "abc (1)",
              "args": "", "gpu_mode": "1gpu", "nvlink": "n/a"} for d in (0, 4096)]
    return {"schema_version": 2,
            "machine": {"id": eq, "name": "PC de prueba", "short_name": "Prueba", "chips": ["CPU X"], "command": "llama-bench",
                       "notes": [], "hardware": {"cpu": "CPU X", "gpus": [], "backend": "CPU"}},
            "measurements": filas}


def cuerpo_issue(doc, extra=""):
    # Como lo pega la gente: el archivo tal cual lo escribe measure.py (una medicion por linea)
    txt = edi.gi.volcar_equipo(doc) if "machine" in doc else json.dumps(doc, indent=1)
    return ("### Machine file / Archivo del equipo\n\n```json\n" + txt + "\n```\n\n"
            "### Comments / Comentarios\n\n" + (extra or "_No response_") + "\n")


class Extraer(unittest.TestCase):
    def test_bloque_json(self):
        doc = edi.extraer_json(cuerpo_issue(equipo_ejemplo()))
        self.assertEqual(doc["machine"]["id"], "prueba-PC")

    def test_sin_bloque_usa_llaves(self):
        doc = edi.extraer_json("Hola\n" + json.dumps(equipo_ejemplo()) + "\nchau")
        self.assertEqual(len(doc["measurements"]), 2)

    def test_errores(self):
        with self.assertRaises(edi.ErrorDatos):
            edi.extraer_json("sin datos")
        with self.assertRaises(edi.ErrorDatos):
            edi.extraer_json("```json\n{ esto no es json }\n```")
        with self.assertRaises(edi.ErrorDatos):
            edi.extraer_json("x" * (edi.MAX_CUERPO + 1))


class Validar(unittest.TestCase):
    def test_valido(self):
        self.assertEqual(edi.validar(equipo_ejemplo()), [])

    def test_id_peligroso(self):
        doc = equipo_ejemplo(eq="../../etc")
        self.assertTrue(edi.validar(doc))

    def test_equipo_distinto_en_mediciones(self):
        doc = equipo_ejemplo()
        doc["measurements"][0]["machine"] = "otro"
        self.assertTrue(edi.validar(doc))

    def test_campo_de_mas_o_tipo_malo(self):
        doc = equipo_ejemplo()
        doc["measurements"][0]["tg_tps"] = "rapido"
        self.assertTrue(edi.validar(doc))

    def test_sin_mediciones(self):
        doc = equipo_ejemplo()
        doc["measurements"] = []
        self.assertTrue(edi.validar(doc))


class Fusionar(unittest.TestCase):
    def test_equipo_nuevo(self):
        doc, nuevas, repetidas = edi.fusionar(None, equipo_ejemplo())
        agregadas = len(nuevas)
        self.assertEqual((agregadas, repetidas), (2, 0))

    def test_repetidas_se_ignoran(self):
        e = equipo_ejemplo()
        doc, nuevas, repetidas = edi.fusionar(e, copy.deepcopy(e))
        agregadas = len(nuevas)
        self.assertEqual((agregadas, repetidas, len(doc["measurements"])), (0, 2, 2))

    def test_choque_de_id_se_renumera_y_se_conserva_la_ficha(self):
        existente = equipo_ejemplo()
        existente["machine"]["name"] = "Nombre editado a mano"
        nuevo = equipo_ejemplo(tg=200.0)          # mismos ids (run 1), otros valores
        nuevo["machine"]["name"] = "Otro nombre"
        doc, nuevas, repetidas = edi.fusionar(existente, nuevo)
        agregadas = len(nuevas)
        self.assertEqual((agregadas, repetidas), (2, 0))
        self.assertEqual(doc["machine"]["name"], "Nombre editado a mano")
        ids = [m["id"] for m in doc["measurements"]]
        self.assertEqual(len(set(ids)), 4)
        self.assertIn("prueba-PC:lfm2.5-8b-q4-on-0-2", ids)
        self.assertEqual(doc["measurements"][-1]["run"], 2)


class Procesar(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        shutil.copytree(DATOS, self.tmp / "data")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_uid_adopcion_misma_pc_y_otra_pc(self):
        U1, U2 = "11111111-1111-4111-8111-111111111111", "22222222-2222-4222-8222-222222222222"
        carpeta = self.tmp / "data" / "machines"
        # 1) Ficha sin uid (de antes): la adopta la primera PC que manda resultados
        self.assertTrue(edi.procesar(cuerpo_issue(equipo_ejemplo()), self.tmp / "data")["ok"])
        doc = equipo_ejemplo(run=2, tg=90.0)
        doc["machine"]["uid"] = U1
        res = edi.procesar(cuerpo_issue(doc), self.tmp / "data")
        self.assertEqual(res["machine"], "prueba-PC")
        guardado = json.loads((carpeta / "prueba-PC.json").read_text(encoding="utf-8"))
        self.assertEqual(list(guardado["machine"])[:2], ["id", "uid"])
        self.assertEqual((guardado["machine"]["uid"], len(guardado["measurements"])), (U1, 4))
        # 2) Otra PC con el mismo hardware: se guarda aparte, con el sufijo de su uid
        doc = equipo_ejemplo(run=1, tg=50.0)
        doc["machine"]["uid"] = U2
        res = edi.procesar(cuerpo_issue(doc), self.tmp / "data")
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["machine"], "prueba-PC-222222")
        otra = json.loads((carpeta / "prueba-PC-222222.json").read_text(encoding="utf-8"))
        self.assertEqual({m["machine"] for m in otra["measurements"]}, {"prueba-PC-222222"})
        self.assertTrue(all(m["id"].startswith("prueba-PC-222222:") for m in otra["measurements"]))
        self.assertEqual(len(json.loads((carpeta / "prueba-PC.json").read_text(encoding="utf-8"))["measurements"]), 4)
        # 3) La misma otra PC otra vez: suma a su propio archivo
        doc = equipo_ejemplo(run=2, tg=51.0)
        doc["machine"]["uid"] = U2
        self.assertEqual(edi.procesar(cuerpo_issue(doc), self.tmp / "data")["machine"], "prueba-PC-222222")

    def test_uid_invalido(self):
        doc = equipo_ejemplo()
        doc["machine"]["uid"] = "serial-de-la-placa"
        self.assertFalse(edi.procesar(cuerpo_issue(doc), self.tmp / "data")["ok"])

    def test_equipo_nuevo_y_mensajes(self):
        res = edi.procesar(cuerpo_issue(equipo_ejemplo()), self.tmp / "data")
        self.assertTrue(res["ok"], res["errors"])
        self.assertTrue((self.tmp / "data" / "machines" / "prueba-PC.json").exists())
        indice = json.loads((self.tmp / "data" / "index.json").read_text(encoding="utf-8"))
        self.assertIn("prueba-PC", [e["id"] for e in indice["machines"]])
        issue, pr = edi.mensajes(res, "7")
        self.assertIn("✅", issue)
        self.assertIn("Closes #7", pr)

    def test_reenvio_igual_no_cambia_nada(self):
        cuerpo = cuerpo_issue(equipo_ejemplo())
        self.assertTrue(edi.procesar(cuerpo, self.tmp / "data")["ok"])
        res = edi.procesar(cuerpo, self.tmp / "data")
        self.assertFalse(res["ok"])

    def test_error_explica_y_no_escribe(self):
        doc = equipo_ejemplo()
        doc["measurements"][0]["flash_attn"] = "si"
        res = edi.procesar(cuerpo_issue(doc), self.tmp / "data")
        self.assertFalse(res["ok"])
        self.assertFalse((self.tmp / "data" / "machines" / "prueba-PC.json").exists())
        issue, pr = edi.mensajes(res, "7")
        self.assertIn("❌", issue)
        self.assertEqual(pr, "")

    def test_equipo_existente_suma_mediciones(self):
        actual = json.loads((DATOS / "machines" / "7800X3D-32GB-RTX3090.json").read_text(encoding="utf-8"))
        # Una parte del archivo real (el completo ya no entra en un issue): 30 mediciones y 10 del servidor
        nuevo = copy.deepcopy(actual)
        nuevo["measurements"] = nuevo["measurements"][:30]
        nuevo["server_measurements"] = nuevo.get("server_measurements", [])[:10]
        extra = copy.deepcopy(actual["measurements"][0])
        extra["tg_tps"] = 999.0
        nuevo["measurements"].append(extra)        # mismo id que una existente, otro valor
        res = edi.procesar(cuerpo_issue(nuevo), self.tmp / "data")
        self.assertTrue(res["ok"], res["errors"])
        ya = 30 + len(nuevo["server_measurements"])
        self.assertEqual((res["added"], res["duplicates"], res["new"]), (1, ya, False))


def equipo_v1(eq="prueba-PC"):
    """The same machine as equipo_ejemplo(), written in format v1 (Spanish keys)."""
    filas = [{"id": f"{eq}:lfm2.5-8b-q4-on-{d}-1", "equipo": eq, "model": "LFM2.5-8B-A1B", "quant": "Q4_K_M",
              "size_gib": 4.79, "params_b": 8.47, "flash_attn": "on", "depth": d, "run": 1, "pp_tps": 1000.0 + d,
              "pp_sd": 1.0, "tg_tps": 100.0 - d / 1000, "tg_sd": 0.5, "date": "2026-12-12", "build": "abc (1)",
              "args": "", "modo_gpu": "1gpu", "nvlink": "no aplica"} for d in (0, 4096)]
    return {"version_esquema": 1,
            "equipo": {"id": eq, "nombre": "PC de prueba", "corto": "Prueba", "chips": ["CPU X"], "comando": "llama-bench",
                       "notas": [], "hardware": {"cpu": "CPU X", "gpus": [], "backend": "CPU"}},
            "mediciones": filas}


class Migracion(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        shutil.copytree(DATOS, self.tmp / "data")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_v1_a_v2(self):
        self.assertEqual(edi.gi.migrar_v1(equipo_v1()), equipo_ejemplo())

    def test_v2_no_cambia(self):
        self.assertEqual(edi.gi.migrar_v1(equipo_ejemplo()), equipo_ejemplo())

    def test_hardware_y_valores(self):
        doc = equipo_v1()
        doc["equipo"]["hardware"] = {"cpu": "X", "so": "Linux", "backend": "otro", "ram_canales": 2,
                                     "modo_gpu": "2gpu-layer", "enlace_gpus": "NVLink (NV4)",
                                     "gpus": [{"nombre": "iGPU", "vram_gb": None, "integrada": True}]}
        doc["mediciones"][0]["nvlink"] = "si"
        v2 = edi.gi.migrar_v1(doc)
        self.assertEqual(v2["machine"]["hardware"], {"cpu": "X", "os": "Linux", "backend": "other", "ram_channels": 2,
                                                     "gpu_mode": "2gpu-layer", "gpu_link": "NVLink (NV4)",
                                                     "gpus": [{"name": "iGPU", "vram_gb": None, "integrated": True}]})
        self.assertEqual([m["nvlink"] for m in v2["measurements"]], ["yes", "n/a"])

    def test_issue_en_v1_se_acepta(self):
        res = edi.procesar(cuerpo_issue(equipo_v1()), self.tmp / "data")
        self.assertTrue(res["ok"], res["errors"])
        guardado = json.loads((self.tmp / "data" / "machines" / "prueba-PC.json").read_text(encoding="utf-8"))
        self.assertEqual(guardado, equipo_ejemplo())

    def test_build_index_rechaza_v1_y_migra(self):
        import subprocess
        ruta = self.tmp / "data" / "machines" / "prueba-PC.json"
        ruta.write_text(json.dumps(equipo_v1()), encoding="utf-8")
        cmd = [sys.executable, str(AQUI / "build_index.py"), "--data", str(self.tmp / "data")]
        r = subprocess.run(cmd, capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("--migrate", r.stderr)
        r = subprocess.run(cmd + ["--migrate"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(ruta.read_text(encoding="utf-8")), equipo_ejemplo())


if __name__ == "__main__":
    unittest.main()
