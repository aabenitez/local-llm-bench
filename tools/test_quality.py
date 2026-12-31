"""Pruebas de tools/quality.py (calidad con llama-perplexity) y de data/quality.json en el indice.

Correr:  python -m unittest discover -s tools -v
"""
import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import build_index as gi  # noqa: E402
import measure as medir  # noqa: E402
import quality as q  # noqa: E402


class LeerResultado(unittest.TestCase):
    def test_hellaswag(self):
        out = "1\t100.00000000%\t[20.6549%, 100.0000%]\n400\t72.50000000%\t[67.9258%, 76.6461%]\n\n"
        p, err, n = q.leer_resultado("hellaswag", out, "")
        self.assertEqual((p, n), (72.5, 400))
        self.assertAlmostEqual(err, (76.6461 - 67.9258) / 2 / 1.96, places=3)

    def test_winogrande(self):
        err = "0.13.766.164 I Final Winogrande score(1267 tasks): 69.3765 +/- 1.2954\n"
        self.assertEqual(q.leer_resultado("winogrande", "", err), (69.3765, 1.2954, 1267))

    def test_opcion_multiple(self):
        out = "1547\t39.0\n1548\t39.01808786\n"
        err = "0.41.290.372 I Final result: 39.0181 +/- 1.2402\n"
        self.assertEqual(q.leer_resultado("mmlu", out, err), (39.0181, 1.2402, 1548))
        self.assertEqual(q.leer_resultado("arc", "299\t45.48\n", "I Final result: 45.4850 +/- 2.8846"), (45.485, 2.8846, 299))

    def test_ppl(self):
        err = "perplexity: 0.45 seconds per pass - ETA 0.17.727.429 I Final estimate: PPL = 9.8588 +/- 0.14561\n"
        self.assertEqual(q.leer_resultado("ppl", "", err), (9.8588, 0.14561, q.PPL_CHUNKS))

    def test_sin_resultado(self):
        for p in q.PRUEBAS:
            self.assertIsNone(q.leer_resultado(p, "nada", "nada"))


class Modelos(unittest.TestCase):
    def test_ruta_gguf(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        snap = tmp / "models--org--Modelo-GGUF" / "snapshots" / "abc"
        snap.mkdir(parents=True)
        for n in ("Modelo-Q4_K_M.gguf", "mmproj-Modelo-Q4_K_M.gguf", "Modelo-Q8_0-00001-of-00002.gguf",
                  "Modelo-Q8_0-00002-of-00002.gguf"):
            (snap / n).write_bytes(b"")
        self.assertEqual(q.ruta_gguf("org/Modelo-GGUF:Q4_K_M", tmp).name, "Modelo-Q4_K_M.gguf")
        self.assertEqual(q.ruta_gguf("org/Modelo-GGUF:Q8_0", tmp).name, "Modelo-Q8_0-00001-of-00002.gguf")
        self.assertIsNone(q.ruta_gguf("org/Modelo-GGUF:Q6_K", tmp))
        self.assertIsNone(q.ruta_gguf("org/Otro-GGUF:Q4_K_M", tmp))

    def test_args_modelo(self):
        self.assertEqual(q.args_modelo("--n-cpu-moe 20 --no-mmproj --jinja -"), ["--n-cpu-moe", "20"])
        self.assertEqual(q.args_modelo(""), [])

    def test_corta_si_no_avanza(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        antes = q.SIN_AVANCE_S
        q.SIN_AVANCE_S = 3
        self.addCleanup(setattr, q, "SIN_AVANCE_S", antes)
        codigo, motivo = q.correr([sys.executable, "-c", "import time; time.sleep(60)"], tmp / "o", tmp / "e")
        self.assertEqual(motivo, "stalled")
        codigo, motivo = q.correr([sys.executable, "-c", "print('ok')"], tmp / "o", tmp / "e")
        self.assertEqual((codigo, motivo), (0, ""))


def fila(test="mmlu", score=39.0, repo="org/M-GGUF:Q4_K_M"):
    return {"id": f"{repo}:{test}", "model": "M", "quant": "Q4_K_M", "repo": repo, "test": test, "score": score,
            "stderr": 1.2, "unit": "ppl" if test == "ppl" else "%", "tasks": 10, "build": "abc (1)",
            "date": "2026-12-14", "args": ""}


class Archivo(unittest.TestCase):
    def test_reemplaza_el_mismo_resultado(self):
        doc = {"schema_version": gi.VERSION, "results": [fila(), fila("arc")]}
        q.sumar_resultado(doc, fila(score=41.0))
        self.assertEqual(len(doc["results"]), 2)
        self.assertEqual([r["score"] for r in doc["results"] if r["test"] == "mmlu"], [41.0])
        self.assertEqual(json.loads(q.volcar_calidad(doc)), doc)
        vacio = {"schema_version": gi.VERSION, "results": []}
        self.assertEqual(json.loads(q.volcar_calidad(vacio)), vacio)

    def test_marca_los_no_fiables(self):
        bien = "org/Bien-GGUF:Q4_K_M"
        roto = "org/Chat-GGUF:Q4_K_M"
        doc = {"schema_version": gi.VERSION, "results": [fila("mmlu", 40.0, bien), fila("ppl", 9.0, bien),
                                                         fila("mmlu", 33.0, roto), fila("ppl", 17000.0, roto)]}
        self.assertEqual(q.marcar_no_fiables(dict(doc, results=[fila("mmlu_pro", 60.0, roto), doc["results"][3]])), [roto])
        self.assertEqual(q.marcar_no_fiables(doc), [roto])
        marcas = {(r["repo"], r["test"]): (r.get("unreliable"), r.get("note")) for r in doc["results"]}
        self.assertEqual(marcas[(roto, "mmlu")], (True, q.NOTA_NO_FIABLE))
        self.assertEqual(marcas[(bien, "mmlu")], (None, None))
        # Si se vuelve a medir y da bien, se quita la marca
        doc["results"][3]["score"] = 8.0
        self.assertEqual(q.marcar_no_fiables(doc), [])
        self.assertFalse(any("unreliable" in r for r in doc["results"]))

    def test_sin_soporte_en_llama_cpp(self):
        """Una prueba que llama.cpp no puede correr se anota sin puntaje, con el motivo, y no cuenta como error."""
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        (tmp / "exe").write_text("")
        (tmp / "models.txt").write_text("qwen4-35b-iq4 | org/X-GGUF:UD-IQ4_XS | x | 32768 | 32 |\n", encoding="utf-8")

        def correr(cmd, ruta_out, ruta_err):
            ruta_out.write_text("")
            ruta_err.write_text('GGML_ASSERT(x && "PLE n-gram embeddings ' + q.ERROR_SIN_SOPORTE + '") failed')
            return 3, ""
        argv = ["quality.py", "--perplexity", str(tmp / "exe"), "--models", str(tmp / "models.txt"), "--only", "qwen4-35b-iq4",
                "--tests", "mmlu,arc", "--data", str(tmp)]
        with mock.patch.object(q, "RAIZ", tmp), mock.patch.object(q, "correr", correr), mock.patch.object(q, "preparar_datos", return_value=tmp), \
                mock.patch.object(q, "ruta_gguf", return_value=Path("X-UD-IQ4_XS.gguf")), mock.patch.object(q.sb, "version_server", return_value="b1"), \
                mock.patch.object(q.medir, "actualizar_indice"), mock.patch.object(sys, "argv", argv), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(q.main(), 0)
        doc = q.leer_calidad(tmp / "quality.json")
        self.assertEqual([(r["test"], r["score"], r["unreliable"], r["note"]) for r in doc["results"]],
                         [(p, None, True, q.NOTA_SIN_SOPORTE) for p in ("mmlu", "arc")])
        q.marcar_no_fiables(doc)                                     # no borra el motivo
        self.assertTrue(all(r["note"] == q.NOTA_SIN_SOPORTE for r in doc["results"]))
        errores = []
        self.assertEqual((len(gi.cargar_calidad(tmp / "quality.json", errores)), errores), (2, []))
        del doc["results"][0]["note"]
        (tmp / "quality.json").write_text(q.volcar_calidad(doc), encoding="utf-8")
        gi.cargar_calidad(tmp / "quality.json", errores)
        self.assertEqual(len(errores), 1)                            # sin puntaje hay que decir por que

    def test_notas_traducidas(self):
        trad = json.loads((q.RAIZ / "data" / "translations.json").read_text(encoding="utf-8"))
        for idioma, textos in trad.items():
            for nota in (q.NOTA_NO_FIABLE, q.NOTA_SIN_SOPORTE):
                self.assertIn(nota, textos, idioma)

    def test_indice_y_validacion(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        ruta = tmp / "quality.json"
        errores = []
        self.assertEqual(gi.cargar_calidad(ruta, errores), [])   # opcional
        ruta.write_text(q.volcar_calidad({"schema_version": gi.VERSION, "results": [fila(), fila("ppl", 9.8)]}),
                        encoding="utf-8")
        filas = gi.cargar_calidad(ruta, errores)
        self.assertEqual((len(filas), errores), (2, []))
        self.assertEqual(gi.armar_indice([], filas)["quality"], filas)
        mal = fila("otra")
        mal["score"] = "alto"
        ruta.write_text(q.volcar_calidad({"schema_version": gi.VERSION, "results": [fila(), fila(), mal]}), encoding="utf-8")
        gi.cargar_calidad(ruta, errores)
        self.assertEqual(len(errores), 3)   # id repetido, prueba invalida, puntaje no numerico

    def test_publicados(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        ruta = tmp / "published.json"
        errores = []
        self.assertEqual(gi.cargar_publicados(ruta, errores), [])   # opcional
        bien = {"model": "M", "benchmark": "gpqa", "score": 70.4, "label": "GPQA Diamond", "mode": "thinking",
                "source": "https://huggingface.co/x/M", "retrieved": "2026-12-29"}
        ruta.write_text(json.dumps({"schema_version": gi.VERSION, "results": [bien]}), encoding="utf-8")
        filas = gi.cargar_publicados(ruta, errores)
        self.assertEqual((filas, errores), ([bien], []))
        self.assertEqual(gi.armar_indice([], [], filas)["published"], filas)
        self.assertEqual(gi.armar_indice([])["published"], [])
        malos = [dict(bien),                                   # repetido
                 dict(bien, benchmark="hle"),                  # prueba desconocida
                 dict(bien, benchmark="aime", score=120),      # fuera de 0-100
                 dict(bien, benchmark="lcb", source="http://x"),
                 dict(bien, benchmark="ifeval", retrieved="ayer")]
        ruta.write_text(json.dumps({"schema_version": gi.VERSION, "results": [bien] + malos}), encoding="utf-8")
        gi.cargar_publicados(ruta, errores)
        self.assertEqual(len(errores), 5)

    def test_publicados_del_repo(self):
        """data/published.json: valido, y cada modelo con su nombre visible de measure.py."""
        errores = []
        filas = gi.cargar_publicados(gi.DATOS / "published.json", errores)
        self.assertEqual(errores, [])
        visibles = set(medir.NOMBRE_VISIBLE.values())
        self.assertFalse({r["model"] for r in filas} - visibles)


if __name__ == "__main__":
    unittest.main()
