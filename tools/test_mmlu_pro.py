"""Pruebas de tools/mmlu_pro.py sin red, sin modelo y sin GPU."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_index as gi  # noqa: E402
import mmlu_pro as mp  # noqa: E402


def pregunta(i, cat="math", answer="B"):
    return {"id": i, "q": f"Question {i}?", "options": ["one", "two", "three"], "answer": answer, "category": cat}


class SrvFalso:
    """Contesta siempre 'the answer is (B)'; falla con los ids de 'rotos'."""

    def __init__(self, rotos=(), texto="So the answer is (B)."):
        self.rotos, self.texto, self.pedidos = set(rotos), texto, []

    def post(self, ruta, cuerpo, timeout=0):
        self.pedidos.append(cuerpo)
        if cuerpo["seed"] in self.rotos:
            raise OSError("cortado")
        return {"choices": [{"message": {"content": self.texto, "reasoning_content": "hmm" + mp.CORTE}, "finish_reason": "stop"}],
                "usage": {"completion_tokens": 100}}


class Letra(unittest.TestCase):
    def test_formas(self):
        for texto, letra in (("the answer is (C)", "C"), ("The answer is C.", "C"), ("**The answer is (J)**", "J"),
                             ("The answer is: **(D)**", "D"), ("$\\boxed{E}$", "E"), ("\\boxed{\\text{F}}", "F"), ("Answer: G", "G"),
                             ("H", "H"), ("(A)", "A"), ("the answer is (A)... no, wait. The answer is (B)", "B"),
                             ("Option C looks right, but I am not sure", None), ("the answer is Berlin", None), ("", None), (None, None)):
            self.assertEqual(mp.leer_letra(texto), letra, texto)

    def test_letra_que_no_existe(self):
        self.assertIsNone(mp.leer_letra("the answer is (J)", 4))


class Muestra(unittest.TestCase):
    def setUp(self):
        self.todas = [pregunta(i, "math" if i % 10 < 6 else "law" if i % 10 < 9 else "history") for i in range(1000)]

    def test_proporcion_y_siempre_la_misma(self):
        m = mp.elegir(self.todas, 100)
        self.assertEqual(Counter(p["category"] for p in m), {"math": 60, "law": 30, "history": 10})
        self.assertEqual([p["id"] for p in m], [p["id"] for p in mp.elegir(self.todas[::-1], 100)])
        self.assertLess({p["id"] for p in mp.elegir(self.todas, 50)}, {p["id"] for p in m})

    def test_redondeo_y_todas(self):
        self.assertEqual(len(mp.elegir(self.todas, 7)), 7)
        self.assertEqual(len(mp.elegir(self.todas, 5000)), 1000)


class Descarga(unittest.TestCase):
    def pagina(self, url):
        desde = int(url.split("offset=")[1].split("&")[0])
        return {"rows": [{"row": {"question_id": i, "question": "¿q?\u2028\x85 sigue", "options": ["a", "b"], "answer": "A", "category": "law",
                                  "answer_index": 0, "cot_content": "", "src": "x"}} for i in range(desde, min(desde + 100, mp.TOTAL))]}

    def test_completa(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(mp, "SHA_PREGUNTAS", ""):
            ruta = Path(d) / "sub" / "p.jsonl"
            mp.descargar(ruta, self.pagina, log=lambda *_: None, pausa=0)
            self.assertEqual(len(mp.leer_preguntas(ruta)), mp.TOTAL)
            self.assertFalse(ruta.with_suffix(".part").exists())

    def test_incompleta_o_cambiada_no_se_guarda(self):
        with tempfile.TemporaryDirectory() as d:
            ruta = Path(d) / "p.jsonl"
            with self.assertRaises(RuntimeError):
                mp.descargar(ruta, lambda u: {"rows": self.pagina(u)["rows"][:99]}, log=lambda *_: None, pausa=0)
            with mock.patch.object(mp, "SHA_PREGUNTAS", "otra"), self.assertRaises(RuntimeError):
                mp.descargar(ruta, self.pagina, log=lambda *_: None, pausa=0)
            self.assertFalse(ruta.exists())

    def test_sigue_donde_quedo(self):
        pedidas = []

        def cortada(url):
            pedidas.append(int(url.split("offset=")[1].split("&")[0]))
            if len(pedidas) == 4:
                raise RuntimeError("429")
            return self.pagina(url)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(mp, "SHA_PREGUNTAS", ""):
            ruta = Path(d) / "p.jsonl"
            with self.assertRaises(RuntimeError):
                mp.descargar(ruta, cortada, log=lambda *_: None, pausa=0)
            self.assertEqual(len(mp.descargar(ruta, cortada, log=lambda *_: None, pausa=0)), mp.TOTAL)
            self.assertEqual(pedidas[:6], [0, 100, 200, 300, 300, 400])

    def test_espera_si_piden_ir_mas_lento(self):
        def curl(codigo): return mock.Mock(returncode=0, stdout=f'{{"rows": []}}\n{codigo}'.encode(), stderr=b"")
        dormidas = []
        with mock.patch.object(mp.subprocess, "run", side_effect=[curl(429), curl(429), curl(200)]):
            self.assertEqual(mp._bajar("u", dormidas.append, lambda *_: None), {"rows": []})
        self.assertEqual(dormidas, list(mp.ESPERAS[:2]))
        with mock.patch.object(mp.subprocess, "run", side_effect=[curl(404)]), self.assertRaises(RuntimeError):
            mp._bajar("u", dormidas.append, lambda *_: None)

    def test_fila_invalida(self):
        f = self.pagina("offset=0&")["rows"][0]["row"]
        with self.assertRaises(ValueError):
            mp.leer_fila({**f, "answer": "C"})


class Corrida(unittest.TestCase):
    def correr(self, srv, preguntas, ruta, razonar=True):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return mp.correr(srv, preguntas, ruta, razonar, 4096, 2, log=lambda *_: None)

    def test_guarda_retoma_y_cuenta(self):
        ps = [pregunta(i, answer="B" if i % 2 else "A") for i in range(10)]
        with tempfile.TemporaryDirectory() as d:
            ruta = Path(d) / "m.jsonl"
            self.assertEqual(self.correr(SrvFalso(rotos=[3]), ps, ruta), 1)
            with open(ruta, "a", encoding="utf-8") as f:
                f.write('{"id": 99, "o')                       # se corto al escribir
            srv = SrvFalso()
            self.assertEqual(self.correr(srv, ps, ruta), 0)
            self.assertEqual([p["seed"] for p in srv.pedidos], [3])    # solo la que faltaba
            r = mp.resumen(mp.leer_respuestas(ruta).values())
            self.assertEqual((r["n"], r["score"], r["blank"], r["cut"], r["tokens"]), (10, 50, 0, 10, 100))

    def test_respuesta_con_separadores_raros(self):
        with tempfile.TemporaryDirectory() as d:
            ruta = Path(d) / "m.jsonl"
            self.correr(SrvFalso(texto="uno\u2028dos\x85 the answer is (B)"), [pregunta(1), pregunta(2)], ruta)
            self.assertEqual(sorted(mp.leer_respuestas(ruta)), [1, 2])

    def test_para_si_falla_todo(self):
        with tempfile.TemporaryDirectory() as d:
            srv = SrvFalso(rotos=range(500))
            self.assertGreaterEqual(self.correr(srv, [pregunta(i) for i in range(500)], Path(d) / "m.jsonl"), 2)
            self.assertLess(len(srv.pedidos), 500)

    def test_pedido(self):
        srv = SrvFalso(texto="no se")
        r = mp.preguntar(srv, pregunta(1), True, 1000)
        self.assertEqual((r["given"], r["ok"], r["cut"]), (None, False, True))
        self.assertIn("B. two", srv.pedidos[0]["messages"][0]["content"])
        self.assertEqual(srv.pedidos[0]["max_tokens"], 1000 + mp.RESPUESTA)
        mp.preguntar(srv, pregunta(1), False, 1000)
        self.assertEqual((srv.pedidos[1]["max_tokens"], srv.pedidos[1]["temperature"]), (mp.SIN_RAZONAR, 0))

    def test_argumentos_del_servidor(self):
        a = mp.args_servidor("m.gguf", "--n-cpu-moe 16 --no-mmproj", True, 4096, 8)
        self.assertEqual(a[a.index("-c") + 1], str(8 * (4096 + mp.RESPUESTA + mp.PREGUNTA)))
        self.assertEqual(a[-2:], ["--n-cpu-moe", "16"])
        self.assertNotIn("--reasoning-budget", mp.args_servidor("m.gguf", "", False, 4096, 8))


class Comparacion(unittest.TestCase):
    def test_mcnemar(self):
        def r(oks): return {i: {"ok": bool(x)} for i, x in enumerate(oks)}
        c = mp.comparar(r([1] * 10 + [0] * 2 + [1] * 50), r([0] * 10 + [1] * 2 + [1] * 50))
        self.assertEqual((c["n"], c["only_a"], c["only_b"]), (62, 10, 2))
        self.assertAlmostEqual(c["p"], 0.0386, places=4)
        self.assertEqual(mp.comparar(r([1, 0]), r([1, 0]))["p"], 1.0)

    def test_no_mezcla_muestras(self):
        with tempfile.TemporaryDirectory() as d:
            for n in ("a.think4096.n500", "b.think4096.n500", "c.think4096.n20"):
                (Path(d) / f"{n}.jsonl").write_text(json.dumps({"id": 1, "ok": True, "given": "A"}) + "\n", encoding="utf-8")
            out = []
            mp.mostrar_comparacion(d, out.append)
            self.assertEqual(sum(" vs " in x for x in out), 1)


class ServidorFalso(SrvFalso):
    """Como sb.Servidor. 'max_par': con mas preguntas a la vez no arranca."""
    max_par, vivos = 99, 0

    def __init__(self, exe, args, registro):
        super().__init__()
        self.par = int(args[args.index("-np") + 1])

    def iniciar(self):
        if self.par > self.max_par:
            raise mp.sb.ErrorServidor("no entra")
        ServidorFalso.vivos += 1
        return 1.0

    def detener(self):
        ServidorFalso.vivos = 0


class Medicion(unittest.TestCase):
    M = {"nombre": "gpt-oss-20b", "repo": "org/M-GGUF:Q4_K_M", "extra": "", "gpus_min": 1}

    def medir(self, d, n=mp.MUESTRA, ps=None, **k):
        self.eventos = []
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()), \
                mock.patch.object(mp.cal, "ruta_gguf", return_value=Path("m-Q4_K_M.gguf")), \
                mock.patch.object(mp.sb, "Servidor", ServidorFalso), mock.patch.object(mp.sb, "version_server", return_value="b1"), \
                mock.patch.object(mp, "vram_libre_mib", return_value=None), mock.patch.object(mp.medir, "actualizar_indice"):
            return mp.medir_modelos([self.M], ps or [pregunta(i) for i in range(n)], Path(d) / "r", "exe", datos=d,
                                    log=lambda *_: None, evento=lambda t, **x: self.eventos.append((t, x)), **k)

    def calidad(self, d):
        a = Path(d) / "quality.json"
        return json.loads(a.read_text(encoding="utf-8"))["results"] if a.exists() else []

    def test_guarda_y_no_pisa_una_muestra_mayor(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(self.medir(d, 510), (1, 0))
            r, = self.calidad(d)
            self.assertEqual((r["test"], r["model"], r["quant"], r["score"], r["tasks"], r["budget"], r["blank"]),
                             ("mmlu_pro", "gpt-oss-20b", "Q4_K_M", 100, 510, 4096, 0))
            errores = []
            self.assertEqual((len(gi.cargar_calidad(Path(d) / "quality.json", errores)), errores), (1, []))
            self.assertEqual([t for t, _ in self.eventos][-1], "mmlu_result")
            self.assertEqual(self.eventos[-2][1]["done"], 510)
            self.assertEqual(self.medir(d, 500), (1, 0))             # ya contestadas: no levanta el servidor
            self.assertEqual(self.calidad(d)[0]["tasks"], 510)
            self.assertEqual(ServidorFalso.vivos, 0)

    def test_ensayos_no_van_a_data(self):
        with tempfile.TemporaryDirectory() as d:
            for k in ({"n": 20}, {"razonar": False}, {"presupuesto": 1000}):
                self.assertEqual(self.medir(d, **k), (1, 0))
            self.assertEqual(self.calidad(d), [])

    def test_incompleta_no_se_guarda(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(ServidorFalso, "post", side_effect=OSError("cortado")):
            self.assertEqual(self.medir(d), (0, 1))
            self.assertEqual((self.calidad(d), self.eventos[-1][1]["reason"]), ([], "incomplete"))

    def test_menos_preguntas_a_la_vez_si_no_entra(self):
        crear = lambda n: ServidorFalso("exe", ["-np", str(n)], None)  # noqa: E731
        with mock.patch.object(ServidorFalso, "max_par", 4):
            self.assertEqual(mp.arrancar(crear, 8, lambda *_: None, lambda: None)[1], 4)
        libres = iter([100, 200, 5000])                              # arranca, pero desborda a la RAM
        self.assertEqual(mp.arrancar(crear, 8, lambda *_: None, lambda: next(libres))[1], 2)
        with mock.patch.object(ServidorFalso, "max_par", 0), self.assertRaises(mp.sb.ErrorServidor):
            mp.arrancar(crear, 8, lambda *_: None, lambda: None)


class DesdeMeasure(unittest.TestCase):
    def correr(self, modelos, tipo="sample", **k):
        a = mock.Mock(mmlu_pro=tipo, no_save=False, data="data")
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()), \
                mock.patch.object(mp, "preparar", return_value=[pregunta(1)]) as pre, mock.patch.object(mp, "medir_modelos", **k) as med:
            return mp.medir.correr_mmlu_pro(a, modelos, "exe", ["-dev", "CUDA0"]), pre, med

    def test_muestra_o_completa(self):
        for tipo, n in (("sample", mp.MUESTRA), ("full", 0)):
            r, pre, med = self.correr([{"nombre": "a"}], tipo, return_value=(1, 0))
            self.assertEqual((r, pre.call_args[1]["n"], med.call_args[1]["datos"]), (0, n, "data"))

    def test_sin_modelos_cortada_o_con_error(self):
        r, pre, _ = self.correr([])
        self.assertEqual((r, pre.called), (0, False))
        self.assertEqual(self.correr([{"nombre": "a"}], side_effect=KeyboardInterrupt)[0], 0)
        self.assertEqual(self.correr([{"nombre": "a"}], side_effect=RuntimeError("sin red"))[0], 1)


if __name__ == "__main__":
    unittest.main()
