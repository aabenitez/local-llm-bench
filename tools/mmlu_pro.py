#!/usr/bin/env python3
"""Local LLM Bench - MMLU-Pro with written answers (llama-server).

tools/quality.py scores multiple-choice tests by probability, without letting the model
reason. Here the model gets each question in its chat format, reasons if it can, and writes
its answer; then the chosen letter is checked. MMLU-Pro has up to 10 options per question.

Every model answers the same questions: a fixed sample of the 12,032 in the test set, split
between the 14 categories in the same proportion. Reasoning is cut at --budget tokens and the
model is asked to answer, so a model that goes round in circles does not take hours. An answer
with no recognizable letter counts as wrong, and is also counted apart.

It is a long test: on an RTX 3090 the sample of 500 questions takes one to three hours per model, and
all of them (--full) one to three days per model; more if the model does not fit in VRAM. The answers go to results/mmlu_pro/, one line per
question: if it is interrupted, running the same command again continues where it left off. When a
model is finished, its score is saved in data/quality.json (test "mmlu_pro").

Examples:
  python tools/mmlu_pro.py --download                       # only get the questions (about 9 MB)
  python tools/mmlu_pro.py --only sage-a1.5-iq4,qwen3.6-35b-iq4
  python tools/mmlu_pro.py --only sage-a1.5-iq4 --reasoning off
  python tools/mmlu_pro.py --only sage-a1.5-iq4 --full      # all 12,032 questions: it can take days
  python tools/measure.py --only sage-a1.5-iq4 --mmlu-pro   # after measuring the speed
  python tools/mmlu_pro.py --compare                        # what is measured, and model vs. model

Questions: https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro (MIT license).
Only uses the Python 3.8+ standard library.
"""
import argparse
import datetime as dt
import hashlib
import itertools
import json
import math
import re
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
sys.path.insert(0, str(AQUI))
import measure as medir  # noqa: E402
import quality as cal  # noqa: E402
import runlock as rl  # noqa: E402
import server_bench as sb  # noqa: E402

URL_FILAS = ("https://datasets-server.huggingface.co/rows?dataset=TIGER-Lab%2FMMLU-Pro&config=default&split=test"
             "&offset={desde}&length={n}")
TOTAL, PAGINA = 12032, 100
PAUSA, ESPERAS = 3, (60, 120, 240)     # segundos entre paginas, y si piden ir mas lento
SHA_PREGUNTAS = "8fde43abdc59d3482e2a81387333ddea4c9a927612b30142b09eb51c053288a4"   # huella()
LETRAS = "ABCDEFGHIJ"
MUESTRA, PRESUPUESTO, PARALELO = 500, 4096, 8
VRAM_MIN_LIBRE = 512              # MiB que tienen que quedar libres con el modelo cargado
PREGUNTAS = RAIZ / "results" / "datasets" / "mmlu-pro-test.jsonl"
SALIDA = RAIZ / "results" / "mmlu_pro"
RESPUESTA = 1024                   # tokens para escribir la respuesta despues de razonar
SIN_RAZONAR = 2048                 # tokens en total sin razonamiento
PREGUNTA = 1536                    # lugar para la pregunta
CORTE = "\n\nI have to stop thinking and give my final answer now.\n"
PEDIDO = ("The following is a multiple choice question about {cat}. Think step by step and then finish your answer with "
          "\"the answer is (X)\" where X is the correct letter choice.\n\nQuestion: {preg}\nOptions:\n{ops}")


# ----------------------------------------------------------------- preguntas
def huella(preguntas):
    h = hashlib.sha256()
    for p in sorted(preguntas, key=lambda x: x["id"]):
        h.update(json.dumps([p["id"], p["q"], p["options"], p["answer"], p["category"]], ensure_ascii=False).encode("utf-8"))
    return h.hexdigest()


def _lineas(ruta):
    """Renglones de un .jsonl. No sirve splitlines(): tambien corta en U+2028 y otros que aparecen dentro de los textos."""
    return [l for l in Path(ruta).read_text(encoding="utf-8").split("\n") if l.strip()]


def leer_fila(f):
    p = {"id": int(f["question_id"]), "q": f["question"], "options": list(f["options"]), "answer": f["answer"], "category": f["category"]}
    if not 2 <= len(p["options"]) <= len(LETRAS) or p["answer"] not in LETRAS[:len(p["options"])]:
        raise ValueError(f"question {p['id']}: wrong options or answer")
    return p


def _bajar(url, dormir=time.sleep, log=medir.log):
    """Una pagina. Si Hugging Face pide ir mas lento (429) espera cada vez mas, y si sigue igual se detiene."""
    for espera in ESPERAS + (None,):
        r = subprocess.run(["curl", "-L", "-sS", "--max-time", "60", "-w", "\n%{http_code}", url]
                           + (["--ssl-revoke-best-effort"] if sys.platform == "win32" else []), capture_output=True)
        cuerpo, _, codigo = r.stdout.decode("utf-8", "replace").rpartition("\n")
        if r.returncode == 0 and codigo == "200":
            return json.loads(cuerpo)
        motivo = r.stderr.decode("utf-8", "replace").strip() or f"HTTP {codigo}"
        if espera is None or (codigo.startswith("4") and codigo != "429"):
            raise RuntimeError(f"Download stopped ({motivo}). What was downloaded is kept: run --download again later to continue.")
        log(f"{motivo}: waiting {espera} s")
        dormir(espera)


def descargar(ruta, bajar=_bajar, log=medir.log, pausa=PAUSA):
    """Baja las preguntas por paginas (JSON: no hace falta leer Parquet) y las guarda si estan completas.

    Las paginas ya bajadas quedan en un archivo .part, para seguir desde ahi si se corta."""
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    parcial = ruta.with_suffix(".part")
    lineas = _lineas(parcial) if parcial.exists() else []
    todas = [json.loads(l) for l in lineas[:len(lineas) // PAGINA * PAGINA]]      # solo paginas completas
    if len(todas) >= TOTAL // PAGINA * PAGINA:
        todas = todas[:TOTAL // PAGINA * PAGINA]
    if todas:
        log(f"Continuing from question {len(todas)}")
    with open(parcial, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(p, ensure_ascii=False) + "\n" for p in todas)
        for desde in range(len(todas), TOTAL, PAGINA):
            nuevas = [leer_fila(x["row"]) for x in bajar(URL_FILAS.format(desde=desde, n=PAGINA))["rows"]]
            if len(nuevas) != min(PAGINA, TOTAL - desde):
                raise RuntimeError(f"Incomplete page at {desde}: {len(nuevas)} questions")
            todas += nuevas
            f.writelines(json.dumps(p, ensure_ascii=False) + "\n" for p in nuevas)
            f.flush()
            if desde % 1000 == 0:
                log(f"Downloading MMLU-Pro: {len(todas)} / {TOTAL}")
            if len(todas) < TOTAL and pausa:
                time.sleep(pausa)
    h = huella(todas)
    motivo = f"got {len({p['id'] for p in todas})} different questions of {TOTAL}" if len({p["id"] for p in todas}) != TOTAL \
        else f"SHA256 {h}: the dataset may have changed" if SHA_PREGUNTAS and h != SHA_PREGUNTAS else ""
    if motivo:
        parcial.unlink()
        raise RuntimeError(f"The questions are not the expected ones ({motivo}).")
    parcial.replace(ruta)
    log(f"Saved {TOTAL} questions in {ruta} (SHA256 {h})")
    return todas


def leer_preguntas(ruta):
    return [json.loads(l) for l in _lineas(ruta)]


def elegir(preguntas, n):
    """Muestra fija de n preguntas, con cada categoria en la misma proporcion que en el total.

    El orden dentro de una categoria sale de un hash del id: siempre es el mismo y no depende del archivo.
    Una muestra mas grande contiene a la mas chica, salvo redondeos."""
    if n >= len(preguntas):
        return sorted(preguntas, key=lambda p: p["id"])
    por = defaultdict(list)
    for p in preguntas:
        por[p["category"]].append(p)
    cuota = {c: n * len(ps) / len(preguntas) for c, ps in por.items()}
    toca = {c: int(q) for c, q in cuota.items()}
    for c in sorted(por, key=lambda c: (toca[c] - cuota[c], c))[:n - sum(toca.values())]:
        toca[c] += 1
    orden = lambda p: hashlib.sha256(f"mmlu-pro:{p['id']}".encode()).hexdigest()  # noqa: E731
    elegidas = [p for c, ps in por.items() for p in sorted(ps, key=orden)[:toca[c]]]
    return sorted(elegidas, key=orden)          # mezcladas: el avance parcial ya representa a todas las categorias


# ----------------------------------------------------------------- pregunta y respuesta
def armar_pedido(p):
    return PEDIDO.format(cat=p["category"], preg=p["q"].strip(), ops="\n".join(f"{LETRAS[i]}. {o}" for i, o in enumerate(p["options"])))


def leer_letra(texto, n_opciones=10):
    """La letra elegida, o None. Vale la ultima que aparezca: el modelo puede corregirse mientras escribe."""
    ok = LETRAS[:n_opciones]
    limpio = re.sub(r"[*_`$]|\\(?:text|mathrm|mathbf|textbf)\b", "", texto or "")
    for patron in (rf"(?i:answer\s+is)\s*:?\s*[\s({{\[]*([{ok}])(?![A-Za-z])", rf"\\boxed\s*{{+\s*\(?([{ok}])(?![A-Za-z])",
                   rf"(?i:answer)\s*:\s*[\s({{\[]*([{ok}])(?![A-Za-z])"):
        m = re.findall(patron, limpio)
        if m:
            return m[-1]
    m = re.fullmatch(rf"\s*\(?([{ok}])\)?\.?\s*", limpio)      # contesto solo la letra
    return m.group(1) if m else None


def preguntar(srv, p, razonar, presupuesto, timeout=1800):
    cuerpo = {"messages": [{"role": "user", "content": armar_pedido(p)}], "seed": p["id"], "cache_prompt": False,
              "max_tokens": presupuesto + RESPUESTA if razonar else SIN_RAZONAR,
              **({"temperature": 0.6, "top_p": 0.95} if razonar else {"temperature": 0})}
    t0 = time.monotonic()
    r = srv.post("/v1/chat/completions", cuerpo, timeout=timeout)
    msj = r["choices"][0]["message"]
    texto = msj.get("content") or ""
    letra = leer_letra(texto, len(p["options"]))
    return {"id": p["id"], "category": p["category"], "answer": p["answer"], "given": letra, "ok": letra == p["answer"],
            "finish": r["choices"][0].get("finish_reason"), "tokens": (r.get("usage") or {}).get("completion_tokens"),
            "cut": CORTE.strip() in (msj.get("reasoning_content") or ""), "seconds": round(time.monotonic() - t0, 1), "text": texto}


# ----------------------------------------------------------------- resultados
def leer_respuestas(ruta):
    """{id: respuesta}. Una linea cortada al final (se interrumpio al escribir) se descarta."""
    out = {}
    if Path(ruta).exists():
        for l in _lineas(ruta):
            try:
                r = json.loads(l)
                out[r["id"]] = r
            except (ValueError, KeyError, TypeError):
                continue
    return out


def resumen(rs):
    rs = list(rs)
    n = len(rs)
    if not n:
        return None
    p = sum(r["ok"] for r in rs) / n
    return {"n": n, "score": 100 * p, "stderr": 100 * math.sqrt(p * (1 - p) / n), "blank": sum(r["given"] is None for r in rs),
            "cut": sum(bool(r.get("cut")) for r in rs), "tokens": sum(r.get("tokens") or 0 for r in rs) / n}


def comparar(a, b):
    """Dos modelos en las preguntas que contestaron los dos. Solo dicen algo las que acierta uno y el otro no
    (McNemar exacto): por eso distingue mejor que mirar si se tocan los margenes de error."""
    ids = a.keys() & b.keys()
    solo_a = sum(a[i]["ok"] and not b[i]["ok"] for i in ids)
    solo_b = sum(b[i]["ok"] and not a[i]["ok"] for i in ids)
    n = solo_a + solo_b
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(solo_a, solo_b) + 1)) / 2 ** n) if n else 1.0
    return {"n": len(ids), "only_a": solo_a, "only_b": solo_b, "p": p}


def mostrar_comparacion(carpeta, log=medir.log):
    datos = {f.stem: leer_respuestas(f) for f in sorted(Path(carpeta).glob("*.jsonl"))}
    datos = {k: v for k, v in datos.items() if v}
    if not datos:
        log(f"Nothing measured yet in {carpeta}")
        return
    for k, v in sorted(datos.items(), key=lambda x: -resumen(x[1].values())["score"]):
        r = resumen(v.values())
        log(f"{k:40} {r['score']:5.1f} % +/- {1.96 * r['stderr']:.1f}  ({r['n']} questions, {r['tokens']:.0f} tokens each, "
            f"{r['blank']} with no answer, {r['cut']} cut)")
    for a, b in itertools.combinations(datos, 2):
        c = comparar(datos[a], datos[b])
        if a.rpartition(".")[2] != b.rpartition(".")[2] or not c["n"]:
            continue                      # con y sin razonamiento, u otro presupuesto: no se comparan
        log(f"  {a} vs {b}: only the first is right in {c['only_a']}, only the second in {c['only_b']} (of {c['n']}) -> "
            + (f"different (p = {c['p']:.3f})" if c["p"] < 0.05 else f"no clear difference (p = {c['p']:.2f})"))


def correr(srv, preguntas, ruta, razonar, presupuesto, paralelo, log=medir.log, avance=lambda **_: None):
    """Contesta las que faltan, de a 'paralelo'. Guarda cada una apenas llega. Devuelve cuantas fallaron."""
    ids = {p["id"] for p in preguntas}
    hechas = {k: r for k, r in leer_respuestas(ruta).items() if k in ids}
    faltan = [p for p in preguntas if p["id"] not in hechas]
    if hechas:
        log(f"Already answered: {len(hechas)}; {len(faltan)} left")
    fallos, seguidos, t0, nuevas = 0, 0, time.monotonic(), 0
    cortada = Path(ruta).exists() and not Path(ruta).read_bytes()[-1:] in (b"", b"\n")     # la cerraron a la mitad de una linea
    with open(ruta, "a", encoding="utf-8", newline="\n") as f, ThreadPoolExecutor(paralelo) as pool:
        if cortada:
            f.write("\n")
        pedidos = [pool.submit(preguntar, srv, p, razonar, presupuesto) for p in faltan]
        try:
            for ped in as_completed(pedidos):
                if ped.cancelled():
                    continue
                try:
                    r = ped.result()
                except Exception as e:   # noqa: BLE001 - queda pendiente para la proxima vez
                    fallos, seguidos = fallos + 1, seguidos + 1
                    medir.aviso(f"A question failed and is left pending: {e}")
                    if seguidos >= paralelo:
                        medir.error("Too many failures in a row: stopping.")
                        for x in pedidos:
                            x.cancel()
                    continue
                seguidos, nuevas = 0, nuevas + 1
                hechas[r["id"]] = r
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                f.flush()
                s, seg = resumen(hechas.values()), time.monotonic() - t0
                resta = round(seg / nuevas * (len(faltan) - nuevas))
                avance(done=len(hechas), questions=len(preguntas), score=round(s["score"], 1),
                       margin=round(1.96 * s["stderr"], 1), seconds_left=resta)
                if nuevas % 25 == 0 or nuevas == len(faltan):
                    log(f"{len(hechas)}/{len(preguntas)}  {s['score']:.1f} % +/- {1.96 * s['stderr']:.1f}  "
                        f"{s['tokens']:.0f} tokens each, {s['blank']} blank, {s['cut']} cut  ~{resta / 60:.0f} min left")
        except BaseException:             # Ctrl+C: descarta lo que no empezo y corta el servidor, para no esperar respuestas
            for x in pedidos:
                x.cancel()
            srv.detener()
            raise
    return fallos


def args_servidor(gguf, extra, razonar, presupuesto, paralelo):
    por_pedido = PREGUNTA + (presupuesto + RESPUESTA if razonar else SIN_RAZONAR)
    a = ["-m", str(gguf), "-ngl", "99", "-fa", "on", "-c", str(paralelo * por_pedido), "-np", str(paralelo), "-kvu", "--jinja",
         "--reasoning-format", "deepseek", "--reasoning", "on" if razonar else "off"]
    if razonar:
        a += ["--reasoning-budget", str(presupuesto), "--reasoning-budget-message", CORTE]
    return a + cal.args_modelo(extra)


def vram_libre_mib():
    """La VRAM libre de la GPU NVIDIA mas ocupada, o None si no se sabe."""
    v = [medir._num(x.strip()) for x in medir.correr(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]).splitlines() if x.strip()]
    v = [x for x in v if x is not None]
    return min(v) if v else None


def arrancar(crear, paralelo, log=medir.log, libre=vram_libre_mib):
    """Levanta el servidor. Contestar varias a la vez pide mas contexto: si no entra en la VRAM, prueba con la mitad.

    En Windows el driver puede no fallar y pasar lo que sobra a la RAM, muy lento: por eso tambien mira la VRAM libre."""
    while True:
        srv = crear(paralelo)
        try:
            seg = srv.iniciar()
            queda = libre()
            if paralelo == 1 or queda is None or queda >= VRAM_MIN_LIBRE:
                log(f"Model loaded in {seg:.0f} s; {paralelo} question{'s' if paralelo > 1 else ''} at a time")
                return srv, paralelo
            motivo = f"only {queda:.0f} MiB of VRAM free"
        except sb.ErrorServidor as e:
            if paralelo == 1:
                srv.detener()
                raise
            motivo = str(e)
        except BaseException:
            srv.detener()
            raise
        srv.detener()
        log(f"With {paralelo} questions at a time: {motivo}; trying {paralelo // 2}")
        paralelo //= 2


def fila_calidad(m, visible, cuant, r, presupuesto, build):
    """La fila de data/quality.json."""
    return {"id": f"{m['repo']}:mmlu_pro", "model": visible, "quant": cuant, "repo": m["repo"], "test": "mmlu_pro",
            "score": round(r["score"], 4), "stderr": round(r["stderr"], 4), "unit": "%", "tasks": r["n"], "build": build,
            "date": dt.date.today().isoformat(), "args": " ".join(cal.args_modelo(m["extra"])), "budget": presupuesto,
            "tokens": round(r["tokens"]), "blank": r["blank"], "cut": r["cut"]}


def medir_modelos(modelos, preguntas, salida, exe, razonar=True, presupuesto=PRESUPUESTO, paralelo=PARALELO, args_gpu=(),
                  datos=None, log=medir.log, evento=lambda *_, **__: None):
    """Mide los modelos (dicts de models.txt). Devuelve (medidos, fallos).

    Con 'datos' guarda en data/quality.json, pero solo lo comparable: razonando, con el presupuesto normal y al
    menos la muestra de siempre. Un resultado con mas preguntas nunca se reemplaza por uno con menos."""
    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    guardar = datos is not None and razonar and presupuesto == PRESUPUESTO and len(preguntas) >= MUESTRA
    if datos is not None and not guardar:
        log(f"A trial: only saved in {salida} (data/ needs reasoning on, a budget of {PRESUPUESTO} and {MUESTRA} questions or more)")
    build, ok, fallos = sb.version_server(exe), 0, 0
    for i, m in enumerate(modelos):
        nombre, visible = m["nombre"], medir.NOMBRE_VISIBLE.get(m["nombre"], m["nombre"])
        print()
        log(f"===================== MMLU-Pro: {visible} =====================")
        info = {"index": i + 1, "total": len(modelos), "name": nombre, "visible": visible}
        evento("mmlu", **info, done=0, questions=len(preguntas))
        gguf = cal.ruta_gguf(m["repo"])
        base = f"{nombre}.{f'think{presupuesto}' if razonar else 'nothink'}"
        ruta, registro = salida / f"{base}.jsonl", salida / f"{base}.server.log"
        ids = {p["id"] for p in preguntas}
        fallidas, srv = 0, None
        try:
            if m["gpus_min"] > 1 or not gguf:
                raise sb.ErrorServidor("needs 2 GPUs: not supported in this test" if gguf else "the model is not downloaded")
            if ids - leer_respuestas(ruta).keys():
                srv, par = arrancar(lambda n: sb.Servidor(exe, args_servidor(gguf, m["extra"], razonar, presupuesto, n) + list(args_gpu),
                                                          registro), paralelo, log)
                fallidas = correr(srv, preguntas, ruta, razonar, presupuesto, par, log, lambda **k: evento("mmlu", **info, **k))
        except (sb.ErrorServidor, OSError) as e:
            medir.error(f"{visible}: {e}" + (f"; see {registro}" if registro.exists() else ""))
            evento("mmlu_fail", name=nombre, visible=visible, reason=str(e))
            fallos += 1
            continue
        finally:
            if srv:
                srv.detener()
        r = resumen([x for k, x in leer_respuestas(ruta).items() if k in ids])
        if fallidas or not r or r["n"] < len(ids):
            medir.aviso(f"{visible}: {(r or {'n': 0})['n']} of {len(ids)} questions answered. Run it again to finish; nothing is saved in data/ yet.")
            evento("mmlu_fail", name=nombre, visible=visible, reason="incomplete")
            fallos += 1
            continue
        ok += 1
        log(f"{visible}: {r['score']:.1f} % +/- {1.96 * r['stderr']:.1f} on MMLU-Pro ({r['n']} questions)")
        evento("mmlu_result", name=nombre, visible=visible, score=round(r["score"], 1), margin=round(1.96 * r["stderr"], 1), questions=r["n"])
        if guardar:
            archivo = Path(datos) / "quality.json"
            doc = cal.leer_calidad(archivo)
            fila = fila_calidad(m, visible, medir.cuantizacion(gguf.name, m["repo"]), r, presupuesto, build)
            if any(x["id"] == fila["id"] and x.get("tasks", 0) > fila["tasks"] for x in doc["results"]):
                log("data/quality.json already has a result with more questions: it is kept.")
                continue
            archivo.write_text(cal.volcar_calidad(cal.sumar_resultado(doc, fila)), encoding="utf-8", newline="\n")
            medir.actualizar_indice(Path(datos), False)
    return ok, fallos


def preparar(ruta=PREGUNTAS, n=MUESTRA, log=medir.log):
    """Las preguntas a usar (0 = todas); las baja si faltan."""
    if not Path(ruta).exists():
        log("The MMLU-Pro questions are downloaded once (about 9 MB; it takes some minutes because Hugging Face limits the pace).")
        descargar(ruta, log=log)
    todas = leer_preguntas(ruta)
    return elegir(todas, n or len(todas))


def main(argv=None):
    for flujo in (sys.stdout, sys.stderr):
        try:
            flujo.reconfigure(errors="replace", line_buffering=True)
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("Examples:")[1])
    ap.add_argument("--only", default="", help="comma-separated models from models.txt (they must be downloaded)")
    ap.add_argument("--models", default=str(RAIZ / "models.txt"), help="file with the model list")
    ap.add_argument("--n", type=int, default=MUESTRA, help=f"questions in the fixed sample (default: {MUESTRA})")
    ap.add_argument("--full", action="store_true", help=f"all {TOTAL} questions: it can take days")
    ap.add_argument("--reasoning", choices=("on", "off"), default="on", help="let the model reason before answering (default: on)")
    ap.add_argument("--budget", type=int, default=PRESUPUESTO, help=f"reasoning tokens per question (default: {PRESUPUESTO})")
    ap.add_argument("--parallel", type=int, default=PARALELO, help=f"questions at the same time; fewer if they don't fit in VRAM (default: {PARALELO})")
    ap.add_argument("--questions", default=str(PREGUNTAS), help="file with the questions")
    ap.add_argument("--out", default=str(SALIDA), help="folder for the answers")
    ap.add_argument("--data", default=str(RAIZ / "data"), help="data folder (default: the repo's data/)")
    ap.add_argument("--no-save", action="store_true", help="measures without touching data/")
    ap.add_argument("--bench", default="", help="path to llama-bench, used to find llama-server")
    ap.add_argument("--download", action="store_true", help="download the questions and exit")
    ap.add_argument("--compare", action="store_true", help="show the results and compare the models, and exit")
    ap.add_argument("--wait", action="store_true", help="if another measurement is running, wait for it to finish")
    a = ap.parse_args(argv)
    if a.compare:
        mostrar_comparacion(a.out)
        return 0
    if a.download:
        descargar(a.questions)
        return 0
    if a.n < 1 or a.parallel < 1 or a.budget < 1:
        medir.error("--n, --parallel and --budget must be 1 or more.")
        return 1
    lista = {m["nombre"]: m for m in medir.leer_modelos(a.models)}
    pedidos = [x.strip() for x in a.only.split(",") if x.strip()]
    malos = [p for p in pedidos if p not in lista or not cal.ruta_gguf(lista[p]["repo"])]
    if not pedidos or malos:
        medir.error(f"Not in the list or not downloaded: {', '.join(malos)}" if malos else "Choose the models with --only.")
        return 1
    exe = sb.buscar_server(medir.buscar_bench(a.bench or None))
    if not exe:
        medir.error("llama-server was not found: pass --bench or set LLAMA_SERVER.")
        return 1
    candado = rl.tomar_o_esperar({"source": "mmlu_pro", "models": pedidos}, a.wait, medir.log)
    if not candado:
        medir.error("Another measurement is running; use --wait to wait for it.")
        return 3
    try:
        preguntas = preparar(a.questions, 0 if a.full else a.n)
        medir.log(f"MMLU-Pro: {len(preguntas)} questions, " + ", ".join(f"{c} {n}" for c, n in Counter(p["category"] for p in preguntas).most_common()))
        _, fallos = medir_modelos([lista[p] for p in pedidos], preguntas, a.out, exe, a.reasoning == "on", a.budget, a.parallel,
                                  datos=None if a.no_save else a.data)
    except KeyboardInterrupt:
        medir.aviso("Interrupted: what was answered is kept. Run the same command to continue.")
        return 130
    except RuntimeError as e:
        medir.error(str(e))
        return 1
    finally:
        candado.soltar()
    print()
    mostrar_comparacion(a.out)
    return 2 if fallos else 0


if __name__ == "__main__":
    sys.exit(main())
