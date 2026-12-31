#!/usr/bin/env python3
"""Local LLM Bench - answer quality of each model and quantization (llama-perplexity).

Speed is measured per machine (tools/measure.py). Quality does not depend on the
machine, only on the model and its quantization, so it is measured once and saved
in data/quality.json. It runs llama.cpp's llama-perplexity with the standard tests
used by the llama.cpp community:

  hellaswag   common sense: pick how a situation continues (400 fixed tasks)
  winogrande  what an ambiguous pronoun refers to (1267 tasks)
  mmlu        general knowledge in 57 subjects (1548 questions, validation set)
  arc         hard science questions (ARC-Challenge, 299 questions)
  ppl         perplexity on wikitext-2 (lower is better; only comparable between
              quantizations of the same model, because each model has its own tokenizer)

They are multiple-choice tests scored with the model's probabilities, designed for
base models: for instruct or thinking models they are a general indicator, and they
are most useful to compare quantizations of the same model.

The test files are downloaded the first time to results/datasets/ (about 13.5 MB) and
checked with SHA256. The model is loaded from the Hugging Face cache with -m: with -hf,
llama-perplexity can hang waiting for the network.

Examples:
  python tools/quality.py --list                          # models and what is already measured
  python tools/quality.py --only qwen2.5-coder-7b-q4
  python tools/quality.py                                 # every downloaded model not measured yet
  python tools/quality.py --tests mmlu,arc --force        # measure again

Only uses the Python 3.8+ standard library.
"""
import argparse
import datetime as dt
import hashlib
import json
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
sys.path.insert(0, str(AQUI))
import build_index as gi  # noqa: E402
import measure as medir  # noqa: E402
import server_bench as sb  # noqa: E402

BASE_URL_HF = "https://huggingface.co/datasets"
DATASETS = {
    "hellaswag_val_full.txt": ("https://raw.githubusercontent.com/klosax/hellaswag_text_data/main/hellaswag_val_full.txt",
                               "d572539320eb2050e858ca34b495bbe2103e3b3f1391a9c3bcdf215b0bb93bd1"),
    "winogrande-debiased-eval.csv": (f"{BASE_URL_HF}/ikawrakow/winogrande-eval-for-llama.cpp/resolve/main/winogrande-debiased-eval.csv",
                                     "6726173ef65ffdc4abb0d28b755375d288ffb3eb41633bd833288c411c8ebf7c"),
    "mmlu-validation.bin": (f"{BASE_URL_HF}/ikawrakow/validation-datasets-for-llama.cpp/resolve/main/mmlu-validation.bin",
                            "470af3a74eccacfaf6f43b08aabf510f61e6c92fe20d17241ded934151e225fa"),
    "arc-challenge-validation.bin": (f"{BASE_URL_HF}/ikawrakow/validation-datasets-for-llama.cpp/resolve/main/arc-challenge-validation.bin",
                                     "19af3dbe27d9bb301a939cebbda1b0e4c6b3c43a4a724ae99fed27fba88edc22"),
    "wikitext-2-raw-v1.zip": (f"{BASE_URL_HF}/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip",
                              "ef7edb566e3e2b2d31b29c1fdb0c89a4cc683597484c3dc2517919c615435a11"),
}
HELLASWAG_TAREAS = 400
PPL_CHUNKS = 144        # multiplo de los 4 fragmentos por pasada (2048 / 512)
# Prueba -> (argumentos de llama-perplexity, unidad, archivo)
PRUEBAS = {
    "hellaswag": (["--hellaswag", "--hellaswag-tasks", str(HELLASWAG_TAREAS), "-c", "2048", "-np", "8", "-kvu"], "%",
                  "hellaswag_val_full.txt", "-f"),
    "winogrande": (["--winogrande", "-c", "2048", "-np", "8", "-kvu"], "%", "winogrande-debiased-eval.csv", "-f"),
    "mmlu": (["--multiple-choice", "-c", "2048", "-np", "8", "-kvu"], "%", "mmlu-validation.bin", "-bf"),
    "arc": (["--multiple-choice", "-c", "2048", "-np", "8", "-kvu"], "%", "arc-challenge-validation.bin", "-bf"),
    "ppl": (["-c", "512", "--chunks", str(PPL_CHUNKS)], "ppl", "wikitext-2-raw/wiki.test.raw", "-f"),
}
PPL_NO_FIABLE = 1000    # con texto plano, algunos modelos de chat contestan en su formato (ej. Gemma-4-26B-A4B)
NOTA_NO_FIABLE = ("Con texto plano contesta con su formato de chat, así que estas pruebas no lo pueden medir "
                  "(su perplejidad dio más de 1000).")
# llama.cpp corta las pruebas de opciones en los modelos con embeddings n-gram por capa (ej. Qwen4-35B-A3B)
ERROR_SIN_SOPORTE = "do not support tokens shared by multiple sequences"
NOTA_SIN_SOPORTE = "llama.cpp todavía no puede correr esta prueba con la arquitectura de este modelo."
SIN_AVANCE_S = 180      # sin salida nueva durante este tiempo: se corta (llama-perplexity a veces se cuelga)
MAX_S = 3600


# ----------------------------------------------------------------- datos de prueba
def _sha256(ruta):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def preparar_datos(carpeta, log=medir.log):
    """Descarga (una vez) y verifica los archivos de prueba. Devuelve la carpeta."""
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    for nombre, (url, sha) in DATASETS.items():
        ruta = carpeta / nombre
        if ruta.exists() and _sha256(ruta) == sha:
            continue
        log(f"Downloading {url}")
        r = subprocess.run(["curl", "-L", "-sS", "--retry", "5", "-o", str(ruta), url]
                           + (["--ssl-revoke-best-effort"] if sys.platform == "win32" else []))
        if r.returncode != 0 or not ruta.exists():
            raise RuntimeError(f"Download of {nombre} failed")
        if _sha256(ruta) != sha:
            ruta.unlink()
            raise RuntimeError(f"{nombre} does not match its SHA256")
    texto = carpeta / "wikitext-2-raw" / "wiki.test.raw"
    if not texto.exists():
        with zipfile.ZipFile(carpeta / "wikitext-2-raw-v1.zip") as z:
            z.extractall(carpeta)
    return carpeta


# ----------------------------------------------------------------- modelos
def ruta_gguf(repo_cuant, cache=None):
    """El GGUF del modelo en la cache de Hugging Face (la primera parte si esta dividido), o None."""
    repo, _, cuant = repo_cuant.partition(":")
    d = (cache or medir.dir_cache_hf()) / ("models--" + repo.replace("/", "--")) / "snapshots"
    if not d.is_dir():
        return None
    cands = [g for g in d.rglob("*.gguf") if "mmproj" not in g.name.lower() and cuant.lower() in g.name.lower()]
    def parte(g):
        m = re.search(r"-(\d+)-of-\d+\.gguf$", g.name)
        return int(m.group(1)) if m else 1
    cands = [g for g in cands if parte(g) == 1]
    return sorted(cands, key=lambda g: len(str(g)))[0] if cands else None


def args_modelo(extra):
    """Flags de models.txt que aplican a llama-perplexity (las de llama-server que no, se quitan)."""
    return [x for x in (extra or "").split() if x and x not in ("-", "--no-mmproj", "--jinja")]


# ----------------------------------------------------------------- lectura de resultados
def leer_resultado(prueba, salida, errores):
    """(puntaje, error estandar, tareas) a partir de la salida de llama-perplexity, o None."""
    if prueba == "hellaswag":
        filas = re.findall(r"^(\d+)\t([\d.]+)%\t\[([\d.]+)%, ([\d.]+)%\]", salida, re.M)
        if not filas:
            return None
        n, p, lo, hi = filas[-1]
        return float(p), round((float(hi) - float(lo)) / 2 / 1.96, 4), int(n)   # intervalo del 95 % -> error estandar
    if prueba == "winogrande":
        m = re.search(r"Final Winogrande score\((\d+) tasks\): ([\d.]+) \+/- ([\d.]+)", errores)
        return (float(m.group(2)), float(m.group(3)), int(m.group(1))) if m else None
    if prueba in ("mmlu", "arc"):
        m = re.search(r"Final result: ([\d.]+) \+/- ([\d.]+)", errores)
        filas = re.findall(r"^(\d+)\t[\d.]+\s*$", salida, re.M)
        return (float(m.group(1)), float(m.group(2)), int(filas[-1]) if filas else None) if m else None
    if prueba == "ppl":
        m = re.search(r"Final estimate: PPL = ([\d.]+) \+/- ([\d.]+)", errores)
        return (float(m.group(1)), float(m.group(2)), PPL_CHUNKS) if m else None
    return None


def correr(cmd, ruta_out, ruta_err):
    """Corre llama-perplexity con salida a archivos. Lo corta si deja de avanzar. Devuelve (codigo, motivo)."""
    with open(ruta_out, "w", encoding="utf-8") as o, open(ruta_err, "w", encoding="utf-8") as e:
        p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=o, stderr=e)
        t0 = ultimo = time.time()
        tam = -1
        while p.poll() is None:
            time.sleep(2)
            nuevo = ruta_out.stat().st_size + ruta_err.stat().st_size
            if nuevo != tam:
                tam, ultimo = nuevo, time.time()
            if time.time() - ultimo > SIN_AVANCE_S or time.time() - t0 > MAX_S:
                p.kill()
                p.wait()
                return -1, "stalled" if time.time() - t0 <= MAX_S else "timeout"
        return p.returncode, ""


# ----------------------------------------------------------------- data/quality.json
def leer_calidad(ruta):
    if not Path(ruta).exists():
        return {"schema_version": gi.VERSION, "results": []}
    return json.loads(Path(ruta).read_text(encoding="utf-8-sig"))


def volcar_calidad(doc):
    filas = ",\n".join("  " + json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in doc["results"])
    return '{\n "schema_version": %d,\n "results": [\n%s\n ]\n}\n' % (doc["schema_version"], filas) if filas else \
        '{\n "schema_version": %d,\n "results": []\n}\n' % doc["schema_version"]


def sumar_resultado(doc, fila):
    """Agrega o reemplaza el resultado de (repo:cuant, prueba): la calidad no cambia entre corridas."""
    doc["results"] = [r for r in doc["results"] if r["id"] != fila["id"]] + [fila]
    return doc


def marcar_no_fiables(doc):
    """Si la perplejidad de un modelo es absurda, sus resultados no miden su calidad: se marcan con una nota.

    Pasa con modelos tan entrenados en su formato de chat que, ante texto plano, contestan con ese formato;
    estas pruebas comparan como continua el texto, asi que los porcentajes tambien salen cerca del azar."""
    rotos = {r["repo"] for r in doc["results"] if r["test"] == "ppl" and (r["score"] or 0) > PPL_NO_FIABLE}
    for r in doc["results"]:
        if r["score"] is None:               # no se pudo medir: la marca y su motivo quedan
            continue
        if r["test"] == "mmlu_pro":          # contesta en su formato de chat (tools/mmlu_pro.py): esto no le afecta
            continue
        if r["repo"] in rotos:
            r["unreliable"], r["note"] = True, NOTA_NO_FIABLE
        else:
            r.pop("unreliable", None)
            r.pop("note", None)
    return sorted(rotos)


def main():
    for flujo in (sys.stdout, sys.stderr):
        try:
            flujo.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("Examples:")[1])
    ap.add_argument("--only", default="", help="comma-separated models from models.txt (default: every downloaded one)")
    ap.add_argument("--models", default=str(RAIZ / "models.txt"), help="file with the model list")
    ap.add_argument("--tests", default=",".join(PRUEBAS), help="comma-separated tests (default: all)")
    ap.add_argument("--force", action="store_true", help="measure again what is already in data/quality.json")
    ap.add_argument("--perplexity", default="", help="path to llama-perplexity (default: next to llama-bench)")
    ap.add_argument("--bench", default="", help="path to llama-bench, used to find llama-perplexity")
    ap.add_argument("--data", default=str(RAIZ / "data"), help="data folder (default: the repo's data/)")
    ap.add_argument("--no-save", action="store_true", help="measures without touching data/")
    ap.add_argument("--list", action="store_true", help="shows the models and what is measured, and exits")
    a = ap.parse_args()

    pruebas = [x.strip() for x in a.tests.split(",") if x.strip()]
    for x in pruebas:
        if x not in PRUEBAS:
            medir.error(f"Unknown test: {x} (valid: {', '.join(PRUEBAS)})")
            return 1
    exe = a.perplexity
    if not exe:
        bench = medir.buscar_bench(a.bench or None)
        nombre = "llama-perplexity.exe" if sys.platform == "win32" else "llama-perplexity"
        exe = str(Path(bench).with_name(nombre)) if bench else ""
    if not exe or not Path(exe).is_file():
        medir.error("llama-perplexity was not found: pass --perplexity or --bench.")
        return 1

    ruta_calidad = Path(a.data) / "quality.json"
    doc = leer_calidad(ruta_calidad)
    hechos = {r["id"] for r in doc["results"]}
    lista = medir.leer_modelos(a.models)
    if a.only:
        pedidos = [x.strip() for x in a.only.split(",") if x.strip()]
        for p in pedidos:
            if p not in [m["nombre"] for m in lista]:
                medir.aviso(f"'{p}' is not in {a.models}; ignored.")
        lista = [m for m in lista if m["nombre"] in pedidos]
    else:
        lista = [m for m in lista if ruta_gguf(m["repo"])]

    medir.log(f"llama-perplexity: {exe}")
    medir.log(f"Tests: {', '.join(pruebas)}")
    for m in lista:
        listos = [p for p in pruebas if f"{m['repo']}:{p}" in hechos]
        medir.log(f"  {m['nombre']:28} {'downloaded' if ruta_gguf(m['repo']) else 'not downloaded':15} "
                  f"measured: {', '.join(listos) or '-'}")
    if a.list:
        return 0
    if not lista:
        medir.error("No models to measure (download them first, e.g. with measure.py).")
        return 1

    datos = preparar_datos(RAIZ / "results" / "datasets")
    build = sb.version_server(exe)
    salida = RAIZ / "results" / "quality" / f"{dt.datetime.now():%Y%m%d_%H%M%S}"
    salida.mkdir(parents=True, exist_ok=True)
    ok = fallos = sin_soporte = 0
    for m in lista:
        pendientes = [p for p in pruebas if a.force or f"{m['repo']}:{p}" not in hechos]
        if not pendientes:
            continue
        print()
        medir.log(f"===================== {m['nombre']} =====================")
        if m["gpus_min"] > 1:
            medir.aviso(f"Needs {m['gpus_min']} GPUs: the quality tests run it like measure.py's 1gpu mode only. Skipped.")
            continue
        gguf = ruta_gguf(m["repo"])
        if not gguf:
            medir.aviso(f"{m['repo']} is not downloaded: run measure.py --only {m['nombre']} first. Skipped.")
            continue
        visible = medir.NOMBRE_VISIBLE.get(m["nombre"], m["nombre"])
        cuant = medir.cuantizacion(gguf.name, m["repo"])
        for p in pendientes:
            args, unidad, archivo, flag = PRUEBAS[p]
            cmd = [exe, "-m", str(gguf), "-ngl", "99", "-fa", "on", flag, str(datos / archivo)] + args + args_modelo(m["extra"])
            t0 = time.time()
            codigo, motivo = correr(cmd, salida / f"{m['nombre']}.{p}.out", salida / f"{m['nombre']}.{p}.err")
            res = leer_resultado(p, (salida / f"{m['nombre']}.{p}.out").read_text(encoding="utf-8", errors="replace"),
                                 (salida / f"{m['nombre']}.{p}.err").read_text(encoding="utf-8", errors="replace"))
            fila = {"id": f"{m['repo']}:{p}", "model": visible, "quant": cuant, "repo": m["repo"], "test": p, "score": None, "stderr": None,
                    "unit": unidad, "tasks": None, "build": build, "date": dt.date.today().isoformat(), "args": " ".join(args_modelo(m["extra"]))}
            if not res and ERROR_SIN_SOPORTE in (salida / f"{m['nombre']}.{p}.err").read_text(encoding="utf-8", errors="replace"):
                # Se anota sin puntaje, asi la pagina dice por que falta. Con --force se vuelve a probar (con otra version)
                medir.aviso(f"{p}: llama.cpp cannot run it with this model's architecture yet; noted without a score.")
                sumar_resultado(doc, dict(fila, unreliable=True, note=NOTA_SIN_SOPORTE))
                sin_soporte += 1
                if not a.no_save:
                    ruta_calidad.write_text(volcar_calidad(doc), encoding="utf-8", newline="\n")
                continue
            if codigo != 0 or not res:
                medir.error(f"{p} failed ({motivo or f'exit code {codigo}'}); see {salida / (m['nombre'] + '.' + p + '.err')}")
                fallos += 1
                continue
            puntaje, err, tareas = res
            medir.log(f"{p:11} {puntaje:.2f}{'' if unidad == 'ppl' else ' %'} +/- {err:.2f}  ({tareas} tasks, {time.time() - t0:.0f} s)")
            sumar_resultado(doc, dict(fila, score=round(puntaje, 4), stderr=round(err, 4), tasks=tareas))
            ok += 1
            if m["repo"] in marcar_no_fiables(doc):
                medir.aviso(f"{visible}: perplexity over {PPL_NO_FIABLE}; its results are marked as unreliable "
                            "(it answers plain text in its chat format).")
            if not a.no_save:
                ruta_calidad.write_text(volcar_calidad(doc), encoding="utf-8", newline="\n")
    print()
    if not a.no_save and (ok or sin_soporte):
        medir.actualizar_indice(Path(a.data), True)
    medir.log(f"Done: {ok} results, {fallos} failed" + (f", {sin_soporte} not supported by llama.cpp" if sin_soporte else "") + f". Logs in {salida}")
    return 0 if fallos == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
