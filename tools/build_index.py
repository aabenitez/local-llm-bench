#!/usr/bin/env python3
"""Validates the files in data/machines/ and builds data/index.json.

Each machine has its own file (data/machines/<id>.json) with its card and its
measurements, so several people can add machines without stepping on each other.
The page (index.html) reads a single file, data/index.json, which this script
builds by joining every machine.

Usage:
  python tools/build_index.py             # validates and writes the index
  python tools/build_index.py --check     # validates and fails if the index is out of date (CI)
  python tools/build_index.py --format    # also rewrites each machine file in the canonical format
  python tools/build_index.py --migrate   # converts machine files from format v1 (Spanish keys) to v2

If the jsonschema package is installed, it validates against data/schema.json.
Without it, it runs the basic checks (required fields, types, ids).
Only uses the Python 3.8+ standard library.
"""
import argparse
import json
import re
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
DATOS = RAIZ / "data"
ESQUEMA = RAIZ / "data" / "schema.json"
VERSION = 2

# Format v1 used Spanish keys. v2 uses the same structure with English keys.
V1_TOP = {"version_esquema": "schema_version", "equipo": "machine", "mediciones": "measurements"}
V1_MACHINE = {"nombre": "name", "corto": "short_name", "comando": "command", "notas": "notes"}
V1_HARDWARE = {"so": "os", "ram_canales": "ram_channels", "modo_gpu": "gpu_mode", "enlace_gpus": "gpu_link"}
V1_GPU = {"nombre": "name", "integrada": "integrated"}
V1_MEASUREMENT = {"equipo": "machine", "modo_gpu": "gpu_mode"}
V1_NVLINK = {"si": "yes", "no aplica": "n/a"}
V1_BACKEND = {"otro": "other"}


def _renombrar(d, mapa):
    return {mapa.get(k, k): v for k, v in d.items()} if isinstance(d, dict) else d


def es_v1(doc):
    return isinstance(doc, dict) and ("version_esquema" in doc or "equipo" in doc or "mediciones" in doc)


def migrar_v1(doc):
    """Converts a machine file from format v1 to v2. Returns a v2 document unchanged."""
    if not es_v1(doc):
        return doc
    out = _renombrar(doc, V1_TOP)
    out["schema_version"] = VERSION
    eq = _renombrar(out.get("machine"), V1_MACHINE)
    if isinstance(eq, dict) and isinstance(eq.get("hardware"), dict):
        hw = _renombrar(eq["hardware"], V1_HARDWARE)
        if isinstance(hw.get("gpus"), list):
            hw["gpus"] = [_renombrar(g, V1_GPU) for g in hw["gpus"]]
        if hw.get("backend") in V1_BACKEND:
            hw["backend"] = V1_BACKEND[hw["backend"]]
        eq["hardware"] = hw
    out["machine"] = eq
    meds = []
    for m in out.get("measurements") or []:
        m = _renombrar(m, V1_MEASUREMENT)
        if isinstance(m, dict) and m.get("nvlink") in V1_NVLINK:
            m["nvlink"] = V1_NVLINK[m["nvlink"]]
        meds.append(m)
    if "measurements" in out:
        out["measurements"] = meds
    # Key order of a v2 file
    orden = ("schema_version", "machine", "measurements")
    res = {k: out[k] for k in orden if k in out}
    res.update((k, v) for k, v in out.items() if k not in orden)
    return res


def _lista(filas):
    """Una fila por linea (diffs legibles)."""
    if not filas:
        return "[]"
    return "[\n" + ",\n".join("  " + json.dumps(m, ensure_ascii=False, separators=(",", ":")) for m in filas) + "\n ]"


def renombrar_equipo(doc, nuevo):
    """Copia del documento de un equipo con otro id: la ficha, el campo 'machine' de cada medicion y
    el prefijo '<id>:' de sus ids (lo usan measure.py, el bot de issues y la central cuando el id ya
    pertenece a otra PC, con otro uid)."""
    viejo = doc["machine"]["id"]
    out = dict(doc, machine=dict(doc["machine"], id=nuevo))

    def fila(m):
        m = dict(m, machine=nuevo)
        if str(m.get("id", "")).startswith(viejo + ":"):
            m["id"] = nuevo + m["id"][len(viejo):]
        return m
    out["measurements"] = [fila(m) for m in doc.get("measurements") or []]
    if doc.get("server_measurements"):
        out["server_measurements"] = [fila(m) for m in doc["server_measurements"]]
    return out


def volcar_equipo(doc):
    """Formato canonico: ficha con sangria y una medicion por linea. server_measurements solo si hay."""
    ficha = json.dumps(doc["machine"], ensure_ascii=False, indent=1).replace("\n", "\n ")
    txt = '{\n "schema_version": %d,\n "machine": %s,\n "measurements": %s' % (
        doc["schema_version"], ficha, _lista(doc["measurements"]))
    if doc.get("server_measurements"):
        txt += ',\n "server_measurements": %s' % _lista(doc["server_measurements"])
    return txt + "\n}\n"


def volcar_indice(ind):
    equipos = json.dumps(ind["machines"], ensure_ascii=False, indent=1).replace("\n", "\n ")
    return ('{\n "schema_version": %d,\n "notice": %s,\n "machines": %s,\n "measurements": %s,\n'
            ' "server_measurements": %s,\n "quality": %s,\n "published": %s\n}\n'
            % (ind["schema_version"], json.dumps(ind["notice"], ensure_ascii=False), equipos,
               _lista(ind["measurements"]), _lista(ind["server_measurements"]), _lista(ind.get("quality", [])),
               _lista(ind.get("published", []))))


PRUEBAS_CALIDAD = ("hellaswag", "winogrande", "mmlu", "arc", "ppl", "mmlu_pro")     # mmlu_pro: tools/mmlu_pro.py


def cargar_calidad(ruta, errores):
    """data/quality.json (tools/quality.py): calidad por modelo y cuantizacion. Opcional."""
    if not ruta.exists():
        return []
    donde = ruta.name
    try:
        doc = json.loads(ruta.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as e:
        errores.append(f"{donde}: invalid JSON ({e})")
        return []
    if doc.get("schema_version") != VERSION or not isinstance(doc.get("results"), list):
        errores.append(f"{donde}: needs schema_version {VERSION} and a 'results' list")
        return []
    ids = set()
    for i, r in enumerate(doc["results"]):
        w = f"{donde}, result {i + 1}"
        for c in ("id", "model", "quant", "repo", "test", "score", "unit", "date"):
            if c not in r:
                errores.append(f"{w}: '{c}' is missing")
        if r.get("test") not in PRUEBAS_CALIDAD:
            errores.append(f"{w}: test must be one of {', '.join(PRUEBAS_CALIDAD)}")
        if r.get("unit") not in ("%", "ppl"):
            errores.append(f"{w}: unit must be '%' or 'ppl'")
        for c in ("score", "stderr", "tasks", "budget", "tokens", "blank", "cut"):
            if r.get(c) is not None and (isinstance(r[c], bool) or not isinstance(r[c], (int, float))):
                errores.append(f"{w}: '{c}' must be a number")
        if "score" in r and r["score"] is None and not (r.get("unreliable") and r.get("note")):
            errores.append(f"{w}: a result without a score needs 'unreliable' and a 'note' with the reason")
        if r.get("id") in ids:
            errores.append(f"{w}: duplicate id {r.get('id')}")
        ids.add(r.get("id"))
    return doc["results"]


# Scores that each maker publishes for its own model (data/published.json). They are not measured
# here: the page shows them apart, with the benchmark name as published and its source.
PRUEBAS_PUBLICADAS = ("mmlu_pro", "gpqa", "lcb", "aime", "ifeval", "swe_verified")


def cargar_publicados(ruta, errores):
    """data/published.json: one row per model and benchmark, with its source. Optional."""
    if not ruta.exists():
        return []
    donde = ruta.name
    try:
        doc = json.loads(ruta.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as e:
        errores.append(f"{donde}: invalid JSON ({e})")
        return []
    if doc.get("schema_version") != VERSION or not isinstance(doc.get("results"), list):
        errores.append(f"{donde}: needs schema_version {VERSION} and a 'results' list")
        return []
    vistos = set()
    for i, r in enumerate(doc["results"]):
        w = f"{donde}, result {i + 1}"
        if not isinstance(r, dict):
            errores.append(f"{w}: must be an object")
            continue
        for c in ("model", "benchmark", "score", "label", "source", "retrieved"):
            if c not in r:
                errores.append(f"{w}: '{c}' is missing")
        if r.get("benchmark") not in PRUEBAS_PUBLICADAS:
            errores.append(f"{w}: benchmark must be one of {', '.join(PRUEBAS_PUBLICADAS)}")
        s = r.get("score")
        if isinstance(s, bool) or not isinstance(s, (int, float)) or not 0 <= s <= 100:
            errores.append(f"{w}: 'score' must be a percentage between 0 and 100")
        if not str(r.get("source", "")).startswith("https://"):
            errores.append(f"{w}: 'source' must be an https:// link")
        if not re.match(r"^\d{4}-\d{2}-\d{2}$", str(r.get("retrieved", ""))):
            errores.append(f"{w}: 'retrieved' must be a date (YYYY-MM-DD)")
        clave = (r.get("model"), r.get("benchmark"))
        if clave in vistos:
            errores.append(f"{w}: {clave[0]} already has a '{clave[1]}' score")
        vistos.add(clave)
    return doc["results"]


def validar_basico(doc, errores, donde):
    def tipo(v, tipos, campo, w):
        if isinstance(v, bool) or not isinstance(v, tipos):
            errores.append(f"{w}: '{campo}' has an invalid type ({type(v).__name__})")
    if doc.get("schema_version") != VERSION:
        errores.append(f"{donde}: schema_version must be {VERSION}")
    eq = doc.get("machine")
    if not isinstance(eq, dict):
        errores.append(f"{donde}: the 'machine' object is missing")
        return
    for c in ("id", "name", "chips", "command", "notes"):
        if c not in eq:
            errores.append(f"{donde}: the machine card is missing '{c}'")
    for c in ("chips", "notes"):
        if c in eq and not (isinstance(eq[c], list) and all(isinstance(x, str) for x in eq[c])):
            errores.append(f"{donde}: '{c}' must be a list of strings")
    if "uid" in eq and not re.match(r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$",
                                    str(eq["uid"])):
        errores.append(f"{donde}: 'uid' must be a random UUID4 in lowercase (tools/machine_uid.py)")
    meds = doc.get("measurements")
    if not isinstance(meds, list):
        errores.append(f"{donde}: 'measurements' must be a list")
        return
    for i, m in enumerate(meds):
        w = f"{donde}, measurement {i + 1}"
        for c in ("id", "machine", "model", "quant", "flash_attn", "depth", "run", "pp_tps", "tg_tps", "date"):
            if c not in m:
                errores.append(f"{w}: '{c}' is missing")
        if m.get("flash_attn") not in ("on", "off"):
            errores.append(f"{w}: flash_attn must be 'on' or 'off'")
        for c in ("depth", "run"):
            if c in m:
                tipo(m[c], int, c, w)
        for c in ("pp_tps", "tg_tps", "pp_sd", "tg_sd", "size_gib", "params_b", "vram_gib", "pp_power_w", "tg_power_w", "temp_max_c"):
            if m.get(c) is not None:
                tipo(m[c], (int, float), c, w)
        if m.get("ctx_train") is not None:
            tipo(m["ctx_train"], int, "ctx_train", w)
        if m.get("test") is not None and m.get("test") != "kv":
            errores.append(f"{w}: 'test' must be 'kv'")
        for c in ("thermal_throttle_pct", "power_cap_pct"):
            if m.get(c) is not None:
                tipo(m[c], int, c, w)
                if isinstance(m[c], int) and not 0 <= m[c] <= 100:
                    errores.append(f"{w}: '{c}' must be between 0 and 100")
    srv = doc.get("server_measurements", [])
    if not isinstance(srv, list):
        errores.append(f"{donde}: 'server_measurements' must be a list")
        return
    for i, m in enumerate(srv):
        w = f"{donde}, server measurement {i + 1}"
        for c in ("id", "machine", "model", "test", "run", "date"):
            if c not in m:
                errores.append(f"{w}: '{c}' is missing")
        if m.get("test") not in ("load", "ttft", "concurrency", "speculative"):
            errores.append(f"{w}: test must be 'load', 'ttft', 'concurrency' or 'speculative'")
        if m.get("test") == "speculative":
            if m.get("spec") not in ("none", "ngram", "draft"):
                errores.append(f"{w}: spec must be 'none', 'ngram' or 'draft'")
            if m.get("prompt_kind") not in ("code", "edit", "chat"):
                errores.append(f"{w}: prompt_kind must be 'code', 'edit' or 'chat'")
        for c in ("run", "prompt_tokens", "gen_tokens", "users"):
            if c in m:
                tipo(m[c], int, c, w)
        for c in ("load_s", "ttft_ms", "ttft_sd", "pp_tps", "total_tps", "user_tps", "tg_tps", "accept_pct"):
            if m.get(c) is not None:
                tipo(m[c], (int, float), c, w)


def cargar(errores, migrar=False):
    """Reads and validates every machine file. With migrar, v1 files are converted in memory
    (and listed in the third value); without it, a v1 file is an error."""
    try:
        import jsonschema  # opcional
        esquema = json.loads(ESQUEMA.read_text(encoding="utf-8"))
        validador = jsonschema.Draft202012Validator(esquema)
    except ImportError:
        validador = None
    docs = []
    migrados = []
    ids_med = {}
    for ruta in sorted(EQUIPOS.glob("*.json")):
        donde = f"machines/{ruta.name}"
        try:
            doc = json.loads(ruta.read_text(encoding="utf-8-sig"))
        except json.JSONDecodeError as e:
            errores.append(f"{donde}: invalid JSON ({e})")
            continue
        if es_v1(doc):
            if not migrar:
                errores.append(f"{donde}: uses format v1 (Spanish keys). Run: python tools/build_index.py --migrate")
                continue
            doc = migrar_v1(doc)
            migrados.append(ruta)
        if validador:
            for e in validador.iter_errors(doc):
                camino = "/".join(str(p) for p in e.absolute_path) or "(root)"
                errores.append(f"{donde}: {camino}: {e.message}")
        else:
            validar_basico(doc, errores, donde)
        eq = doc.get("machine") or {}
        if eq.get("id") != ruta.stem:
            errores.append(f"{donde}: machine.id ('{eq.get('id')}') must match the file name")
        srv = doc.get("server_measurements") if isinstance(doc.get("server_measurements"), list) else []
        for m in (doc.get("measurements") or []) + srv:
            if not isinstance(m, dict):
                continue
            if m.get("machine") != eq.get("id"):
                errores.append(f"{donde}: measurement {m.get('id')} says machine '{m.get('machine')}'")
            if m.get("id") in ids_med:
                errores.append(f"{donde}: duplicate measurement id {m.get('id')} (also in {ids_med[m.get('id')]})")
            ids_med[m.get("id")] = donde
        docs.append((ruta, doc))
    return docs, validador is not None, migrados


def armar_indice(docs, calidad=(), publicados=()):
    # Orden: por la fecha de la primera medicion (el primero es la base de la comparacion)
    def clave(d):
        fechas = [m.get("date", "9999") for m in d["measurements"] + d.get("server_measurements", [])] or ["9999"]
        return (min(fechas), d["machine"]["id"])
    ordenados = sorted((d for _, d in docs), key=clave)
    return {
        "schema_version": VERSION,
        "notice": "Generated by tools/build_index.py from data/machines/. Do not edit by hand.",
        "machines": [d["machine"] for d in ordenados],
        "measurements": [m for d in ordenados for m in d["measurements"]],
        "server_measurements": [m for d in ordenados for m in d.get("server_measurements", [])],
        "quality": list(calidad),
        "published": list(publicados),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="writes nothing; fails if the index is out of date")
    ap.add_argument("--format", action="store_true", help="rewrites each machine file in the canonical format")
    ap.add_argument("--migrate", action="store_true", help="converts machine files in format v1 (Spanish keys) to v2")
    ap.add_argument("--data", default=str(DATOS), help="data folder (default: the repo's data/)")
    a = ap.parse_args()
    if a.check and a.migrate:
        ap.error("--check and --migrate cannot be used together")
    global EQUIPOS, INDICE
    EQUIPOS = Path(a.data) / "machines"
    INDICE = Path(a.data) / "index.json"

    errores = []
    docs, con_esquema, migrados = cargar(errores, a.migrate)
    calidad = cargar_calidad(Path(a.data) / "quality.json", errores)
    publicados = cargar_publicados(Path(a.data) / "published.json", errores)
    if not docs and not errores:
        errores.append(f"no files in {EQUIPOS}")
    if errores:
        print("Errors in the data:", file=sys.stderr)
        for e in errores:
            print("  - " + e, file=sys.stderr)
        sys.exit(1)

    indice = armar_indice(docs, calidad, publicados)
    n_med = len(indice["measurements"])
    n_srv = len(indice["server_measurements"])
    modo = "full schema (jsonschema)" if con_esquema else "basic checks (no jsonschema)"
    print(f"OK: {len(docs)} machines and {n_med} measurements" + (f" (+{n_srv} server)" if n_srv else "")
          + (f" and {len(calidad)} quality results" if calidad else "")
          + (f" and {len(publicados)} published scores" if publicados else "") + f" are valid; {modo}.")

    if a.check:
        actual = json.loads(INDICE.read_text(encoding="utf-8-sig")) if INDICE.exists() else None
        if actual != indice:
            print("data/index.json is out of date. Run: python tools/build_index.py", file=sys.stderr)
            sys.exit(1)
        print("data/index.json is up to date.")
        return

    for ruta, doc in docs:
        if a.format or ruta in migrados:
            ruta.write_text(volcar_equipo(doc), encoding="utf-8", newline="\n")
    for ruta in migrados:
        print(f"Migrated to format v{VERSION}: {ruta.name}")
    INDICE.write_text(volcar_indice(indice), encoding="utf-8", newline="\n")
    print(f"Written {INDICE}")


if __name__ == "__main__":
    main()
