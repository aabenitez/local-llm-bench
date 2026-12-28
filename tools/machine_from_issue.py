#!/usr/bin/env python3
"""Turns an "Add my machine" issue into a file in data/machines/.

It is run by the GitHub Action .github/workflows/machine-from-issue.yml when
someone fills in the issue form and pastes their machine file: usually the
<machine>.share.json that tools/measure.py or measure.ps1 write for each run
(only that run's measurements), or the whole data/machines/<machine>.json while
it fits in an issue. The script:

  1. extracts the JSON from the issue body (the form's ```json block),
  2. converts it from format v1 (Spanish keys) if needed and validates it against data/schema.json,
  3. if the machine already exists, keeps its card and adds only the new
     measurements (renumbering "run" if needed); otherwise it creates it,
  4. rebuilds data/index.json and writes the messages for the issue and the pull request.

The issue content comes from anyone: it is handled only as data (JSON), never
executed, and the file name comes from a validated id.

Local usage (for testing):  python tools/machine_from_issue.py --body issue.md --number 1
Only uses the standard library; with jsonschema installed it validates against the full schema.
"""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
sys.path.insert(0, str(AQUI))
import build_index as gi  # noqa: E402
import machine_uid as mu  # noqa: E402

MAX_CUERPO = 70000      # el cuerpo de un issue no puede pasar de 65536 caracteres
MAX_MEDICIONES = 5000
ID_VALIDO = re.compile(r"^[A-Za-z0-9._-]{1,80}$")
FORMULARIO = "https://github.com/aabenitez/local-llm-bench/issues/new?template=new-machine.yml"


class ErrorDatos(Exception):
    pass


def extraer_json(cuerpo):
    """Saca el JSON del cuerpo del issue: el primer bloque ```json, o de la primera { a la ultima }."""
    if len(cuerpo) > MAX_CUERPO:
        raise ErrorDatos("The issue is too long. Paste the <machine>.share.json file that measure.py writes in "
                         "results/quick/<date>_<machine>/: it has only the latest run. To send more, use a pull request.")
    m = re.search(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n[ \t]*```", cuerpo, re.S)
    txt = m.group(1) if m else ""
    if not txt.strip():
        a, b = cuerpo.find("{"), cuerpo.rfind("}")
        if a < 0 or b <= a:
            raise ErrorDatos("Could not find the machine JSON in the issue.")
        txt = cuerpo[a:b + 1]
    try:
        doc = json.loads(txt)
    except ValueError as e:
        raise ErrorDatos(f"Invalid JSON: {e}")
    if not isinstance(doc, dict):
        raise ErrorDatos("The JSON must be an object with schema_version, machine and measurements.")
    return doc


def validar(doc):
    """Devuelve la lista de errores (vacia si es valido)."""
    errores = []
    try:
        import jsonschema
        esquema = json.loads((RAIZ / "data" / "schema.json").read_text(encoding="utf-8"))
        for e in jsonschema.Draft202012Validator(esquema).iter_errors(doc):
            camino = "/".join(str(p) for p in e.absolute_path) or "(root)"
            errores.append(f"{camino}: {e.message}")
    except ImportError:
        gi.validar_basico(doc, errores, "machine")
    if errores:
        return errores
    eq = doc["machine"]["id"]
    if not ID_VALIDO.match(eq):
        errores.append(f"machine.id '{eq}' may only contain letters, digits, dot, hyphen and underscore (max. 80).")
    srv = doc.get("server_measurements") or []
    total = len(doc["measurements"]) + len(srv)
    if total > MAX_MEDICIONES:
        errores.append(f"Too many measurements ({total}; maximum {MAX_MEDICIONES}).")
    if not total:
        errores.append("There are no measurements.")
    for m in doc["measurements"] + srv:
        if m["machine"] != eq:
            errores.append(f"Measurement {m['id']} says machine '{m['machine']}' but the card says '{eq}'.")
            break
    return errores


def _sin_id(m):
    return {k: v for k, v in m.items() if k not in ("id", "run")}


def _nombre_base(m, eq, sufijo=r"(?:on|off)-\d+"):
    r = re.match(rf"^{re.escape(eq)}:(.+)-{sufijo}-\d+$", m.get("id", ""))
    return r.group(1) if r else re.sub(r"[^A-Za-z0-9._-]", "-", m["model"])


def _renumerar_bench(m, filas, eq):
    run = 1 + sum(1 for f in filas if f["model"] == m["model"] and f["flash_attn"] == m["flash_attn"]
                  and int(f["depth"]) == int(m["depth"]))
    return run, f"{eq}:{_nombre_base(m, eq)}-{m['flash_attn']}-{m['depth']}-{run}"


def _renumerar_srv(m, filas, eq):
    clave = {"load": None, "ttft": "prompt_tokens", "concurrency": "users"}.get(m.get("test"))
    run = 1 + sum(1 for f in filas if f["model"] == m["model"] and f.get("test") == m.get("test")
                  and (clave is None or f.get(clave) == m.get(clave)))
    sufijo = {"load": "load", "ttft": f"ttft-{m.get('prompt_tokens')}", "concurrency": f"users-{m.get('users')}"}
    base = _nombre_base(m, eq, r"(?:load|ttft-\d+|users-\d+)")
    return run, f"{eq}:{base}-{sufijo.get(m.get('test'), 'srv')}-{run}"


def _sumar(filas_existentes, nuevas, eq, renumerar):
    """Agrega las filas nuevas que no estaban; las que chocan de id se renumeran (run 2, 3...)."""
    filas = list(filas_existentes)
    ids = {f["id"] for f in filas}
    ya = [_sin_id(f) for f in filas]
    agregadas, repetidas = [], 0
    for m in nuevas:
        if _sin_id(m) in ya:
            repetidas += 1
            continue
        m = dict(m)
        if m["id"] in ids:
            m["run"], m["id"] = renumerar(m, filas, eq)
        filas.append(m)
        ids.add(m["id"])
        ya.append(_sin_id(m))
        agregadas.append(m)
    return filas, agregadas, repetidas


def fusionar(existente, nuevo):
    """Suma las mediciones de 'nuevo' (llama-bench y servidor) a 'existente'.

    - Si el equipo no existia, se usa el documento nuevo tal cual.
    - Si existia, se conserva su ficha (puede tener ediciones a mano) y se agregan
      solo las mediciones que no estaban; las que chocan de id se renumeran (run 2, 3...).
    Devuelve (documento, filas agregadas, repetidas).
    """
    if existente is None:
        return nuevo, list(nuevo["measurements"]) + list(nuevo.get("server_measurements") or []), 0
    eq = existente["machine"]["id"]
    filas, ag1, rep1 = _sumar(existente["measurements"], nuevo["measurements"], eq, _renumerar_bench)
    srv, ag2, rep2 = _sumar(existente.get("server_measurements") or [], nuevo.get("server_measurements") or [],
                            eq, _renumerar_srv)
    doc = {"schema_version": gi.VERSION, "machine": existente["machine"], "measurements": filas}
    if srv:
        doc["server_measurements"] = srv
    return doc, ag1 + ag2, rep1 + rep2


def procesar(cuerpo, dir_datos):
    """Hace todo el trabajo. Devuelve un dict con ok, machine, new, added, duplicates, models, name, errors."""
    try:
        doc = extraer_json(cuerpo)
    except ErrorDatos as e:
        return {"ok": False, "errors": [str(e)]}
    return procesar_doc(doc, dir_datos)


def procesar_doc(doc, dir_datos):
    """Valida un documento de equipo y lo suma a dir_datos (lo usan el issue y la central local).
    Un documento en formato v1 (claves en espanol) se convierte a v2 antes de validarlo."""
    doc = gi.migrar_v1(doc)
    errores = validar(doc)
    if errores:
        return {"ok": False, "errors": errores}
    def leer(eq):
        ruta = Path(dir_datos) / "machines" / f"{eq}.json"
        texto = ruta.read_text(encoding="utf-8-sig") if ruta.exists() else None
        return ruta, texto, (gi.migrar_v1(json.loads(texto)) if texto is not None else None)

    eq = doc["machine"]["id"]
    uid = doc["machine"].get("uid")
    ruta, texto_previo, existente = leer(eq)
    # Otra PC con el mismo hardware (otro uid): se guarda aparte, como lo hace measure.py
    propio = mu.id_propio(eq, uid, existente["machine"] if existente else None)
    if propio != eq:
        doc, eq = gi.renombrar_equipo(doc, propio), propio
        ruta, texto_previo, existente = leer(eq)
        if existente and existente["machine"].get("uid") not in (None, uid):
            return {"ok": False, "machine": eq, "errors": [f"{eq} already belongs to another machine uid."]}
    final, filas_nuevas, repetidas = fusionar(existente, doc)
    if uid and not final["machine"].get("uid"):
        # Ficha de antes de los uid: la adopta la primera PC con ese id que manda resultados
        m = final["machine"]
        final["machine"] = {"id": m["id"], "uid": uid, **{k: v for k, v in m.items() if k != "id"}}
    agregadas = len(filas_nuevas)
    if agregadas == 0:
        return {"ok": False, "machine": eq, "errors": [
            "All measurements were already there; nothing new."]}
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(gi.volcar_equipo(final), encoding="utf-8", newline="\n")
    r = subprocess.run([sys.executable, str(AQUI / "build_index.py"), "--migrate", "--data", str(dir_datos)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        # Deja el archivo como estaba: un envio invalido no puede romper los datos
        if texto_previo is None:
            ruta.unlink()
        else:
            ruta.write_text(texto_previo, encoding="utf-8", newline="\n")
        return {"ok": False, "machine": eq, "errors": ["Validation of the whole data set failed:"] + r.stderr.splitlines()[1:]}
    modelos = sorted({m["model"] for m in filas_nuevas})
    return {"ok": True, "machine": eq, "new": existente is None, "added": agregadas,
            "duplicates": repetidas, "models": modelos, "name": final["machine"].get("name", eq), "errors": []}


def mensajes(res, numero):
    """Text for the issue comment and the pull request."""
    if not res["ok"]:
        lista = "\n".join(f"- {e}" for e in res["errors"][:30])
        issue = ("### ❌ Could not add the machine\n\n"
                 f"{lista}\n\n"
                 "Fix the file and **edit this issue** pasting it again: it will be checked again automatically.\n\n"
                 "The format is in [`data/schema.json`](https://github.com/aabenitez/local-llm-bench/blob/main/data/schema.json).")
        return issue, ""
    accion = "New machine" if res["new"] else "New measurements for an existing machine"
    detalle = (f"- **{res['name']}** (`{res['machine']}`)\n"
               f"- {accion}\n"
               f"- {res['added']} measurements added"
               + (f", {res['duplicates']} already present" if res['duplicates'] else "") + "\n"
               f"- Models: {', '.join(res['models'])}")
    issue = ("### ✅ Valid data\n\n" + detalle + "\n\n"
             "A pull request was opened for review; once merged, the machine shows up on the page.")
    pr = (f"Data submitted with the form in issue #{numero}.\n\n" + detalle + "\n\n"
          "The Action already validated the files against `data/schema.json` and rebuilt `data/index.json`.\n"
          + ("" if res["new"] else "The existing machine card was kept; only measurements were added.\n")
          + f"\nCloses #{numero}\n")
    return issue, pr


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--body", help="file with the issue body (default: the GitHub event)")
    ap.add_argument("--number", default="", help="issue number")
    ap.add_argument("--data", default=str(RAIZ / "data"), help="data folder (default: the repo's data/)")
    ap.add_argument("--output", default=".", help="folder where comment.md and pr.md are written")
    a = ap.parse_args()

    if a.body:
        cuerpo, numero = Path(a.body).read_text(encoding="utf-8"), a.number
    else:
        evento = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text(encoding="utf-8"))
        cuerpo = evento["issue"].get("body") or ""
        numero = str(evento["issue"]["number"])

    res = procesar(cuerpo, a.data)
    issue, pr = mensajes(res, numero)
    salida = Path(a.output)
    (salida / "comment.md").write_text(issue, encoding="utf-8")
    (salida / "pr.md").write_text(pr, encoding="utf-8")

    print("OK" if res["ok"] else "With errors:", res.get("machine", ""))
    for e in res["errors"]:
        print("  - " + e)
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
            f.write(f"ok={'true' if res['ok'] else 'false'}\n")
            f.write(f"machine={res.get('machine', '') if ID_VALIDO.match(res.get('machine', '') or '-') else ''}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
