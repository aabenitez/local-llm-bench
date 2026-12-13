#!/usr/bin/env python3
"""Convierte un issue "Nuevo equipo" en un archivo de data/machines/.

Lo corre la GitHub Action .github/workflows/machine-from-issue.yml cuando
alguien completa el formulario de issue y pega el archivo de su equipo (el que
genera tools/measure.py o quick_bench). El script:

  1. saca el JSON del cuerpo del issue (el bloque ```json del formulario),
  2. lo valida contra data/schema.json,
  3. si el equipo ya existe, conserva su ficha y suma solo las mediciones nuevas
     (renumerando "run" si hace falta); si no existe, lo crea,
  4. regenera data/index.json y escribe el mensaje para el issue y el pull request.

El contenido del issue es de cualquier persona: se trata solo como datos (JSON),
nunca se ejecuta, y el nombre del archivo sale de un id validado.

Uso local (para probar):  python tools/machine_from_issue.py --cuerpo issue.md --numero 1
Solo usa la biblioteca estandar; si esta jsonschema valida contra el esquema completo.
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

MAX_CUERPO = 70000      # el cuerpo de un issue no puede pasar de 65536 caracteres
MAX_MEDICIONES = 5000
ID_VALIDO = re.compile(r"^[A-Za-z0-9._-]{1,80}$")
FORMULARIO = "https://github.com/aabenitez/local-llm-bench/issues/new?template=new-machine.yml"


class ErrorDatos(Exception):
    pass


def extraer_json(cuerpo):
    """Saca el JSON del cuerpo del issue: el primer bloque ```json, o de la primera { a la ultima }."""
    if len(cuerpo) > MAX_CUERPO:
        raise ErrorDatos("El issue es demasiado largo. / The issue is too long.")
    m = re.search(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n[ \t]*```", cuerpo, re.S)
    txt = m.group(1) if m else ""
    if not txt.strip():
        a, b = cuerpo.find("{"), cuerpo.rfind("}")
        if a < 0 or b <= a:
            raise ErrorDatos("No encontre el JSON del equipo en el issue. / Could not find the machine JSON in the issue.")
        txt = cuerpo[a:b + 1]
    try:
        doc = json.loads(txt)
    except ValueError as e:
        raise ErrorDatos(f"El JSON no es valido / Invalid JSON: {e}")
    if not isinstance(doc, dict):
        raise ErrorDatos("El JSON tiene que ser un objeto con version_esquema, equipo y mediciones.")
    return doc


def validar(doc):
    """Devuelve la lista de errores (vacia si es valido)."""
    errores = []
    try:
        import jsonschema
        esquema = json.loads((RAIZ / "data" / "schema.json").read_text(encoding="utf-8"))
        for e in jsonschema.Draft202012Validator(esquema).iter_errors(doc):
            camino = "/".join(str(p) for p in e.absolute_path) or "(raiz)"
            errores.append(f"{camino}: {e.message}")
    except ImportError:
        gi.validar_basico(doc, errores, "equipo")
    if errores:
        return errores
    eq = doc["equipo"]["id"]
    if not ID_VALIDO.match(eq):
        errores.append(f"equipo.id '{eq}' solo puede tener letras, numeros, punto, guion y guion bajo (max. 80).")
    if len(doc["mediciones"]) > MAX_MEDICIONES:
        errores.append(f"Demasiadas mediciones ({len(doc['mediciones'])}; maximo {MAX_MEDICIONES}).")
    if not doc["mediciones"]:
        errores.append("No hay mediciones. / There are no measurements.")
    for m in doc["mediciones"]:
        if m["equipo"] != eq:
            errores.append(f"La medicion {m['id']} dice equipo '{m['equipo']}' y la ficha '{eq}'.")
            break
    return errores


def _sin_id(m):
    return {k: v for k, v in m.items() if k not in ("id", "run")}


def _nombre_base(m, eq):
    r = re.match(rf"^{re.escape(eq)}:(.+)-(?:on|off)-\d+-\d+$", m.get("id", ""))
    return r.group(1) if r else re.sub(r"[^A-Za-z0-9._-]", "-", m["model"])


def fusionar(existente, nuevo):
    """Suma las mediciones de 'nuevo' a 'existente'.

    - Si el equipo no existia, se usa el documento nuevo tal cual.
    - Si existia, se conserva su ficha (puede tener ediciones a mano) y se agregan
      solo las mediciones que no estaban; las que chocan de id se renumeran (run 2, 3...).
    Devuelve (documento, agregadas, repetidas).
    """
    if existente is None:
        return nuevo, len(nuevo["mediciones"]), 0
    eq = existente["equipo"]["id"]
    filas = list(existente["mediciones"])
    ids = {f["id"] for f in filas}
    ya = [_sin_id(f) for f in filas]
    agregadas = repetidas = 0
    for m in nuevo["mediciones"]:
        if _sin_id(m) in ya:
            repetidas += 1
            continue
        m = dict(m)
        if m["id"] in ids:
            run = 1 + sum(1 for f in filas if f["model"] == m["model"] and f["flash_attn"] == m["flash_attn"]
                          and int(f["depth"]) == int(m["depth"]))
            m["run"] = run
            m["id"] = f"{eq}:{_nombre_base(m, eq)}-{m['flash_attn']}-{m['depth']}-{run}"
        filas.append(m)
        ids.add(m["id"])
        ya.append(_sin_id(m))
        agregadas += 1
    return {"version_esquema": gi.VERSION, "equipo": existente["equipo"], "mediciones": filas}, agregadas, repetidas


def procesar(cuerpo, dir_datos):
    """Hace todo el trabajo. Devuelve un dict con ok, equipo, nuevo, agregadas, repetidas, errores."""
    try:
        doc = extraer_json(cuerpo)
    except ErrorDatos as e:
        return {"ok": False, "errores": [str(e)]}
    return procesar_doc(doc, dir_datos)


def procesar_doc(doc, dir_datos):
    """Valida un documento de equipo y lo suma a dir_datos (lo usan el issue y la central local)."""
    errores = validar(doc)
    if errores:
        return {"ok": False, "errores": errores}
    eq = doc["equipo"]["id"]
    ruta = Path(dir_datos) / "machines" / f"{eq}.json"
    texto_previo = ruta.read_text(encoding="utf-8-sig") if ruta.exists() else None
    existente = json.loads(texto_previo) if texto_previo is not None else None
    final, agregadas, repetidas = fusionar(existente, doc)
    if agregadas == 0:
        return {"ok": False, "equipo": eq, "errores": [
            "Todas las mediciones ya estaban; no hay nada nuevo. / All measurements were already there."]}
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(gi.volcar_equipo(final), encoding="utf-8", newline="\n")
    r = subprocess.run([sys.executable, str(AQUI / "build_index.py"), "--datos", str(dir_datos)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        # Deja el archivo como estaba: un envio invalido no puede romper los datos
        if texto_previo is None:
            ruta.unlink()
        else:
            ruta.write_text(texto_previo, encoding="utf-8", newline="\n")
        return {"ok": False, "equipo": eq, "errores": ["Fallo la validacion del conjunto:"] + r.stderr.splitlines()[1:]}
    modelos = sorted({m["model"] for m in final["mediciones"][-agregadas:]})
    return {"ok": True, "equipo": eq, "nuevo": existente is None, "agregadas": agregadas,
            "repetidas": repetidas, "modelos": modelos, "nombre": final["equipo"].get("nombre", eq), "errores": []}


def mensajes(res, numero):
    """Texto para el comentario del issue y para el pull request (en espanol e ingles)."""
    if not res["ok"]:
        lista = "\n".join(f"- {e}" for e in res["errores"][:30])
        issue = ("### ❌ No se pudo agregar el equipo / Could not add the machine\n\n"
                 f"{lista}\n\n"
                 "Corregí el archivo y **editá este issue** pegándolo de nuevo: se vuelve a revisar solo.\n"
                 "Fix the file and **edit this issue** pasting it again: it will be checked again automatically.\n\n"
                 "El formato está en / The format is in [`data/schema.json`](https://github.com/aabenitez/local-llm-bench/blob/main/data/schema.json).")
        return issue, ""
    accion = "Equipo nuevo / New machine" if res["nuevo"] else "Mediciones nuevas para un equipo existente / New measurements for an existing machine"
    detalle = (f"- **{res['nombre']}** (`{res['equipo']}`)\n"
               f"- {accion}\n"
               f"- {res['agregadas']} mediciones agregadas / measurements added"
               + (f", {res['repetidas']} ya estaban / already present" if res["repetidas"] else "") + "\n"
               f"- Modelos / Models: {', '.join(res['modelos'])}")
    issue = ("### ✅ Datos válidos / Valid data\n\n" + detalle + "\n\n"
             "Se abrió un pull request para revisarlos; cuando se mergee, el equipo aparece en la página.\n"
             "A pull request was opened for review; once merged, the machine shows up on the page.")
    pr = (f"Datos enviados con el formulario del issue #{numero}.\n\n" + detalle + "\n\n"
          "La Action ya validó los archivos contra `data/schema.json` y regeneró `data/index.json`.\n"
          + ("" if res["nuevo"] else "La ficha del equipo existente se conservó; solo se sumaron mediciones.\n")
          + f"\nCloses #{numero}\n")
    return issue, pr


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cuerpo", help="archivo con el cuerpo del issue (por defecto, el evento de GitHub)")
    ap.add_argument("--numero", default="", help="numero del issue")
    ap.add_argument("--datos", default=str(RAIZ / "data"))
    ap.add_argument("--salida", default=".", help="carpeta donde escribir comentario.md y pr.md")
    a = ap.parse_args()

    if a.cuerpo:
        cuerpo, numero = Path(a.cuerpo).read_text(encoding="utf-8"), a.numero
    else:
        evento = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text(encoding="utf-8"))
        cuerpo = evento["issue"].get("body") or ""
        numero = str(evento["issue"]["number"])

    res = procesar(cuerpo, a.datos)
    issue, pr = mensajes(res, numero)
    salida = Path(a.salida)
    (salida / "comentario.md").write_text(issue, encoding="utf-8")
    (salida / "pr.md").write_text(pr, encoding="utf-8")

    print("OK" if res["ok"] else "Con errores:", res.get("equipo", ""))
    for e in res["errores"]:
        print("  - " + e)
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
            f.write(f"ok={'true' if res['ok'] else 'false'}\n")
            f.write(f"equipo={res.get('equipo', '') if ID_VALIDO.match(res.get('equipo', '') or '-') else ''}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
