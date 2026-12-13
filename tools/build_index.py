#!/usr/bin/env python3
"""Valida los archivos de data/machines/ y genera data/index.json.

Cada equipo tiene su propio archivo (data/machines/<id>.json) con su ficha y
sus mediciones, asi que varias personas pueden agregar equipos sin pisarse.
La pagina (index.html) lee un solo archivo, data/index.json, que este script
arma juntando todos los equipos.

Uso:
  python tools/build_index.py              # valida y escribe el indice
  python tools/build_index.py --comprobar  # valida y falla si el indice no esta al dia (CI)
  python tools/build_index.py --formatear  # ademas reescribe cada equipo con el formato canonico

Si esta instalado el paquete jsonschema, valida contra data/schema.json.
Sin el, hace las comprobaciones basicas (campos obligatorios, tipos, ids).
Solo usa la biblioteca estandar de Python 3.8+.
"""
import argparse
import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
DATOS = RAIZ / "data"
ESQUEMA = RAIZ / "data" / "schema.json"
VERSION = 1


def volcar_equipo(doc):
    """Formato canonico: ficha con sangria y una medicion por linea (diffs legibles)."""
    ficha = json.dumps(doc["equipo"], ensure_ascii=False, indent=1).replace("\n", "\n ")
    filas = ",\n".join("  " + json.dumps(m, ensure_ascii=False, separators=(",", ":")) for m in doc["mediciones"])
    return ('{\n "version_esquema": %d,\n "equipo": %s,\n "mediciones": [\n%s\n ]\n}\n'
            % (doc["version_esquema"], ficha, filas)) if filas else \
           ('{\n "version_esquema": %d,\n "equipo": %s,\n "mediciones": []\n}\n' % (doc["version_esquema"], ficha))


def volcar_indice(ind):
    equipos = json.dumps(ind["equipos"], ensure_ascii=False, indent=1).replace("\n", "\n ")
    filas = ",\n".join("  " + json.dumps(m, ensure_ascii=False, separators=(",", ":")) for m in ind["mediciones"])
    return ('{\n "version_esquema": %d,\n "aviso": %s,\n "equipos": %s,\n "mediciones": [\n%s\n ]\n}\n'
            % (ind["version_esquema"], json.dumps(ind["aviso"], ensure_ascii=False), equipos, filas))


def validar_basico(doc, errores, donde):
    def tipo(v, tipos, campo, w):
        if isinstance(v, bool) or not isinstance(v, tipos):
            errores.append(f"{w}: '{campo}' tiene un tipo invalido ({type(v).__name__})")
    if doc.get("version_esquema") != VERSION:
        errores.append(f"{donde}: version_esquema tiene que ser {VERSION}")
    eq = doc.get("equipo")
    if not isinstance(eq, dict):
        errores.append(f"{donde}: falta el objeto 'equipo'")
        return
    for c in ("id", "nombre", "chips", "comando", "notas"):
        if c not in eq:
            errores.append(f"{donde}: a la ficha le falta '{c}'")
    for c in ("chips", "notas"):
        if c in eq and not (isinstance(eq[c], list) and all(isinstance(x, str) for x in eq[c])):
            errores.append(f"{donde}: '{c}' tiene que ser una lista de textos")
    meds = doc.get("mediciones")
    if not isinstance(meds, list):
        errores.append(f"{donde}: 'mediciones' tiene que ser una lista")
        return
    for i, m in enumerate(meds):
        w = f"{donde}, medicion {i + 1}"
        for c in ("id", "equipo", "model", "quant", "flash_attn", "depth", "run", "pp_tps", "tg_tps", "date"):
            if c not in m:
                errores.append(f"{w}: falta '{c}'")
        if m.get("flash_attn") not in ("on", "off"):
            errores.append(f"{w}: flash_attn tiene que ser 'on' u 'off'")
        for c in ("depth", "run"):
            if c in m:
                tipo(m[c], int, c, w)
        for c in ("pp_tps", "tg_tps", "pp_sd", "tg_sd", "size_gib", "params_b"):
            if m.get(c) is not None:
                tipo(m[c], (int, float), c, w)


def cargar(errores):
    try:
        import jsonschema  # opcional
        esquema = json.loads(ESQUEMA.read_text(encoding="utf-8"))
        validador = jsonschema.Draft202012Validator(esquema)
    except ImportError:
        validador = None
    docs = []
    ids_med = {}
    for ruta in sorted(EQUIPOS.glob("*.json")):
        donde = f"machines/{ruta.name}"
        try:
            doc = json.loads(ruta.read_text(encoding="utf-8-sig"))
        except json.JSONDecodeError as e:
            errores.append(f"{donde}: JSON invalido ({e})")
            continue
        if validador:
            for e in validador.iter_errors(doc):
                camino = "/".join(str(p) for p in e.absolute_path) or "(raiz)"
                errores.append(f"{donde}: {camino}: {e.message}")
        else:
            validar_basico(doc, errores, donde)
        eq = doc.get("equipo") or {}
        if eq.get("id") != ruta.stem:
            errores.append(f"{donde}: equipo.id ('{eq.get('id')}') tiene que coincidir con el nombre del archivo")
        for m in doc.get("mediciones") or []:
            if m.get("equipo") != eq.get("id"):
                errores.append(f"{donde}: la medicion {m.get('id')} dice equipo '{m.get('equipo')}'")
            if m.get("id") in ids_med:
                errores.append(f"{donde}: id de medicion repetido {m.get('id')} (tambien en {ids_med[m.get('id')]})")
            ids_med[m.get("id")] = donde
        docs.append((ruta, doc))
    return docs, validador is not None


def armar_indice(docs):
    # Orden: por la fecha de la primera medicion (el primero es la base de la comparacion)
    def clave(d):
        fechas = [m.get("date", "9999") for m in d["mediciones"]] or ["9999"]
        return (min(fechas), d["equipo"]["id"])
    ordenados = sorted((d for _, d in docs), key=clave)
    return {
        "version_esquema": VERSION,
        "aviso": "Archivo generado por tools/build_index.py a partir de data/machines/. No editar a mano.",
        "equipos": [d["equipo"] for d in ordenados],
        "mediciones": [m for d in ordenados for m in d["mediciones"]],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--comprobar", action="store_true", help="no escribe; falla si el indice no coincide")
    ap.add_argument("--formatear", action="store_true", help="reescribe cada equipo con el formato canonico")
    ap.add_argument("--datos", default=str(DATOS), help="carpeta de datos (por defecto data/ del repo)")
    a = ap.parse_args()
    global EQUIPOS, INDICE
    EQUIPOS = Path(a.datos) / "machines"
    INDICE = Path(a.datos) / "index.json"

    errores = []
    docs, con_esquema = cargar(errores)
    if not docs and not errores:
        errores.append(f"no hay archivos en {EQUIPOS}")
    if errores:
        print("Errores en los datos:", file=sys.stderr)
        for e in errores:
            print("  - " + e, file=sys.stderr)
        sys.exit(1)

    indice = armar_indice(docs)
    n_med = len(indice["mediciones"])
    modo = "esquema completo (jsonschema)" if con_esquema else "comprobaciones basicas (sin jsonschema)"
    print(f"OK: {len(docs)} equipos y {n_med} mediciones validos; {modo}.")

    if a.comprobar:
        actual = json.loads(INDICE.read_text(encoding="utf-8-sig")) if INDICE.exists() else None
        if actual != indice:
            print("data/index.json no esta al dia. Corre: python tools/build_index.py", file=sys.stderr)
            sys.exit(1)
        print("data/index.json esta al dia.")
        return

    if a.formatear:
        for ruta, doc in docs:
            ruta.write_text(volcar_equipo(doc), encoding="utf-8", newline="\n")
    INDICE.write_text(volcar_indice(indice), encoding="utf-8", newline="\n")
    print(f"Escrito {INDICE}")


if __name__ == "__main__":
    main()
