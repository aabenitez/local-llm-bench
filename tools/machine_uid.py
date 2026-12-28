#!/usr/bin/env python3
"""The identity of this PC: a random id (UUID4) created the first time and kept in a local file.

The machine "id" of data/machines (e.g. 7800X3D-32GB-RTX3090) describes the configuration, so two
PCs with the same hardware get the same one. The uid tells them apart:

  - it is random: it says nothing about the hardware or the person, unlike serial numbers,
    the motherboard UUID or the MAC address, which should not be published;
  - it lives outside the repo (~/.local-llm-bench/machine_id), so it survives a new clone;
  - it stays the same when the hardware changes (the card records the new configuration);
  - a fresh Windows install without that file creates a new one (back it up to keep the history).

measure.py and measure.ps1 put it in the machine card ("uid"). When a file with the same id
already belongs to another uid, the run is saved under "<id>-<first 6 characters of the uid>"
(the same rule as tools/machine_from_issue.py and the hub). A card without a uid (made before
this existed) is adopted by the first PC with that id that measures.

  python tools/machine_uid.py          # shows this PC's uid and where it is kept
Only uses the Python 3.8+ standard library.
"""
import os
import re
import sys
import uuid
from pathlib import Path

PATRON = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")
VAR_RUTA = "LLM_BENCH_MACHINE_ID"   # otra ruta para el archivo (pruebas, o varias instalaciones)


def ruta_por_defecto():
    return Path(os.environ.get(VAR_RUTA) or (Path.home() / ".local-llm-bench" / "machine_id"))


def es_valido(uid):
    return isinstance(uid, str) and bool(PATRON.match(uid))


def nuevo():
    """Un uid nuevo: UUID4 (122 bits al azar)."""
    return str(uuid.uuid4())


def leer_o_crear(ruta=None):
    """El uid de esta PC. Si el archivo no existe o no tiene un uid valido, crea uno nuevo.
    Devuelve (uid, creado)."""
    ruta = Path(ruta) if ruta else ruta_por_defecto()
    try:
        actual = ruta.read_text(encoding="utf-8").strip().lower()
        if es_valido(actual):
            return actual, False
    except OSError:
        pass
    uid = nuevo()
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(uid + "\n", encoding="utf-8")
    return uid, True


def sufijo(uid):
    return uid.replace("-", "")[:6]


def id_propio(eq, uid, ficha_existente):
    """El id con el que esta PC guarda el equipo 'eq': el mismo si el archivo no existe, no tiene uid
    (se adopta) o es suyo; '<eq>-<sufijo>' si pertenece a otra PC."""
    otro = (ficha_existente or {}).get("uid")
    if not uid or not otro or otro == uid:
        return eq
    return f"{eq}-{sufijo(uid)}"


def main():
    uid, creado = leer_o_crear()
    print(uid)
    print(("Created now in " if creado else "Kept in ") + str(ruta_por_defecto()), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
