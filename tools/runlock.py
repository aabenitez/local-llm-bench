#!/usr/bin/env python3
"""Local LLM Bench - only one measurement at a time.

Two measurements at once share the GPU (both come out lower) and write the same
machine file. measure.py, measure.ps1 and the panel take this lock before
measuring; the one that comes second stops (or waits, with --wait / -Wait).

The lock is a file in the user's temp folder, locked by the operating system
(msvcrt on Windows, flock elsewhere; measure.ps1 opens it with FileShare
None). If the process ends or is killed, the system releases it: no stale
locks. Next to it, <lock>.json says who holds it (pid, from where, since when,
which models), to show it to the one that has to wait.

  python tools/runlock.py          # who is measuring now, if anyone

Only uses the Python 3.8+ standard library.
"""
import datetime as dt
import json
import os
import sys
import tempfile
import time
from pathlib import Path

RUTA = Path(tempfile.gettempdir()) / "local-llm-bench-measure.lock"
# measure.ps1 ya tiene el candado cuando llama a measure.py --suite server: se lo avisa con esta variable
VAR_HEREDADO = "LOCAL_LLM_BENCH_LOCK_HELD"
VAR_ORIGEN = "LOCAL_LLM_BENCH_SOURCE"   # "panel" cuando lo lanza tools/panel.py


def ruta_info(ruta=RUTA):
    return Path(str(ruta) + ".json")


def _bloquear(fd):
    if os.name == "nt":
        import msvcrt
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _desbloquear(fd):
    try:
        if os.name == "nt":
            import msvcrt
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_UN)
    except OSError:
        pass


class Candado:
    """El candado de la medicion. tomar() no espera: devuelve False si otro lo tiene."""

    def __init__(self, ruta=RUTA):
        self.ruta = Path(ruta)
        self.fd = None

    def tomar(self, info=None):
        try:
            fd = os.open(str(self.ruta), os.O_RDWR | os.O_CREAT, 0o644)
        except OSError:            # measure.ps1 lo tiene abierto en exclusiva
            return False
        try:
            _bloquear(fd)
        except OSError:
            os.close(fd)
            return False
        self.fd = fd
        datos = dict(info or {}, pid=os.getpid(), started=dt.datetime.now().isoformat(timespec="seconds"))
        try:
            ruta_info(self.ruta).write_text(json.dumps(datos, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass
        return True

    def soltar(self):
        if self.fd is None:
            return
        try:
            d = json.loads(ruta_info(self.ruta).read_text(encoding="utf-8"))
            if d.get("pid") == os.getpid():
                ruta_info(self.ruta).unlink()
        except (OSError, ValueError):
            pass
        _desbloquear(self.fd)
        os.close(self.fd)
        self.fd = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.soltar()


def quien(ruta=RUTA):
    """None si nadie mide; si no, lo que dejo el que tiene el candado (al menos {"pid": None})."""
    if _libre(ruta):
        return None
    try:
        d = json.loads(ruta_info(ruta).read_text(encoding="utf-8-sig"))
        return d if isinstance(d, dict) else {"pid": None}
    except (OSError, ValueError):
        return {"pid": None}


def _libre(ruta):
    """Prueba el candado sin dejarlo tomado ni tocar el archivo de info."""
    try:
        fd = os.open(str(ruta), os.O_RDWR | os.O_CREAT, 0o644)
    except OSError:
        return False
    try:
        _bloquear(fd)
    except OSError:
        os.close(fd)
        return False
    _desbloquear(fd)
    os.close(fd)
    return True


def describir(d):
    """Texto corto de quien mide, para los mensajes."""
    if not d:
        return "nobody"
    origen = {"panel": "the control panel", "measure_ps1": "measure.ps1"}.get(d.get("source"), "the console")
    partes = [f"from {origen}"]
    if d.get("started"):
        partes.append("since " + str(d["started"]).replace("T", " ")[:16])
    if d.get("pid"):
        partes.append(f"pid {d['pid']}")
    modelos = d.get("models") or []
    if modelos:
        partes.append("models: " + ", ".join(modelos[:6]) + (f" and {len(modelos) - 6} more" if len(modelos) > 6 else ""))
    return ", ".join(partes)


def tomar_o_esperar(info, esperar, avisar, cada=2.0, ruta=RUTA, al_esperar=None):
    """Toma el candado. Si otro lo tiene: con esperar=False devuelve None; si no, espera hasta que se libere.

    avisar(texto) se llama una vez al empezar a esperar; al_esperar(dict) tambien (para el panel)."""
    if os.environ.get(VAR_HEREDADO) == "1":
        return Candado(ruta)          # el que nos lanzo ya lo tiene (measure.ps1)
    c = Candado(ruta)
    if c.tomar(info):
        return c
    if not esperar:
        return None
    otro = quien(ruta)
    avisar(f"Another measurement is running ({describir(otro)}): waiting until it ends (Ctrl+C to cancel)...")
    if al_esperar:
        al_esperar(otro or {})
    while not c.tomar(info):
        time.sleep(cada)
    return c


def main():
    d = quien()
    if d is None:
        print("No measurement is running.")
        return 0
    print("Measuring now: " + describir(d))
    return 1


if __name__ == "__main__":
    sys.exit(main())
