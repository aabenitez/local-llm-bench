#!/usr/bin/env python3
"""Publishes results on a public results server (a run with its own page), only if you choose to.

  python tools/publish.py results/quick/<run>/<machine>.share.json      # on https://localllmbench.io
  python tools/publish.py <file> --server https://bench.example.org     # on another server
  python tools/publish.py <file> --server URL --yes      # without asking (e.g. from a script)

It shows what would be sent (machine, models, number of measurements) and asks before sending.
The server is https://localllmbench.io unless --server or the LLM_BENCH_SERVER variable says otherwise
(LLM_BENCH_SERVER=off turns the offer off in measure.py and the panel).
measure.py offers the same at the end of a saved run (--results-server URL; --publish / --no-publish)
and the panel has a button for it (--results-server); none of them sends anything unless you choose to.

The first upload of a PC (its random uid, tools/machine_uid.py) receives a secret token from the
server, kept in ~/.local-llm-bench/tokens.json (one per server); later uploads bring it so nobody
else can post as that PC. Back that file up together with machine_id.
Only uses the Python 3.8+ standard library.
"""
import argparse
import json
import os
import re
import ssl
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import build_index as gi  # noqa: E402
import machine_uid as mu  # noqa: E402

VAR_SERVIDOR = "LLM_BENCH_SERVER"
VAR_TOKENS = "LLM_BENCH_TOKENS"     # otra ruta para tokens.json (pruebas)
SERVIDOR_OFICIAL = "https://localllmbench.io"
APAGADO = ("off", "none", "no", "0")


def servidor_por_defecto():
    """El servidor publico, salvo que LLM_BENCH_SERVER diga otro; con off/none/no/0, ninguno."""
    v = (os.environ.get(VAR_SERVIDOR) or "").strip()
    if not v:
        return SERVIDOR_OFICIAL
    return None if v.lower() in APAGADO else v


def normalizar(url):
    url = (url or "").strip().rstrip("/")
    if url and not re.match(r"^https?://", url):
        url = "https://" + url
    return url


def ruta_tokens():
    return Path(os.environ.get(VAR_TOKENS) or (mu.ruta_por_defecto().parent / "tokens.json"))


def leer_tokens(ruta=None):
    try:
        d = json.loads(Path(ruta or ruta_tokens()).read_text(encoding="utf-8-sig"))   # tolera BOM (PowerShell)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def guardar_token(servidor, token, ruta=None):
    ruta = Path(ruta or ruta_tokens())
    d = leer_tokens(ruta)
    d[normalizar(servidor)] = token
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(d, indent=1) + "\n", encoding="utf-8")


def resumen(doc):
    """Lo que se enviaria, en pocas lineas, para mostrar antes de preguntar."""
    m = doc.get("machine") or {}
    filas = (doc.get("measurements") or []) + (doc.get("server_measurements") or [])
    modelos = sorted({f.get("model") for f in filas if f.get("model")})
    hw = m.get("hardware") or {}
    gpus = ", ".join(g.get("name", "?") for g in hw.get("gpus") or []) or "-"
    # Los datos extra de la ficha (tools/hw_detail.py), para que se vea todo lo que se envia
    det = [f"{hw[k]} {txt}".strip() for k, txt in (("cpu_cores", "cores"), ("cpu_threads", "threads"), ("cpu_l3_mb", "MB L3"),
                                                   ("ram_type", ""), ("ram_modules", "RAM modules")) if hw.get(k)]
    for g in hw.get("gpus") or []:
        det += [f"{g['power_limit_w']} W limit"] if g.get("power_limit_w") else []
        det += [f"PCIe {g['pcie_gen']}.0 x{g['pcie_width']}"] if g.get("pcie_gen") and g.get("pcie_width") else []
        det += [f"{g['mem_bus_bits']}-bit memory bus"] if g.get("mem_bus_bits") else []
    lineas = [f"  Machine: {m.get('name', m.get('id', '?'))}",
              f"  Hardware: {hw.get('cpu', '?')} / {gpus} / {hw.get('ram_gb', '?')} GB RAM / {hw.get('os', '?')}",
              *([f"  Details: {', '.join(det)}"] if det else []),
              f"  Models ({len(modelos)}): " + (", ".join(modelos[:6]) + (f" and {len(modelos) - 6} more" if len(modelos) > 6 else "")),
              f"  Measurements: {len(filas)}",
              f"  PC uid: {m.get('uid', '(none)')} (random, says nothing about you)"]
    return "\n".join(lineas)


def vencido(der, ahora=None):
    """True si el certificado (DER) ya vencio. Si no se puede saber, False: decide la verificacion de siempre."""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    try:
        ctx.load_verify_locations(cadata=der)
        return any(ssl.cert_time_to_seconds(c["notAfter"]) < (ahora or time.time()) for c in ctx.get_ca_certs())
    except (ssl.SSLError, ValueError, KeyError):
        return False


def contexto_tls(enumerar=getattr(ssl, "enum_certificates", None)):
    """Contexto TLS con la verificacion completa. En Windows, sin los certificados vencidos de su almacen: a veces guarda
    la copia vieja de un intermedio, y Python la usa en lugar de la vigente que manda el sitio ("certificate has expired")."""
    ctx = ssl.create_default_context()
    if not enumerar:
        return ctx
    limpio = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)        # exige certificado valido y que coincida el nombre
    limpio.verify_flags = ctx.verify_flags
    limpio.set_default_verify_paths()                       # respeta SSL_CERT_FILE, como el contexto normal
    cargados = 0
    for almacen in ("CA", "ROOT"):
        try:
            certs = enumerar(almacen)
        except OSError:
            continue
        for der, tipo, usos in certs:
            if tipo != "x509_asn" or not (usos is True or ssl.Purpose.SERVER_AUTH.oid in usos) or vencido(der):
                continue
            try:
                limpio.load_verify_locations(cadata=der)
                cargados += 1
            except ssl.SSLError:
                pass
    return limpio if cargados else ctx


def enviar(doc, servidor, token=None, timeout=60):
    """POST /api/runs. Devuelve (codigo HTTP, respuesta). Codigo 0: no se pudo conectar."""
    req = urllib.request.Request(normalizar(servidor) + "/api/runs", method="POST",
                                 data=json.dumps(doc, ensure_ascii=False).encode("utf-8"),
                                 headers={"Content-Type": "application/json; charset=utf-8"})
    if token:
        req.add_header("Authorization", "Bearer " + token)
    try:
        tls = contexto_tls() if req.type == "https" else None
        with urllib.request.urlopen(req, timeout=timeout, context=tls) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read().decode("utf-8"))
        except ValueError:
            return e.code, {"ok": False, "errors": [f"HTTP {e.code}"]}
    except (urllib.error.URLError, OSError, ValueError) as e:
        return 0, {"ok": False, "errors": [f"Could not connect to {servidor}: {getattr(e, 'reason', e)}"]}


def explicar(codigo, res):
    """Mensaje para una subida que fallo."""
    errores = res.get("errors") or [f"HTTP {codigo}"]
    if codigo == 401:
        return ("The server already has results from this PC (same uid) and this upload has no valid token. "
                f"If you reinstalled, restore {ruta_tokens()} and machine_id from a backup; "
                "otherwise delete machine_id to publish as a new PC. Server says: " + "; ".join(errores))
    if codigo == 429:
        return "Too many uploads for now: try again in a few minutes."
    return "Not published: " + "; ".join(errores)


def publicar(doc, servidor, ruta_tok=None):
    """Sube un documento (sin preguntar: la pregunta va antes) y guarda el token la primera vez.
    Devuelve (ok, respuesta o mensaje de error)."""
    servidor = normalizar(servidor)
    token = leer_tokens(ruta_tok).get(servidor)
    codigo, res = enviar(doc, servidor, token)
    if codigo == 201 and res.get("ok"):
        if res.get("token"):
            guardar_token(servidor, res["token"], ruta_tok)
        return True, res
    return False, explicar(codigo, res)


def preguntar(doc, servidor, entrada=input, salida=print):
    """Muestra el resumen y pregunta. Solo 's'/'si'/'y'/'yes' cuenta como si."""
    salida(f"Publish these results on {normalizar(servidor)}? This is sent:")
    salida(resumen(doc))
    try:
        r = entrada("Publish? [y/N] ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return False
    return r in ("y", "yes", "s", "si", "sí")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+", help="<machine>.share.json files written by measure.py (or data/machines files)")
    ap.add_argument("--server", "--results-server", dest="server", default=servidor_por_defecto(),
                    help=f"server address (also {VAR_SERVIDOR})")
    ap.add_argument("--yes", action="store_true", help="publish without asking")
    a = ap.parse_args()
    if not a.server:
        ap.error(f"no server: pass --server URL ({VAR_SERVIDOR} is off)")
    fallos = 0
    for f in a.files:
        try:
            doc = gi.migrar_v1(json.loads(Path(f).read_text(encoding="utf-8-sig")))
        except (OSError, ValueError) as e:
            print(f"{f}: could not read it ({e})")
            fallos += 1
            continue
        if not a.yes and not preguntar(doc, a.server):
            print("Not published.")
            continue
        ok, res = publicar(doc, a.server)
        if ok:
            print(f"Published. Run: {res.get('url')}")
            print(f"           History of this PC: {res.get('machine_url')}")
        else:
            print(res)
            fallos += 1
    return 0 if fallos == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
