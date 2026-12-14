#!/usr/bin/env python3
"""Local LLM Bench - results hub for your local network.

One PC acts as the "hub": it serves the page with every machine and receives the
results sent by the other PCs on the network. No git or GitHub needed.

  python tools/hub.py serve                 # this PC only: http://127.0.0.1:8000
  python tools/hub.py serve --lan           # whole local network (generates a token)
  python tools/hub.py upload data/machines/MY-PC.json --to http://192.168.0.10:8000 --token XXXX

The other PCs can also measure and upload in a single step:
  python tools/measure.py --upload http://192.168.0.10:8000 --token XXXX

The hub stores the results in data/ (or --data), in the same format as the repo,
so they can be committed later or sent with the issue form.

Security: by default it only listens on this PC (127.0.0.1). With --lan it listens
on the local network and requires a token to upload (generated if --token is not given).
It is not meant to be exposed to the internet. Only uses the standard library.
"""
import argparse
import datetime as dt
import hmac
import json
import re
import secrets
import socket
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
sys.path.insert(0, str(AQUI))
import machine_from_issue as edi  # noqa: E402
import build_index as gi  # noqa: E402

MAX_ENVIO = 4 * 1024 * 1024   # 4 MB por envio
VACIO = {"schema_version": gi.VERSION, "notice": "This hub has no machines yet.", "machines": [], "measurements": [],
         "server_measurements": [], "quality": []}


def _hora():
    return dt.datetime.now().strftime("%H:%M:%S")


def ip_local():
    """IP de esta PC en la red local (no manda ningun paquete: UDP 'connect' solo elige la interfaz)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.254.254.254", 1))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


# --------------------------------------------------------------------- servidor
class Central(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, direccion, datos, token=None, silencioso=False):
        super().__init__(direccion, Manejador)
        self.datos = Path(datos)
        self.token = token
        self.silencioso = silencioso
        self.cerrojo = threading.Lock()
        (self.datos / "machines").mkdir(parents=True, exist_ok=True)
        self.rebuild_index()

    def rebuild_index(self):
        """Arma data/index.json con los equipos que haya (por ejemplo si se copiaron archivos a mano)."""
        if not any((self.datos / "machines").glob("*.json")):
            return True
        r = subprocess.run([sys.executable, str(AQUI / "build_index.py"), "--migrate", "--data", str(self.datos)],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode != 0 and not self.silencioso:
            print(f"[{_hora()}] WARNING: some machine files have errors; the page may be out of date:")
            print(r.stderr.strip())
        return r.returncode == 0


class Manejador(BaseHTTPRequestHandler):
    server_version = "LocalLLMBench-Central/1"

    def log_message(self, formato, *args):
        if not self.server.silencioso:
            print(f"[{_hora()}] {self.client_address[0]} {formato % args}", flush=True)

    # --- respuestas
    def _enviar(self, codigo, cuerpo, tipo):
        self.send_response(codigo)
        self.send_header("Content-Type", tipo)
        self.send_header("Content-Length", str(len(cuerpo)))
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(cuerpo)

    def _json(self, codigo, obj):
        self._enviar(codigo, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def _archivo(self, ruta, tipo):
        if ruta.is_file():
            self._enviar(200, ruta.read_bytes(), tipo)
        else:
            self._json(404, {"ok": False, "errors": ["Not found."]})

    # --- GET
    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        ruta = self.path.split("?", 1)[0]
        datos = self.server.datos
        if ruta in ("/", "/index.html"):
            return self._archivo(RAIZ / "index.html", "text/html; charset=utf-8")
        if ruta == "/data/index.json":
            ind = datos / "index.json"
            if ind.is_file():
                return self._archivo(ind, "application/json; charset=utf-8")
            return self._json(200, VACIO)
        if ruta == "/data/translations.json":
            propia = datos / "translations.json"
            return self._archivo(propia if propia.is_file() else RAIZ / "data" / "translations.json",
                                 "application/json; charset=utf-8")
        m = re.match(r"^/data/machines/([A-Za-z0-9._-]{1,80})\.json$", ruta)
        if m and ".." not in m.group(1):
            return self._archivo(datos / "machines" / f"{m.group(1)}.json", "application/json; charset=utf-8")
        if ruta == "/api/status":
            n = len(list((datos / "machines").glob("*.json")))
            return self._json(200, {"ok": True, "schema_version": gi.VERSION, "machines": n,
                                    "requires_token": bool(self.server.token)})
        if ruta == "/api/machines":
            lista = []
            for f in sorted((datos / "machines").glob("*.json")):
                try:
                    d = gi.migrar_v1(json.loads(f.read_text(encoding="utf-8-sig")))
                    lista.append({"id": f.stem, "name": d["machine"].get("name", f.stem),
                                  "measurements": len(d.get("measurements", []))})
                except (ValueError, KeyError, OSError):
                    lista.append({"id": f.stem, "error": "invalid file"})
            return self._json(200, {"ok": True, "machines": lista})
        self._json(404, {"ok": False, "errors": ["Not found."]})

    # --- POST /api/machines
    def do_POST(self):
        try:
            largo = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            largo = 0
        if largo <= 0 or largo > MAX_ENVIO:
            self.close_connection = True
            return self._json(413 if largo > MAX_ENVIO else 400,
                              {"ok": False, "errors": [f"The upload must be between 1 byte and {MAX_ENVIO // 1024 // 1024} MB."]})
        # Se lee el envio antes de responder (aun para rechazarlo): si no, el cliente ve la conexion cortada
        crudo = self.rfile.read(largo)
        if self.path.split("?", 1)[0] != "/api/machines":
            return self._json(404, {"ok": False, "errors": ["Not found."]})
        if self.server.token:
            dado = self.headers.get("X-Token", "")
            auth = self.headers.get("Authorization", "")
            if auth.lower().startswith("bearer "):
                dado = auth[7:].strip()
            if not hmac.compare_digest(dado.encode(), self.server.token.encode()):
                return self._json(401, {"ok": False, "errors": ["Missing or wrong token (--token)."]})
        try:
            doc = json.loads(crudo.decode("utf-8-sig"))
        except (ValueError, UnicodeDecodeError) as e:
            return self._json(400, {"ok": False, "errors": [f"Invalid JSON: {e}"]})
        if not isinstance(doc, dict):
            return self._json(400, {"ok": False, "errors": ["Expected a machine file (a JSON object)."]})
        with self.server.cerrojo:  # un envio a la vez: escriben el mismo indice
            res = edi.procesar_doc(doc, self.server.datos)
        if res["ok"] and not self.server.silencioso:
            print(f"[{_hora()}] + {res['machine']}: {res['added']} new measurements"
                  + (f", {res['duplicates']} already present" if res['duplicates'] else ""), flush=True)
        self._json(200 if res["ok"] else 422, res)


def servir(puerto=8000, red=False, token=None, datos=None):
    datos = Path(datos or RAIZ / "data")
    host = "0.0.0.0" if red else "127.0.0.1"
    if red and not token:
        token = secrets.token_urlsafe(9)
    srv = Central((host, puerto), datos, token)
    ip = ip_local() if red else "127.0.0.1"
    url = f"http://{ip}:{srv.server_address[1]}"
    print(f"[{_hora()}] Results hub at {url}  (Ctrl+C to stop)")
    print(f"[{_hora()}] Data in: {datos}")
    if red:
        print(f"[{_hora()}] Upload token: {token}")
        print(f"[{_hora()}] From another PC on the network:")
        print(f"             python tools/measure.py --upload {url} --token {token}")
        print(f"             python tools/hub.py upload data/machines/<machine>.json --to {url} --token {token}")
        print(f"[{_hora()}] If it does not connect, allow Python through the firewall for private networks.")
    else:
        print(f"[{_hora()}] Only reachable from this PC. For the local network: --lan")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print(f"\n[{_hora()}] Hub stopped.")
    finally:
        srv.server_close()


# --------------------------------------------------------------------- cliente
def normalizar_url(url):
    url = url.strip().rstrip("/")
    if not re.match(r"^https?://", url):
        url = "http://" + url
    return url


def subir_doc(doc, url, token=None, timeout=60):
    """Manda un documento de equipo a una central. Devuelve (codigo_http, respuesta_dict)."""
    cuerpo = json.dumps(doc, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(normalizar_url(url) + "/api/machines", data=cuerpo, method="POST",
                                 headers={"Content-Type": "application/json; charset=utf-8"})
    if token:
        req.add_header("X-Token", token)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read().decode("utf-8"))
        except ValueError:
            return e.code, {"ok": False, "errors": [f"HTTP {e.code}"]}
    except (urllib.error.URLError, OSError) as e:
        return 0, {"ok": False, "errors": [f"Could not connect to {url}: {getattr(e, 'reason', e)}"]}


def informar(nombre, codigo, res):
    if res.get("ok"):
        print(f"[{_hora()}] OK {nombre}: {res['added']} new measurements in the hub"
              + (f", {res['duplicates']} already present" if res.get("duplicates") else ""))
        return True
    sin_cambios = codigo == 422 and any("already there" in e for e in res.get("errors", []))
    print(f"[{_hora()}] {'No changes' if sin_cambios else 'ERROR'} {nombre}:")
    for e in res.get("errors", [])[:20]:
        print(f"    - {e}")
    return sin_cambios


def subir(archivos, url, token=None):
    ok = True
    for a in archivos:
        try:
            doc = json.loads(Path(a).read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as e:
            print(f"[{_hora()}] ERROR {a}: {e}")
            ok = False
            continue
        codigo, res = subir_doc(doc, url, token)
        ok = informar(Path(a).name, codigo, res) and ok
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description="Local LLM Bench results hub for your local network.",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="starts the hub (page + API to receive results)")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--lan", action="store_true", help="listen on the local network (default: this PC only)")
    s.add_argument("--token", default=None, help="upload token (with --lan one is generated if missing)")
    s.add_argument("--data", default=None, help="data folder (default: the repo's data/)")
    u = sub.add_parser("upload", help="sends machine files to a hub")
    u.add_argument("files", nargs="+", help="data/machines/<machine>.json files")
    u.add_argument("--to", dest="url", required=True, help="hub address, e.g. http://192.168.0.10:8000")
    u.add_argument("--token", default=None)
    a = ap.parse_args()
    if a.cmd == "serve":
        servir(a.port, a.lan, a.token, a.data)
        return 0
    return subir(a.files, a.url, a.token)


if __name__ == "__main__":
    sys.exit(main())
