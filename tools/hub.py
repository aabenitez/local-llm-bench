#!/usr/bin/env python3
"""Local LLM Bench - central de resultados en tu red local.

Una PC hace de "central": sirve la pagina con todos los equipos y recibe los
resultados que le mandan las demas PCs de la red. No hace falta git ni GitHub.

  python tools/hub.py servir                 # solo en esta PC: http://127.0.0.1:8000
  python tools/hub.py servir --red           # para toda la red local (genera un token)
  python tools/hub.py subir data/machines/MI-PC.json --a http://192.168.0.10:8000 --token XXXX

Desde las otras PCs tambien se puede medir y subir en un solo paso:
  python tools/measure.py --subir http://192.168.0.10:8000 --token XXXX

La central guarda los resultados en data/ (o en --datos), con el mismo formato
que el repo, asi que despues se pueden commitear o mandar con el formulario de issue.

Seguridad: por defecto solo escucha en esta PC (127.0.0.1). Con --red escucha en
la red local y exige un token para subir datos (lo genera si no se pasa --token).
No esta pensada para exponerse a internet. Solo usa la biblioteca estandar.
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
VACIO = {"version_esquema": gi.VERSION, "aviso": "Todavia no hay equipos en esta central.", "equipos": [], "mediciones": []}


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
        r = subprocess.run([sys.executable, str(AQUI / "build_index.py"), "--datos", str(self.datos)],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode != 0 and not self.silencioso:
            print(f"[{_hora()}] AVISO: hay archivos de equipo con errores; la pagina puede quedar desactualizada:")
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
            self._json(404, {"ok": False, "errores": ["No existe."]})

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
        if ruta == "/api/estado":
            n = len(list((datos / "machines").glob("*.json")))
            return self._json(200, {"ok": True, "version_esquema": gi.VERSION, "equipos": n,
                                    "pide_token": bool(self.server.token)})
        if ruta == "/api/equipos":
            lista = []
            for f in sorted((datos / "machines").glob("*.json")):
                try:
                    d = json.loads(f.read_text(encoding="utf-8-sig"))
                    lista.append({"id": f.stem, "nombre": d["equipo"].get("nombre", f.stem),
                                  "mediciones": len(d.get("mediciones", []))})
                except (ValueError, KeyError, OSError):
                    lista.append({"id": f.stem, "error": "archivo invalido"})
            return self._json(200, {"ok": True, "equipos": lista})
        self._json(404, {"ok": False, "errores": ["No existe."]})

    # --- POST /api/equipos
    def do_POST(self):
        try:
            largo = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            largo = 0
        if largo <= 0 or largo > MAX_ENVIO:
            self.close_connection = True
            return self._json(413 if largo > MAX_ENVIO else 400,
                              {"ok": False, "errores": [f"El envio tiene que tener entre 1 byte y {MAX_ENVIO // 1024 // 1024} MB."]})
        # Se lee el envio antes de responder (aun para rechazarlo): si no, el cliente ve la conexion cortada
        crudo = self.rfile.read(largo)
        if self.path.split("?", 1)[0] != "/api/equipos":
            return self._json(404, {"ok": False, "errores": ["No existe."]})
        if self.server.token:
            dado = self.headers.get("X-Token", "")
            auth = self.headers.get("Authorization", "")
            if auth.lower().startswith("bearer "):
                dado = auth[7:].strip()
            if not hmac.compare_digest(dado.encode(), self.server.token.encode()):
                return self._json(401, {"ok": False, "errores": ["Falta el token o es incorrecto (--token). / Missing or wrong token."]})
        try:
            doc = json.loads(crudo.decode("utf-8-sig"))
        except (ValueError, UnicodeDecodeError) as e:
            return self._json(400, {"ok": False, "errores": [f"JSON invalido: {e}"]})
        if not isinstance(doc, dict):
            return self._json(400, {"ok": False, "errores": ["Se espera el archivo de un equipo (un objeto JSON)."]})
        with self.server.cerrojo:  # un envio a la vez: escriben el mismo indice
            res = edi.procesar_doc(doc, self.server.datos)
        if res["ok"] and not self.server.silencioso:
            print(f"[{_hora()}] + {res['equipo']}: {res['agregadas']} mediciones nuevas"
                  + (f", {res['repetidas']} ya estaban" if res["repetidas"] else ""), flush=True)
        self._json(200 if res["ok"] else 422, res)


def servir(puerto=8000, red=False, token=None, datos=None):
    datos = Path(datos or RAIZ / "data")
    host = "0.0.0.0" if red else "127.0.0.1"
    if red and not token:
        token = secrets.token_urlsafe(9)
    srv = Central((host, puerto), datos, token)
    ip = ip_local() if red else "127.0.0.1"
    url = f"http://{ip}:{srv.server_address[1]}"
    print(f"[{_hora()}] Central de resultados en {url}  (Ctrl+C para cortar)")
    print(f"[{_hora()}] Datos en: {datos}")
    if red:
        print(f"[{_hora()}] Token para subir resultados: {token}")
        print(f"[{_hora()}] Desde otra PC de la red:")
        print(f"             python tools/measure.py --subir {url} --token {token}")
        print(f"             python tools/hub.py subir data/machines/<equipo>.json --a {url} --token {token}")
        print(f"[{_hora()}] Si no conecta, permitir Python en el firewall para redes privadas.")
    else:
        print(f"[{_hora()}] Solo accesible desde esta PC. Para la red local: --red")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print(f"\n[{_hora()}] Central detenida.")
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
    req = urllib.request.Request(normalizar_url(url) + "/api/equipos", data=cuerpo, method="POST",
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
            return e.code, {"ok": False, "errores": [f"HTTP {e.code}"]}
    except (urllib.error.URLError, OSError) as e:
        return 0, {"ok": False, "errores": [f"No se pudo conectar con {url}: {getattr(e, 'reason', e)}"]}


def informar(nombre, codigo, res):
    if res.get("ok"):
        print(f"[{_hora()}] OK {nombre}: {res['agregadas']} mediciones nuevas en la central"
              + (f", {res['repetidas']} ya estaban" if res.get("repetidas") else ""))
        return True
    print(f"[{_hora()}] {'Sin cambios' if codigo == 422 and any('ya estaban' in e for e in res.get('errores', [])) else 'ERROR'} {nombre}:")
    for e in res.get("errores", [])[:20]:
        print(f"    - {e}")
    return codigo == 422 and any("ya estaban" in e for e in res.get("errores", []))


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
    ap = argparse.ArgumentParser(description="Central de resultados de Local LLM Bench en tu red local.",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("servir", help="levanta la central (pagina + API para recibir resultados)")
    s.add_argument("--puerto", type=int, default=8000)
    s.add_argument("--red", action="store_true", help="escuchar en la red local (por defecto, solo esta PC)")
    s.add_argument("--token", default=None, help="token para subir datos (con --red se genera uno si falta)")
    s.add_argument("--datos", default=None, help="carpeta de datos (por defecto data/ del repo)")
    u = sub.add_parser("subir", help="manda archivos de equipo a una central")
    u.add_argument("archivos", nargs="+", help="archivos data/machines/<equipo>.json")
    u.add_argument("--a", dest="url", required=True, help="direccion de la central, ej. http://192.168.0.10:8000")
    u.add_argument("--token", default=None)
    a = ap.parse_args()
    if a.cmd == "servir":
        servir(a.puerto, a.red, a.token, a.datos)
        return 0
    return subir(a.archivos, a.url, a.token)


if __name__ == "__main__":
    sys.exit(main())
