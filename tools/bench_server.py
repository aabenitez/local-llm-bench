#!/usr/bin/env python3
"""Local LLM Bench - public results server (to run on a VPS, behind a reverse proxy with HTTPS).

Each upload is a "run" with a short id assigned by the server, e.g. https://<server>/r/a7Kx92Qe.
Each PC is identified by its random uid (tools/machine_uid.py); its first upload receives a secret
token, and later uploads with that uid must bring it, so nobody else can post as that PC.
There are no user accounts and no IP addresses are stored.

  python tools/bench_server.py serve --db bench.sqlite3 --public-url https://bench.example.org
  python tools/bench_server.py import data/machines/*.json --db bench.sqlite3   # existing results
  python tools/bench_server.py hide a7Kx92Qe --db bench.sqlite3                 # moderation
  python tools/bench_server.py runs --db bench.sqlite3                          # latest runs

API (JSON):
  POST /api/runs               upload: a machine document (data/schema.json) with machine.uid;
                               header "Authorization: Bearer <token>" from the second upload on.
                               Answers {ok, id, url, machine_url, token (only the first time)}.
  GET  /api/runs/<id>          one run: its machine card and measurements
  GET  /api/machines/<uid>     one PC: its latest card(s) and list of runs
  GET  /api/runs?limit=N       latest runs
  GET  /data/index.json        every visible run, in the format of data/index.json (the page reads it)
  GET  /                       the results page (index.html)

Security: it listens on 127.0.0.1 by default (the reverse proxy forwards to it); uploads are limited
in size and per address per minute (in memory only); every upload is validated like the issue form.
Only uses the Python 3.8+ standard library (sqlite3 included).
"""
import argparse
import datetime as dt
import hashlib
import hmac
import json
import re
import secrets
import sqlite3
import string
import sys
import threading
import time
from collections import defaultdict, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
sys.path.insert(0, str(AQUI))
import build_index as gi  # noqa: E402
import machine_from_issue as edi  # noqa: E402
import machine_uid as mu  # noqa: E402

MAX_ENVIO = 2 * 1024 * 1024      # 2 MB por subida (un share.json de muchos modelos ocupa ~100 KB)
MAX_FILAS = 2000                 # mediciones por subida
LIMITE_SUBIDAS = (10, 600)       # 10 subidas cada 10 minutos por direccion
ALFABETO = string.ascii_letters + string.digits
LARGO_ID = 8
PATRON_ID = re.compile(r"^[A-Za-z0-9]{%d}$" % LARGO_ID)

ESQUEMA = """
CREATE TABLE IF NOT EXISTS machines (
    uid TEXT PRIMARY KEY,
    token_sha256 TEXT NOT NULL,
    created TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    uid TEXT NOT NULL REFERENCES machines(uid),
    created TEXT NOT NULL,
    machine_id TEXT NOT NULL,
    doc TEXT NOT NULL,
    n_rows INTEGER NOT NULL,
    hidden INTEGER NOT NULL DEFAULT 0,
    source TEXT NOT NULL DEFAULT 'upload'
);
CREATE INDEX IF NOT EXISTS runs_uid ON runs(uid, created);
"""


def _ahora():
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _hash(token):
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def nuevo_id():
    return "".join(secrets.choice(ALFABETO) for _ in range(LARGO_ID))


class ErrorSubida(Exception):
    def __init__(self, codigo, errores):
        super().__init__("; ".join(errores))
        self.codigo, self.errores = codigo, list(errores)


class Base:
    """La base SQLite: una conexion por llamada (los hilos del servidor no comparten conexiones)
    y un cerrojo para las escrituras."""

    def __init__(self, ruta):
        self.ruta = str(ruta)
        self.cerrojo = threading.Lock()
        self._indice = None              # cache de /data/index.json, se borra al escribir
        with self.conectar() as c:
            c.executescript(ESQUEMA)

    def conectar(self):
        c = sqlite3.connect(self.ruta, timeout=30)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA foreign_keys = ON")
        return c

    # ------------------------------------------------------------- escritura
    def subir(self, doc, token=None, origen="upload", confiar=False):
        """Valida y guarda una corrida. Devuelve {'id', 'uid', 'machine_id', 'token' (solo si la PC es nueva)}.
        confiar: no pide el token de una PC conocida (solo para importar archivos del administrador)."""
        if not isinstance(doc, dict):
            raise ErrorSubida(400, ["Expected a machine document (a JSON object)."])
        doc = gi.migrar_v1(doc)
        errores = edi.validar(doc)
        if errores:
            raise ErrorSubida(422, errores)
        ficha = doc["machine"]
        uid = ficha.get("uid")
        if not mu.es_valido(uid or ""):
            raise ErrorSubida(422, ["machine.uid is missing: update the tools (git pull) so measure.py adds it."])
        filas = list(doc.get("measurements") or [])
        srv = list(doc.get("server_measurements") or [])
        if not filas and not srv:
            raise ErrorSubida(422, ["The upload has no measurements."])
        if len(filas) + len(srv) > MAX_FILAS:
            raise ErrorSubida(413, [f"At most {MAX_FILAS} measurements per upload."])
        otras = sorted({str(m.get("machine")) for m in filas + srv if m.get("machine") != ficha["id"]})
        if otras:
            raise ErrorSubida(422, [f"Measurements of another machine ({', '.join(otras)}): upload one machine per run."])
        nuevo_token = None
        with self.cerrojo, self.conectar() as c:
            fila = c.execute("SELECT token_sha256 FROM machines WHERE uid = ?", (uid,)).fetchone()
            if fila is None:
                nuevo_token = secrets.token_urlsafe(32)
                c.execute("INSERT INTO machines(uid, token_sha256, created) VALUES (?, ?, ?)",
                          (uid, _hash(nuevo_token), _ahora()))
            elif not confiar and (not token or not hmac.compare_digest(_hash(token), fila["token_sha256"])):
                raise ErrorSubida(401, ["This machine uid already has results here and the upload did not bring its "
                                        "token (~/.local-llm-bench/token). Uploads from another PC need their own uid."])
            rid = nuevo_id()
            while c.execute("SELECT 1 FROM runs WHERE id = ?", (rid,)).fetchone():
                rid = nuevo_id()
            guardado = {"schema_version": gi.VERSION, "machine": ficha, "measurements": filas}
            if srv:
                guardado["server_measurements"] = srv
            c.execute("INSERT INTO runs(id, uid, created, machine_id, doc, n_rows, source) VALUES (?, ?, ?, ?, ?, ?, ?)",
                      (rid, uid, _ahora(), ficha["id"], json.dumps(guardado, ensure_ascii=False), len(filas) + len(srv),
                       origen))
            self._indice = None
        return {"id": rid, "uid": uid, "machine_id": ficha["id"], "token": nuevo_token}

    def ocultar(self, rid, oculto=True):
        with self.cerrojo, self.conectar() as c:
            n = c.execute("UPDATE runs SET hidden = ? WHERE id = ?", (1 if oculto else 0, rid)).rowcount
            self._indice = None
        return n == 1

    # --------------------------------------------------------------- lectura
    def corrida(self, rid):
        if not PATRON_ID.match(rid or ""):
            return None
        with self.conectar() as c:
            f = c.execute("SELECT * FROM runs WHERE id = ? AND hidden = 0", (rid,)).fetchone()
        if f is None:
            return None
        return {"id": f["id"], "uid": f["uid"], "created": f["created"], **json.loads(f["doc"])}

    @staticmethod
    def _resumen(f):
        doc = json.loads(f["doc"])
        filas = doc.get("measurements", []) + doc.get("server_measurements", [])
        return {"id": f["id"], "created": f["created"], "machine_id": f["machine_id"],
                "name": doc["machine"].get("name", f["machine_id"]), "rows": f["n_rows"],
                "models": sorted({m.get("model") for m in filas if m.get("model")})}

    def equipo(self, uid):
        if not mu.es_valido(uid or ""):
            return None
        with self.conectar() as c:
            fs = c.execute("SELECT * FROM runs WHERE uid = ? AND hidden = 0 ORDER BY created DESC", (uid,)).fetchall()
        if not fs:
            return None
        fichas = {}
        for f in fs:                     # la ficha mas reciente de cada modo (1gpu, 2gpu-layer...)
            fichas.setdefault(f["machine_id"], json.loads(f["doc"])["machine"])
        return {"uid": uid, "machines": list(fichas.values()), "runs": [self._resumen(f) for f in fs]}

    def ultimas(self, limite=20):
        with self.conectar() as c:
            fs = c.execute("SELECT * FROM runs WHERE hidden = 0 ORDER BY created DESC LIMIT ?",
                           (max(1, min(int(limite), 200)),)).fetchall()
        return [dict(self._resumen(f), uid=f["uid"]) for f in fs]

    def indice(self, calidad=()):
        """Todas las corridas visibles en el formato de data/index.json. Un equipo es (uid, id legible);
        si dos PCs tienen el mismo id legible, la que llego despues lleva el sufijo de su uid."""
        if self._indice is not None:
            return self._indice
        with self.conectar() as c:
            fs = c.execute("SELECT uid, machine_id, doc FROM runs WHERE hidden = 0 ORDER BY created").fetchall()
        grupos, orden = {}, []
        for f in fs:
            clave = (f["uid"], f["machine_id"])
            doc = json.loads(f["doc"])
            if clave not in grupos:
                grupos[clave] = {"machine": doc["machine"], "measurements": [], "server_measurements": [], "_ids": set()}
                orden.append(clave)
            g = grupos[clave]
            g["machine"] = doc["machine"]          # la ficha de la ultima corrida
            for lista in ("measurements", "server_measurements"):
                for m in doc.get(lista, []):
                    if m.get("id") not in g["_ids"]:   # la misma fila subida dos veces cuenta una
                        g["_ids"].add(m.get("id"))
                        g[lista].append(m)
        usados, docs = {}, []
        for uid, mid in orden:
            g = grupos[(uid, mid)]
            final = mid if mid not in usados else f"{mid}-{mu.sufijo(uid)}"
            usados[final] = uid
            doc = gi.renombrar_equipo({"schema_version": gi.VERSION, "machine": g["machine"],
                                       "measurements": g["measurements"],
                                       "server_measurements": g["server_measurements"]}, final)
            docs.append((None, doc))
        ind = gi.armar_indice(docs, calidad)
        ind["notice"] = "Generated by tools/bench_server.py from the uploaded runs."
        self._indice = ind
        return ind


class Limitador:
    """Cuenta subidas por direccion en memoria (no se guarda en ningun lado)."""

    def __init__(self, maximo, segundos):
        self.maximo, self.segundos = maximo, segundos
        self.vistas = defaultdict(deque)
        self.cerrojo = threading.Lock()

    def permitir(self, clave):
        ahora = time.monotonic()
        with self.cerrojo:
            q = self.vistas[clave]
            while q and ahora - q[0] > self.segundos:
                q.popleft()
            if len(q) >= self.maximo:
                return False
            q.append(ahora)
            return True


class Servidor(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, direccion, base, url_publica="", calidad=(), detras_de_proxy=False):
        super().__init__(direccion, Manejador)
        self.base = base
        self.url_publica = url_publica.rstrip("/")
        self.calidad = list(calidad)
        self.detras_de_proxy = detras_de_proxy
        self.limitador = Limitador(*LIMITE_SUBIDAS)


class Manejador(BaseHTTPRequestHandler):
    server_version = "LocalLLMBench"
    sys_version = ""

    def log_message(self, formato, *args):
        pass                                        # sin registro de direcciones

    def _enviar(self, codigo, cuerpo, tipo):
        self.send_response(codigo)
        self.send_header("Content-Type", tipo)
        self.send_header("Content-Length", str(len(cuerpo)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(cuerpo)

    def _json(self, codigo, obj):
        self._enviar(codigo, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def _archivo(self, ruta, tipo):
        try:
            self._enviar(200, Path(ruta).read_bytes(), tipo)
        except OSError:
            self._json(404, {"ok": False, "errors": ["Not found."]})

    def _url(self, ruta):
        return (self.server.url_publica or f"http://{self.headers.get('Host', 'localhost')}") + ruta

    def _direccion(self):
        # Detras del proxy todas las conexiones vienen de 127.0.0.1: se usa la que el proxy informa
        if self.server.detras_de_proxy:
            return (self.headers.get("X-Forwarded-For", "").split(",")[0].strip()) or self.client_address[0]
        return self.client_address[0]

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        ruta, _, consulta = self.path.partition("?")
        base = self.server.base
        if ruta in ("/", "/index.html") or re.match(r"^/(r|m)/[A-Za-z0-9-]+/?$", ruta):
            return self._archivo(RAIZ / "index.html", "text/html; charset=utf-8")
        if ruta == "/data/index.json":
            return self._json(200, base.indice(self.server.calidad))
        if ruta == "/data/translations.json":
            return self._archivo(RAIZ / "data" / "translations.json", "application/json; charset=utf-8")
        m = re.match(r"^/api/runs/([A-Za-z0-9]+)$", ruta)
        if m:
            r = base.corrida(m.group(1))
            return self._json(200, {"ok": True, **r}) if r else self._json(404, {"ok": False, "errors": ["No such run."]})
        if ruta == "/api/runs":
            lim = re.search(r"(?:^|&)limit=(\d+)", consulta)
            return self._json(200, {"ok": True, "runs": base.ultimas(int(lim.group(1)) if lim else 20)})
        m = re.match(r"^/api/machines/([0-9a-f-]+)$", ruta)
        if m:
            e = base.equipo(m.group(1))
            return self._json(200, {"ok": True, **e}) if e else self._json(404, {"ok": False, "errors": ["No such machine."]})
        if ruta == "/api/status":
            return self._json(200, {"ok": True, "schema_version": gi.VERSION, "server": "bench_server"})
        self._json(404, {"ok": False, "errors": ["Not found."]})

    def do_POST(self):
        try:
            largo = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            largo = 0
        if largo <= 0 or largo > MAX_ENVIO:
            self.close_connection = True
            return self._json(413 if largo > MAX_ENVIO else 400,
                              {"ok": False, "errors": [f"The upload must be between 1 byte and {MAX_ENVIO // 1024 // 1024} MB."]})
        crudo = self.rfile.read(largo)
        if self.path.split("?", 1)[0] != "/api/runs":
            return self._json(404, {"ok": False, "errors": ["Not found."]})
        if not self.server.limitador.permitir(self._direccion()):
            return self._json(429, {"ok": False, "errors": ["Too many uploads: try again in a few minutes."]})
        auth = self.headers.get("Authorization", "")
        token = auth[7:].strip() if auth.lower().startswith("bearer ") else None
        try:
            doc = json.loads(crudo.decode("utf-8-sig"))
            r = self.server.base.subir(doc, token)
        except (ValueError, UnicodeDecodeError) as e:
            return self._json(400, {"ok": False, "errors": [f"Invalid JSON: {e}"]})
        except ErrorSubida as e:
            return self._json(e.codigo, {"ok": False, "errors": e.errores})
        res = {"ok": True, "id": r["id"], "machine_id": r["machine_id"], "url": self._url(f"/r/{r['id']}"),
               "machine_url": self._url(f"/m/{r['uid']}")}
        if r["token"]:
            res["token"] = r["token"]
        self._json(201, res)


# ------------------------------------------------------------------------ comandos
def importar(base, rutas, uid_por_defecto=None):
    """Importa archivos de data/machines como corridas. Un archivo sin uid recibe uno nuevo.
    Devuelve [(archivo, id de corrida, uid, token o None)]."""
    out = []
    for ruta in rutas:
        doc = gi.migrar_v1(json.loads(Path(ruta).read_text(encoding="utf-8-sig")))
        if not doc["machine"].get("uid"):
            m = doc["machine"]
            doc["machine"] = {"id": m["id"], "uid": uid_por_defecto or mu.nuevo(),
                              **{k: v for k, v in m.items() if k != "id"}}
        # Otro archivo de una PC ya importada (otro modo de GPU): se agrega sin pedir su token
        r = base.subir(doc, origen="import", confiar=True)
        out.append((str(ruta), r["id"], doc["machine"]["uid"], r["token"]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="serve the page and the API")
    s.add_argument("--db", default="bench.sqlite3")
    s.add_argument("--host", default="127.0.0.1", help="127.0.0.1 behind a reverse proxy (default)")
    s.add_argument("--port", type=int, default=8080)
    s.add_argument("--public-url", default="", help="public address, for the links it answers (https://...)")
    s.add_argument("--behind-proxy", action="store_true",
                   help="trust X-Forwarded-For for the upload limit (only behind your own proxy)")
    s.add_argument("--quality", default=str(RAIZ / "data" / "quality.json"), help="quality results to include")
    i = sub.add_parser("import", help="import machine files (data/machines/*.json) as runs")
    i.add_argument("files", nargs="+")
    i.add_argument("--db", default="bench.sqlite3")
    for nombre, ayuda in (("hide", "hide a run (moderation)"), ("unhide", "show a hidden run again")):
        h = sub.add_parser(nombre, help=ayuda)
        h.add_argument("run")
        h.add_argument("--db", default="bench.sqlite3")
    r = sub.add_parser("runs", help="list the latest runs")
    r.add_argument("--db", default="bench.sqlite3")
    r.add_argument("--limit", type=int, default=20)
    a = ap.parse_args()
    base = Base(a.db)

    if a.cmd == "serve":
        errores = []
        calidad = gi.cargar_calidad(Path(a.quality), errores) if Path(a.quality).is_file() else []
        srv = Servidor((a.host, a.port), base, a.public_url, calidad, a.behind_proxy)
        print(f"Serving on http://{a.host}:{srv.server_address[1]}  (database {a.db})  Ctrl+C to stop", flush=True)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            srv.server_close()
        return 0
    if a.cmd == "import":
        for archivo, rid, uid, token in importar(base, a.files):
            print(f"{archivo}: run {rid}, uid {uid}" + (f", token {token}" if token else ""))
        print("Keep each token: the PC with that uid needs it to upload (~/.local-llm-bench/token).")
        return 0
    if a.cmd in ("hide", "unhide"):
        ok = base.ocultar(a.run, a.cmd == "hide")
        print("OK" if ok else f"No run {a.run}")
        return 0 if ok else 1
    if a.cmd == "runs":
        for x in base.ultimas(a.limit):
            print(f"{x['id']}  {x['created']}  {x['uid']}  {x['machine_id']}  {x['rows']} rows  {', '.join(x['models'])}")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
