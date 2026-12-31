#!/usr/bin/env python3
"""Local LLM Bench - control panel in the browser.

Starts a small web server on this PC (only 127.0.0.1) and opens a page from
which you can:

  - see the machine (CPU, RAM, GPUs) and the checks before measuring;
  - pick the models to measure, with a suggestion based on the hardware:
    the reference models (the HP ones, comparable with every machine) that fit
    in the VRAM and the RAM;
  - see which ones are already downloaded and how much the rest weigh;
  - start and stop the measurement and follow it live (model, phase,
    temperature, power, VRAM) with the results as they come out.

The measurement itself is tools/measure.py, the same as from the console: the
panel runs it with --only <models> --events and reads its progress.

  python tools/panel.py                 # opens http://127.0.0.1:8770
  python tools/panel.py --port 9000 --no-browser

Only uses the Python 3.8+ standard library.
"""
import argparse
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
sys.path.insert(0, str(AQUI))
import checks as chk  # noqa: E402
import runlock as rl  # noqa: E402
import measure as med  # noqa: E402
import publish as pub  # noqa: E402

PUERTO = 8770
MAX_LINEAS = 3000

# Tamano aproximado de descarga (GiB) de los modelos de models.txt que todavia no se midieron en
# ningun equipo (los medidos salen de data/index.json y los descargados, de la cache). Sacado de la
# API de Hugging Face en diciembre de 2026.
TAMANO_GIB = {
    "qwen3-8b-q4": 4.68, "qwen3-8b-q8": 8.11, "llama3.1-8b-q4": 4.58, "qwen3-14b-q4": 8.38,
    "mistral-24b-q4": 13.35, "gemma3-27b-q4": 15.41, "gemma3-27b-q8": 26.74, "qwen3-32b-q4": 18.4,
    "qwen3-32b-q8": 32.43, "qwen3-30b-a3b-q4": 17.28, "gpt-oss-120b": 59.03, "llama3.3-70b-iq4": 35.3,
    "glm-4.5-air-q4": 67.96, "qwen2.5-1.5b-q4": 1.04, "gemma4-e2b-q4": 3.12,
}

# Margen de VRAM que dejan el contexto (hasta 16k), la cache KV y el escritorio
MARGEN_VRAM_GIB = 1.5


# ----------------------------------------------------------------- modelos y sugerencia
def tamano_en_cache(repo_cuant, cache=None):
    """GiB de los GGUF (sin mmproj) del repo:cuant en la cache de Hugging Face, o None."""
    repo, _, cuant = repo_cuant.partition(":")
    snaps = (cache or med.dir_cache_hf()) / ("models--" + repo.replace("/", "--")) / "snapshots"
    if not snaps.is_dir():
        return None
    cuant = cuant.lower()
    total = 0
    for g in snaps.rglob("*.gguf"):
        n = g.name.lower()
        if "mmproj" not in n and cuant in n:
            try:
                total += g.stat().st_size
            except OSError:
                pass
    return round(total / 2**30, 2) if total else None


def tamanos_medidos(indice):
    """{modelo visible: GiB} de las mediciones de data/index.json."""
    out = {}
    for r in indice.get("measurements", []):
        if r.get("size_gib"):
            out[r["model"]] = max(out.get(r["model"], 0), r["size_gib"])
    return out


def ultimos_resultados(indice, equipo):
    """{modelo visible: {"tg_tps", "pp_tps", "date"}} a contexto 0 y flash attention on, del equipo."""
    out = {}
    for r in indice.get("measurements", []):
        if r.get("machine") != equipo or r.get("depth") != 0 or r.get("flash_attn", "on") != "on" or r.get("test"):
            continue
        prev = out.get(r["model"])
        if prev is None or (r.get("date") or "") >= prev["date"]:
            out[r["model"]] = {"tg_tps": r.get("tg_tps"), "pp_tps": r.get("pp_tps"), "date": r.get("date") or ""}
    return out


def descarga_moe(extra):
    return bool(re.search(r"(--n-cpu-moe|-ncmoe)\s+\d+", extra or ""))


def sugerir(modelo, tamano, hw):
    """Decide si un modelo entra en el equipo y si se sugiere medirlo.

    hw: {"vram_gib": VRAM de la GPU (None = solo CPU), "gpus": GPUs del mismo backend, "ram_gib": RAM utilizable}
    Devuelve {"fit": "vram" | "tight" | "vram+ram" | "ram" | "no" | "unknown", "suggested": bool, "reason": texto}.
    """
    ram = hw.get("ram_gib") or 0
    gpus = hw.get("gpus") or 0
    vram = hw.get("vram_gib")
    if modelo["gpus_min"] > max(gpus, 1):
        return {"fit": "no", "suggested": False, "reason": f"needs {modelo['gpus_min']} GPUs"}
    if ram and ram < modelo["ram_min"] * 0.9:   # mismo criterio que measure.py para saltearlo
        return {"fit": "no", "suggested": False, "reason": f"needs {modelo['ram_min']:g} GB of RAM"}
    referencia = modelo["nombre"] in med.GRUPO_HP
    if tamano is None:
        return {"fit": "unknown", "suggested": False, "reason": "size unknown"}
    if vram is None:
        if tamano > ram * 0.7:
            return {"fit": "no", "suggested": False, "reason": f"{tamano:g} GiB does not fit in {ram:g} GB of RAM"}
        return {"fit": "ram", "suggested": modelo["nombre"] in med.GRUPO_LIVIANO,
                "reason": "CPU only" + ("" if tamano <= 8 else ": slow, it is big")}
    vram_total = vram * (modelo["gpus_min"] if modelo["gpus_min"] > 1 else 1)
    if descarga_moe(modelo["extra_2gpu"] if modelo["gpus_min"] > 1 and modelo["extra_2gpu"] else modelo["extra"]):
        if tamano > vram_total + ram * 0.7:
            return {"fit": "no", "suggested": False, "reason": "does not fit in VRAM + RAM"}
        return {"fit": "vram+ram", "suggested": False,
                "reason": "part of the MoE experts goes to the CPU and RAM (--n-cpu-moe)"}
    if tamano + MARGEN_VRAM_GIB <= vram_total:
        return {"fit": "vram", "suggested": referencia, "reason": "reference model" if referencia else ""}
    if tamano <= vram_total + 0.5:
        return {"fit": "tight", "suggested": False, "reason": f"just fits in {vram_total:g} GB of VRAM"}
    return {"fit": "no", "suggested": False, "reason": f"{tamano:g} GiB does not fit in {vram_total:g} GB of VRAM"}


def lista_modelos(ruta_modelos, indice, hw, equipo, cache=None, referencia=None):
    """referencia: otro indice de donde sacar tamanos (el del repo, si los datos van en otra carpeta)."""
    medidos = {**tamanos_medidos(referencia or {}), **tamanos_medidos(indice)}
    ultimos = ultimos_resultados(indice, equipo)
    con_8 = {r["model"]: r.get("total_tps") for r in indice.get("server_measurements", [])
             if r.get("machine") == equipo and r.get("users") == 8}      # para estimar MMLU-Pro
    out = []
    for m in med.leer_modelos(ruta_modelos):
        visible = med.NOMBRE_VISIBLE.get(m["nombre"], m["nombre"])
        descargado = med.ya_descargado(m["repo"], cache)
        # Primero lo medido (el modelo que carga llama-bench); la cache puede tener otros GGUF del mismo repo
        tam = medidos.get(visible) or (tamano_en_cache(m["repo"], cache) if descargado else None) \
            or TAMANO_GIB.get(m["nombre"])
        s = sugerir(m, tam, hw)
        if s["fit"] == "tight" and visible in ultimos:
            # Entra justo, pero en este equipo ya se midio: anda
            s = {"fit": "vram", "suggested": m["nombre"] in med.GRUPO_HP, "reason": "already measured on this machine"}
        out.append({"name": m["nombre"], "visible": visible, "repo": m["repo"],
                    "quant": med.cuantizacion("", m["repo"]) if ":" in m["repo"] else "",
                    "size_gib": tam, "ram_min": m["ram_min"], "gpus_min": m["gpus_min"], "args": m["extra"],
                    "downloaded": descargado, "reference": m["nombre"] in med.GRUPO_HP,
                    "last": ultimos.get(visible), "tps_8": con_8.get(visible), **s})
    return out


# ----------------------------------------------------------------- hardware
def leer_hardware(bench):
    """CPU, RAM, GPUs (llama-bench --list-devices) y el id del equipo, como measure.py."""
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    devs = med.parsear_dispositivos(med._salida_completa([bench, "--list-devices"])) if bench else []
    cpu = med.info_cpu()
    ram_inst, ram_util, ram_mts, _ = med.info_ram()
    d0 = devs[0] if devs else None
    backend = d0["backend"] if d0 else "CPU"
    mismos = [d for d in devs if d0 and d["backend"] == backend]
    return {
        "machine": med.equipo_base(cpu, ram_inst, d0), "cpu": cpu, "os": med.info_so(),
        "ram_gb": ram_inst, "ram_usable_gb": ram_util, "ram_mts": ram_mts, "backend": backend,
        "gpus": [{"id": d["id"], "name": med.nombre_gpu(d), "vram_gib": round(d["mem_mib"] / 1024, 1),
                  "backend": d["backend"]} for d in devs],
        "same_backend": len(mismos),
        "modes": (["1gpu", "2gpu-layer"] + (["2gpu-tensor"] if backend == "CUDA" else [])) if len(mismos) >= 2 else ["1gpu"],
        "bench": bench, "server": bool(bench and med.sb.buscar_server(bench)),
        "_devs": devs,
    }


def hw_para_sugerir(hw):
    g = hw["gpus"][0] if hw["gpus"] else None
    return {"vram_gib": g["vram_gib"] if g else None, "gpus": hw["same_backend"], "ram_gib": hw["ram_usable_gb"]}


def controles(hw, datos):
    devs = hw["_devs"]
    d0 = devs[0] if devs else None
    indices, amd, nombres = [], [], {}
    if hw["backend"] == "CUDA":
        indices = [int(re.sub(r"\D", "", d0["id"]) or 0)]
    elif hw["backend"] in ("Vulkan", "ROCm") and d0:
        t = chk.tarjeta_amd(devs, d0, chk.tarjetas_amd())
        if t:
            amd, nombres = [t], {str(t): med.nombre_gpu(d0)}
    res = chk.controlar(hw["ram_mts"], Path(datos) / "machines", hw["machine"], indices, amd=amd, nombres_amd=nombres)
    return [{"level": n, "text": t} for n, t in res]


# ----------------------------------------------------------------- la medicion
def armar_comando(pedido, nombres_validos, modos_validos, datos):
    """Valida lo que pide la pagina y arma los argumentos de measure.py. Devuelve (argv, error)."""
    modelos = pedido.get("models") or []
    if not isinstance(modelos, list) or not modelos:
        return None, "Pick at least one model."
    malos = [m for m in modelos if m not in nombres_validos]
    if malos:
        return None, "Unknown models: " + ", ".join(map(str, malos))
    suite = pedido.get("suite", "bench")
    if suite not in ("bench", "server", "all", "long", "kv", "spec"):
        return None, "Invalid suite."
    modos = pedido.get("modes") or ["1gpu"]
    if not isinstance(modos, list) or any(m not in modos_validos for m in modos):
        return None, "Invalid GPU modes."
    reps = pedido.get("reps")            # None: las de siempre, segun el contexto (measure.tandas)
    try:
        reps = None if reps is None else int(reps)
    except (TypeError, ValueError):
        return None, "Invalid repetitions."
    if reps is not None and not 1 <= reps <= 10:
        return None, "Repetitions must be between 1 and 10."
    argv = [sys.executable, "-u", str(AQUI / "measure.py"), "--events", "--no-live",
            "--only", ",".join(modelos), "--suite", suite, "--modes", " ".join(modos),
            "--data", str(datos)]
    if reps is not None:
        argv += ["--reps", str(reps)]
    if pedido.get("light"):
        argv.append("--light")
    if pedido.get("no_save"):
        argv.append("--no-save")
    if pedido.get("wait"):
        argv.append("--wait")
    if pedido.get("tune_moe"):
        argv.append("--tune-moe")
    if pedido.get("mmlu_pro"):
        if pedido["mmlu_pro"] not in ("sample", "full"):
            return None, "Invalid MMLU-Pro option."
        argv += ["--mmlu-pro", pedido["mmlu_pro"]]
    return argv, None


class Corrida:
    """Una corrida de measure.py: guarda la salida, el estado que mandan los eventos y permite cortarla."""

    def __init__(self, ruta_candado=None):
        self.lock = threading.Lock()
        self.proc = None
        self.ruta_candado = ruta_candado or rl.RUTA
        self.reiniciar()

    def reiniciar(self):
        self.lineas = []          # (n, texto)
        self.n = 0
        self.estado = {"running": False, "plan": None, "checks": None, "current": None, "phase": None,
                       "live": None, "results": [], "server_results": [], "fails": [], "skips": [],
                       "downloads": [], "done": None, "exit_code": None, "stopped": False, "started": None,
                       "waiting": None, "busy": None, "mmlu": None, "mmlu_results": [], "mmlu_fails": []}

    def activa(self):
        return self.proc is not None and self.proc.poll() is None

    def iniciar(self, argv):
        with self.lock:
            if self.activa():
                return False
            self.reiniciar()
            env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", **{rl.VAR_ORIGEN: "panel"})
            extra = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" \
                else {"start_new_session": True}
            self.proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                         env=env, cwd=str(RAIZ), text=True, encoding="utf-8", errors="replace", **extra)
            self.estado.update(running=True, started=time.time())
        threading.Thread(target=self._leer, args=(self.proc,), daemon=True).start()
        return True

    def _leer(self, proc):
        with proc.stdout:
            for linea in proc.stdout:
                self.procesar(linea)
        codigo = proc.wait()
        with self.lock:
            self.estado.update(running=False, exit_code=codigo, current=None, phase=None, live=None)

    def procesar(self, linea):
        linea = linea.rstrip("\r\n")
        if "\r" in linea:
            linea = linea.rsplit("\r", 1)[-1]
        with self.lock:
            if linea.startswith("@@"):
                try:
                    ev = json.loads(linea[2:])
                except ValueError:
                    ev = None
                if isinstance(ev, dict):
                    self._evento(ev)
                    return
            self.n += 1
            self.lineas.append((self.n, linea))
            if len(self.lineas) > MAX_LINEAS:
                del self.lineas[:len(self.lineas) - MAX_LINEAS]

    def _evento(self, ev):
        e, t = self.estado, ev.get("type")
        if t == "live":
            e["live"] = ev
        elif t == "plan":
            e["plan"], e["waiting"] = ev, None
        elif t == "checks":
            e["checks"], e["waiting"] = ev.get("items"), None
        elif t == "waiting":
            e["waiting"] = ev.get("holder") or {}
        elif t == "busy":
            e["busy"] = ev.get("holder") or {}
        elif t == "model":
            e["current"], e["phase"], e["live"] = ev, None, None
        elif t in ("bench", "server", "download", "tune", "long", "kv", "spec"):
            e["phase"] = {"what": t, "mode": ev.get("mode")}
            if t == "spec":
                e["phase"]["kind"] = ev.get("kind")
            if t in ("long", "kv"):
                e["phase"].update(depth=ev.get("depth"), kv=ev.get("kv"))
            if t == "tune" and ev.get("depth"):
                e["phase"]["depth"] = ev.get("depth")
            if t == "download":
                e["downloads"].append(ev.get("name"))
        elif t == "result":
            e["results"].append(ev)
            e["live"] = None
        elif t == "server_result":
            e["server_results"].append(ev)
        elif t == "fail":
            e["fails"].append(ev)
        elif t == "skip":
            e["skips"].append(ev)
        elif t == "done":
            e["done"] = ev
        elif t == "mmlu":                    # MMLU-Pro va despues de "done": la velocidad ya quedo guardada
            e["mmlu"], e["current"], e["phase"], e["live"] = ev, None, None, None
        elif t == "mmlu_result":
            e["mmlu_results"].append(ev)
        elif t == "mmlu_fail":
            e["mmlu_fails"].append(ev)

    def detener(self):
        """Corta measure.py y lo que haya lanzado (llama-bench, llama-server)."""
        with self.lock:
            p = self.proc
            if p is None or p.poll() is not None:
                return False
            self.estado["stopped"] = True
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)
        else:
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except OSError:
                p.terminate()
        return True

    def detener_otra(self, pid):
        """Corta la medicion de otro (la consola) si es la que tiene el candado ahora."""
        d = rl.quien(self.ruta_candado)
        propio = self.proc.pid if self.activa() else None
        if not d or not pid or d.get("pid") != pid or pid in (propio, os.getpid()):
            return False
        if os.name == "nt":
            r = subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
            return r.returncode == 0
        try:
            os.kill(pid, signal.SIGTERM)     # measure.py lo toma como Ctrl+C y corta llama-bench
            return True
        except OSError:
            return False

    def para_compartir(self, consulta=""):
        """(codigo HTTP, respuesta) con el contenido de un <equipo>.share.json de la ultima corrida, para
        el boton de compartir. Solo lee archivos que measure.py anuncio en su evento "done", dentro de la
        carpeta de esa corrida."""
        m = re.search(r"(?:^|&)i=(\d+)", consulta or "")
        i = int(m.group(1)) if m else 0
        with self.lock:
            done = self.estado.get("done") or {}
        lista = done.get("share") or []
        if not 0 <= i < len(lista):
            return 404, {"ok": False, "error": "Nothing to share from the last run."}
        try:
            ruta = Path(lista[i]["path"]).resolve()
            carpeta = Path(done.get("output") or "").resolve()
            if ruta.parent != carpeta or not ruta.name.endswith(".share.json"):
                return 403, {"ok": False, "error": "Forbidden."}
            texto = ruta.read_text(encoding="utf-8")
        except (OSError, KeyError, TypeError, ValueError):
            return 404, {"ok": False, "error": "The file to share was not found."}
        return 200, {"ok": True, "content": texto, "path": str(ruta), "form": done.get("form"),
                     "fits": bool(lista[i].get("fits", True)), "machine": lista[i].get("machine")}

    def foto(self, desde=0):
        otra = None if self.activa() else rl.quien(self.ruta_candado)
        with self.lock:
            e = dict(self.estado)
            e["other"] = otra
            e["lines"] = [{"n": n, "text": t} for n, t in self.lineas if n > desde]
            e["last_line"] = self.n
            if e["started"]:
                e["elapsed"] = round(time.time() - e["started"])
            return e


# ----------------------------------------------------------------- servidor
class Panel(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, direccion, datos, modelos, bench, leer_hw=True, servidor=None, inicio=False):
        super().__init__(direccion, Manejador)
        self.servidor = servidor           # servidor publico de resultados (boton "Publicar"); None = sin boton
        self.inicio = inicio               # la primera vez de alguien: el panel arranca con pocos modelos elegidos
        self.datos = Path(datos)
        self.modelos = Path(modelos)
        self.bench = bench
        self.corrida = Corrida()
        self.hw = None
        self.hw_error = None
        if leer_hw:
            threading.Thread(target=self._cargar_hw, daemon=True).start()

    def _cargar_hw(self):
        try:
            self.hw = leer_hardware(self.bench)
        except Exception as e:   # noqa: BLE001 - se muestra en la pagina
            self.hw_error = str(e)

    def indice_repo(self):
        try:
            return json.loads((RAIZ / "data" / "index.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def indice(self):
        try:
            return json.loads((self.datos / "index.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}


class Manejador(BaseHTTPRequestHandler):
    server_version = "LocalLLMBench-Panel/1"

    def log_message(self, formato, *args):
        pass

    def _enviar(self, codigo, cuerpo, tipo):
        self.send_response(codigo)
        self.send_header("Content-Type", tipo)
        self.send_header("Content-Length", str(len(cuerpo)))
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(cuerpo)

    def _json(self, codigo, obj):
        self._enviar(codigo, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def _archivo(self, ruta, tipo):
        if ruta.is_file():
            return self._enviar(200, ruta.read_bytes(), tipo)
        self._json(404, {"ok": False, "error": "Not found."})

    def _host_ok(self):
        """Solo se atiende a 127.0.0.1/localhost (evita que otra pagina use el panel con DNS rebinding)."""
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]").lower()
        return host in ("127.0.0.1", "localhost", "::1")

    def do_GET(self):
        if not self._host_ok():
            return self._json(403, {"ok": False, "error": "Forbidden host."})
        ruta, _, consulta = self.path.partition("?")
        s = self.server
        if ruta in ("/", "/panel.html"):
            return self._archivo(AQUI / "panel.html", "text/html; charset=utf-8")
        if ruta == "/index.html":
            return self._archivo(RAIZ / "index.html", "text/html; charset=utf-8")
        if ruta in ("/data/index.json", "/data/translations.json"):
            nombre = ruta.rsplit("/", 1)[1]
            propio = s.datos / nombre
            return self._archivo(propio if propio.is_file() else RAIZ / "data" / nombre, "application/json; charset=utf-8")
        if ruta == "/api/info":
            if s.hw is None:
                return self._json(200, {"ready": False, "error": s.hw_error})
            hw = {k: v for k, v in s.hw.items() if not k.startswith("_")}
            modelos = lista_modelos(s.modelos, s.indice(), hw_para_sugerir(s.hw), s.hw["machine"], referencia=s.indice_repo())
            return self._json(200, {"ready": True, "hardware": hw, "models": modelos,
                                    "server": pub.normalizar(s.servidor) if s.servidor else None, "starter": s.inicio})
        if ruta == "/api/checks":
            if s.hw is None:
                return self._json(200, {"ready": False})
            return self._json(200, {"ready": True, "checks": controles(s.hw, s.datos)})
        if ruta == "/api/share":
            return self._json(*s.corrida.para_compartir(consulta))
        if ruta == "/api/status":
            m = re.search(r"(?:^|&)since=(\d+)", consulta)
            return self._json(200, s.corrida.foto(int(m.group(1)) if m else 0))
        self._json(404, {"ok": False, "error": "Not found."})

    def do_POST(self):
        # Se lee el cuerpo antes de responder, aun para rechazarlo: si no, en Windows el cliente ve la
        # conexion cortada (ConnectionResetError) mientras todavia esta mandando el pedido
        try:
            largo = min(int(self.headers.get("Content-Length") or 0), 65536)
            crudo = self.rfile.read(largo) if largo > 0 else b""
        except (ValueError, OSError):
            crudo = None
        # El encabezado propio obliga al navegador a una consulta previa (CORS) que este servidor no
        # contesta: otra pagina abierta no puede lanzar ni cortar mediciones.
        if not self._host_ok() or self.headers.get("X-Panel") != "1":
            return self._json(403, {"ok": False, "error": "Forbidden."})
        s = self.server
        try:
            pedido = json.loads(crudo or b"{}")
        except (ValueError, TypeError):
            return self._json(400, {"ok": False, "error": "Invalid JSON."})
        if self.path == "/api/run":
            if s.hw is None:
                return self._json(409, {"ok": False, "error": "Still reading the hardware."})
            if not s.hw["bench"]:
                return self._json(409, {"ok": False, "error": "llama-bench was not found (see the README)."})
            nombres = {m["nombre"] for m in med.leer_modelos(s.modelos)}
            argv, err = armar_comando(pedido, nombres, s.hw["modes"], s.datos)
            if err:
                return self._json(400, {"ok": False, "error": err})
            if (pedido.get("suite", "bench") in ("server", "all", "spec") or pedido.get("mmlu_pro")) and not s.hw["server"]:
                return self._json(409, {"ok": False, "error": "llama-server was not found next to llama-bench."})
            if s.modelos != RAIZ / "models.txt":
                argv += ["--models", str(s.modelos)]
            if s.bench:
                argv += ["--bench", s.bench]
            if not s.corrida.iniciar(argv):
                return self._json(409, {"ok": False, "error": "A measurement is already running."})
            return self._json(200, {"ok": True})
        if self.path == "/api/stop_other":
            try:
                pid = int(pedido.get("pid") or 0)
            except (TypeError, ValueError):
                pid = 0
            return self._json(200, {"ok": s.corrida.detener_otra(pid)})
        if self.path == "/api/stop":
            return self._json(200, {"ok": s.corrida.detener()})
        if self.path == "/api/publish":
            # Solo con un clic de la persona (el boton pide confirmacion antes): nunca automatico
            if not s.servidor:
                return self._json(409, {"ok": False, "error": "No public results server configured (--results-server)."})
            codigo, r = s.corrida.para_compartir(f"i={int(pedido.get('i') or 0)}")
            if codigo != 200:
                return self._json(codigo, r)
            try:
                doc = json.loads(r["content"])
            except ValueError:
                return self._json(400, {"ok": False, "error": "The file to publish is not valid JSON."})
            ok, res = pub.publicar(doc, s.servidor)
            if not ok:
                return self._json(200, {"ok": False, "error": res})
            return self._json(200, {"ok": True, "url": res.get("url"), "machine_url": res.get("machine_url")})
        self._json(404, {"ok": False, "error": "Not found."})


def main():
    ap = argparse.ArgumentParser(description="Local LLM Bench control panel (web page on 127.0.0.1).")
    ap.add_argument("--port", type=int, default=PUERTO, help=f"port (default {PUERTO})")
    ap.add_argument("--no-browser", action="store_true", help="do not open the browser")
    ap.add_argument("--models", default=str(RAIZ / "models.txt"), help="file with the model list")
    ap.add_argument("--data", default=str(RAIZ / "data"), help="data folder (default: the repo's data/)")
    ap.add_argument("--bench", default="", help="path to llama-bench (also LLAMA_BENCH or LLAMA_DIR)")
    ap.add_argument("--starter", action="store_true", help="start with only a few small models picked (used by start.py)")
    ap.add_argument("--results-server", default=pub.servidor_por_defecto(),
                    help=f"public results server: shows a 'Publish' button after a saved run (also {pub.VAR_SERVIDOR})")
    a = ap.parse_args()
    bench = med.buscar_bench(a.bench)
    if not bench:
        print("WARNING: llama-bench was not found: the panel opens, but cannot measure. "
              "Pass --bench, set LLAMA_BENCH or LLAMA_DIR, or add it to the PATH.", flush=True)
    try:
        srv = Panel(("127.0.0.1", a.port), a.data, a.models, bench, servidor=a.results_server, inicio=a.starter)
    except OSError as e:
        print(f"ERROR: could not open port {a.port}: {e}. Try --port with another number.", file=sys.stderr)
        return 1
    url = f"http://127.0.0.1:{a.port}/"
    print(f"Local LLM Bench panel: {url}  (Ctrl+C to close)", flush=True)
    if not a.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.corrida.detener()
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
