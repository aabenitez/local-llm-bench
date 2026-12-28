#!/usr/bin/env python3
"""Measures through llama-server what llama-bench cannot.

  - load time: seconds from starting llama-server until /health answers (model ready);
  - time to first token (TTFT): a new prompt of 512, 4096 or 16384 tokens, without cache,
    until the first generated token arrives;
  - concurrency: 1, 2, 4 and 8 users at once, each with a 512-token prompt and 128 generated
    tokens; total tokens/s, tokens/s per user and average TTFT.

These numbers include what a real chat sees (the HTTP server, the slots, the batching), so they
are saved apart from the llama-bench ones (server_measurements in data/machines/<id>.json).
Used by tools/measure.py --suite server|all. Only uses the Python 3.8+ standard library.

With --suite spec it measures speculative decoding: generation speed with real chat requests
(code, editing code and plain text) without speculation, with n-gram lookup (copies pieces
already in the conversation, no extra model) and with a small draft model of the same family.
"""
import json
import os
import re
import shutil
import socket
import statistics
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

PROMPTS_TTFT = (512, 4096, 16384)
GEN_TTFT = 16
USUARIOS = (1, 2, 4, 8)
PROMPT_CONC = 512
GEN_CONC = 128
REPS_TTFT = 3
REPS_CONC = 2
# Decodificacion especulativa (--suite spec): pedidos de chat reales, a temperatura 0
GEN_SPEC = 256
REPS_SPEC = 2
CTX_SPEC = 8192
PROMPTS_SPEC = (
    ("code", "Write a Python function that reads a CSV file of sales (date, product, units, price) and returns the "
             "total revenue per product and per month, with type hints, a docstring and three unit tests using pytest."),
    ("edit", "Add type hints and a docstring to every function in this code and return the whole file:\n\n"
             "import json\n\ndef load(path):\n    with open(path) as f:\n        return json.load(f)\n\n"
             "def save(path, data):\n    with open(path, 'w') as f:\n        json.dump(data, f, indent=2)\n\n"
             "def merge(a, b):\n    out = dict(a)\n    for k, v in b.items():\n"
             "        if k in out and isinstance(out[k], dict) and isinstance(v, dict):\n"
             "            out[k] = merge(out[k], v)\n        else:\n            out[k] = v\n    return out\n\n"
             "def main():\n    a = load('a.json')\n    b = load('b.json')\n    save('out.json', merge(a, b))\n\n"
             "if __name__ == '__main__':\n    main()\n"),
    ("chat", "Explain in plain words, in about 300 words, how a refrigerator keeps food cold, for someone without a "
             "science background."),
)
# Variantes: sin especulacion, n-gramas (busca en lo ya escrito: sirve sobre todo al editar) y modelo borrador
SPEC_NGRAM = ["--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", "4", "--spec-ngram-simple-size-m", "16"]
SPEC_DRAFT_N_MAX = 8      # probado en la 3090: 8 rindio mas que 4 y 16 (Qwen2.5-Coder-7B + 0.5B)


def args_spec(tipo, borrador=None):
    """Flags de llama-server para una variante: 'none', 'ngram' o 'draft' (con el repo del borrador)."""
    if tipo == "none":
        return []
    if tipo == "ngram":
        return list(SPEC_NGRAM)
    if tipo == "draft" and borrador:
        return ["--spec-type", "draft-simple", "-hfd", borrador, "-ngld", "99", "--spec-draft-n-max", str(SPEC_DRAFT_N_MAX)]
    raise ValueError(f"unknown speculative variant: {tipo}")


# Texto para armar prompts: se tokeniza una vez y se repite hasta el largo pedido
TEXTO = ("Local language models are measured with the same command on every machine, so their numbers can be "
         "compared. The quick brown fox jumps over the lazy dog while five boxing wizards jump quickly. ")


class ErrorServidor(Exception):
    pass


def buscar_server(bench=None):
    """llama-server: LLAMA_SERVER, junto a llama-bench, o en el PATH."""
    exe = "llama-server.exe" if os.name == "nt" else "llama-server"
    cands = []
    if os.environ.get("LLAMA_SERVER"):
        cands.append(Path(os.environ["LLAMA_SERVER"]))
    if bench:
        cands.append(Path(bench).with_name(exe))
    for c in cands:
        if c.is_file():
            return str(c.resolve())
    return shutil.which("llama-server")


def version_de(texto):
    """'version: 1.1.1-dev (build 13132, commit 756aea708)' o 'version: 13132 (756aea708)' -> '756aea708 (13132)'."""
    m = re.search(r"build (\d+), commit ([0-9a-f]+)", texto) or re.search(r"version: (\d+) \(([0-9a-f]+)\)", texto)
    return f"{m.group(2)} ({m.group(1)})" if m else "?"


def version_server(exe):
    try:
        r = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=60,
                           encoding="utf-8", errors="replace")
        return version_de((r.stdout or "") + (r.stderr or ""))
    except (OSError, subprocess.SubprocessError):
        return "?"


def puerto_libre():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def armar_prompt(base, n, desplazamiento=0):
    """Una lista de exactamente n tokens, repitiendo 'base' desde 'desplazamiento'."""
    if not base:
        raise ErrorServidor("Could not tokenize the base text.")
    veces = (n + desplazamiento) // len(base) + 2
    return (base * veces)[desplazamiento:desplazamiento + n]


class Servidor:
    """Un llama-server local con un modelo, en 127.0.0.1 y un puerto libre."""

    def __init__(self, exe, args, ruta_log, env=None, url=None):
        self.exe, self.args, self.ruta_log, self.env = exe, list(args), ruta_log, env
        self.url = url
        self._p = None
        self._log = None

    def iniciar(self, timeout=900):
        """Arranca el servidor y espera a que /health responda 200. Devuelve los segundos que tardo."""
        puerto = puerto_libre()
        self.url = f"http://127.0.0.1:{puerto}"
        cmd = [self.exe] + self.args + ["--host", "127.0.0.1", "--port", str(puerto), "--no-webui"]
        self._log = open(self.ruta_log, "w", encoding="utf-8", errors="replace")
        t0 = time.monotonic()
        self._p = subprocess.Popen(cmd, stdout=self._log, stderr=subprocess.STDOUT, env=self.env)
        while time.monotonic() - t0 < timeout:
            if self._p.poll() is not None:
                raise ErrorServidor(f"llama-server exited with code {self._p.returncode}")
            if self.listo():
                return time.monotonic() - t0
            time.sleep(0.05)
        raise ErrorServidor(f"llama-server was not ready after {timeout} s")

    def listo(self):
        try:
            with urllib.request.urlopen(self.url + "/health", timeout=2) as r:
                return r.status == 200
        except (urllib.error.URLError, OSError, ValueError):
            return False

    def detener(self):
        if self._p and self._p.poll() is None:
            self._p.terminate()
            try:
                self._p.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self._p.kill()
                self._p.wait(timeout=10)
        if self._log:
            self._log.close()
            self._log = None

    def _pedido(self, ruta, cuerpo, timeout):
        req = urllib.request.Request(self.url + ruta, data=json.dumps(cuerpo).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        return urllib.request.urlopen(req, timeout=timeout)

    def post(self, ruta, cuerpo, timeout=120):
        with self._pedido(ruta, cuerpo, timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    def get(self, ruta, timeout=30):
        with urllib.request.urlopen(self.url + ruta, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    def tokens_base(self):
        return self.post("/tokenize", {"content": TEXTO * 8})["tokens"]

    def completar(self, prompt, n_predict, timeout=900):
        """Un pedido con streaming. Devuelve {'t0', 'ttft', 'fin', 'timings'} (tiempos de time.monotonic)."""
        cuerpo = {"prompt": prompt, "n_predict": n_predict, "stream": True, "cache_prompt": False,
                  "ignore_eos": True, "temperature": 0}
        t0 = time.monotonic()
        primero, ultimo = None, {}
        with self._pedido("/completion", cuerpo, timeout) as r:
            for crudo in r:
                linea = crudo.decode("utf-8", errors="replace").strip()
                if not linea.startswith("data:"):
                    continue
                d = json.loads(linea[5:])
                if primero is None and d.get("content") is not None and not d.get("stop"):
                    primero = time.monotonic()
                ultimo = d
        fin = time.monotonic()
        if ultimo.get("tokens_predicted", n_predict) < n_predict:
            raise ErrorServidor(f"only {ultimo.get('tokens_predicted')} of {n_predict} tokens were generated")
        return {"t0": t0, "ttft": (primero or fin) - t0, "fin": fin, "timings": ultimo.get("timings") or {}}


def chat(srv, mensaje, max_tokens=GEN_SPEC, timeout=900):
    """Un pedido de chat sin streaming a temperatura 0. Devuelve los 'timings' del servidor
    (predicted_n, predicted_per_second y, con especulacion, draft_n y draft_n_accepted)."""
    r = srv.post("/v1/chat/completions", {"messages": [{"role": "user", "content": mensaje}], "max_tokens": max_tokens,
                                          "temperature": 0, "cache_prompt": False}, timeout=timeout)
    t = r.get("timings") or {}
    if not t.get("predicted_per_second"):
        raise ErrorServidor("the server did not report the generation speed")
    return t


def medir_spec(srv, prompts=PROMPTS_SPEC, reps=REPS_SPEC, aviso=print):
    """Velocidad de generacion por tipo de pedido. Devuelve [{'prompt_kind', 'gen_tokens', 'tg_tps', 'accept_pct'}];
    accept_pct (tokens del borrador aceptados / propuestos) es None si no hubo especulacion."""
    out = []
    for tipo, texto in prompts:
        vel, gen, propuestos, aceptados = [], [], 0, 0
        for _ in range(reps):
            t = chat(srv, texto)
            vel.append(float(t["predicted_per_second"]))
            gen.append(int(t.get("predicted_n") or 0))
            propuestos += int(t.get("draft_n") or 0)
            aceptados += int(t.get("draft_n_accepted") or 0)
        fila = {"prompt_kind": tipo, "gen_tokens": max(1, round(_media(gen))), "tg_tps": round(_media(vel), 2),
                "accept_pct": round(100 * aceptados / propuestos, 1) if propuestos else None}
        out.append(fila)
        aviso(f"{tipo}: {fila['tg_tps']} tok/s" + (f", {fila['accept_pct']} % of the draft accepted" if propuestos else ""))
    return out


def filas_spec(equipo, nombre_modelo, visible, cuant, build, args_txt, modo, variante, borrador, medidas, previas,
               fecha):
    """Filas de server_measurements con test = "speculative": una por tipo de pedido."""
    filas = []
    for m in medidas:
        run = 1 + sum(1 for f in previas + filas if f.get("machine") == equipo and f.get("model") == visible
                      and f.get("test") == "speculative" and f.get("spec") == variante
                      and f.get("prompt_kind") == m["prompt_kind"])
        fila = {"id": f"{equipo}:{nombre_modelo}-spec-{variante}-{m['prompt_kind']}-{run}", "machine": equipo,
                "model": visible, "quant": cuant, "test": "speculative", "run": run, "date": fecha, "build": build,
                "args": args_txt, "gpu_mode": modo, "spec": variante, **m}
        if borrador:
            fila["draft_model"] = borrador
        if fila.get("accept_pct") is None:
            fila.pop("accept_pct", None)
        filas.append(fila)
    return filas


def _media(v):
    return sum(v) / len(v) if v else None


def _desvio(v):
    return statistics.stdev(v) if len(v) > 1 else 0.0


def medir_ttft(srv, base, prompts=PROMPTS_TTFT, reps=REPS_TTFT, aviso=print):
    """TTFT para cada largo de prompt. Devuelve [{'prompt_tokens', 'gen_tokens', 'ttft_ms', 'ttft_sd', 'pp_tps'}]."""
    out = []
    for p in prompts:
        ttft, pp = [], []
        for r in range(reps):
            res = srv.completar(armar_prompt(base, p, desplazamiento=r * 7 + 1), GEN_TTFT)
            ttft.append(res["ttft"] * 1000)
            if res["timings"].get("prompt_per_second"):
                pp.append(float(res["timings"]["prompt_per_second"]))
        out.append({"prompt_tokens": p, "gen_tokens": GEN_TTFT, "ttft_ms": round(_media(ttft), 1),
                     "ttft_sd": round(_desvio(ttft), 1), "pp_tps": round(_media(pp), 2) if pp else None})
        aviso(f"TTFT {p} tokens: {out[-1]['ttft_ms']} ms")
    return out


def ronda_concurrente(srv, base, usuarios, prompt=PROMPT_CONC, gen=GEN_CONC):
    """'usuarios' pedidos a la vez. Devuelve (total_tps, user_tps, ttft_ms)."""
    barrera = threading.Barrier(usuarios)
    resultados, errores = [None] * usuarios, []

    def uno(i):
        try:
            p = armar_prompt(base, prompt, desplazamiento=i * 13 + 3)
            barrera.wait()
            resultados[i] = srv.completar(p, gen)
        except Exception as e:   # noqa: BLE001 - se informa abajo
            errores.append(e)
            barrera.abort()

    hilos = [threading.Thread(target=uno, args=(i,)) for i in range(usuarios)]
    for h in hilos:
        h.start()
    for h in hilos:
        h.join()
    if errores or None in resultados:
        raise ErrorServidor(f"concurrent request failed: {errores[0] if errores else 'no result'}")
    t0 = min(r["t0"] for r in resultados)
    t1 = max(r["fin"] for r in resultados)
    por_usuario = [float(r["timings"]["predicted_per_second"]) for r in resultados if r["timings"].get("predicted_per_second")]
    return (usuarios * gen / (t1 - t0), _media(por_usuario), _media([r["ttft"] * 1000 for r in resultados]))


def medir_concurrencia(srv, base, usuarios=USUARIOS, reps=REPS_CONC, aviso=print):
    """Devuelve [{'users', 'prompt_tokens', 'gen_tokens', 'total_tps', 'user_tps', 'ttft_ms'}]."""
    out = []
    for u in usuarios:
        rondas = [ronda_concurrente(srv, base, u) for _ in range(reps)]
        tot = _media([r[0] for r in rondas])
        usr = [r[1] for r in rondas if r[1] is not None]
        out.append({"users": u, "prompt_tokens": PROMPT_CONC, "gen_tokens": GEN_CONC, "total_tps": round(tot, 2),
                    "user_tps": round(_media(usr), 2) if usr else None,
                    "ttft_ms": round(_media([r[2] for r in rondas]), 1)})
        aviso(f"{u} user{'s' if u > 1 else ''}: {out[-1]['total_tps']} tok/s in total, {out[-1]['user_tps']} tok/s each")
    return out


def args_servidor(repo, extra, args_modo, ctx, paralelo):
    """Argumentos de llama-server para medir: mismo modelo y flags que llama-bench, flash attention activado,
    cache KV unificada (los usuarios comparten el contexto) y 'paralelo' slots.

    Va con --no-jinja: los pedidos mandan tokens directo a /completion, sin plantilla de chat, y algunas
    plantillas (como la de Apriel 1.6) hacen fallar el arranque del servidor."""
    a = ["-hf", repo] + list(args_modo) + ["-ngl", "99", "-fa", "on", "-c", str(ctx), "-np", str(paralelo), "-kvu",
                                           "--no-jinja"]
    return a + [x for x in (extra or "").split() if x and x not in ("-", "--jinja")]


def filas_servidor(equipo, nombre_modelo, visible, cuant, build, args_txt, modo, carga_s, ttft, conc, previas,
                   fecha):
    """Filas de server_measurements: una de carga, una por largo de prompt y una por cantidad de usuarios."""
    filas = []

    def run_de(test, clave, valor):
        return 1 + sum(1 for f in previas + filas if f.get("machine") == equipo and f.get("model") == visible
                       and f.get("test") == test and f.get(clave) == valor)

    def comun(test, sufijo, run):
        return {"id": f"{equipo}:{nombre_modelo}-{sufijo}-{run}", "machine": equipo, "model": visible, "quant": cuant,
                "test": test, "run": run, "date": fecha, "build": build, "args": args_txt, "gpu_mode": modo}

    if carga_s is not None:
        run = run_de("load", "test", "load")
        filas.append({**comun("load", "load", run), "load_s": round(carga_s, 2)})
    for t in ttft or []:
        run = run_de("ttft", "prompt_tokens", t["prompt_tokens"])
        filas.append({**comun("ttft", f"ttft-{t['prompt_tokens']}", run), **t})
    for c in conc or []:
        run = run_de("concurrency", "users", c["users"])
        filas.append({**comun("concurrency", f"users-{c['users']}", run), **c})
    return filas
