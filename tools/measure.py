#!/usr/bin/env python3
"""Local LLM Bench - cross-platform benchmark (Windows, Linux and macOS).

Measures models with llama-bench, always with the same command, and saves the
results in data/machines/<machine>.json (card + measurements). Then it rebuilds
data/index.json, which is what the index.html page reads.

Works with any llama.cpp backend: CUDA (NVIDIA), ROCm and Vulkan (AMD, Intel,
NVIDIA), Metal (Apple) or CPU only. It detects the GPUs with
"llama-bench --list-devices", so it does not depend on vendor tools
(nvidia-smi is only used, if present, for the driver, NVLink and the GPU
telemetry: peak VRAM, power and temperature while llama-bench runs; on Linux
the same telemetry for AMD GPUs, iGPUs included, is read from amdgpu sysfs).

Examples:
  python tools/measure.py                                 # the HP models, on the first GPU
  python tools/measure.py --only gpt-oss-20b,lfm2.5-8b-q4
  python tools/measure.py --all                           # the whole models.txt list
  python tools/measure.py --device Vulkan1                # another GPU (see --list)
  python tools/measure.py --list                          # shows GPUs, machine and models, without measuring
  python tools/measure.py --modes "1gpu 2gpu-layer"
  python tools/measure.py --suite server                  # load time, time to first token and concurrency (llama-server)
  python tools/measure.py --only qwen3-30b-a3b-q8 --tune-moe   # first finds the best --n-cpu-moe for this machine
  python tools/measure.py --only gpt-oss-20b --suite long      # long contexts: 32k, 64k and 128k
  python tools/measure.py --only gpt-oss-20b --suite kv        # KV cache f16 vs q8_0 vs q4_0
  python tools/measure.py --upload http://192.168.0.10:8000 --token XXXX   # sends to a hub (hub.py)
  python tools/measure.py --results-server https://bench.example.org       # offers to publish there at the end

Only uses the Python 3.8+ standard library.
"""
import argparse
import atexit
import datetime as dt
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
sys.path.insert(0, str(AQUI))
import build_index as gi  # noqa: E402
import checks as chk  # noqa: E402
import gguf_meta as gm  # noqa: E402
import hw_detail as hd  # noqa: E402
import machine_uid as mu  # noqa: E402
import publish as pub  # noqa: E402
import moe_tune as moe  # noqa: E402
import runlock as rl  # noqa: E402
import server_bench as sb  # noqa: E402

# Modelos medidos en la HP (nombres de models.txt): el grupo por defecto
GRUPO_HP = ["gpt-oss-20b", "qwen3-coder-30b-q4", "qwen3.6-35b-iq4", "gemma4-26b-q4", "glm-4.7-flash-q4",
            "lfm2.5-8b-q4", "nemotron-nano-9b-q4", "qwen2.5-coder-7b-q4", "nemotron-9b-opencode-q4",
            "nemotron3.5-lightning-q4", "gemma4-e4b-q4"]

# --light: para equipos sin placa de video. Uno chico y un MoE que en un procesador rinde mucho mas que otros de su tamano (usa
# solo una parte del modelo por token); este pide 16 GB de RAM en models.txt, y con menos no se usa. Los publican sus fabricantes
GRUPO_LIVIANO = ["qwen2.5-1.5b-q4", "lfm2.5-8b-q4"]
PROF, PROF_LIVIANO = [0, 4096, 16384], [0, 4096]
# Repeticiones si no se piden otras (--reps). Comparado en 5 pasadas de 11 modelos: con contexto, la primera repeticion ya queda
# a menos de 4 % del promedio de 5 en 9 de cada 10 casos, y cada una vuelve a llenar todo el contexto. Sin contexto la lectura del
# prompt dura una fraccion de segundo y la primera sale hasta 27 % distinta: ahi van 3, que casi no suman tiempo.
REPS_VACIO, REPS_CONTEXTO = 3, 1


def tandas(depths, reps):
    """[(contextos, repeticiones)]: una corrida de llama-bench por elemento. Con reps, todo junto y con esas."""
    if reps:
        return [(list(depths), reps)]
    out = [([d for d in depths if d == 0], REPS_VACIO), ([d for d in depths if d > 0], REPS_CONTEXTO)]
    return [t for t in out if t[0]]


# Nombre visible en la pagina. Tiene que coincidir entre equipos para poder comparar.
NOMBRE_VISIBLE = {
    "qwen2.5-1.5b-q4": "Qwen2.5-1.5B",
    "gpt-oss-20b": "gpt-oss-20b",
    "qwen3-coder-30b-q4": "Qwen3-Coder-30B-A3B",
    "qwen3.6-35b-iq4": "Qwen3.6-35B-A3B",
    "gemma4-26b-q4": "Gemma-4-26B-A4B",
    "glm-4.7-flash-q4": "GLM-4.7-Flash",
    "lfm2.5-8b-q4": "LFM2.5-8B-A1B",
    "nemotron-nano-9b-q4": "Nemotron-Nano-9B-v2",
    "qwen2.5-coder-7b-q4": "Qwen2.5-Coder-7B",
    "nemotron-9b-opencode-q4": "Nemotron-9B-OpenCode",
    "nemotron3.5-lightning-q4": "Nemotron-3.5-Lightning-30B-A3B",
    "gemma4-e4b-q4": "Gemma-4-E4B",
    "gemma4-e2b-q4": "Gemma-4-E2B",
    "apriel1.6-15b-q4": "Apriel-1.6-15B-Thinker",
    "nemotron3-nano-30b-q4": "Nemotron-3-Nano-30B-A3B",
    "qwen3-vl-32b-thinking-q4": "Qwen3-VL-32B-Thinking",
    "qwen4-35b-iq4": "Qwen4-35B-A3B",
    "sage-a1.5-iq4": "Sage-A1.5",
    # Los que tienen dos cuantizaciones en models.txt llevan la segunda entre parentesis
    "qwen3-8b-q4": "Qwen3-8B",
    "qwen3-8b-q8": "Qwen3-8B (Q8)",
    "llama3.1-8b-q4": "Llama-3.1-8B",
    "qwen3-14b-q4": "Qwen3-14B",
    "mistral-24b-q4": "Mistral-Small-3.2-24B",
    "gemma3-27b-q4": "Gemma-3-27B",
    "gemma3-27b-q8": "Gemma-3-27B (Q8)",
    "qwen3-32b-q4": "Qwen3-32B",
    "qwen3-32b-q8": "Qwen3-32B (Q8)",
    "qwen3-30b-a3b-q4": "Qwen3-30B-A3B-2507",
    "qwen3-30b-a3b-q8": "Qwen3-30B-A3B-2507 (Q8)",
    "gpt-oss-120b": "gpt-oss-120b",
    "llama3.3-70b-iq4": "Llama-3.3-70B",
    "glm-4.5-air-q4": "GLM-4.5-Air",
}

NOTA_VRAM = ("Modelo completo en la VRAM, salvo los que tienen -ncmoe en el campo args de data/machines/*.json: "
             "esos dejan parte de los expertos MoE en la CPU y la RAM.")
NOTAS_2GPU = ["Mismo modelo y parametros que en 1 GPU, repartido entre dos GPUs. En el modo tensor la cache KV va "
              "siempre en f16 (no admite -ctk/-ctv).",
              "Los flags por modelo salen de la columna args_2gpu de models.txt cuando existe."]
# Contextos largos (--suite long): hasta el contexto con el que se entreno cada modelo
LARGOS = (32768, 65536, 131072)
KV_Q8 = ["-ctk", "q8_0", "-ctv", "q8_0"]
# Decodificacion especulativa (--suite spec): modelo borrador de la misma familia (mismo tokenizer)
BORRADORES = {
    "qwen2.5-coder-7b-q4": "Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF:Q8_0",
    "qwen3-32b-q4": "Qwen/Qwen3-0.6B-GGUF:Q8_0",
    "qwen3-32b-q8": "Qwen/Qwen3-0.6B-GGUF:Q8_0",
    "qwen3-vl-32b-thinking-q4": "Qwen/Qwen3-0.6B-GGUF:Q8_0",
}
KV_TIPOS = ("f16", "q8_0", "q4_0")   # --suite kv: el mismo modelo con cada tipo de cache KV
PROF_KV = (0, 32768)                 # contexto vacio y 32k: velocidad y cuanto crece la VRAM con el contexto
MODOS_VALIDOS = ("1gpu", "2gpu-layer", "2gpu-tensor", "2gpu-row")
MODO_TXT = {"1gpu": "1 GPU", "2gpu-layer": "reparto por capas", "2gpu-tensor": "paralelismo de tensores",
            "2gpu-row": "reparto por filas"}
MODO_CORTO = {"2gpu-layer": "capas", "2gpu-tensor": "tensores", "2gpu-row": "filas"}
REPO = "https://github.com/aabenitez/local-llm-bench"
FORMULARIO = REPO + "/issues/new?template=new-machine.yml"


# ----------------------------------------------------------------- mensajes
def _hora():
    return dt.datetime.now().strftime("%H:%M:%S")


def log(m):
    print(f"[{_hora()}] {m}", flush=True)


def aviso(m):
    print(f"[{_hora()}] WARNING: {m}", flush=True)


def error(m):
    print(f"[{_hora()}] ERROR: {m}", file=sys.stderr, flush=True)


# Con --events, ademas de los mensajes se imprimen lineas "@@{json}" con el progreso (las lee tools/panel.py)
EVENTOS = False


def evento(tipo, **datos):
    if EVENTOS:
        print("@@" + json.dumps(dict(datos, type=tipo), ensure_ascii=False), flush=True)


def datos_muestra(muestra, base_mib, segundos):
    """Ultima muestra de la telemetria como dict, para el evento "live"."""
    n, tipo, mem, w, temp = muestra[:5]
    uso = muestra[5] if len(muestra) > 5 else None
    return {"seconds": round(segundos), "temp_c": temp, "power_w": None if w is None else round(w),
            "gpu_pct": uso, "vram_gib": None if mem is None else round(max(0.0, mem - (base_mib or 0)) / 1024, 2),
            "benchmark": n or None, "phase": ("pp" if tipo == "prompt" else "tg") if tipo else None,
            "limited": limitada(muestra)}


def limitada(muestra):
    """'temp' si la GPU esta bajando la frecuencia por calor o fuente, 'power' si por su limite de potencia."""
    mot = muestra[6] if len(muestra) > 6 else None
    if mot is None:
        return None
    return "temp" if mot & MOTIVO_TERMICO else "power" if mot & MOTIVO_POTENCIA else None


def avisar_termico(filas, visible):
    """Avisa si en alguna fila la GPU bajo la frecuencia por calor o fuente una parte relevante del tiempo."""
    peor = max((f.get("thermal_throttle_pct") or 0 for f in filas), default=0)
    if peor >= AVISO_TERMICO_PCT:
        aviso(f"{visible}: the GPU slowed down because of temperature (or the power supply) during {peor} % of the "
              "measured time, so the results may be lower than they should. Check the cooling and measure again.")


def correr(cmd, timeout=30):
    """Corre un comando y devuelve su salida (texto) o "" si falla."""
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                           encoding="utf-8", errors="replace")
        return r.stdout if r.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def powershell(script):
    return correr(["powershell", "-NoProfile", "-NonInteractive", "-Command", script])


# ----------------------------------------------------------------- models.txt
def leer_modelos(ruta):
    """nombre | repo:cuant | tokenizer | ctx | ram_min | args | gpus_min | args_2gpu"""
    lista = []
    for linea in Path(ruta).read_text(encoding="utf-8").splitlines():
        t = linea.strip()
        if not t or t.startswith("#"):
            continue
        c = [x.strip() for x in linea.split("|")]
        if len(c) < 5:
            continue
        lista.append({
            "nombre": c[0], "repo": c[1],
            "ram_min": float(c[4]) if c[4] else 0.0,
            "extra": c[5] if len(c) > 5 else "",
            "gpus_min": int(c[6]) if len(c) > 6 and c[6] else 1,
            "extra_2gpu": c[7] if len(c) > 7 else "",
        })
    return lista


def args_bench(extra):
    """Traduce los flags de llama-server de models.txt a los de llama-bench."""
    t = [x for x in (extra or "").split() if x and x != "-"]
    out, i = [], 0
    pares = {"--n-cpu-moe": "-ncmoe", "-ncmoe": "-ncmoe", "-ctk": "-ctk", "--cache-type-k": "-ctk",
             "-ctv": "-ctv", "--cache-type-v": "-ctv", "-ot": "-ot", "--override-tensor": "-ot"}
    while i < len(t):
        a = t[i]
        if a in pares and i + 1 < len(t):
            out += [pares[a], t[i + 1]]
            i += 2
        elif a in ("--no-mmproj", "--jinja"):
            i += 1
        else:
            aviso(f"Flag '{a}' does not apply to llama-bench; ignored.")
            i += 1
    return out


def sin_kv_cuant(a):
    """Quita -ctk/-ctv: el modo tensor no admite cache KV cuantizada."""
    out, salta = [], False
    for x in a:
        if salta:
            salta = False
            continue
        if x in ("-ctk", "-ctv"):
            salta = True
            continue
        out.append(x)
    return out


def cuantizacion(archivo, repo_cuant):
    base = re.sub(r"-\d{5}-of-\d{5}$", "", Path(str(archivo or "")).stem)
    ms = re.findall(r"(?i)((?:UD-)?(?:IQ\d_[A-Z0-9]+(?:_[A-Z0-9]+)*|Q\d_[A-Z0-9]+(?:_[A-Z0-9]+)*|MXFP4(?:_MOE)?|BF16|F16|F32))", base)
    if ms:
        return ms[-1].upper()
    q = repo_cuant.split(":", 1)[1] if ":" in repo_cuant else ""
    return q or "?"


def flash_txt(v):
    if isinstance(v, bool):
        return "on" if v else "off"
    s = str(v).lower()
    if s in ("1", "true", "on", "enabled"):
        return "on"
    if s in ("0", "false", "off", "disabled"):
        return "off"
    return s


# ----------------------------------------------------------------- cache de modelos
def dir_cache_hf():
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def archivo_gguf(repo_cuant, cache=None):
    """Ruta del GGUF del modelo en la cache de Hugging Face (la primera parte si esta dividido), o None."""
    repo, _, cuant = repo_cuant.partition(":")
    snaps = (cache or dir_cache_hf()) / ("models--" + repo.replace("/", "--")) / "snapshots"
    if not snaps.is_dir():
        return None
    cuant = cuant.lower()
    cands = sorted(g for g in snaps.rglob("*.gguf") if "mmproj" not in g.name.lower() and cuant in g.name.lower())
    return cands[0] if cands else None


def profundidades_largas(ctx_max):
    """Las profundidades de LARGOS hasta el contexto entrenado (todas si no se conoce). Con 128k en un modelo
    de 131072 tokens, el prompt y la respuesta pasan unos cientos de tokens: llama.cpp solo avisa."""
    return [d for d in LARGOS if not ctx_max or d <= ctx_max]


def kv_de(args):
    """Tipo de cache KV de una lista de flags de llama-bench: el de -ctk, o f16 por defecto."""
    return next((args[i + 1] for i, x in enumerate(args[:-1]) if x == "-ctk"), "f16")


def ya_descargado(repo_cuant, cache=None):
    """True si el GGUF ya esta completo en la cache de Hugging Face (la que usa llama.cpp con -hf)."""
    repo, _, cuant = repo_cuant.partition(":")
    d = (cache or dir_cache_hf()) / ("models--" + repo.replace("/", "--"))
    snaps = d / "snapshots"
    if not snaps.is_dir():
        return False
    if any(d.rglob("*.incomplete")) or any(d.rglob("*.downloadInProgress")):
        return False
    cuant = cuant.lower()
    for g in snaps.rglob("*.gguf"):
        n = g.name.lower()
        if "mmproj" not in n and cuant in n:
            return True
    return False


# ----------------------------------------------------------------- llama-bench
def buscar_bench(explicito=None):
    exe = "llama-bench.exe" if os.name == "nt" else "llama-bench"
    cands = []
    if explicito:
        cands.append(Path(explicito))
    if os.environ.get("LLAMA_BENCH"):
        cands.append(Path(os.environ["LLAMA_BENCH"]))
    if os.environ.get("LLAMA_DIR"):
        base = Path(os.environ["LLAMA_DIR"])
        cands += [base / exe, base / "build" / "bin" / exe, base / "build" / "bin" / "Release" / exe]
    cands += [RAIZ / "llama.cpp" / exe, RAIZ / "llama.cpp" / "build" / "bin" / exe,
              RAIZ / "llama.cpp" / "build" / "bin" / "Release" / exe]
    cands += sorted((RAIZ / "llama.cpp").glob(f"*/{exe}"))      # descomprimido con su propia carpeta adentro
    for c in cands:
        if c.is_file():
            return str(c.resolve())
    g = shutil.which("llama-bench")
    if g:
        return g
    srv = shutil.which(os.environ.get("LLAMA_SERVER", "llama-server"))
    if srv and (Path(srv).parent / exe).is_file():
        return str(Path(srv).parent / exe)
    return None


BACKENDS = {"CUDA": "CUDA", "ROCM": "ROCm", "HIP": "ROCm", "VULKAN": "Vulkan", "MTL": "Metal",
            "METAL": "Metal", "SYCL": "SYCL", "OPENCL": "other", "CANN": "other", "MUSA": "other"}


def parsear_dispositivos(texto):
    """Lee la salida de 'llama-bench --list-devices'.

    Lineas como:  CUDA0: NVIDIA GeForce RTX 3090 (24575 MiB, 23332 MiB free)
                  Vulkan0: AMD Radeon 780M Graphics (RADV PHOENIX) (16384 MiB, 15000 MiB free)
                  MTL0: Apple M2 Max (49152 MiB, 49151 MiB free)
    """
    devs = []
    en_lista = False
    for linea in texto.splitlines():
        if linea.strip().startswith("Available devices"):
            en_lista = True
            continue
        if not en_lista:
            continue
        m = re.match(r"^\s*([A-Za-z]+)(\d+):\s*(.*?)\s*\((\d+)\s*MiB,\s*(\d+)\s*MiB free\)\s*$", linea)
        if not m:
            continue
        pref, num, desc, total, _libre = m.groups()
        backend = BACKENDS.get(pref.upper(), "other")
        devs.append({"id": f"{pref}{num}", "backend": backend, "desc": desc, "mem_mib": int(total)})
    return devs


def es_integrada(dev):
    if dev["backend"] == "Metal":
        return True
    return bool(re.search(r"\b\d{3}M\b|Radeon\(TM\) Graphics|Radeon Graphics|UHD|Iris|Intel\(R\) Graphics|Apple",
                          dev["desc"]))


def nombre_gpu(dev):
    """Nombre limpio: sin el detalle del driver entre parentesis (ej. '(RADV PHOENIX)')."""
    n = re.sub(r"\((R|TM)\)", "", dev["desc"], flags=re.I)
    return re.sub(r"\s+", " ", re.sub(r"\s*\([^)]*\)\s*$", "", n)).strip() or dev["id"]


def detalle_driver(dev):
    m = re.search(r"\(([^)]*)\)\s*$", dev["desc"])
    return m.group(1) if m else ""


# ----------------------------------------------------------------- hardware del sistema
def info_cpu():
    nombre = ""
    so = platform.system()
    if so == "Windows":
        nombre = powershell("(Get-CimInstance Win32_Processor | Select-Object -First 1).Name").strip()
    elif so == "Linux":
        try:
            for l in Path("/proc/cpuinfo").read_text(errors="replace").splitlines():
                if l.lower().startswith("model name"):
                    nombre = l.split(":", 1)[1].strip()
                    break
        except OSError:
            pass
    elif so == "Darwin":
        nombre = correr(["sysctl", "-n", "machdep.cpu.brand_string"]).strip()
    return limpiar_cpu(nombre or platform.processor() or "CPU")


def limpiar_cpu(nombre):
    n = re.sub(r"\s+", " ", nombre).strip()
    n = re.sub(r"\s+\d+-Core Processor$", "", n)
    n = re.sub(r"\s+w/ Radeon.*$", "", n)
    n = n.replace("(R)", "").replace("(TM)", "").replace("  ", " ").strip()
    return n


def cpu_corto(nombre):
    m = re.search(r"\d{4}X3D|\d{4}(?:HX|HS|GE|XT|KF|KS|[GXUHFK])?\b|\b(?:M\d+)(?: (?:Pro|Max|Ultra))?\b"
                  r"|i\d-\d{4,5}[A-Z]*|Ultra \d \d{3}[A-Z]*", nombre)
    if not m:
        return re.sub(r"[^A-Za-z0-9]", "", nombre)[:12] or "CPU"
    return m.group(0).replace(" ", "")


def redondear_ram(gb):
    """Memoria utilizable -> capacidad instalada aproximada (31,1 -> 32; 62,7 -> 64)."""
    return int(math.ceil(gb / 4.0) * 4) if gb else None


def info_ram():
    """Devuelve (instalada_gb, utilizable_gb, velocidad_mts, canales) con None donde no se sabe."""
    so = platform.system()
    inst = util = mts = None
    if so == "Windows":
        txt = powershell("$m=@(Get-CimInstance Win32_PhysicalMemory); $c=Get-CimInstance Win32_ComputerSystem; "
                         "@{inst=($m|Measure-Object Capacity -Sum).Sum; vel=($m|Select-Object -First 1).ConfiguredClockSpeed; "
                         "util=$c.TotalPhysicalMemory} | ConvertTo-Json -Compress")
        try:
            d = json.loads(txt)
            inst = round(d["inst"] / 2**30) if d.get("inst") else None
            util = round(d["util"] / 2**30, 1) if d.get("util") else None
            mts = int(d["vel"]) if d.get("vel") else None
        except (ValueError, TypeError, KeyError):
            pass
    elif so == "Linux":
        try:
            for l in Path("/proc/meminfo").read_text().splitlines():
                if l.startswith("MemTotal:"):
                    util = round(int(l.split()[1]) / 2**20, 1)
        except OSError:
            pass
        dmi = correr(["dmidecode", "-t", "memory"])  # necesita root; si no, se ignora
        if dmi:
            tam = [int(x) * (1024 if u == "GB" else 1) for x, u in re.findall(r"^\s*Size:\s*(\d+)\s*(MB|GB)", dmi, re.M)]
            if tam:
                inst = round(sum(tam) / 1024)
            v = re.findall(r"Configured (?:Memory|Clock) Speed:\s*(\d+)", dmi)
            if v:
                mts = int(v[0])
    elif so == "Darwin":
        b = correr(["sysctl", "-n", "hw.memsize"]).strip()
        if b.isdigit():
            util = round(int(b) / 2**30, 1)
            inst = round(int(b) / 2**30)
    if not inst and util:
        inst = redondear_ram(util)
    return inst, util or (float(inst) if inst else None), mts, None


def info_so():
    so = platform.system()
    if so == "Windows":
        cap = powershell("(Get-CimInstance Win32_OperatingSystem).Caption").strip()
        return re.sub(r"^Microsoft\s+", "", cap) or f"Windows {platform.release()}"
    if so == "Linux":
        try:
            for l in Path("/etc/os-release").read_text().splitlines():
                if l.startswith("PRETTY_NAME="):
                    return l.split("=", 1)[1].strip().strip('"')
        except OSError:
            pass
        return f"Linux {platform.release()}"
    if so == "Darwin":
        return f"macOS {platform.mac_ver()[0]}".strip()
    return f"{so} {platform.release()}".strip()


def info_nvidia():
    """Driver de NVIDIA y nombre/VRAM por indice, si nvidia-smi esta disponible."""
    if not shutil.which("nvidia-smi"):
        return {}
    out = correr(["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv,noheader,nounits"])
    gpus = {}
    for l in out.splitlines():
        c = [x.strip() for x in l.split(",")]
        if len(c) >= 4 and c[0].isdigit():
            gpus[int(c[0])] = {"nombre": c[1], "vram_gb": round(float(c[2]) / 1024), "vram_mib": float(c[2]),
                               "driver": c[3]}
    return gpus


def celda_topo(texto, a, b):
    """Celda GPU<a> x GPU<b> de 'nvidia-smi topo -m' (ej. NV4, PHB, SYS)."""
    lineas = [re.sub(r"\x1b\[[0-9;]*m", "", l) for l in texto.splitlines() if l.strip()]
    if not lineas:
        return "-"
    hdr = lineas[0].split()
    if f"GPU{b}" not in hdr:
        return "-"
    col = hdr.index(f"GPU{b}")
    for l in lineas[1:]:
        c = l.split()
        if c and c[0] == f"GPU{a}" and len(c) > col + 1:
            return c[col + 1]
    return "-"


# ----------------------------------------------------------------- equipo y ficha
def gpu_corto(dev):
    if dev is None:
        return "CPU"
    if dev["backend"] == "Metal":
        return "Metal"
    n = nombre_gpu(dev)
    m = re.search(r"(RTX|GTX|RX|Arc)\s*[A-Z]?\d{3,4}(\s*Ti|\s*XTX|\s*XT|\s*SUPER)?", n, re.I)
    if m:
        return re.sub(r"\s", "", m.group(0))
    m = re.search(r"\b\d{3,4}M\b", n)
    if m:
        return m.group(0)
    return re.sub(r"[^A-Za-z0-9]", "", n)[:16] or dev["id"]


def equipo_base(cpu, ram_inst, dev):
    return re.sub(r"\s", "_", f"{cpu_corto(cpu)}-{ram_inst or '?'}GB-{gpu_corto(dev)}")


def equipo_de(base, modo, backend, nvlink):
    if modo == "1gpu":
        return base
    sufijo = ("NVLink" if nvlink == "yes" else "PCIe") if backend == "CUDA" else backend
    return f"{base}-{modo}-{sufijo}"


def gpu_sin_marca(nombre):
    return re.sub(r"^NVIDIA (GeForce )?", "", nombre)


def armar_ficha(ctx, modo, build, previo):
    """Ficha de un equipo/modo. Se conservan nombre, corto, notas y datos de hardware cargados a mano."""
    d0, d1 = ctx["devs_modo"][0], (ctx["devs_modo"][1] if len(ctx["devs_modo"]) > 1 else None)
    cpu, so = ctx["cpu"], ctx["so"]
    nv = ctx["nvidia"]
    if d0 is None:  # solo CPU
        nombre, corto = f"{cpu} (solo CPU)", f"{cpu_corto(cpu)} CPU"
        chips_gpu, notas, gpus_hw, backend = [], [], [], "CPU"
    else:
        backend = d0["backend"]
        g0 = nombre_gpu(d0)
        i0 = int(re.sub(r"\D", "", d0["id"]) or 0)
        vram0 = nv.get(i0, {}).get("vram_gb") if backend == "CUDA" and i0 in nv else round(d0["mem_mib"] / 1024)
        integrada = es_integrada(d0)
        num = re.search(r"\d{3,4}(\s*Ti|\s*XT)?", g0)
        num = re.sub(r"\s", "", num.group(0)) if num else gpu_corto(d0)
        if modo == "1gpu":
            nombre = f"{cpu} + {gpu_sin_marca(g0)}" if backend != "Metal" else f"{cpu} (Metal)"
            corto = f"{cpu_corto(cpu)} {num}".strip() if backend != "Metal" else cpu_corto(cpu)
            chips_gpu = [f"{g0} {vram0} GB"] if not integrada else [f"iGPU {g0} · {backend}"]
            notas = [NOTA_VRAM] if not integrada else []
            gpus_hw = [{"name": g0, "vram_gb": vram0}] if not integrada else [{"name": g0, "vram_gb": None, "integrated": True}]
        else:
            g1 = nombre_gpu(d1)
            vram1 = round(d1["mem_mib"] / 1024)
            gtxt = f"2x {gpu_sin_marca(g0)}" if g0 == g1 else f"{gpu_sin_marca(g0)} + {gpu_sin_marca(g1)}"
            enlace = ("NVLink" if ctx["nvlink"] == "yes" else "PCIe") if backend == "CUDA" else backend
            nombre = f"{cpu} + {gtxt} ({MODO_TXT[modo]}, {enlace})"
            corto = f"{cpu_corto(cpu)} 2x{num} {MODO_CORTO[modo]} " + ("NVL" if ctx["nvlink"] == "yes" else "PCIe" if backend == "CUDA" else backend)
            chips_gpu = [f"{gtxt} ({vram0} + {vram1} GB)", f"{MODO_TXT[modo]} (-sm {modo.replace('2gpu-', '')})"]
            if backend == "CUDA":
                chips_gpu.append(f"NVLink ({ctx['topo']})" if ctx["nvlink"] == "yes" else f"sin NVLink: PCIe ({ctx['topo']})")
                chips_gpu.append("GGML_CUDA_P2P desactivado" if ctx["sin_p2p"] else "GGML_CUDA_P2P=1")
            notas = list(NOTAS_2GPU)
            gpus_hw = [{"name": g0, "vram_gb": vram0}, {"name": g1, "vram_gb": vram1}]

    driver = ""
    if backend == "CUDA" and nv:
        driver = next(iter(nv.values())).get("driver", "")
        chip_driver = f"driver NVIDIA {driver}"
    elif d0 is not None and detalle_driver(d0):
        driver = detalle_driver(d0)
        chip_driver = f"{backend} ({driver})"
    else:
        chip_driver = "solo CPU" if backend == "CPU" else backend
    ram_txt = f"{ctx['ram_inst']} GB RAM" + (f" @ {ctx['ram_mts']} MT/s" if ctx["ram_mts"] else "")
    chips = [cpu] + chips_gpu + [chip_driver, ram_txt, so, f"llama.cpp {build} - llama-bench"]

    if previo:
        nombre = previo.get("name") or nombre
        corto = previo.get("short_name") or corto
        if previo.get("notes"):
            notas = list(previo["notes"])

    hw = {"cpu": cpu, "gpus": gpus_hw, "ram_gb": ctx["ram_inst"], "ram_mts": ctx["ram_mts"], "os": so,
          "backend": backend, "driver": driver, "llama_cpp": build, "gpu_mode": "cpu" if d0 is None else modo}
    if modo != "1gpu":
        hw["gpu_link"] = (f"NVLink ({ctx['topo']})" if ctx["nvlink"] == "yes" else f"PCIe ({ctx['topo']})") \
            if backend == "CUDA" else backend
    hw = hd.completar(hw, ctx.get("detalle") or {}, ctx.get("detalle_gpus") or [])
    hw_previo = (previo or {}).get("hardware") or {}
    # Lo que esta vez no se pudo leer de la misma placa se conserva
    for g, antes in zip(hw["gpus"], hw_previo.get("gpus") or []):
        if antes.get("name") == g["name"]:
            g.update({k: v for k, v in antes.items() if k not in g})
    for k, v in hw_previo.items():
        if k not in hw or hw[k] in (None, ""):
            hw[k] = v
    hw = {k: v for k, v in hw.items() if k == "gpus" or v not in (None, "")}

    ficha = {"id": ctx["equipo_modo"]}
    if ctx.get("uid") or (previo or {}).get("uid"):
        ficha["uid"] = ctx.get("uid") or previo["uid"]
    ficha.update({"name": nombre, "short_name": corto, "chips": chips,
             "command": f"llama-bench -hf <repo:cuant> {' '.join(ctx['args_modo'])} -ngl 99 -fa {','.join(ctx['fas'])} "
                        f"-p {ctx['pp']} -n {ctx['tg']} "
                        + " / ".join(f"-d {','.join(map(str, d))} -r {n}" for d, n in tandas(ctx['depths'], ctx['reps'])),
             "notes": notas, "repo": REPO, "hardware": hw})
    return ficha


def filas_de_resultado(res, equipo, nombre_modelo, visible, repo, fas, depths, previas, args_txt, modo, nvlink,
                       telemetria=None):
    """Una fila por (flash attention, profundidad) con pp y tg juntos, (el formato de siempre de data/machines).

    telemetria: (muestras, base_mib) de Telemetria, para sumar VRAM, potencia y temperatura.
    Los benchmarks de llama-bench se numeran en el mismo orden que los resultados del JSON."""
    r0 = res[0]
    cuant = cuantizacion(r0.get("model_filename"), repo)
    build = f"{r0.get('build_commit', '?')} ({r0.get('build_number', '?')})"
    fecha = str(r0.get("test_time", ""))[:10]
    if not re.match(r"^\d{4}-\d{2}-\d{2}$", fecha):
        fecha = dt.date.today().isoformat()
    filas = []
    for fa in fas:
        for d in depths:
            sel = [r for r in res if flash_txt(r.get("flash_attn")) == fa and int(r.get("n_depth", 0)) == d]
            pp = next((r for r in sel if int(r.get("n_prompt", 0)) > 0 and int(r.get("n_gen", 0)) == 0), None)
            tg = next((r for r in sel if int(r.get("n_gen", 0)) > 0 and int(r.get("n_prompt", 0)) == 0), None)
            if not pp and not tg:
                aviso(f"No data for fa={fa} depth={d}")
                continue
            run = 1 + sum(1 for f in previas + filas if f["machine"] == equipo and f["model"] == visible
                          and str(f["flash_attn"]) == fa and int(f["depth"]) == d)
            filas.append({
                "id": f"{equipo}:{nombre_modelo}-{fa}-{d}-{run}",
                "machine": equipo, "model": visible, "quant": cuant,
                "size_gib": round(float(r0.get("model_size", 0)) / 2**30, 2),
                "params_b": round(float(r0.get("model_n_params", 0)) / 1e9, 2),
                "flash_attn": fa, "depth": d, "run": run,
                "pp_tps": round(float(pp["avg_ts"]), 2) if pp else None,
                "pp_sd": round(float(pp["stddev_ts"]), 2) if pp else None,
                "tg_tps": round(float(tg["avg_ts"]), 2) if tg else None,
                "tg_sd": round(float(tg["stddev_ts"]), 2) if tg else None,
                "reps": len((tg or pp).get("samples_ts") or []) or None,
                "date": fecha, "build": build, "args": args_txt, "gpu_mode": modo, "nvlink": nvlink,
            })
            if not filas[-1]["reps"]:
                del filas[-1]["reps"]
            if telemetria:
                n_pp = next((i + 1 for i, r in enumerate(res) if r is pp), 0)
                n_tg = next((i + 1 for i, r in enumerate(res) if r is tg), 0)
                filas[-1].update(resumir_telemetria(telemetria[0], telemetria[1], n_pp, n_tg))
    return filas, build, cuant


# ----------------------------------------------------------------- datos
def leer_docs(dir_equipos):
    docs = {}
    for f in sorted(Path(dir_equipos).glob("*.json")):
        try:
            docs[f.stem] = gi.migrar_v1(json.loads(f.read_text(encoding="utf-8-sig")))
        except (OSError, ValueError) as e:
            aviso(f"Could not read {f.name}: {e}")
    return docs


LIMITE_ISSUE = 65536    # caracteres que admite GitHub en el cuerpo de un issue
MARGEN_ISSUE = 2000     # lo que ocupan los titulos y el resto del formulario


def archivo_para_compartir(carpeta, ficha, filas, filas_srv):
    """Escribe <equipo>.share.json en la carpeta de la corrida: la ficha y solo las mediciones nuevas.

    Es lo que se pega en el formulario de GitHub: el archivo completo de data/machines/ crece con cada
    corrida y termina pasando el limite de un issue. Del otro lado se suman sin repetir (machine_from_issue).
    Devuelve (ruta, cantidad de caracteres)."""
    doc = {"schema_version": gi.VERSION, "machine": ficha, "measurements": list(filas)}
    if filas_srv:
        doc["server_measurements"] = list(filas_srv)
    txt = gi.volcar_equipo(doc)
    ruta = Path(carpeta) / f"{ficha['id']}.share.json"
    ruta.write_text(txt, encoding="utf-8", newline="\n")
    return ruta, len(txt)


def guardar_equipo(dir_equipos, ficha, filas, filas_srv=None):
    doc = {"schema_version": gi.VERSION, "machine": ficha, "measurements": filas}
    if filas_srv:
        doc["server_measurements"] = filas_srv
    (Path(dir_equipos) / f"{ficha['id']}.json").write_text(gi.volcar_equipo(doc), encoding="utf-8", newline="\n")


def actualizar_indice(datos, mostrar):
    r = subprocess.run([sys.executable, str(AQUI / "build_index.py"), "--migrate", "--data", str(datos)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        aviso("build_index.py failed:")
        print(r.stdout + r.stderr)
    elif mostrar:
        for l in r.stdout.splitlines():
            log(l)


# ----------------------------------------------------------------- medicion
# ----------------------------------------------------------------- telemetria de GPU
MIN_MUESTRAS = 3        # menos muestras que esto en una fase: no se guarda la potencia
CAMPOS_SMI = ("power.draw.instant", "power.draw")   # el primero no existe en drivers viejos
# Motivos por los que la GPU baja la frecuencia (nvidia-smi clocks_throttle_reasons.active, bits de nvml.h)
MOTIVO_POTENCIA = 0x4                       # SW power cap: llego a su limite de potencia (normal a plena carga)
MOTIVO_TERMICO = 0x8 | 0x20 | 0x40 | 0x80   # HW slowdown, SW/HW thermal slowdown, power brake: calor o fuente
AVISO_TERMICO_PCT = 5                       # desde este % del tiempo medido, se avisa que el resultado puede salir bajo


def fase_de_linea(linea):
    """De una linea de 'llama-bench --progress' saca (numero de benchmark, fase).

    La fase es 'prompt' o 'generation' durante las corridas que se miden, y None en el
    calentamiento y al llenar el contexto (depth). Devuelve None si no es una linea de progreso."""
    m = re.search(r"llama-bench: benchmark (\d+)/\d+: (.*)", linea)
    if not m:
        return None
    resto = m.group(2).strip()
    tipo = None
    if resto.startswith("prompt run"):
        tipo = "prompt"
    elif resto.startswith("generation run"):
        tipo = "generation"
    return int(m.group(1)), tipo


def resumir_telemetria(muestras, base_mib, n_pp, n_tg):
    """Resume las muestras de una fila (benchmarks n_pp y n_tg, numerados desde 1).

    Cada muestra es (benchmark, fase, vram_mib, watts, temp_c), sumando las GPUs usadas.
    Devuelve los campos opcionales de la medicion: VRAM maxima usada por llama-bench (GiB,
    descontando lo que ya estaba ocupado), potencia media durante la lectura y la generacion (W)
    y temperatura maxima (C). Los que no se pudieron medir no aparecen."""
    ns = {n for n in (n_pp, n_tg) if n}
    propias = [m for m in muestras if m[0] in ns]
    out = {}
    vram = [m[2] for m in propias if m[2] is not None]
    if vram and base_mib is not None:
        out["vram_gib"] = round(max(0.0, max(vram) - base_mib) / 1024, 2)
    for clave, n, fase in (("pp_power_w", n_pp, "prompt"), ("tg_power_w", n_tg, "generation")):
        w = [m[3] for m in propias if m[0] == n and m[1] == fase and m[3] is not None]
        if n and len(w) >= MIN_MUESTRAS:
            out[clave] = round(sum(w) / len(w), 1)
    temps = [m[4] for m in propias if m[4] is not None]
    if temps:
        out["temp_max_c"] = int(round(max(temps)))
    # Parte del tiempo medido (no el calentamiento ni el llenado del contexto) en que la GPU bajo la
    # frecuencia por temperatura o fuente (malo: el resultado puede salir bajo) o por su limite de potencia
    activas = [m for m in propias if m[1] in ("prompt", "generation") and len(m) > 6 and m[6] is not None]
    if len(activas) >= MIN_MUESTRAS:
        for clave, bits in (("thermal_throttle_pct", MOTIVO_TERMICO), ("power_cap_pct", MOTIVO_POTENCIA)):
            out[clave] = round(100 * sum(1 for m in activas if int(m[6]) & bits) / len(activas))
    return out


def _num(txt):
    try:
        return float(txt)
    except (TypeError, ValueError):
        return None   # "[N/A]", "[Not Supported]"...


def _hex(txt):
    try:
        return int(txt, 16)
    except (TypeError, ValueError):
        return None


def _or(mascaras):
    """Motivos de varias GPUs juntos (OR de bits), o None si ninguna los informa."""
    out = None
    for m in mascaras:
        out = m if out is None else out | m
    return out


class Telemetria:
    """Muestrea GPUs NVIDIA con nvidia-smi (unas 10 veces por segundo) mientras corre llama-bench.

    correr_bench va actualizando 'fase' con las lineas de --progress, asi cada muestra queda
    marcada con el benchmark y la fase en curso. Cada muestra es (benchmark, fase, vram_mib, W, C,
    None, motivos): el sexto lugar es el uso % de TelemetriaAMD, y motivos, la mascara de
    clocks_throttle_reasons.active de todas las GPUs juntas (None si el driver no la informa)."""

    def __init__(self, indices, intervalo_ms=100):
        self.indices = sorted(set(indices))
        self.intervalo_ms = intervalo_ms
        self.fase = (0, None)
        self.muestras = []
        self.base_mib = None
        self._motivos = False
        self._p = None
        self._hilo = None

    def _consulta(self, potencia, motivos):
        campos = f"index,memory.used,{potencia},temperature.gpu" + (",clocks_throttle_reasons.active" if motivos else "")
        return ["nvidia-smi", f"--query-gpu={campos}", "--format=csv,noheader,nounits", "-i", ",".join(map(str, self.indices))]

    def iniciar(self):
        """Toma la memoria ya ocupada y arranca el muestreo. Devuelve False si no se puede."""
        for motivos, potencia in [(m, p) for m in (True, False) for p in CAMPOS_SMI]:
            txt = correr(self._consulta(potencia, motivos))
            filas = [[c.strip() for c in l.split(",")] for l in txt.splitlines() if l.strip()]
            mem = [_num(f[1]) for f in filas if len(f) >= (5 if motivos else 4)]
            if mem and None not in mem:
                self.base_mib, self._motivos = sum(mem), motivos
                break
        else:
            return False
        try:
            self._p = subprocess.Popen(self._consulta(potencia, self._motivos) + ["-lms", str(self.intervalo_ms)],
                                       stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                       text=True, encoding="utf-8", errors="replace")
        except OSError:
            return False
        self._hilo = threading.Thread(target=self._leer, daemon=True)
        self._hilo.start()
        return True

    def _leer(self):
        ronda = {}
        for linea in self._p.stdout:
            c = [x.strip() for x in linea.split(",")]
            if len(c) < 4 or _num(c[0]) is None:
                continue
            i = int(_num(c[0]))
            if i in ronda:
                self._guardar(ronda)
                ronda = {}
            ronda[i] = (_num(c[1]), _num(c[2]), _num(c[3]), _hex(c[4]) if self._motivos and len(c) > 4 else None)
            if len(ronda) == len(self.indices):
                self._guardar(ronda)
                ronda = {}

    def _guardar(self, ronda):
        def suma(k):
            v = [r[k] for r in ronda.values()]
            return None if None in v else sum(v)
        temps = [r[2] for r in ronda.values() if r[2] is not None]
        mot = [r[3] for r in ronda.values() if r[3] is not None]
        n, tipo = self.fase
        self.muestras.append((n, tipo, suma(0), suma(1), max(temps) if temps else None, None, _or(mot)))

    def detener(self):
        if self._p:
            self._p.terminate()
            try:
                self._p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._p.kill()
        if self._hilo:
            self._hilo.join(timeout=5)


class TelemetriaAMD:
    """Lo mismo que Telemetria, para GPUs AMD en Linux: lee los sensores del driver amdgpu en sysfs
    (sin programas extra) unas 10 veces por segundo. Sirve con Vulkan y con ROCm, y con iGPUs como
    la Radeon 780M, donde la "VRAM" es la VRAM reservada mas la memoria compartida (GTT) y la
    potencia es la de todo el chip (CPU incluida).

    Cada muestra es (benchmark, fase, mem_mib, W, C, uso %)."""

    def __init__(self, tarjetas, intervalo_ms=100):
        self.tarjetas = list(tarjetas)
        self.intervalo_ms = intervalo_ms
        self.fase = (0, None)
        self.muestras = []
        self.base_mib = None
        self._fin = threading.Event()
        self._hilo = None

    def _ronda(self):
        return [chk.leer_amd(t) for t in self.tarjetas]

    @staticmethod
    def _sumar(lecturas, fase):
        def suma(k):
            v = [r[k] for r in lecturas]
            return None if None in v else sum(v)
        temps = [r["temp_c"] for r in lecturas if r["temp_c"] is not None]
        usos = [r["util_pct"] for r in lecturas if r["util_pct"] is not None]
        n, tipo = fase
        return (n, tipo, suma("mem_used_mib"), suma("power_w"), max(temps) if temps else None,
                max(usos) if usos else None)

    def iniciar(self):
        if not self.tarjetas:
            return False
        r = self._sumar(self._ronda(), (0, None))
        if all(x is None for x in r[2:]):
            return False
        self.base_mib = r[2]
        self._hilo = threading.Thread(target=self._bucle, daemon=True)
        self._hilo.start()
        return True

    def _bucle(self):
        while not self._fin.wait(self.intervalo_ms / 1000):
            self.muestras.append(self._sumar(self._ronda(), self.fase))

    def detener(self):
        self._fin.set()
        if self._hilo:
            self._hilo.join(timeout=5)


def texto_estado(muestra, base_mib, segundos):
    """Linea de estado en vivo a partir de la ultima muestra: (benchmark, fase, vram_mib, W, C[, uso %])."""
    n, tipo, mem, w, temp = muestra[:5]
    uso = muestra[5] if len(muestra) > 5 else None
    partes = [f"{int(segundos) // 60:02d}:{int(segundos) % 60:02d}"]
    if temp is not None:
        partes.append(f"{temp:.0f} C")
    if w is not None:
        partes.append(f"{w:.0f} W")
    if uso is not None:
        partes.append(f"GPU {uso:.0f} %")
    if mem is not None:
        partes.append(f"VRAM {max(0.0, mem - (base_mib or 0)) / 1024:.1f} GiB")
    lim = limitada(muestra)
    if lim:
        partes.append("THROTTLING (temperature)" if lim == "temp" else "at power limit")
    if n:
        partes.append(f"benchmark {n}" + (f" {'pp' if tipo == 'prompt' else 'tg'}" if tipo else ""))
    return "    live: " + "  ".join(partes)


class EstadoEnVivo:
    """Muestra, una vez por segundo y en la misma linea, la ultima muestra de la telemetria.

    No agrega consultas a la GPU: solo lee lo que Telemetria ya junta. Antes de imprimir una linea
    normal (con imprimir) borra la de estado, asi no se mezclan."""

    def __init__(self, telemetria, activo=True, eventos=False):
        self.tel = telemetria
        self.eventos = bool(eventos and telemetria is not None)
        self.consola = bool(activo and telemetria is not None and sys.stdout.isatty())
        self.activo = self.consola or self.eventos
        self._lock = threading.Lock()
        self._ancho = 0
        self._fin = threading.Event()
        self._t0 = time.time()
        self._hilo = None

    def __enter__(self):
        if self.activo:
            self._hilo = threading.Thread(target=self._bucle, daemon=True)
            self._hilo.start()
        return self

    def __exit__(self, *exc):
        self._fin.set()
        if self._hilo:
            self._hilo.join(timeout=3)
        self._borrar()

    def _borrar(self):
        with self._lock:
            if self._ancho:
                sys.stdout.write("\r" + " " * self._ancho + "\r")
                sys.stdout.flush()
                self._ancho = 0

    def _bucle(self):
        while not self._fin.wait(1.0):
            if not self.tel.muestras:
                continue
            if self.eventos:
                with self._lock:
                    evento("live", **datos_muestra(self.tel.muestras[-1], self.tel.base_mib, time.time() - self._t0))
            if not self.consola:
                continue
            txt = texto_estado(self.tel.muestras[-1], self.tel.base_mib, time.time() - self._t0)
            with self._lock:
                sys.stdout.write("\r" + txt.ljust(self._ancho))
                sys.stdout.flush()
                self._ancho = len(txt)

    def imprimir(self, linea):
        self._borrar()
        with self._lock:
            print(linea, flush=True)


CODIGO_VRAM = -99      # correr_bench corto llama-bench porque la VRAM paso el limite


def _vigilar_vram(p, telemetria, limite_mib, cortado):
    """Corta llama-bench si la VRAM medida pasa el limite: en Windows, en vez de fallar, el driver sigue en
    la memoria compartida y la corrida se vuelve muy lenta (minutos) para terminar descartada igual."""
    while p.poll() is None:
        ult = telemetria.muestras[-1] if telemetria.muestras else None
        if ult and ult[2] is not None and ult[2] > limite_mib:
            cortado.set()
            p.kill()
            return
        time.sleep(0.25)


def correr_bench(cmd, crudo, ruta_log, env, telemetria=None, en_vivo=True, limite_mib=None):
    """Corre llama-bench: el JSON va a 'crudo', stderr al log y las lineas utiles a la consola.

    Con telemetria y una consola interactiva, muestra una linea de estado en vivo (temperatura,
    potencia, VRAM y fase), salvo con en_vivo=False. Con limite_mib (y telemetria), corta la corrida
    apenas la VRAM pasa ese valor y devuelve CODIGO_VRAM."""
    cortado = threading.Event()
    with open(crudo, "w", encoding="utf-8") as out, open(ruta_log, "w", encoding="utf-8") as lg, \
            EstadoEnVivo(telemetria, en_vivo, EVENTOS) as estado:
        p = subprocess.Popen(cmd, stdout=out, stderr=subprocess.PIPE, env=env,
                             text=True, encoding="utf-8", errors="replace")
        if telemetria is not None and limite_mib:
            threading.Thread(target=_vigilar_vram, args=(p, telemetria, limite_mib, cortado), daemon=True).start()
        try:
            for l in p.stderr:
                lg.write(l)
                if telemetria is not None:
                    fase = fase_de_linea(l)
                    if fase:
                        telemetria.fase = fase
                if re.search(r"llama-bench: benchmark|error|failed|ggml_cuda_init|Device \d", l):
                    estado.imprimir("    " + l.rstrip())
        except BaseException:
            p.kill()      # Ctrl+C o "Detener": que no quede un llama-bench suelto usando la GPU
            raise
        if telemetria is not None:
            telemetria.fase = (0, None)   # lo que sigue (cierre del proceso) no es de ninguna fila
        codigo = p.wait()
        return CODIGO_VRAM if cortado.is_set() else codigo


def archivar_fallo(crudo, ruta_log):
    """Tras un llama-bench fallido, pasa su stdout (resultados parciales y, si crasheo, el backtrace
    de gdb que imprime ggml) al final del log y borra el .json, para no dejar un JSON roto en la
    carpeta de la corrida."""
    try:
        txt = crudo.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return
    if txt.strip():
        with open(ruta_log, "a", encoding="utf-8") as lg:
            lg.write("\n----- llama-bench stdout (measurement failed, not saved) -----\n" + txt)
    try:
        crudo.unlink()
    except OSError:
        pass


def main():
    for flujo in (sys.stdout, sys.stderr):
        try:
            flujo.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(description="Local LLM Bench: cross-platform benchmark with llama-bench.",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__.split("Examples:")[1])
    ap.add_argument("--only", default="", help="comma-separated models from models.txt (default: the HP models)")
    ap.add_argument("--all", action="store_true", help="the whole models.txt list")
    ap.add_argument("--models", default=str(RAIZ / "models.txt"), help="file with the model list")
    ap.add_argument("--machine", default="", help="machine id (default CPU-RAM-GPU, e.g. 7800X3D-32GB-RTX3090)")
    ap.add_argument("--device", default="", help="GPU for the 1gpu mode, e.g. CUDA0, Vulkan1, MTL0 or 'none' (CPU only)")
    ap.add_argument("--modes", default="", help='GPU modes, e.g. "1gpu 2gpu-layer 2gpu-tensor" (default: depends on the GPUs)')
    ap.add_argument("--nvlink", choices=["auto", "yes", "no"], default="auto", help="force the NVLink state if detection fails")
    ap.add_argument("--no-p2p", action="store_true", help="do not set GGML_CUDA_P2P=1 in 2-GPU modes")
    ap.add_argument("--no-telemetry", action="store_true",
                    help="do not sample peak VRAM, power and temperature (nvidia-smi, or amdgpu sysfs on Linux)")
    ap.add_argument("--no-live", action="store_true",
                    help="do not show the live status line (temperature, power, VRAM) while llama-bench runs")
    ap.add_argument("--suite", choices=["bench", "server", "all", "long", "kv", "spec"], default="bench",
                    help="bench: llama-bench (default); server: load time, time to first token and concurrency "
                         "through llama-server; all: both; long: long contexts (32k, 64k, 128k) with llama-bench; "
                         "kv: the same model with the KV cache in f16, q8_0 and q4_0; spec: speculative decoding "
                         "through llama-server (none, n-gram lookup and a draft model)")
    ap.add_argument("--mmlu-pro", nargs="?", const="sample", choices=["sample", "full"],
                    help="after measuring, also test the answers with MMLU-Pro (tools/mmlu_pro.py). It is an exhaustive test: "
                         "'sample' (default) asks 500 questions, one to three hours per model on an RTX 3090; 'full' asks all "
                         "12,032, one to three days per model. If interrupted, it continues where it left off")
    ap.add_argument("--server", default="", help="path to llama-server (also LLAMA_SERVER; default: next to llama-bench)")
    ap.add_argument("--no-checks", action="store_true",
                    help="skip the machine checks before measuring (RAM speed, power plan, GPU temperature...)")
    ap.add_argument("--strict", action="store_true", help="stop if a check before measuring gives a warning")
    ap.add_argument("--no-share", action="store_true",
                    help="do not write <machine>.share.json nor print the form instructions")
    ap.add_argument("--wait", action="store_true",
                    help="if another measurement is running, wait until it ends (default: stop with a message)")
    ap.add_argument("--tune-moe", action="store_true",
                    help="for hybrid MoE models (--n-cpu-moe in models.txt), first find the lowest --n-cpu-moe that "
                         "fits in VRAM on this machine and measure with it (with --suite long, one value per context)")
    ap.add_argument("--events", action="store_true",
                    help="also prints machine-readable progress lines (@@{json}); used by tools/panel.py")
    ap.add_argument("--light", action="store_true",
                    help="light profile, for PCs with no graphics card: Qwen2.5-1.5B (1 GB) and, with 16 GB of RAM, LFM2.5-8B (4.8 GB), "
                         "unless --only says otherwise, "
                         "and no 16k context, which can take very long on a processor")
    ap.add_argument("--depth", default=None, help="context depths (default 0,4096,16384; keep it to stay comparable)")
    ap.add_argument("--pp", type=int, default=512, help="prompt tokens")
    ap.add_argument("--tg", type=int, default=128, help="generated tokens")
    ap.add_argument("--reps", type=int, default=None, help=f"repetitions (default: {REPS_VACIO} with an empty context and {REPS_CONTEXTO} with 4k and 16k; "
                         "with --suite long 1, with kv 3)")
    ap.add_argument("--fa", default="on", help='flash attention: "on", "off" or "on,off"')
    ap.add_argument("--bench", default="", help="path to llama-bench (also LLAMA_BENCH or LLAMA_DIR)")
    ap.add_argument("--data", default=str(RAIZ / "data"), help="data folder (default: the repo's data/)")
    ap.add_argument("--no-save", action="store_true", help="measures without touching data/")
    ap.add_argument("--list", action="store_true", help="shows GPUs, machine and models, and exits without measuring")
    ap.add_argument("--upload", default="", help="when done, sends the results to a hub (tools/hub.py), e.g. http://192.168.0.10:8000")
    ap.add_argument("--token", default=None, help="hub token (shown by 'hub.py serve --lan')")
    ap.add_argument("--results-server", default=pub.servidor_por_defecto(),
                    help=f"public results server; at the end it asks whether to publish (also {pub.VAR_SERVIDOR})")
    ap.add_argument("--publish", action="store_true", help="publish on --results-server without asking")
    ap.add_argument("--no-publish", action="store_true", help="never ask to publish")
    a = ap.parse_args()
    if a.reps is None:
        a.reps = {"long": 1, "kv": 3}.get(a.suite)      # None: segun el contexto (tandas)
    global EVENTOS
    EVENTOS = a.events

    fas = [x.strip().lower() for x in a.fa.split(",") if x.strip()]
    if any(f not in ("on", "off") for f in fas):
        error(f"--fa accepts on, off or on,off (got: {a.fa})")
        return 1
    depths = [int(x) for x in re.split(r"[,\s]+", a.depth) if x] if a.depth else list(PROF_LIVIANO if a.light else PROF)
    grupo = GRUPO_LIVIANO if a.light else GRUPO_HP

    bench = buscar_bench(a.bench)
    if not bench:
        error("llama-bench not found. Pass --bench, set LLAMA_BENCH or LLAMA_DIR, or add it to the PATH.")
        return 1

    # --- Una sola medicion a la vez (consola o panel): comparten la GPU y los archivos
    if not a.list:
        pedidos_txt = ["all"] if a.all else ([x.strip() for x in a.only.split(",") if x.strip()] or grupo)
        info = {"source": os.environ.get(rl.VAR_ORIGEN) or "console", "models": pedidos_txt}
        candado = rl.tomar_o_esperar(info, a.wait, log, al_esperar=lambda d: evento("waiting", holder=d))
        if candado is None:
            otro = rl.quien()
            evento("busy", holder=otro or {})
            error(f"Another measurement is running ({rl.describir(otro)}). Two at once share the GPU and both come "
                  "out lower. Wait until it ends, stop it, or run again with --wait.")
            return 3
        atexit.register(candado.soltar)

    # --- Hardware
    # CUDA0, CUDA1... en el mismo orden que nvidia-smi
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    devs = parsear_dispositivos(_salida_completa([bench, "--list-devices"]))
    cpu = info_cpu()
    ram_inst, ram_util, ram_mts, _ = info_ram()
    so = info_so()
    if a.device.lower() in ("none", "cpu"):
        d0 = None
    elif a.device:
        d0 = next((d for d in devs if d["id"].lower() == a.device.lower()), None)
        if d0 is None:
            error(f"Device {a.device} does not exist. Available: {', '.join(d['id'] for d in devs) or 'none'}")
            return 1
    else:
        d0 = devs[0] if devs else None
    backend = d0["backend"] if d0 else "CPU"
    mismos = [d for d in devs if d0 and d["backend"] == backend]
    nvidia = info_nvidia() if backend == "CUDA" else {}

    if a.modes:
        modos = a.modes.split()
    elif len(mismos) >= 2:
        modos = ["1gpu", "2gpu-layer"] + (["2gpu-tensor"] if backend == "CUDA" else [])
    else:
        modos = ["1gpu"]
    for mo in modos:
        if mo not in MODOS_VALIDOS:
            error(f"Unknown GPU mode: {mo}")
            return 1
    if any(mo != "1gpu" for mo in modos) and len(mismos) < 2:
        aviso("There are no 2 GPUs of the same backend: 2-GPU modes are skipped.")
        modos = ["1gpu"]
    d1 = None
    if len(mismos) >= 2:
        d1 = next(d for d in mismos if d["id"] != d0["id"])

    topo, nvlink = "-", "n/a"
    if backend == "CUDA" and d1 and any(mo != "1gpu" for mo in modos):
        i0, i1 = int(re.sub(r"\D", "", d0["id"])), int(re.sub(r"\D", "", d1["id"]))
        topo = celda_topo(correr(["nvidia-smi", "topo", "-m"]), i0, i1)
        nvlink = {"yes": "yes", "no": "no"}.get(a.nvlink) or ("yes" if topo.startswith("NV") else "no")

    # GPUs AMD en Linux: sus carpetas de sensores (amdgpu sysfs) para la telemetria y los controles
    tarjetas_uso, nombres_amd = [], {}
    if backend in ("Vulkan", "ROCm"):
        sysfs = chk.tarjetas_amd()
        usadas = [d0] + ([d1] if d1 and modos != ["1gpu"] else [])
        tarjetas_uso = [chk.tarjeta_amd(devs, d, sysfs) for d in usadas]
        nombres_amd = {str(t): nombre_gpu(d) for t, d in zip(tarjetas_uso, usadas) if t}

    # Detalles para la ficha: nucleos, cache L3, tipo de RAM, limite de potencia, PCIe...
    detalle, usadas = hd.detalle_sistema(), [d for d in (d0, d1) if d]
    if backend == "CUDA":
        det_nv = hd.detalle_nvidia()
        detalle_gpus = [det_nv.get(int(re.sub(r"\D", "", d["id"]) or 0), {}) for d in usadas]
    elif backend in ("Vulkan", "ROCm"):
        detalle_gpus = [hd.detalle_amd(chk.tarjeta_amd(devs, d, sysfs)) for d in usadas]
    else:
        detalle_gpus = []

    base = a.machine or equipo_base(cpu, ram_inst, d0)
    lista = leer_modelos(a.models)
    pedidos = [m["nombre"] for m in lista] if a.all else \
        ([x.strip() for x in a.only.split(",") if x.strip()] if a.only else grupo)
    for p in pedidos:
        if p not in [m["nombre"] for m in lista]:
            aviso(f"'{p}' is not in {a.models}; ignored.")
    lista = [m for m in lista if m["nombre"] in pedidos]
    if a.light and not a.only and not a.all and ram_util:       # del perfil, los que entran en la memoria
        lista = [m for m in lista if ram_util >= m["ram_min"] * 0.9]

    log(f"Machine:     {base}")
    log(f"System:      {cpu} - {so} - {ram_inst} GB RAM" + (f" @ {ram_mts} MT/s" if ram_mts else ""))
    log("GPUs:        " + ("; ".join(f"{d['id']} {d['desc']} ({round(d['mem_mib'] / 1024)} GB)" for d in devs) or "none (CPU only)"))
    log(f"Uses:        {d0['id'] if d0 else 'CPU'}" + (f" and {d1['id']}" if d1 and modos != ['1gpu'] else "") + f" - backend {backend}")
    if nvlink != "n/a":
        log(f"Link:        NVLink={nvlink} - topology={topo}")
    if tarjetas_uso:
        log("Sensors:     " + ("; ".join(f"{d['id']} -> {t.parent.name if t else 'not found'}"
                                       for d, t in zip([d0, d1], tarjetas_uso)) + " (amdgpu sysfs)"))
    log(f"Modes:       {' '.join(modos)}")
    log(f"llama-bench: {bench}")
    if a.suite == "long":
        log(f"Long context: -fa on -p {a.pp} -n {a.tg} -r {a.reps} at {', '.join(f'{d // 1024}k' for d in LARGOS)} "
            "(up to each model's trained context); KV cache q8_0 where f16 does not fit")
    elif a.suite == "kv":
        log(f"KV cache:    {', '.join(KV_TIPOS)} with -fa on -p {a.pp} -n {a.tg} -r {a.reps} at "
            f"{', '.join('0' if d == 0 else f'{d // 1024}k' for d in PROF_KV)} context")
        if a.tune_moe:
            aviso("--tune-moe is not used with --suite kv: hybrids are measured with the --n-cpu-moe of models.txt.")
            a.tune_moe = False
    else:
        log(f"Parameters:  -fa {','.join(fas)} -p {a.pp} -n {a.tg} " + " and ".join(
            f"-d {','.join(map(str, d))} -r {n}" for d, n in tandas(depths, a.reps)))
    if a.tune_moe:
        donde = "each long context" if a.suite == "long" else f"{max(depths)} context"
        log(f"MoE tuning:  lowest --n-cpu-moe that fits at {donde}, leaving {moe.MARGEN_MIB} MiB of VRAM free")
    hacer_bench, hacer_srv, hacer_largo = a.suite in ("bench", "all"), a.suite in ("server", "all"), a.suite == "long"
    hacer_kv = a.suite == "kv"
    hacer_spec = a.suite == "spec"
    server_exe = None
    if hacer_srv or hacer_spec or a.mmlu_pro:
        server_exe = a.server or sb.buscar_server(bench)
        if not server_exe:
            error("llama-server was not found: pass --server or set LLAMA_SERVER.")
            return 1
        log(f"llama-server: {server_exe}")
    if hacer_spec:
        log(f"Speculative: none, n-gram and draft model (where models.txt has one); chat requests "
            f"({', '.join(k for k, _ in sb.PROMPTS_SPEC)}), {sb.GEN_SPEC} tokens, temperature 0, {sb.REPS_SPEC} repetitions")
    if hacer_srv:
        log(f"Server tests: TTFT with {', '.join(map(str, sb.PROMPTS_TTFT))} tokens; "
            f"{', '.join(map(str, sb.USUARIOS))} users ({sb.PROMPT_CONC} + {sb.GEN_CONC} tokens each)")
    if a.mmlu_pro:
        log("MMLU-Pro:    at the end, " + ("all 12,032 questions, one to three days per model on an RTX 3090" if a.mmlu_pro == "full"
                                             else "500 questions, one to three hours per model on an RTX 3090"))
    log(f"Models:      {', '.join(m['nombre'] for m in lista) or 'none'}")
    controles = []
    if not a.no_checks:
        indices = [int(re.sub(r"\D", "", d["id"]) or 0) for d in ([d0, d1] if d1 and modos != ["1gpu"] else [d0])
                   if d] if backend == "CUDA" else []
        print()
        controles = chk.controlar(ram_mts, Path(a.data) / "machines", base, indices,
                                  amd=[t for t in tarjetas_uso if t], nombres_amd=nombres_amd)
        n_avisos = chk.mostrar(controles, log, aviso)
        evento("checks", items=[{"level": n, "text": t} for n, t in controles])
        if n_avisos and a.strict and not a.list:
            error("Stopped by --strict: fix the warnings above, or run without --strict.")
            return 1
    if a.list:
        return 0
    if not lista:
        error("No models to measure.")
        return 1

    datos = Path(a.data)
    dir_eq = datos / "machines"
    if not a.no_save:
        dir_eq.mkdir(parents=True, exist_ok=True)
    docs = leer_docs(dir_eq)
    # Identidad de esta PC (tools/machine_uid.py): separa equipos con el mismo hardware
    uid, uid_nuevo = mu.leer_o_crear()
    log(f"Machine uid: {uid}" + (f"  (created now in {mu.ruta_por_defecto()})" if uid_nuevo else ""))
    renombrados = set()     # ids de otra PC con el mismo hardware: se avisa una vez
    previas = [m for d in docs.values() for m in d.get("measurements", [])]
    previas_srv = [m for d in docs.values() for m in d.get("server_measurements", [])]
    nuevas, nuevas_srv = [], []
    salida = RAIZ / "results" / "quick" / f"{dt.datetime.now():%Y%m%d_%H%M%S}_{base}"
    salida.mkdir(parents=True, exist_ok=True)
    if controles:
        chk.guardar(controles, salida / "checks.json")
    ok = fallos = saltados = 0
    build = "?"
    evento("plan", machine=base, models=[{"name": m["nombre"], "visible": NOMBRE_VISIBLE.get(m["nombre"], m["nombre"])}
                                         for m in lista], modes=modos, suite=a.suite, output=str(salida))

    env = dict(os.environ)
    if backend == "CUDA":
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

    def args_modo(modo):
        if d0 is None:
            return ["-dev", "none"]
        if modo == "1gpu":
            return ["-dev", d0["id"]]
        return ["-dev", f"{d0['id']}/{d1['id']}", "-sm", modo.replace("2gpu-", ""), "-ts", "1/1"]

    def crear_telemetria(modo):
        """Telemetria de la GPU para una corrida de llama-bench, o None si no se puede o no se pidio."""
        if backend == "CUDA" and not a.no_telemetry and shutil.which("nvidia-smi"):
            devs_tel = [d0] if modo == "1gpu" else [d0, d1]
            tel = Telemetria(int(re.sub(r"\D", "", d["id"]) or 0) for d in devs_tel)
            if not tel.iniciar():
                aviso("Could not sample the GPU with nvidia-smi: no VRAM, power or temperature for this model.")
                return None
            return tel
        if tarjetas_uso and not a.no_telemetry:
            t_modo = tarjetas_uso[:1] if modo == "1gpu" else tarjetas_uso
            tel = TelemetriaAMD(t_modo) if all(t_modo) and len(t_modo) == (1 if modo == "1gpu" else 2) else None
            if tel is None or not tel.iniciar():
                aviso("Could not read the AMD GPU sensors (amdgpu sysfs): no VRAM, power or temperature for this model.")
                return None
            return tel
        return None

    def vram_total(modo):
        """(VRAM total en MiB de las GPUs del modo, cantidad de GPUs); None si no hay telemetria de NVIDIA."""
        devs_m = [d0] if modo == "1gpu" else [d0, d1]
        if a.no_telemetry or backend != "CUDA":     # antes de mirar los ids: sin placa de video, d0 es None
            return None, len(devs_m)
        idx = [int(re.sub(r"\D", "", d["id"]) or 0) for d in devs_m]
        if not all(i in nvidia for i in idx):
            return None, len(devs_m)
        return sum(nvidia[i]["vram_mib"] for i in idx), len(devs_m)

    def pico_vram(tel):
        vram = [x[2] for x in tel.muestras if x[2] is not None] if tel else []
        return max(vram) if vram else None

    def medir_largo(m, modo, eq, extra, env_m, visible):
        """Contextos largos: una corrida de llama-bench por profundidad, hasta el contexto entrenado.

        Si con la cache KV del modelo no entra en la VRAM, prueba con q8_0; si tampoco, corta ahi
        (las profundidades mayores necesitan mas). Con --tune-moe, en los hibridos MoE busca antes
        el --n-cpu-moe de cada contexto, partiendo del encontrado para el anterior. Devuelve las filas medidas."""
        ident = m["nombre"] if modo == "1gpu" else f"{m['nombre']}@{modo}"
        ruta = archivo_gguf(m["repo"])
        ctx_max = gm.contexto_entrenado(ruta) if ruta else None
        profs = profundidades_largas(ctx_max)
        if ctx_max:
            log(f"Trained context: {ctx_max:,} tokens")
            fuera = [d for d in LARGOS if d not in profs]
            if fuera:
                log("Skipped, beyond the trained context: " + ", ".join(f"{d // 1024}k" for d in fuera))
        else:
            aviso("Could not read the trained context from the GGUF: trying every depth.")
        total, n_gpus = vram_total(modo)
        if total is None:
            aviso("Without NVIDIA telemetry only a failed run counts as 'does not fit'. On Windows the driver may "
                  "spill into shared memory instead of failing: those runs are slower than they should be.")
        nv_fila = "n/a" if modo == "1gpu" else (nvlink if backend == "CUDA" else "n/a")
        limite = total - moe.MARGEN_MIB * n_gpus if total else None
        filas = []
        sin_f16 = False          # si la cache del modelo no entro en un contexto, tampoco entra en uno mayor
        afinar = a.tune_moe and moe.valor(extra) is not None
        n_prev = None            # --n-cpu-moe del contexto anterior: piso para el siguiente
        for d in profs:
            base = extra
            if afinar:
                n_moe = ajustar_moe(m, modo, extra, env_m, d, inicial=n_prev, minimo=n_prev or 0)
                if n_moe is None:
                    resto = [x for x in profs if x >= d]
                    log("Does not fit in VRAM at " + ", ".join(f"{x // 1024}k" for x in resto)
                        + f" even with --n-cpu-moe {moe.TOPE}: stopped here.")
                    evento("skip", name=m["nombre"], reason=f"does not fit at {d // 1024}k context")
                    break
                n_prev, base = n_moe, moe.con_valor(extra, n_moe)
            variantes = [] if sin_f16 else [base]
            if "-ctk" not in base and modo != "2gpu-tensor":
                variantes.append(base + KV_Q8)
            medida = False
            for args_v in variantes:
                kv = kv_de(args_v)
                sufijo = f"ctx{d // 1024}k" + ("" if args_v is base else ".kv-" + kv)
                cmd = [bench, "-hf", m["repo"]] + args_modo(modo) + ["-ngl", "99", "-fa", "on", "-p", str(a.pp),
                       "-n", str(a.tg), "-d", str(d), "-r", str(a.reps), "--progress", "-o", "json"] + args_v
                crudo, ruta_log = salida / f"{ident}.{sufijo}.json", salida / f"{ident}.{sufijo}.log"
                log(f"{d // 1024}k context, KV cache {kv}: llama-bench " + " ".join(cmd[1:]))
                evento("long", name=m["nombre"], mode=modo, depth=d, kv=kv)
                tel = crear_telemetria(modo)
                t0 = time.time()
                try:
                    codigo = correr_bench(cmd, crudo, ruta_log, env_m, tel, not a.no_live, limite)
                finally:
                    if tel:
                        tel.detener()
                try:
                    res = json.loads(crudo.read_text(encoding="utf-8") or "[]")
                except ValueError:
                    res = []
                if codigo == 0 and not res:
                    codigo = -1
                pico = pico_vram(tel)
                if not moe.cabe(codigo, pico, total, n_gpus):
                    if codigo == CODIGO_VRAM or (codigo == 0 and pico is not None):
                        motivo = f"VRAM reached {pico / 1024:.2f} of {total / 1024:.2f} GiB (it would spill into shared memory)"
                    else:
                        motivo = f"llama-bench exit code {codigo}"
                    log(f"   Does not fit with KV cache {kv}: {motivo}. Not saved.  ({time.time() - t0:.0f} s)")
                    archivar_fallo(crudo, ruta_log)
                    if args_v is base and not afinar:     # con --tune-moe, el contexto siguiente busca otro N
                        sin_f16 = True
                    continue
                nuevas_d, _, cuant = filas_de_resultado(res, eq, m["nombre"], visible, m["repo"], ["on"], [d],
                                                        previas + nuevas + filas, " ".join(args_v),
                                                        "cpu" if d0 is None else modo, nv_fila,
                                                        (tel.muestras, tel.base_mib) if tel else None)
                filas += nuevas_d
                f = nuevas_d[0]
                n_txt = f", --n-cpu-moe {moe.valor(args_v)}" if moe.valor(args_v) is not None else ""
                avisar_termico(nuevas_d, visible)
                log(f"OK {visible} {d // 1024}k [KV {kv}{n_txt}]  tg {f['tg_tps']} tok/s  pp {f['pp_tps']} tok/s"
                    + (f"  VRAM {f['vram_gib']} GiB" if "vram_gib" in f else "") + f"  ({time.time() - t0:.0f} s)")
                evento("result", name=m["nombre"], visible=visible, mode=modo, quant=cuant, size_gib=f["size_gib"],
                       rows=[{k: x.get(k) for k in ("depth", "flash_attn", "pp_tps", "tg_tps", "vram_gib",
                                                     "pp_power_w", "tg_power_w", "temp_max_c", "thermal_throttle_pct", "power_cap_pct")} for x in nuevas_d],
                       seconds=round(time.time() - t0))
                medida = True
                break
            if not medida:
                resto = [x for x in profs if x >= d]
                log("Does not fit in VRAM at " + ", ".join(f"{x // 1024}k" for x in resto) + ": stopped here.")
                evento("skip", name=m["nombre"], reason=f"does not fit at {d // 1024}k context")
                break
        return filas

    def medir_kv(m, modo, eq, extra, env_m, visible):
        """Cache KV: el mismo modelo con la cache en f16, q8_0 y q4_0, con contexto vacio y con 32k.

        Cada fila lleva test = "kv" (la pagina las muestra aparte) y los -ctk/-ctv en args. Si un tipo no
        entra en la VRAM con 32k, se queda con lo medido sin contexto. Devuelve las filas medidas."""
        ident = m["nombre"] if modo == "1gpu" else f"{m['nombre']}@{modo}"
        if modo == "2gpu-tensor":
            aviso("Tensor mode does not support a quantized KV cache: skipped.")
            return []
        ruta = archivo_gguf(m["repo"])
        ctx_max = gm.contexto_entrenado(ruta) if ruta else None
        profs = [d for d in PROF_KV if not ctx_max or d <= ctx_max]
        total, n_gpus = vram_total(modo)
        limite = total - moe.MARGEN_MIB * n_gpus if total else None
        nv_fila = "n/a" if modo == "1gpu" else (nvlink if backend == "CUDA" else "n/a")
        base = sin_kv_cuant(extra)
        filas = []
        for kv in KV_TIPOS:
            args_v = base + ([] if kv == "f16" else ["-ctk", kv, "-ctv", kv])
            for d in profs:
                cmd = [bench, "-hf", m["repo"]] + args_modo(modo) + ["-ngl", "99", "-fa", "on", "-p", str(a.pp),
                       "-n", str(a.tg), "-d", str(d), "-r", str(a.reps), "--progress", "-o", "json"] + args_v
                sufijo = f"kv-{kv}.ctx{d // 1024}k"
                crudo, ruta_log = salida / f"{ident}.{sufijo}.json", salida / f"{ident}.{sufijo}.log"
                ctx_txt = "empty context" if d == 0 else f"{d // 1024}k context"
                log(f"KV cache {kv}, {ctx_txt}: llama-bench " + " ".join(cmd[1:]))
                evento("kv", name=m["nombre"], mode=modo, depth=d, kv=kv)
                tel = crear_telemetria(modo)
                t0 = time.time()
                try:
                    codigo = correr_bench(cmd, crudo, ruta_log, env_m, tel, not a.no_live, limite)
                finally:
                    if tel:
                        tel.detener()
                try:
                    res = json.loads(crudo.read_text(encoding="utf-8") or "[]")
                except ValueError:
                    res = []
                if codigo == 0 and not res:
                    codigo = -1
                pico = pico_vram(tel)
                if not moe.cabe(codigo, pico, total, n_gpus):
                    motivo = (f"VRAM reached {pico / 1024:.2f} of {total / 1024:.2f} GiB"
                              if pico is not None and total and codigo in (0, CODIGO_VRAM) else f"llama-bench exit code {codigo}")
                    log(f"   Does not fit with KV cache {kv} at {ctx_txt}: {motivo}. Not saved.  ({time.time() - t0:.0f} s)")
                    archivar_fallo(crudo, ruta_log)
                    break                 # con mas contexto necesita mas: el siguiente tipo de cache
                nuevas_d, _, cuant = filas_de_resultado(res, eq, m["nombre"], visible, m["repo"], ["on"], [d],
                                                        previas + nuevas + filas, " ".join(args_v),
                                                        "cpu" if d0 is None else modo, nv_fila,
                                                        (tel.muestras, tel.base_mib) if tel else None)
                for f in nuevas_d:
                    f["test"] = "kv"
                    if ctx_max:
                        f["ctx_train"] = ctx_max     # la pagina no estima mas contexto que este
                filas += nuevas_d
                avisar_termico(nuevas_d, visible)
                f = nuevas_d[0]
                log(f"OK {visible} [KV {kv}, {ctx_txt}]  tg {f['tg_tps']} tok/s  pp {f['pp_tps']} tok/s"
                    + (f"  VRAM {f['vram_gib']} GiB" if "vram_gib" in f else "") + f"  ({time.time() - t0:.0f} s)")
                evento("result", name=m["nombre"], visible=visible, mode=modo, quant=cuant, size_gib=f["size_gib"], kv=kv,
                       rows=[{k: x.get(k) for k in ("depth", "flash_attn", "pp_tps", "tg_tps", "vram_gib", "pp_power_w",
                                                     "tg_power_w", "temp_max_c", "thermal_throttle_pct", "power_cap_pct")}
                             for x in nuevas_d],
                       seconds=round(time.time() - t0))
        return filas

    def ajustar_moe(m, modo, extra, env_m, depth=None, inicial=None, minimo=0):
        """Busca el --n-cpu-moe mas bajo que entra en la VRAM (moe_tune.py). Devuelve N o None.

        depth: contexto de las pruebas (None = el mayor de la medicion normal, con sus -fa; con
        --suite long, cada contexto largo con -fa on). inicial: desde donde buscar (None = models.txt).
        minimo: N por debajo del cual ya se sabe que no entra (el del contexto largo anterior)."""
        de_txt = moe.valor(extra)
        inicial = de_txt if inicial is None else inicial
        largo = depth is not None
        prof, fa_p = (depth, "on") if largo else (max(depths), ",".join(fas))
        ident = m["nombre"] if modo == "1gpu" else f"{m['nombre']}@{modo}"
        total, n_gpus = vram_total(modo)
        if total is None:
            aviso("MoE tuning without NVIDIA telemetry: only a failed run counts as 'does not fit'. On Windows the "
                  "driver may spill into shared memory instead of failing, so the result may be too low.")
        en = f" at {prof // 1024}k context" if largo else ""
        log(f"Tuning --n-cpu-moe for {ident}{en} (models.txt: {de_txt}" + (f"; starting at {inicial}" if inicial != de_txt else "")
            + (f"; at least {minimo}, the value for the previous context" if minimo else "") + ") ...")
        evento("tune", name=m["nombre"], mode=modo, initial=inicial, depth=prof if largo else None)
        pref = f"ctx{prof // 1024}k." if largo else ""

        def probar(n):
            cmd = [bench, "-hf", m["repo"]] + args_modo(modo) + ["-ngl", "99", "-fa", fa_p, "-p", str(a.pp),
                   "-n", "32", "-d", str(prof), "-r", "1", "--progress", "-o", "json"] + moe.con_valor(extra, n)
            crudo, ruta_log = salida / f"{ident}.{pref}tune-{n}.json", salida / f"{ident}.{pref}tune-{n}.log"
            tel = crear_telemetria(modo) if total is not None else None
            t0 = time.time()
            try:
                codigo = correr_bench(cmd, crudo, ruta_log, env_m, tel, False,
                                      total - moe.MARGEN_MIB * n_gpus if total else None)
            finally:
                if tel:
                    tel.detener()
            try:
                res = json.loads(crudo.read_text(encoding="utf-8") or "[]")
            except ValueError:
                res = []
            if codigo == 0 and not res:
                codigo = -1
            pico = pico_vram(tel)
            entra = moe.cabe(codigo, pico, total, n_gpus)
            tg = next((float(r["avg_ts"]) for r in res if int(r.get("n_gen", 0)) > 0), None)
            partes = [("fits" if entra else "does not fit")]
            if codigo == CODIGO_VRAM:
                partes.append("stopped when the VRAM went over the limit")
            elif codigo != 0:
                partes.append(f"llama-bench exit code {codigo}")
            if pico is not None:
                partes.append(f"peak VRAM {pico / 1024:.2f} of {total / 1024:.2f} GiB")
            if tg is not None:
                partes.append(f"tg {tg:.1f} tok/s")
            log(f"   --n-cpu-moe {n}: " + ", ".join(partes) + f"  ({time.time() - t0:.0f} s)")
            evento("tune_probe", name=m["nombre"], mode=modo, value=n, fits=entra, exit_code=codigo, depth=prof if largo else None,
                   peak_gib=round(pico / 1024, 2) if pico is not None else None, tg_tps=tg)
            if codigo != 0:
                archivar_fallo(crudo, ruta_log)
            return entra

        mejor, hechas = moe.buscar(probar, inicial, minimo=minimo)
        with open(salida / "moe_tuning.json", "a", encoding="utf-8") as f:
            f.write(json.dumps({"model": m["nombre"], "mode": modo, "depth": prof, "initial": inicial, "best": mejor,
                                "probes": {str(k): v for k, v in hechas.items()}}) + "\n")
        evento("tuned", name=m["nombre"], mode=modo, initial=inicial, value=mejor, depth=prof if largo else None)
        if mejor is None:
            error(f"{ident} does not fit{en} even with --n-cpu-moe {moe.TOPE}.")
        elif largo:
            log(f"Best for {prof // 1024}k context: --n-cpu-moe {mejor}")
        elif mejor != de_txt:
            log(f"Best for this machine: --n-cpu-moe {mejor} (models.txt has {de_txt}; you can update it there)")
        else:
            log(f"Best for this machine: --n-cpu-moe {mejor}, the same as models.txt")
        return mejor

    def medir_especulativa(m, modo, eq, extra_txt, env_m, visible, args_txt):
        """Decodificacion especulativa con llama-server: sin, con n-gramas y con borrador (si tiene uno).
        Cada variante arranca su propio servidor. Devuelve (filas, build) con las variantes que se pudieron medir."""
        if modo == "2gpu-tensor":
            aviso("Speculative decoding is not measured in tensor mode: skipped.")
            return [], None
        base_args = ["-hf", m["repo"]] + args_modo(modo) + ["-ngl", "99", "-fa", "on", "-c", str(sb.CTX_SPEC), "-np", "1"] \
            + [x for x in (extra_txt or "").split() if x and x not in ("-", "--jinja", "--no-jinja")]
        borrador = BORRADORES.get(m["nombre"])
        variantes = [("none", None), ("ngram", None)] + ([("draft", borrador)] if borrador else [])
        if not borrador:
            log("No draft model for this one (BORRADORES in measure.py): only n-gram lookup.")
        ident = (m["nombre"] if modo == "1gpu" else f"{m['nombre']}@{modo}") + ".spec"
        build_srv = sb.version_server(server_exe)
        filas, cuant = [], None
        for variante, borr in variantes:
            args = base_args + sb.args_spec(variante, borr)
            ruta_log = salida / f"{ident}-{variante}.log"
            log(f"Speculative: {variante}" + (f" ({borr})" if borr else "") + ": llama-server " + " ".join(args))
            if borr and not ya_descargado(borr):
                log(f"   The draft model is not in the cache: llama-server downloads it ({borr})")
            evento("spec", name=m["nombre"], mode=modo, kind=variante)
            srv = sb.Servidor(server_exe, args, ruta_log, env_m)
            try:
                srv.iniciar()
                props = srv.get("/props")
                cuant = cuant or cuantizacion(Path(str(props.get("model_path", ""))).name, m["repo"])
                sb.chat(srv, "Say hello.", max_tokens=16)       # calentamiento
                medidas = sb.medir_spec(srv, aviso=lambda s: log("   " + s))
            except (sb.ErrorServidor, OSError, ValueError, KeyError) as e:
                error(f"Speculative '{variante}' of {ident} failed: {e}. Last lines of {ruta_log}:")
                for l in ruta_log.read_text(encoding="utf-8", errors="replace").splitlines()[-8:]:
                    print("    " + l)
                continue
            finally:
                srv.detener()
            filas += sb.filas_spec(eq, m["nombre"], visible, cuant, build_srv, args_txt, "cpu" if d0 is None else modo,
                                   variante, borr, medidas, previas_srv + nuevas_srv + filas, dt.date.today().isoformat())
        ref = {f["prompt_kind"]: f["tg_tps"] for f in filas if f["spec"] == "none"}
        for variante in ("ngram", "draft"):
            fs = [f for f in filas if f["spec"] == variante]
            if fs and ref:
                log(f"{variante}: " + ", ".join(f"{f['prompt_kind']} x{f['tg_tps'] / ref[f['prompt_kind']]:.2f}"
                                                for f in fs if ref.get(f["prompt_kind"])))
        if filas:
            evento("server_result", name=m["nombre"], visible=visible, mode=modo, rows=filas)
        return filas, build_srv

    def medir_servidor(m, modo, eq, extra_txt, env_m, visible, args_txt):
        """Carga, TTFT y concurrencia con llama-server. Devuelve (filas, build, cuant) o None si falla."""
        extra = extra_txt
        if modo == "2gpu-tensor":
            extra = " ".join(sin_kv_cuant(extra_txt.split()))
        args = sb.args_servidor(m["repo"], extra, args_modo(modo), max(sb.PROMPTS_TTFT) + 512, max(sb.USUARIOS))
        ident = (m["nombre"] if modo == "1gpu" else f"{m['nombre']}@{modo}") + ".server"
        ruta_log = salida / f"{ident}.log"
        log("llama-server " + " ".join(args))
        srv = sb.Servidor(server_exe, args, ruta_log, env_m)
        try:
            carga = srv.iniciar()
            log(f"Ready in {carga:.1f} s")
            props = srv.get("/props")
            cuant = cuantizacion(Path(str(props.get("model_path", ""))).name, m["repo"])
            base_tok = srv.tokens_base()
            srv.completar(sb.armar_prompt(base_tok, sb.PROMPT_CONC), 16)   # calentamiento
            ttft = sb.medir_ttft(srv, base_tok, aviso=lambda s: log("   " + s))
            conc = sb.medir_concurrencia(srv, base_tok, aviso=lambda s: log("   " + s))
        except (sb.ErrorServidor, OSError, ValueError, KeyError) as e:
            srv.detener()
            error(f"Server measurement of {ident} failed: {e}. Last lines of {ruta_log}:")
            for l in ruta_log.read_text(encoding="utf-8", errors="replace").splitlines()[-12:]:
                print("    " + l)
            return None
        finally:
            srv.detener()   # tambien si se corta con Ctrl+C: no queda un llama-server suelto
        build_srv = sb.version_server(server_exe)
        filas = sb.filas_servidor(eq, m["nombre"], visible, cuant, build_srv, args_txt,
                                  "cpu" if d0 is None else modo, carga, ttft, conc,
                                  previas_srv + nuevas_srv, dt.date.today().isoformat())
        return filas, build_srv, cuant

    for i_m, m in enumerate(lista, 1):
        print()
        log(f"===================== {m['nombre']} =====================")
        evento("model", index=i_m, total=len(lista), name=m["nombre"], visible=NOMBRE_VISIBLE.get(m["nombre"], m["nombre"]))
        modos_m = [mo for mo in modos if mo != "1gpu" or m["gpus_min"] <= 1]
        if not modos_m:
            aviso(f"Needs {m['gpus_min']} GPUs and only the 1gpu mode was requested. Skipped.")
            evento("skip", name=m["nombre"], reason=f"needs {m['gpus_min']} GPUs")
            saltados += 1
            continue
        if ram_util and ram_util < m["ram_min"] * 0.9:
            aviso(f"Needs {m['ram_min']:g} GB of RAM and there are {ram_util} GB. Skipped.")
            evento("skip", name=m["nombre"], reason=f"needs {m['ram_min']:g} GB of RAM")
            saltados += 1
            continue
        if not ya_descargado(m["repo"]):
            log(f"Not in the cache: downloading {m['repo']} ...")
            evento("download", name=m["nombre"], repo=m["repo"])
            r = subprocess.run([bench, "-hf", m["repo"], "-ngl", "0", "-p", "16", "-n", "0", "-r", "1", "--no-warmup"],
                               stdout=subprocess.DEVNULL)
            if r.returncode != 0:
                error(f"Download of {m['repo']} failed.")
                evento("fail", name=m["nombre"], mode=None, reason="download failed")
                fallos += 1
                continue

        for modo in modos_m:
            eq0 = equipo_de(base, modo, backend, nvlink)
            eq = mu.id_propio(eq0, uid, (docs.get(eq0) or {}).get("machine"))
            if eq != eq0 and eq not in renombrados:
                aviso(f"data/machines/{eq0}.json belongs to another PC with the same hardware (another uid): "
                      f"this one is saved as {eq}.")
                renombrados.add(eq)
            if len(modos_m) > 1 or modo != "1gpu":
                log(f"----- {m['nombre']} - {modo} ({eq}) -----")
            extra_txt = m["extra_2gpu"] if modo != "1gpu" and m["extra_2gpu"] else m["extra"]
            extra = args_bench(extra_txt)
            if modo == "2gpu-tensor":
                extra = sin_kv_cuant(extra)
            env_m = dict(env)
            if backend == "CUDA" and modo != "1gpu" and not a.no_p2p:
                env_m["GGML_CUDA_P2P"] = "1"
            else:
                env_m.pop("GGML_CUDA_P2P", None)
            visible = NOMBRE_VISIBLE.get(m["nombre"], m["nombre"])
            if a.tune_moe and moe.valor(extra) is not None and not hacer_largo:     # long: por contexto, en medir_largo
                n_moe = ajustar_moe(m, modo, extra, env_m)
                if n_moe is None:
                    evento("fail", name=m["nombre"], mode=modo, reason="does not fit in VRAM with any --n-cpu-moe")
                    fallos += 1
                    continue
                extra = moe.con_valor(extra, n_moe)
                extra_txt = moe.con_valor_txt(extra_txt, n_moe)
            filas, filas_srv = [], []
            if hacer_bench:
                ident = m["nombre"] if modo == "1gpu" else f"{m['nombre']}@{modo}"
                nv_fila = "n/a" if modo == "1gpu" else (nvlink if backend == "CUDA" else "n/a")
                t0 = time.time()
                evento("bench", name=m["nombre"], mode=modo)
                for prof, reps in tandas(depths, a.reps):       # con contexto y sin el llevan distintas repeticiones
                    cmd = [bench, "-hf", m["repo"]] + args_modo(modo) + ["-ngl", "99", "-fa", ",".join(fas), "-p", str(a.pp),
                           "-n", str(a.tg), "-d", ",".join(map(str, prof)), "-r", str(reps), "--progress", "-o", "json"] + extra
                    parte = ident if prof[0] == depths[0] else f"{ident}.ctx"
                    crudo, ruta_log = salida / f"{parte}.json", salida / f"{parte}.log"
                    log("llama-bench " + " ".join(cmd[1:]))
                    t1 = time.time()
                    tel = crear_telemetria(modo)
                    try:
                        codigo = correr_bench(cmd, crudo, ruta_log, env_m, tel, not a.no_live)
                    finally:
                        if tel:
                            tel.detener()
                    log(f"Finished in {time.time() - t1:.0f} s (exit code {codigo})")
                    try:
                        res = json.loads(crudo.read_text(encoding="utf-8") or "[]")
                    except ValueError:
                        res = []
                    if codigo != 0 or not res:
                        break
                    parcial, build, cuant = filas_de_resultado(res, eq, m["nombre"], visible, m["repo"], fas, prof,
                                                               previas + nuevas, " ".join(extra),
                                                               "cpu" if d0 is None else modo, nv_fila,
                                                               (tel.muestras, tel.base_mib) if tel else None)
                    filas += parcial
                if codigo != 0 or not res:
                    filas = []
                    error(f"Measurement of {ident} failed. Last lines of {ruta_log}:")
                    for l in ruta_log.read_text(encoding="utf-8", errors="replace").splitlines()[-12:]:
                        print("    " + l)
                    archivar_fallo(crudo, ruta_log)
                    if modo == "2gpu-tensor":
                        aviso("Tensor mode is experimental and does not support many MoE architectures; some failures are expected.")
                    evento("fail", name=m["nombre"], mode=modo, reason=f"llama-bench exit code {codigo}", log=str(ruta_log))
                    fallos += 1
                    continue
                filas.sort(key=lambda f: (fas.index(f["flash_attn"]), f["depth"]))
                nuevas += filas
                ult = [f for f in filas if f["flash_attn"] == fas[0]]
                log(f"OK {visible} [{cuant}, {ult[0]['size_gib']} GiB, {modo}]  tg: " + " / ".join(str(f["tg_tps"]) for f in ult)
                    + " tok/s  pp: " + " / ".join(str(f["pp_tps"]) for f in ult) + " tok/s  (context "
                    + " / ".join(f"{f['depth'] // 1024}k" if f["depth"] else "0" for f in ult) + ")")
                if any("vram_gib" in f for f in ult):
                    log("   GPU: VRAM " + " / ".join(str(f.get("vram_gib", "-")) for f in ult) + " GiB  tg power "
                        + " / ".join(str(f.get("tg_power_w", "-")) for f in ult) + " W  pp power "
                        + " / ".join(str(f.get("pp_power_w", "-")) for f in ult) + " W  max temp "
                        + str(max(f.get("temp_max_c", 0) for f in ult)) + " C"
                        + (f"  at power limit {max(f.get('power_cap_pct', 0) for f in ult)} % of the time"
                           if any("power_cap_pct" in f for f in ult) else ""))
                avisar_termico(filas, visible)
                evento("result", name=m["nombre"], visible=visible, mode=modo, quant=cuant, size_gib=ult[0]["size_gib"],
                       rows=[{k: f.get(k) for k in ("depth", "flash_attn", "pp_tps", "tg_tps", "vram_gib",
                                                     "pp_power_w", "tg_power_w", "temp_max_c", "thermal_throttle_pct", "power_cap_pct")} for f in filas],
                       seconds=round(time.time() - t0))
                ok += 1
            if hacer_srv:
                args_txt = " ".join(x for x in extra_txt.split() if x != "-")
                evento("server", name=m["nombre"], mode=modo)
                r_srv = medir_servidor(m, modo, eq, extra_txt, env_m, visible, args_txt)
                if r_srv is None:
                    evento("fail", name=m["nombre"], mode=modo, reason="server measurement failed")
                    fallos += 1
                    if not filas:
                        continue
                else:
                    filas_srv, build_srv, _ = r_srv
                    nuevas_srv += filas_srv
                    evento("server_result", name=m["nombre"], visible=visible, mode=modo, rows=filas_srv)
                    if not hacer_bench:
                        build = build_srv
                        ok += 1

            if hacer_largo:
                filas = medir_largo(m, modo, eq, extra, env_m, visible)
                if not filas:
                    evento("fail", name=m["nombre"], mode=modo, reason="no long context fits in VRAM")
                    fallos += 1
                    continue
                nuevas += filas
                ok += 1
                build = filas[0]["build"]

            if hacer_spec:
                args_txt = " ".join(x for x in extra_txt.split() if x != "-")
                filas_e, build_e = medir_especulativa(m, modo, eq, extra_txt, env_m, visible, args_txt)
                if not filas_e:
                    evento("fail", name=m["nombre"], mode=modo, reason="speculative decoding could not be measured")
                    fallos += 1
                    continue
                nuevas_srv += filas_e
                ok += 1
                build = build_e

            if hacer_kv:
                filas = medir_kv(m, modo, eq, extra, env_m, visible)
                if not filas:
                    evento("fail", name=m["nombre"], mode=modo, reason="does not fit in VRAM with any KV cache")
                    fallos += 1
                    continue
                nuevas += filas
                ok += 1
                build = filas[0]["build"]

            # Arma la ficha y guarda despues de cada medicion: si se corta a mitad, no se pierde lo medido
            ctx = {"cpu": cpu, "so": so, "nvidia": nvidia, "ram_inst": ram_inst, "ram_mts": ram_mts,
                   "detalle": detalle, "detalle_gpus": detalle_gpus,
                   "devs_modo": [d0] if modo == "1gpu" else [d0, d1], "nvlink": nvlink, "topo": topo,
                   "sin_p2p": a.no_p2p, "equipo_modo": eq, "args_modo": args_modo(modo), "fas": fas,
                   "pp": a.pp, "tg": a.tg, "depths": depths, "reps": a.reps, "uid": uid}
            previo = (docs.get(eq) or {}).get("machine")
            ficha = armar_ficha(ctx, modo, build, previo)
            if (hacer_largo or hacer_kv or hacer_spec) and previo and previo.get("command"):
                ficha["command"] = previo["command"]     # la ficha describe la medicion normal, no la larga ni la de KV
            todas = [f for f in previas + nuevas if f["machine"] == eq]
            todas_srv = [f for f in previas_srv + nuevas_srv if f["machine"] == eq]
            docs[eq] = {"machine": ficha, "measurements": todas, "server_measurements": todas_srv}
            if not a.no_save:
                guardar_equipo(dir_eq, ficha, todas, todas_srv)
                actualizar_indice(datos, False)

    print()
    medidos = sorted({f["machine"] for f in nuevas + nuevas_srv})
    if not a.no_save and medidos:
        actualizar_indice(datos, True)
    log(f"Done: {ok} ok, {fallos} failed, {saltados} skipped.")
    # Archivo para compartir por el formulario de GitHub: solo las mediciones de esta corrida
    compartir = []
    if not a.no_save and medidos and not a.no_share:
        for eq in medidos:
            ruta, largo = archivo_para_compartir(salida, docs[eq]["machine"],
                                                 [f for f in nuevas if f["machine"] == eq],
                                                 [f for f in nuevas_srv if f["machine"] == eq])
            compartir.append({"machine": eq, "path": str(ruta), "chars": largo,
                              "fits": largo <= LIMITE_ISSUE - MARGEN_ISSUE})
    evento("done", ok=ok, failed=fallos, skipped=saltados, saved=bool(not a.no_save and medidos), output=str(salida),
           share=compartir, form=FORMULARIO)
    if a.upload and medidos:
        import hub as central
        for eq in medidos:
            doc = {"schema_version": gi.VERSION, "machine": docs[eq]["machine"], "measurements": docs[eq]["measurements"]}
            if docs[eq].get("server_measurements"):
                doc["server_measurements"] = docs[eq]["server_measurements"]
            codigo, res = central.subir_doc(doc, a.upload, a.token)
            if not central.informar(eq, codigo, res):
                fallos += 1
    log(f"Raw results in: {salida}")
    if not a.no_save and medidos:
        log(f"Saved in: {dir_eq}  (open index.html through a local web server, see the README)")
    if a.mmlu_pro:
        # Al final: la velocidad ya esta guardada y anunciada, asi que cortar esta prueba no pierde nada
        medidos_ok = {f["model"] for f in nuevas + nuevas_srv}
        fallos += correr_mmlu_pro(a, [m for m in lista if NOMBRE_VISIBLE.get(m["nombre"], m["nombre"]) in medidos_ok],
                                  server_exe, args_modo("1gpu"))
    if compartir:
        print()
        log("To share the results on GitHub without git, open")
        log(f"  {FORMULARIO}")
        log("and paste the whole content of this file (only this run's measurements):")
        for c in compartir:
            log(f"  {c['path']}")
        for c in compartir:
            if c["fits"]:
                continue
            nombre, largo = Path(c["path"]).name, c["chars"]
            aviso(f"{nombre} has {largo:,} characters and GitHub issues allow {LIMITE_ISSUE:,}: it does not fit in the form. "
                  "Send it with a pull request (the files in data/machines/ and data/index.json) or with a hub "
                  "(--upload), or measure fewer models per run.")
        log(f"The full history of the machine stays in {dir_eq}.")
        ofrecer_publicar(a, compartir)
    return 0 if fallos == 0 else 2


def correr_mmlu_pro(a, modelos, server_exe, args_gpu):
    """--mmlu-pro: la prueba de calidad larga con los modelos que se acaban de medir. Devuelve cuantos fallaron."""
    if not modelos:
        aviso("MMLU-Pro: no model was measured in this run, so there is nothing to test.")
        return 0
    import mmlu_pro as mp
    try:
        preguntas = mp.preparar(n=0 if a.mmlu_pro == "full" else mp.MUESTRA, log=log)
        ok, malos = mp.medir_modelos(modelos, preguntas, mp.SALIDA, server_exe, args_gpu=args_gpu,
                                     datos=None if a.no_save else a.data, log=log, evento=evento)
    except KeyboardInterrupt:
        aviso("MMLU-Pro interrupted: what was answered is kept, and the next run continues from there.")
        return 0
    except RuntimeError as e:
        error(f"MMLU-Pro: {e}")
        evento("mmlu_fail", name="MMLU-Pro", visible="MMLU-Pro", reason=str(e))
        return 1
    print()
    log(f"MMLU-Pro done: {ok} ok, {malos} failed.")
    return malos


def ofrecer_publicar(a, compartir, entrada=input, interactivo=None):
    """Publica en el servidor publico solo si la persona lo elige: --publish, o 'y' a la pregunta del final.
    Sin servidor, con --no-publish o sin consola interactiva (scripts, el panel) no manda nada."""
    if not a.results_server or a.no_publish or not compartir:
        return []
    if interactivo is None:
        interactivo = sys.stdin.isatty() and not a.events
    hechos = []
    for c in compartir:
        try:
            doc = json.loads(Path(c["path"]).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        print()
        if not a.publish:
            if not interactivo:
                log(f"To publish it on {pub.normalizar(a.results_server)}: python tools/publish.py \"{c['path']}\" "
                    f"--server {a.results_server}")
                continue
            if not pub.preguntar(doc, a.results_server, entrada=entrada, salida=lambda s: log(s)):
                log("Not published.")
                continue
        ok, res = pub.publicar(doc, a.results_server)
        if ok:
            log(f"Published. Run: {res.get('url')}")
            log(f"           History of this PC: {res.get('machine_url')}")
            evento("published", machine=c.get("machine"), url=res.get("url"), machine_url=res.get("machine_url"))
            hechos.append(res)
        else:
            aviso(res)
    return hechos


def _salida_completa(cmd):
    """Algunas versiones de llama-bench salen con codigo != 0 en --list-devices: se toma la salida igual."""
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120, encoding="utf-8", errors="replace")
        return (r.stdout or "") + "\n" + (r.stderr or "")
    except (OSError, subprocess.SubprocessError):
        return ""


def _cortar(*_):
    raise KeyboardInterrupt


if __name__ == "__main__":
    if os.name != "nt":
        import signal
        # "Detener" del panel manda SIGTERM: que corte como Ctrl+C (y llama-bench con el)
        signal.signal(signal.SIGTERM, _cortar)
    sys.exit(main())
