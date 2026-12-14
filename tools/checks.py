#!/usr/bin/env python3
"""Local LLM Bench - machine checks before measuring.

Looks for things that make a benchmark slower than the machine really is, so
they show up before measuring and not afterwards in the results:

  - RAM slower than in this machine's saved results (EXPO/XMP turned off,
    for example after a BIOS update);
  - laptop on battery, or the Windows "power saver" plan;
  - CPU busy with other programs, little free RAM;
  - another LLM program open (llama-server, Ollama, LM Studio...);
  - NVIDIA GPU: still hot, VRAM already in use, busy, power limit below the
    default, or PCIe link narrower than the slot (e.g. x4 instead of x16).

It only warns: the measurement continues unless --strict is used.

  python tools/checks.py                     # only the checks (GPU 0)
  python tools/checks.py --gpus 0,1 --machine 7800X3D-32GB-RTX3090
  python tools/measure.py ...                # runs them on its own before measuring

Only uses the Python 3.8+ standard library.
"""
import argparse
import json
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent

# Umbrales
TEMP_MAX_C = 60          # GPU todavia caliente de algo anterior
VRAM_MAX_MIB = 1536      # VRAM ya ocupada por otros programas (el escritorio usa unos cientos de MiB)
USO_GPU_MAX = 15         # % de uso de la GPU en reposo
CPU_MAX = 25             # % de uso de la CPU en reposo
RAM_LIBRE_MIN_GB = 4
RAM_LIBRE_MIN_FRAC = 0.15
TOL_RAM = 0.97           # RAM a menos del 97 % de la velocidad guardada
TOL_POTENCIA = 0.97      # limite de potencia a menos del 97 % del de fabrica
PLAN_AHORRO = "a1841308-3541-4fab-bc81-f71556f20b4a"   # GUID del plan "Economizador" de Windows
OTROS_LLM = ("llama-server", "llama-bench", "llama-cli", "llama-perplexity", "ollama", "ollama app", "ollama_llama_server",
             "lm studio", "lmstudio", "lms", "koboldcpp", "vllm", "text-generation-launcher", "jan")

OK, AVISO = "ok", "warning"


def _num(txt):
    try:
        return float(str(txt).strip())
    except (TypeError, ValueError):
        return None


def correr(cmd, timeout=20):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace")
        return r.stdout if r.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


# ----------------------------------------------------------------- lectura del estado
CAMPOS_GPU = ("index", "name", "temperature.gpu", "power.limit", "power.default_limit", "memory.used",
              "memory.total", "utilization.gpu", "pcie.link.width.current", "pcie.link.width.max")


def parsear_gpus(texto):
    """Salida de nvidia-smi --query-gpu=<CAMPOS_GPU> --format=csv,noheader,nounits -> lista de dicts."""
    gpus = []
    for l in texto.splitlines():
        c = [x.strip() for x in l.split(",")]
        if len(c) < len(CAMPOS_GPU) or not c[0].isdigit():
            continue
        gpus.append({"index": int(c[0]), "name": c[1], "temp_c": _num(c[2]), "power_limit_w": _num(c[3]),
                     "power_default_w": _num(c[4]), "vram_used_mib": _num(c[5]), "vram_total_mib": _num(c[6]),
                     "util_pct": _num(c[7]), "pcie_width": _num(c[8]), "pcie_width_max": _num(c[9])})
    return gpus


def estado_gpus(indices=None):
    if not shutil.which("nvidia-smi"):
        return []
    gpus = parsear_gpus(correr(["nvidia-smi", "--query-gpu=" + ",".join(CAMPOS_GPU), "--format=csv,noheader,nounits"]))
    if indices is not None:
        gpus = [g for g in gpus if g["index"] in indices]
    return gpus


def nombre_proceso(nombre):
    # Corta por / y por \ en cualquier sistema (Path no separa rutas de Windows en Linux/macOS)
    n = re.split(r"[\\/]", nombre.strip())[-1].lower()
    return n[:-4] if n.endswith(".exe") else n


def otros_llm(nombres, propio=()):
    """Procesos de otros programas de LLM entre los nombres dados (sin repetir)."""
    vistos = []
    for n in nombres:
        b = nombre_proceso(n)
        if b in OTROS_LLM and b not in propio and b not in vistos:
            vistos.append(b)
    return vistos


def _estado_windows():
    script = (
        "$o=Get-CimInstance Win32_OperatingSystem; $c=Get-CimInstance Win32_ComputerSystem; "
        "$b=@(Get-CimInstance Win32_Battery); "
        "$p=(powercfg /getactivescheme) -join ' '; "
        "@{cpu=(Get-CimInstance Win32_Processor | Measure-Object LoadPercentage -Average).Average; "
        "libre=$o.FreePhysicalMemory; total=$c.TotalPhysicalMemory; "
        "bateria=$(if ($b.Count) { $b[0].BatteryStatus } else { $null }); plan=$p; "
        "procs=@(Get-Process | ForEach-Object { $_.ProcessName })} | ConvertTo-Json -Compress")
    txt = correr(["powershell", "-NoProfile", "-NonInteractive", "-Command", script])
    try:
        d = json.loads(txt)
    except ValueError:
        return {}
    m = re.search(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", d.get("plan") or "", re.I)
    n = re.search(r"\(([^)]+)\)\s*$", (d.get("plan") or "").strip())
    est = {"cpu_pct": _num(d.get("cpu")),
           "ram_free_gb": round(d["libre"] / 2**20, 1) if d.get("libre") else None,
           "ram_total_gb": round(d["total"] / 2**30, 1) if d.get("total") else None,
           # BatteryStatus 1 = descargandose (sin cargador)
           "on_battery": (d.get("bateria") == 1) if d.get("bateria") is not None else None,
           "power_plan": m.group(0).lower() if m else None,
           "power_plan_name": n.group(1) if n else None,
           "procesos": d.get("procs") or []}
    return est


def _cpu_linux():
    def leer():
        c = [int(x) for x in Path("/proc/stat").read_text().splitlines()[0].split()[1:]]
        return sum(c), c[3] + (c[4] if len(c) > 4 else 0)
    try:
        t0, i0 = leer()
        time.sleep(1)
        t1, i1 = leer()
        return round(100 * (1 - (i1 - i0) / max(1, t1 - t0)), 1)
    except (OSError, ValueError, IndexError):
        return None


def _estado_linux():
    est = {"cpu_pct": _cpu_linux(), "on_battery": None, "power_plan": None, "power_plan_name": None}
    try:
        mi = dict(l.split(":", 1) for l in Path("/proc/meminfo").read_text().splitlines() if ":" in l)
        est["ram_total_gb"] = round(int(mi["MemTotal"].split()[0]) / 2**20, 1)
        est["ram_free_gb"] = round(int(mi["MemAvailable"].split()[0]) / 2**20, 1)
    except (OSError, KeyError, ValueError):
        pass
    est["on_battery"] = None
    for bat in Path("/sys/class/power_supply").glob("BAT*"):
        try:
            est["on_battery"] = (bat / "status").read_text().strip() == "Discharging"
        except OSError:
            pass
    perfil = correr(["powerprofilesctl", "get"]).strip()
    if perfil:
        est["power_plan_name"] = perfil
        est["power_plan"] = "power-saver" if perfil == "power-saver" else perfil
    est["procesos"] = correr(["ps", "-eo", "comm="]).splitlines()
    return est


def _estado_mac():
    est = {"cpu_pct": None, "ram_free_gb": None, "ram_total_gb": None, "power_plan": None, "power_plan_name": None}
    batt = correr(["pmset", "-g", "batt"])
    est["on_battery"] = ("Battery Power" in batt) if batt else None
    if "lowpowermode 1" in correr(["pmset", "-g"]).replace("  ", " "):
        est["power_plan"], est["power_plan_name"] = "power-saver", "Low Power Mode"
    est["procesos"] = correr(["ps", "-axco", "comm="]).splitlines()
    return est


def estado_sistema():
    so = platform.system()
    if so == "Windows":
        return _estado_windows()
    if so == "Linux":
        return _estado_linux()
    if so == "Darwin":
        return _estado_mac()
    return {}


def ram_guardada(dir_equipos, equipo):
    """MT/s de la RAM en la ficha guardada del equipo (data/machines/<equipo>.json), o None."""
    ruta = Path(dir_equipos) / f"{equipo}.json"
    try:
        d = json.loads(ruta.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    hw = ((d.get("machine") or d.get("equipo") or {}).get("hardware") or {})
    v = hw.get("ram_mts")
    return int(v) if isinstance(v, (int, float)) and v else None


# ----------------------------------------------------------------- controles
def evaluar(sistema, gpus, ram_mts=None, ram_previa=None, propio=()):
    """Devuelve una lista de (nivel, texto) con nivel "ok" o "warning". No lee nada: solo decide."""
    r = []
    if ram_mts and ram_previa and ram_mts < ram_previa * TOL_RAM:
        r.append((AVISO, f"RAM at {ram_mts} MT/s, but this machine's saved results were measured at {ram_previa} MT/s. "
                         "Is EXPO/XMP off (for example after a BIOS update)? Models that use the CPU and RAM will be slower."))
    elif ram_mts:
        r.append((OK, f"RAM at {ram_mts} MT/s" + (" (same as the saved results)" if ram_previa else "")))

    if sistema.get("on_battery"):
        r.append((AVISO, "Running on battery: plug in the charger, laptops slow down the CPU and GPU on battery."))
    plan = sistema.get("power_plan")
    if plan in (PLAN_AHORRO, "power-saver"):
        r.append((AVISO, f"Power plan '{sistema.get('power_plan_name') or 'power saver'}': switch to balanced or "
                         "high performance before measuring."))
    elif sistema.get("power_plan_name"):
        r.append((OK, f"Power plan: {sistema['power_plan_name']}"))

    cpu = sistema.get("cpu_pct")
    if cpu is not None:
        if cpu > CPU_MAX:
            r.append((AVISO, f"The CPU is {cpu:.0f} % busy before starting: close other programs (updates, "
                             "antivirus scans, compilations) or wait until they finish."))
        else:
            r.append((OK, f"CPU idle ({cpu:.0f} % in use)"))
    libre, total = sistema.get("ram_free_gb"), sistema.get("ram_total_gb")
    if libre is not None and total:
        if libre < RAM_LIBRE_MIN_GB or libre < total * RAM_LIBRE_MIN_FRAC:
            r.append((AVISO, f"Only {libre:g} GB of {total:g} GB of RAM free: models that do not fit in the VRAM "
                             "may not load or may use the disk."))
        else:
            r.append((OK, f"RAM free: {libre:g} of {total:g} GB"))

    otros = otros_llm(sistema.get("procesos") or [], propio)
    if otros:
        r.append((AVISO, "Other LLM programs are open (" + ", ".join(otros) + "): they share the GPU and the "
                         "memory. Close them before measuring."))

    for g in gpus:
        n = f"GPU {g['index']} ({re.sub(r'^NVIDIA (GeForce )?', '', g.get('name') or '')})"
        problemas = []
        t = g.get("temp_c")
        if t is not None and t > TEMP_MAX_C:
            problemas.append(f"{n} is at {t:.0f} C: wait until it cools down (below {TEMP_MAX_C} C) so it does not "
                             "slow down sooner than in other runs.")
        lim, fab = g.get("power_limit_w"), g.get("power_default_w")
        if lim and fab and lim < fab * TOL_POTENCIA:
            problemas.append(f"{n} has its power limit at {lim:.0f} W and the default is {fab:.0f} W: it will be "
                             "slower than a stock card (MSI Afterburner, nvidia-smi -pl...).")
        usada = g.get("vram_used_mib")
        if usada is not None and usada > VRAM_MAX_MIB:
            problemas.append(f"{n} already has {usada / 1024:.1f} GiB of VRAM in use: close programs that use the "
                             "GPU (browsers, games, other models) so the models fit and the peak VRAM is right.")
        uso = g.get("util_pct")
        if uso is not None and uso > USO_GPU_MAX:
            problemas.append(f"{n} is {uso:.0f} % busy before starting: something else is using it.")
        w, wmax = g.get("pcie_width"), g.get("pcie_width_max")
        if w and wmax and w < wmax:
            problemas.append(f"{n} runs at PCIe x{w:.0f} and supports x{wmax:.0f}: check the slot and the riser. "
                             "It matters when the model does not fit in the VRAM and with 2 GPUs.")
        if problemas:
            r += [(AVISO, p) for p in problemas]
        else:
            det = [f"{t:.0f} C" if t is not None else None,
                   f"{lim:.0f} W limit" if lim else None,
                   f"{usada / 1024:.1f} GiB VRAM in use" if usada is not None else None,
                   f"PCIe x{w:.0f}" if w else None]
            r.append((OK, f"{n}: " + ", ".join(x for x in det if x)))
    return r


def mostrar(resultados, log, aviso):
    log("Checks before measuring:")
    for nivel, texto in resultados:
        if nivel == AVISO:
            aviso(texto)
        else:
            log(f"  ok  {texto}")
    n = sum(1 for nivel, _ in resultados if nivel == AVISO)
    if n:
        aviso(f"{n} check(s) with warnings: the results may be lower than this machine can do.")
    return n


def guardar(resultados, ruta):
    datos = [{"level": nivel, "text": texto} for nivel, texto in resultados]
    Path(ruta).write_text(json.dumps(datos, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def controlar(ram_mts=None, dir_equipos=None, equipo=None, indices_gpu=None, propio=()):
    """Lee el estado del equipo y devuelve los resultados de evaluar()."""
    previa = ram_guardada(dir_equipos, equipo) if dir_equipos and equipo else None
    return evaluar(estado_sistema(), estado_gpus(indices_gpu), ram_mts, previa, propio)


def main():
    ap = argparse.ArgumentParser(description="Machine checks before measuring (RAM speed, power, GPU state).")
    ap.add_argument("--gpus", default="", help="nvidia-smi indexes to check, e.g. 0,1 (default: all)")
    ap.add_argument("--machine", default="", help="machine id, to compare the RAM speed with its saved results")
    ap.add_argument("--data", default=str(RAIZ / "data"), help="data folder (default: the repo's data/)")
    ap.add_argument("--json", action="store_true", help="prints the results as JSON")
    a = ap.parse_args()
    indices = [int(x) for x in a.gpus.split(",") if x.strip().isdigit()] or None
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import measure  # noqa: E402
    ram_mts = measure.info_ram()[2]
    res = controlar(ram_mts, Path(a.data) / "machines", a.machine or None, indices)
    if a.json:
        print(json.dumps([{"level": n, "text": t} for n, t in res], ensure_ascii=False, indent=1))
    else:
        mostrar(res, lambda m: print(m), lambda m: print("WARNING: " + m))
    return 1 if any(n == AVISO for n, _ in res) else 0


if __name__ == "__main__":
    sys.exit(main())
