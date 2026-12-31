#!/usr/bin/env python3
"""Extra hardware details for the machine card: CPU cores, threads and L3 cache; RAM type and
modules; GPU power limit, PCIe link and memory bus width.

measure.py saves them on every run. What the system does not report is left out. No serial
numbers, part numbers or anything else that identifies the PC are read.

  python tools/hw_detail.py                                      # show what this PC reports
  python tools/hw_detail.py --update data/machines/<machine>.json   # add it to a machine already
                                                                 # measured, without measuring again

Only uses the Python standard library.
"""
import argparse
import ctypes
import json
import platform
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import checks as chk  # noqa: E402

SYS_CPU = Path("/sys/devices/system/cpu")
# SMBIOS, tabla "Memory Device - Type"
TIPOS_RAM = {24: "DDR3", 26: "DDR4", 29: "LPDDR3", 30: "LPDDR4", 34: "DDR5", 35: "LPDDR5"}
CAMPOS_NV = ("index", "power.limit", "pcie.link.gen.max", "pcie.link.width.current")


def _entero(v):
    """Entero positivo, o None ("[N/A]", 0, vacio...)."""
    try:
        n = int(round(float(v)))
    except (TypeError, ValueError):
        return None
    return n if n > 0 else None


def _limpiar(d):
    return {k: v for k, v in d.items() if v is not None}


# ----------------------------------------------------------------- CPU y RAM
def parsear_windows(texto):
    """JSON de _windows(): una lista de procesadores (uno por zocalo) y otra de modulos de RAM."""
    try:
        d = json.loads(texto)
        cpus, ram = d.get("cpu") or [], d.get("ram") or []
    except (ValueError, AttributeError):
        return {}
    def suma(k):
        return _entero(sum(_entero(c.get(k)) or 0 for c in cpus))
    l3 = suma("L3CacheSize")
    tipos = {TIPOS_RAM.get(_entero(m.get("SMBIOSMemoryType"))) for m in ram}
    return _limpiar({"cpu_cores": suma("NumberOfCores"), "cpu_threads": suma("NumberOfLogicalProcessors"),
                     "cpu_l3_mb": _entero(l3 / 1024) if l3 else None,
                     "ram_type": tipos.pop() if len(tipos) == 1 else None, "ram_modules": _entero(len(ram))})


def _windows():
    return parsear_windows(chk.correr(["powershell", "-NoProfile", "-NonInteractive", "-Command",
        "@{cpu=@(Get-CimInstance Win32_Processor | Select-Object NumberOfCores,NumberOfLogicalProcessors,L3CacheSize);"
        " ram=@(Get-CimInstance Win32_PhysicalMemory | Select-Object SMBIOSMemoryType)} | ConvertTo-Json -Compress -Depth 4"]))


def cpu_linux(raiz=None):
    """Nucleos, hilos y L3 desde /sys/devices/system/cpu. Cada bloque de L3 (uno por CCD) se cuenta una vez."""
    nucleos, hilos, l3 = set(), 0, {}
    for c in Path(raiz or SYS_CPU).glob("cpu[0-9]*"):
        nucleo = chk._leer(c / "topology" / "core_id")
        if nucleo is None:
            continue                         # apagado, o no es un CPU
        hilos += 1
        nucleos.add((chk._leer(c / "topology" / "physical_package_id"), chk._leer(c / "topology" / "die_id"), nucleo))
        for i in (c / "cache").glob("index[0-9]*"):
            m = re.fullmatch(r"(\d+)([KM])", chk._leer(i / "size") or "")
            if chk._leer(i / "level") == "3" and m:
                l3[chk._leer(i / "shared_cpu_list")] = int(m.group(1)) * (1024 if m.group(2) == "M" else 1)
    return _limpiar({"cpu_cores": _entero(len(nucleos)), "cpu_threads": _entero(hilos),
                     "cpu_l3_mb": _entero(sum(l3.values()) / 1024)})


def parsear_dmidecode(texto):
    """Tipo y cantidad de modulos de 'dmidecode -t memory' (necesita root). Los zocalos vacios no cuentan."""
    bloques = [b for b in re.split(r"\n\s*\n", texto or "") if re.search(r"^Memory Device\s*$", b, re.M)
               and re.search(r"^\s*Size:\s*\d+\s*[MGT]B", b, re.M)]
    tipos = {m.group(1) for b in bloques for m in [re.search(r"^\s*Type:\s*((?:LP)?DDR\d\w*)\s*$", b, re.M)] if m}
    return _limpiar({"ram_type": tipos.pop() if len(tipos) == 1 else None, "ram_modules": _entero(len(bloques))})


def detalle_sistema():
    so = platform.system()
    if so == "Windows":
        return _windows()
    if so == "Linux":
        return {**cpu_linux(), **parsear_dmidecode(chk.correr(["dmidecode", "-t", "memory"]))}
    if so == "Darwin":
        return _limpiar({"cpu_cores": _entero(chk.correr(["sysctl", "-n", "hw.physicalcpu"])),
                         "cpu_threads": _entero(chk.correr(["sysctl", "-n", "hw.logicalcpu"]))})
    return {}


# ----------------------------------------------------------------- GPU
def parsear_nvidia(texto):
    """Salida de nvidia-smi --query-gpu=<CAMPOS_NV> -> {indice: datos}.

    La generacion PCIe es la maxima entre placa y equipo: la actual baja sola en reposo. El ancho si es el
    actual: el maximo no muestra que la placa este en una ranura x8 o x4."""
    out = {}
    for l in (texto or "").splitlines():
        c = [x.strip() for x in l.split(",")]
        if len(c) >= len(CAMPOS_NV) and c[0].isdigit():
            out[int(c[0])] = _limpiar({"power_limit_w": _entero(c[1]), "pcie_gen": _entero(c[2]), "pcie_width": _entero(c[3])})
    return out


def bus_nvidia(indices):
    """Ancho del bus de memoria en bits por indice, desde NVML (viene con el driver; nvidia-smi no lo muestra)."""
    out = {}
    try:
        nv = ctypes.CDLL("nvml.dll" if platform.system() == "Windows" else "libnvidia-ml.so.1")
        if nv.nvmlInit_v2() != 0:
            return out
        try:
            for i in indices:
                h, bits = ctypes.c_void_p(), ctypes.c_uint(0)
                if nv.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(i), ctypes.byref(h)) == 0 \
                        and nv.nvmlDeviceGetMemoryBusWidth(h, ctypes.byref(bits)) == 0 and bits.value:
                    out[i] = bits.value
        finally:
            nv.nvmlShutdown()
    except (OSError, AttributeError):        # sin driver, o un driver viejo sin esa funcion
        pass
    return out


def detalle_nvidia():
    gpus = parsear_nvidia(chk.correr(["nvidia-smi", "--query-gpu=" + ",".join(CAMPOS_NV), "--format=csv,noheader,nounits"]))
    for i, bits in bus_nvidia(gpus).items():
        gpus[i]["mem_bus_bits"] = bits
    return gpus


def detalle_amd(tarjeta):
    """Limite de potencia de una placa amdgpu (carpeta sysfs). El enlace PCIe no se guarda: esas placas
    suelen informar el de su puente interno, no el de la ranura."""
    hw = chk._hwmon(tarjeta) if tarjeta else None
    uw = chk._num(chk._leer(hw / "power1_cap")) if hw else None
    return _limpiar({"power_limit_w": _entero(uw / 1e6) if uw else None})


def completar(hw, sistema, gpus):
    """Suma los detalles a un bloque 'hardware'. gpus: una lista de dicts en el mismo orden que hw['gpus']."""
    out = {**hw, **sistema}
    if hw.get("gpus"):
        det = list(gpus) + [{}] * len(hw["gpus"])
        out["gpus"] = [{**g, **({} if g.get("integrated") else d)} for g, d in zip(hw["gpus"], det)]
    return out


# ----------------------------------------------------------------- uso directo
def main(argv=None):
    p = argparse.ArgumentParser(description="Extra hardware details for the machine card.")
    p.add_argument("--update", metavar="FILE", help="add them to this data/machines/<machine>.json, without measuring")
    a = p.parse_args(argv)
    import measure as med
    sistema, cpu = detalle_sistema(), med.info_cpu()
    nv, nombres = detalle_nvidia(), {i: g["nombre"] for i, g in med.info_nvidia().items()}
    amd = [detalle_amd(t) for t in chk.tarjetas_amd()]
    print(json.dumps({"cpu": cpu, **sistema, "nvidia": [{"name": nombres.get(i), **d} for i, d in nv.items()], "amd": amd}, indent=2))
    if not a.update:
        return 0
    ruta = Path(a.update)
    doc = json.loads(ruta.read_text(encoding="utf-8"))
    hw = doc["machine"].get("hardware") or {}
    if hw.get("cpu") != cpu:
        print(f"ERROR: {ruta.name} is from another PC ({hw.get('cpu')}; this one has {cpu}). Nothing was changed.", file=sys.stderr)
        return 1
    # Cada placa guardada toma los datos de una de esta PC con el mismo nombre. Con AMD, solo si hay una de cada lado
    libres, det = dict(nv), []
    for g in hw.get("gpus") or []:
        i = next((i for i in libres if nombres.get(i) == g["name"]), None)
        det.append(libres.pop(i) if i is not None else amd[0] if len(amd) == len(hw["gpus"]) == 1 and not nv else {})
    ficha = {**doc["machine"], "hardware": completar(hw, sistema, det)}
    med.guardar_equipo(ruta.parent, ficha, doc["measurements"], doc.get("server_measurements") or [])
    print(f"{ruta.name} updated. Now run: python tools/build_index.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
