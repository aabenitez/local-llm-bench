#!/usr/bin/env python3
"""Local LLM Bench - gets this PC ready and opens the control panel (called by LocalLLMBench.bat).

LocalLLMBench.bat, a single file, gets Python (if missing) and this kit; this script does the rest:
  1. looks at the graphics card and picks the llama.cpp build for it (CUDA, Vulkan or processor only);
  2. downloads it once from the official GitHub release and checks its SHA256;
  3. opens the panel with a few small models already picked.

Everything goes to one folder (--dir). Two things live outside it, like with the rest of the tools: the models,
in the Hugging Face cache (~/.cache/huggingface), and this PC's random id (~/.local-llm-bench).

  python tools/start.py --dir C:\\Users\\me\\LocalLLMBench
  python tools/start.py --dir ... --build cpu       # choose the build: cuda, vulkan or cpu
Only for Windows for now. Only uses the Python 3.8+ standard library.
"""
import argparse
import hashlib
import locale
import os
import re
import shutil
import subprocess
import sys
import urllib.request
import webbrowser
import zipfile
from pathlib import Path

AQUI = Path(__file__).resolve().parent
# Una version fija: la "ultima" de GitHub no trae los programas, y asi todos miden con la misma. Al cambiarla, actualizar tambien
# LLAMA en index.html (una prueba compara las dos). Huellas: "digest" de cada archivo en la API de GitHub
LLAMA = "b13805"
URL = "https://github.com/ggml-org/llama.cpp/releases/download/{tag}/{archivo}"
ARCHIVOS = {        # variante -> [(archivo, bytes, SHA256)]
    "cuda": [("llama-b13805-bin-win-cuda-13.5-x64.zip", 230797161, "7d44b7b48cba7247c4cc21b34ce04cd071a17c5bdbfd1fbbf0d3f094398fe8df"),
             ("cudart-llama-bin-win-cuda-13.5-x64.zip", 426314199, "c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba")],
    "vulkan": [("llama-b13805-bin-win-vulkan-x64.zip", 31227265, "e1a5108f431c6aa7547f0b26a6470044854f774dbb8fc7f61ae4b87241736241")],
    "cpu": [("llama-b13805-bin-win-cpu-x64.zip", 27822940, "af28a189f4e95251f042aae6cca8a7574164f8bab1f3884db5403ef808d5a1fd")],
}
CUDA_MINIMO = 13        # version de CUDA que tiene que admitir el driver para esos archivos
PUERTO = 8770

TEXTOS = {
    "es": {"cuda": "Placa NVIDIA: {g}", "vulkan": "Placa de video: {g}", "cpu": "Sin placa de video compatible: se mide el procesador.",
           "viejo": "El driver de NVIDIA es viejo para CUDA {n}: se usa Vulkan. Con el driver actualizado puede ir mas rapido.",
           "baja": "Bajando llama.cpp ({n} de {m}, {mb} MB)...", "listo": "llama.cpp ya esta descargado.",
           "huella": "El archivo {f} no es el esperado (SHA256 distinto). Se borro; proba de nuevo.", "error": "No se pudo bajar {f}. Revisa la conexion y proba de nuevo.",
           "abre": "Abriendo el panel en el navegador. Deja esta ventana abierta mientras medis; para terminar, cerrala.",
           "ya": "El panel ya estaba abierto.", "so": "Por ahora este programa es solo para Windows de 64 bits. Los pasos para tu sistema: https://localllmbench.io/#join"},
    "en": {"cuda": "NVIDIA card: {g}", "vulkan": "Graphics card: {g}", "cpu": "No supported graphics card: the processor is measured.",
           "viejo": "The NVIDIA driver is too old for CUDA {n}: using Vulkan. It may be faster with an updated driver.",
           "baja": "Downloading llama.cpp ({n} of {m}, {mb} MB)...", "listo": "llama.cpp is already downloaded.",
           "huella": "The file {f} is not the expected one (different SHA256). It was deleted; try again.", "error": "Could not download {f}. Check the connection and try again.",
           "abre": "Opening the panel in the browser. Keep this window open while measuring; close it when you are done.",
           "ya": "The panel was already open.", "so": "For now this program is only for 64-bit Windows. The steps for your system: https://localllmbench.io/#join"},
}


def idioma():
    try:
        import ctypes
        return "es" if ctypes.windll.kernel32.GetUserDefaultUILanguage() & 0x3FF == 0x0A else "en"
    except (ImportError, AttributeError):
        return "es" if (locale.getlocale()[0] or "").lower().startswith(("es", "spanish")) else "en"


def t(clave, **k):
    return TEXTOS[idioma()][clave].format(**k)


def placas():
    """Nombres de las placas de video activas. El registro no sirve: guarda tambien las que ya no estan."""
    try:
        import ctypes
        from ctypes import wintypes

        class Pantalla(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("DeviceName", wintypes.WCHAR * 32), ("DeviceString", wintypes.WCHAR * 128),
                        ("StateFlags", wintypes.DWORD), ("DeviceID", wintypes.WCHAR * 128), ("DeviceKey", wintypes.WCHAR * 128)]
        out, i = [], 0
        while True:
            p = Pantalla()
            p.cb = ctypes.sizeof(p)
            if not ctypes.windll.user32.EnumDisplayDevicesW(None, i, ctypes.byref(p), 0):
                return out
            if p.DeviceString and p.DeviceString not in out:
                out.append(p.DeviceString)
            i += 1
    except (ImportError, AttributeError, OSError):
        return []


def nvidia():
    """(nombre de la placa, version de CUDA que admite el driver), o (None, None) sin una NVIDIA que ande."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None, None
    try:
        nombre = subprocess.run([exe, "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, timeout=20)
        tabla = subprocess.run([exe], capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None, None
    if nombre.returncode != 0 or not nombre.stdout.strip():
        return None, None
    v = re.search(r"CUDA(?: UMD)? Version:\s*(\d+)", tabla)
    return nombre.stdout.strip().splitlines()[0], int(v.group(1)) if v else 0


def elegir(nv, cuda, otras):
    """(variante, mensajes). Las graficas integradas de Intel no se usan: suelen ser mas lentas que el procesador."""
    if nv:
        if cuda >= CUDA_MINIMO:
            return "cuda", [t("cuda", g=nv)]
        return "vulkan", [t("cuda", g=nv), t("viejo", n=CUDA_MINIMO)]
    for g in otras:
        if re.search(r"radeon|\bamd\b|\barc\b", g, re.I):
            return "vulkan", [t("vulkan", g=g)]
    return "cpu", [t("cpu")]


def huella(ruta):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def bajar(url, destino):
    """Con el curl de Windows, que usa los certificados del sistema y muestra el avance."""
    curl = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "curl.exe"
    exe = str(curl) if curl.is_file() else shutil.which("curl")
    if not exe:
        return False
    return subprocess.run([exe, "-fL", "--retry", "3", "--progress-bar", "--ssl-revoke-best-effort", "-o", str(destino), url]).returncode == 0


def preparar_llama(carpeta, variante, bajar=bajar):
    """Deja llama.cpp en carpeta/llama.cpp/<version>-<variante> y devuelve la ruta de llama-bench."""
    destino = Path(carpeta) / "llama.cpp" / f"{LLAMA}-{variante}"
    bench = destino / "llama-bench.exe"
    marca = destino / "ok.txt"                   # se escribe al final: sin ella, quedo a medias
    if marca.is_file() and bench.is_file():
        print(t("listo"), flush=True)
        return bench
    if destino.is_dir():
        shutil.rmtree(destino)
    destino.mkdir(parents=True)
    archivos = ARCHIVOS[variante]
    for i, (nombre, tam, sha) in enumerate(archivos, 1):
        print(t("baja", n=i, m=len(archivos), mb=round(tam / 1e6)), flush=True)
        zip_ = destino / nombre
        if not bajar(URL.format(tag=LLAMA, archivo=nombre), zip_):
            raise RuntimeError(t("error", f=nombre))
        if huella(zip_) != sha:
            zip_.unlink()
            raise RuntimeError(t("huella", f=nombre))
        with zipfile.ZipFile(zip_) as z:
            z.extractall(destino)
        zip_.unlink()
    marca.write_text(LLAMA, encoding="utf-8")
    return bench


def panel_abierto(puerto):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{puerto}/api/status", timeout=2) as r:
            return r.status == 200
    except OSError:
        return False


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", required=True, help="folder for llama.cpp and the results")
    ap.add_argument("--build", choices=("auto", *ARCHIVOS), default="auto", help="llama.cpp build (default: the one for this PC)")
    ap.add_argument("--port", type=int, default=PUERTO, help=f"port of the panel (default {PUERTO})")
    ap.add_argument("--no-browser", action="store_true", help="do not open the browser")
    a = ap.parse_args(argv)
    for flujo in (sys.stdout, sys.stderr):
        try:
            flujo.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    if os.name != "nt" or sys.maxsize < 2**32:
        print(t("so"))
        return 1
    if panel_abierto(a.port):
        print(t("ya"))
        if not a.no_browser:
            webbrowser.open(f"http://127.0.0.1:{a.port}/")
        return 0
    if a.build == "auto":
        variante, mensajes = elegir(*nvidia(), placas())
        print("\n".join(mensajes), flush=True)
    else:
        variante = a.build
    try:
        bench = preparar_llama(a.dir, variante)
    except (RuntimeError, OSError, zipfile.BadZipFile) as e:
        print(f"ERROR: {e}")
        return 1
    print(t("abre"), flush=True)
    cmd = [sys.executable, "-u", str(AQUI / "panel.py"), "--starter", "--bench", str(bench), "--data", str(Path(a.dir) / "data"),
           "--port", str(a.port)] + (["--no-browser"] if a.no_browser else [])
    try:
        return subprocess.run(cmd).returncode
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
