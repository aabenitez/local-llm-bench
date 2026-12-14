"""Pruebas de la telemetria de GPU de quick_bench.ps1 (solo en Windows, con PowerShell).

Carga las funciones del script (sin correrlo) y les pasa muestras de nvidia-smi y lineas de
progreso armadas a mano; el resultado tiene que ser el mismo que calcula tools/measure.py.
Correr:  python -m unittest discover -s tools -v
"""
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import measure as medir  # noqa: E402

PS = shutil.which("powershell") or shutil.which("pwsh")

ARNES = r"""
param([string]$Script, [string]$Csv, [string]$Fases)
$ast = [System.Management.Automation.Language.Parser]::ParseFile($Script, [ref]$null, [ref]$null)
$nombres = @('Num', 'FaseDeLinea', 'MuestrasDe', 'ResumirTelemetria')
foreach ($f in $ast.FindAll({ param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $nombres -contains $n.Name }, $true)) {
    . ([scriptblock]::Create($f.Extent.Text))
}
$Inv = [Globalization.CultureInfo]::InvariantCulture
$tel = [pscustomobject]@{ Ruta = $Csv; Gpus = 1; Base = 1000.0; Fases = New-Object Collections.ArrayList }
foreach ($l in [IO.File]::ReadAllLines($Fases)) {
    $c = $l -split '\|'
    $f = FaseDeLinea $c[1]
    $t = [DateTime]::ParseExact($c[0], "yyyy/MM/dd HH:mm:ss.fff", $Inv)
    if ($f) { [void]$tel.Fases.Add([pscustomobject]@{ T = $t; N = $f.N; Tipo = $f.Tipo }) }
    else { [void]$tel.Fases.Add([pscustomobject]@{ T = $t; N = 0; Tipo = $null }) }
}
$m = MuestrasDe $tel
$r = ResumirTelemetria $m $tel.Base 1 2
[Console]::Out.Write((New-Object PSObject -Property $r | ConvertTo-Json -Compress))
"""


@unittest.skipUnless(os.name == "nt" and PS, "needs Windows PowerShell")
class TelemetriaPowerShell(unittest.TestCase):
    def test_igual_que_measure(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        t0 = dt.datetime(2026, 12, 14, 2, 0, 0)
        fmt = lambda s: (t0 + dt.timedelta(seconds=s)).strftime("%Y/%m/%d %H:%M:%S.%f")[:-3]
        # Fases: benchmark 1 = lectura (pp), benchmark 2 = generacion (tg); al final, fuera de toda fila
        eventos = [(0.00, "llama-bench: benchmark 1/2: starting"), (0.20, "llama-bench: benchmark 1/2: prompt run 1/5"),
                   (0.60, "llama-bench: benchmark 2/2: starting"), (0.80, "llama-bench: benchmark 2/2: generation run 1/5"),
                   (1.30, "fin")]
        (tmp / "fases.txt").write_text("\n".join(f"{fmt(s)}|{l}" for s, l in eventos), encoding="utf-8")
        filas, muestras = [], []
        for i in range(15):
            s = 0.05 + i * 0.1
            n, tipo = next((n, tp) for lim, n, tp in [(0.2, 1, None), (0.6, 1, "prompt"), (0.8, 2, None),
                                                       (1.3, 2, "generation"), (99, 0, None)] if s < lim)
            mem = 9000.0 if n == 0 else 1000.0 + 100 * i
            w = {"prompt": 300.0, "generation": 350.0}.get(tipo, 100.0)
            temp = 99.0 if n == 0 else 50.0 + i
            filas.append(f"{fmt(s)}, 0, {mem:.0f}, {w:.2f}, {temp:.0f}")
            muestras.append((n, tipo, mem, w, temp))
        (tmp / "smi.csv").write_text("\n".join(filas) + "\n", encoding="utf-8")
        (tmp / "arnes.ps1").write_text(ARNES, encoding="utf-8")
        r = subprocess.run([PS, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(tmp / "arnes.ps1"),
                            "-Script", str(AQUI.parent / "quick_bench.ps1"), "-Csv", str(tmp / "smi.csv"),
                            "-Fases", str(tmp / "fases.txt")], capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr)
        ps = json.loads(r.stdout)
        esperado = medir.resumir_telemetria(muestras, 1000.0, 1, 2)
        self.assertEqual(esperado, {"vram_gib": round(1200 / 1024, 2), "pp_power_w": 300.0, "tg_power_w": 350.0,
                                    "temp_max_c": 62})
        self.assertEqual(ps, esperado)


if __name__ == "__main__":
    unittest.main()
