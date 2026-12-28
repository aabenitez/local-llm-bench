<#
=============================================================================
 measure.ps1 - Quick benchmark with llama-bench, comparable with the HP 805 G9

 Repeats exactly the measurement made on the HP Elite SFF 805 G9
 (llama-bench -fa on -p 512 -n 128 -d 0,4096,16384) on this PC's GPU, and saves
 the results in data\machines\<machine>.json (one file per machine, with its
 card and its measurements). Then it rebuilds data\index.json with
 tools\build_index.py, which is what the index.html page reads.

 It does not start a server: it measures the engine directly with llama-bench.
 tools\measure.py does the same measurement on Windows, Linux and macOS.

 By default it measures the HP models (same repos and quantizations). It reads
 them from models.txt, so it honors each model's minimum RAM and flags
 (--n-cpu-moe, -ctk/-ctv, and args_2gpu in 2-GPU modes). If a model is not
 downloaded yet, it downloads it first showing the progress bar.

 GPU modes (-GpuModes), the same as in tools\measure.py:
   1gpu         a single GPU (reference)
   2gpu-layer   2 GPUs, split by layers (-sm layer -ts 1/1)
   2gpu-tensor  2 GPUs, tensor parallelism (-sm tensor, experimental).
                It depends the most on the link between GPUs: NVLink shows here.
   2gpu-row     2 GPUs, split by rows (deprecated, optional)
 Each mode is saved as a separate machine (e.g. 9950X3D-96GB-RTX3090-2gpu-layer-NVLink)
 so the page can compare them with each other and with the HP. NVLink is detected
 automatically; to measure "without NVLink" disable it first (see GUIDE.md, section 3).

 Examples:
   .\measure.ps1                                # HP models; with 2 GPUs, every mode
   .\measure.ps1 -Only "gpt-oss-20b,lfm2.5-8b-q4"
   .\measure.ps1 -Only all                      # the whole models.txt list
   .\measure.ps1 -FlashAttn "on,off"            # also measures without flash attention
   .\measure.ps1 -GpuModes "2gpu-layer 2gpu-tensor"
   .\measure.ps1 -Machine 7800X3D-32GB-6000-RTX3090
   .\measure.ps1 -Suite all                     # also load time, time to first token and concurrency
   .\measure.ps1 -NoLive                        # without the live status line (temperature, power, VRAM)
   .\measure.ps1 -Strict                        # stops if a check before measuring gives a warning
   .\measure.ps1 -Wait                          # if another measurement is running, waits until it ends

 While llama-bench runs it samples the GPU with nvidia-smi (about 10 times per
 second) and saves, per row, the peak VRAM, the average power while reading and
 generating and the highest temperature, like tools\measure.py (-NoTelemetry
 turns it off). -Suite server/all also measures through llama-server: that part
 runs tools\measure.py --suite server with the same machine, models and modes.

 Requirements: llama-bench.exe (llama.cpp CUDA build) and nvidia-smi.
 Works with Windows PowerShell 5.1 and PowerShell 7.
=============================================================================
#>
[CmdletBinding()]
param(
    [string]$Machine     = "",                  # empty = CPU-RAM-GPU, e.g. 7800X3D-32GB-RTX3090
    [string]$Models      = "",                  # empty = models.txt next to the script
    [string]$Only        = "",                  # empty = HP models; "all" = the whole list
    [string]$Device      = "",                  # 1gpu mode only; empty = CUDA<first GPU>. See: llama-bench --list-devices
    [string]$Gpus        = "",                  # nvidia-smi indexes, e.g. "0,1" (empty = the first 2)
    [string]$GpuModes    = "",                  # empty = "1gpu" or, with 2 GPUs, "1gpu 2gpu-layer 2gpu-tensor"
    [ValidateSet("auto", "yes", "no")]
    [string]$NvLink      = "auto",
    [switch]$NoP2P,                             # do not set GGML_CUDA_P2P=1 in 2-GPU modes
    [string]$Depth       = "0,4096,16384",
    [int]   $PP          = 512,
    [int]   $TG          = 128,
    [int]   $Reps        = 5,
    [string]$FlashAttn   = "on",                # "on", "off" or "on,off"
    [string]$Bench       = $(if ($env:LLAMA_BENCH) { $env:LLAMA_BENCH } else { "" }),
    [string]$Data        = "",                  # empty = data folder next to the script
    [switch]$NoSave,                            # changes nothing in data\
    [switch]$NoTelemetry,                       # do not sample peak VRAM, power and temperature with nvidia-smi
    [switch]$NoLive,                            # do not show the live status line (temperature, power, VRAM)
    [switch]$NoChecks,                          # skip the machine checks before measuring (tools\checks.py)
    [switch]$Strict,                            # stop if a check before measuring gives a warning
    [switch]$Wait,                              # if another measurement is running, wait until it ends
    [ValidateSet("bench", "server", "all")]
    [string]$Suite       = "bench"              # server/all: also load time, time to first token and concurrency
                                                # through llama-server (runs tools\measure.py --suite server; needs Python)
)

# En PowerShell 5.1, con [CmdletBinding()] y "powershell -File" (como lo llama
# el .bat), $PSScriptRoot esta vacio dentro de param(). En el cuerpo si anda.
if (-not $Models) { $Models = Join-Path $PSScriptRoot "models.txt" }
if (-not $Data)   { $Data   = Join-Path $PSScriptRoot "data" }

$ErrorActionPreference = "Continue"
$Utf8 = New-Object Text.UTF8Encoding $false

function Log  ($m) { Write-Host ("[{0}] {1}" -f (Get-Date -Format HH:mm:ss), $m) -ForegroundColor Cyan }
function Warn ($m) { Write-Host ("[{0}] WARNING: {1}" -f (Get-Date -Format HH:mm:ss), $m) -ForegroundColor Yellow }
function Err  ($m) { Write-Host ("[{0}] ERROR: {1}" -f (Get-Date -Format HH:mm:ss), $m) -ForegroundColor Red }

# Modelos medidos en la HP (nombres de models.txt)
$GrupoHP = @("gpt-oss-20b", "qwen3-coder-30b-q4", "qwen3.6-35b-iq4", "gemma4-26b-q4", "glm-4.7-flash-q4",
             "lfm2.5-8b-q4", "nemotron-nano-9b-q4", "qwen2.5-coder-7b-q4", "nemotron-9b-opencode-q4",
             "nemotron3.5-lightning-q4", "gemma4-e4b-q4")

# Nombre que se muestra en los datos / index.html. Tiene que coincidir con
# el que se uso en la HP para que la pagina pueda comparar el mismo modelo.
$NombreVisible = @{
    "gpt-oss-20b"              = "gpt-oss-20b"
    "qwen3-coder-30b-q4"       = "Qwen3-Coder-30B-A3B"
    "qwen3.6-35b-iq4"          = "Qwen3.6-35B-A3B"
    "gemma4-26b-q4"            = "Gemma-4-26B-A4B"
    "glm-4.7-flash-q4"         = "GLM-4.7-Flash"
    "lfm2.5-8b-q4"             = "LFM2.5-8B-A1B"
    "nemotron-nano-9b-q4"      = "Nemotron-Nano-9B-v2"
    "qwen2.5-coder-7b-q4"      = "Qwen2.5-Coder-7B"
    "nemotron-9b-opencode-q4"  = "Nemotron-9B-OpenCode"
    "nemotron3.5-lightning-q4" = "Nemotron-3.5-Lightning-30B-A3B"
    "gemma4-e4b-q4"            = "Gemma-4-E4B"
    "apriel1.6-15b-q4"         = "Apriel-1.6-15B-Thinker"
    "nemotron3-nano-30b-q4"    = "Nemotron-3-Nano-30B-A3B"
    "qwen3-vl-32b-thinking-q4" = "Qwen3-VL-32B-Thinking"
    "qwen3-8b-q4"              = "Qwen3-8B"
    "qwen3-8b-q8"              = "Qwen3-8B (Q8)"
    "llama3.1-8b-q4"           = "Llama-3.1-8B"
    "qwen3-14b-q4"             = "Qwen3-14B"
    "mistral-24b-q4"           = "Mistral-Small-3.2-24B"
    "gemma3-27b-q4"            = "Gemma-3-27B"
    "gemma3-27b-q8"            = "Gemma-3-27B (Q8)"
    "qwen3-32b-q4"             = "Qwen3-32B"
    "qwen3-32b-q8"             = "Qwen3-32B (Q8)"
    "qwen3-30b-a3b-q4"         = "Qwen3-30B-A3B-2507"
    "qwen3-30b-a3b-q8"         = "Qwen3-30B-A3B-2507 (Q8)"
    "gpt-oss-120b"             = "gpt-oss-120b"
    "llama3.3-70b-iq4"         = "Llama-3.3-70B"
    "glm-4.5-air-q4"           = "GLM-4.5-Air"
}

# --- JSON: ficha con sangria y una medicion por linea (mismo formato que build_index.py)
function JStr ([string]$s) {
    $b = New-Object Text.StringBuilder
    [void]$b.Append('"')
    foreach ($ch in $s.ToCharArray()) {
        switch ($ch) {
            '"'  { [void]$b.Append('\"') }
            '\'  { [void]$b.Append('\\') }
            "`n" { [void]$b.Append('\n') }
            "`r" { [void]$b.Append('\r') }
            "`t" { [void]$b.Append('\t') }
            default { if ([int]$ch -lt 32) { [void]$b.AppendFormat('\u{0:x4}', [int]$ch) } else { [void]$b.Append($ch) } }
        }
    }
    [void]$b.Append('"')
    $b.ToString()
}
function JVal ($v) {
    if ($null -eq $v) { return 'null' }
    if ($v -is [bool]) { return $(if ($v) { 'true' } else { 'false' }) }
    if ($v -is [int] -or $v -is [long] -or $v -is [double] -or $v -is [decimal] -or $v -is [single]) {
        return ([double]$v).ToString("R", [Globalization.CultureInfo]::InvariantCulture)
    }
    if ($v -is [array]) { return '[' + (($v | ForEach-Object { JVal $_ }) -join ', ') + ']' }
    return JStr "$v"
}
function JObj ($o) {
    $props = if ($o -is [Collections.IDictionary]) { $o.Keys | ForEach-Object { ,@($_, $o[$_]) } }
             else { $o.PSObject.Properties | ForEach-Object { ,@($_.Name, $_.Value) } }
    '{' + (($props | ForEach-Object { (JStr $_[0]) + ':' + (JVal $_[1]) }) -join ',') + '}'
}
function LeerJsonArray ($ruta) {
    if (-not (Test-Path $ruta)) { return @() }
    $txt = [IO.File]::ReadAllText($ruta, $Utf8)
    if (-not $txt.Trim()) { return @() }
    # ForEach-Object desarma el array (en PS 5.1 ConvertFrom-Json lo devuelve envuelto)
    return @($txt | ConvertFrom-Json | ForEach-Object { $_ })
}
function JPretty ($v, [string]$sangria) {
    $s2 = $sangria + " "
    if ($null -eq $v) { return 'null' }
    if ($v -is [string]) { return JStr $v }
    if ($v -is [bool] -or $v -is [ValueType]) { return JVal $v }
    if ($v -is [array]) {
        if (-not $v.Count) { return '[]' }
        return "[`n" + (($v | ForEach-Object { $s2 + (JPretty $_ $s2) }) -join ",`n") + "`n$sangria]"
    }
    $props = if ($v -is [Collections.IDictionary]) { @($v.Keys | ForEach-Object { ,@($_, $v[$_]) }) }
             else { @($v.PSObject.Properties | ForEach-Object { ,@($_.Name, $_.Value) }) }
    if (-not $props.Count) { return '{}' }
    return "{`n" + (($props | ForEach-Object { $s2 + (JStr $_[0]) + ': ' + (JPretty $_[1] $s2) }) -join ",`n") + "`n$sangria}"
}
# Format v1 used Spanish keys; v2 uses the same structure with English keys
$MapaV1 = @{
    Ficha   = @{ nombre = "name"; corto = "short_name"; comando = "command"; notas = "notes" }
    Hw      = @{ so = "os"; ram_canales = "ram_channels"; modo_gpu = "gpu_mode"; enlace_gpus = "gpu_link" }
    Gpu     = @{ nombre = "name"; integrada = "integrated" }
    Medida  = @{ equipo = "machine"; modo_gpu = "gpu_mode" }
}
function RenombrarClaves ($o, $mapa) {
    $h = [ordered]@{}
    foreach ($p in $o.PSObject.Properties) { $h[$(if ($mapa.ContainsKey($p.Name)) { $mapa[$p.Name] } else { $p.Name })] = $p.Value }
    return [pscustomobject]$h
}
# Converts a machine file read in format v1 to v2 (a v2 file is returned as is)
function MigrarV1 ($d) {
    $nombres = @($d.PSObject.Properties.Name)
    if ($nombres -notcontains "version_esquema" -and $nombres -notcontains "equipo") { return $d }
    $eq = RenombrarClaves $d.equipo $MapaV1.Ficha
    if ($eq.hardware) {
        $hw = RenombrarClaves $eq.hardware $MapaV1.Hw
        if ($hw.gpus) { $hw.gpus = @($hw.gpus | ForEach-Object { RenombrarClaves $_ $MapaV1.Gpu }) }
        if ($hw.backend -eq "otro") { $hw.backend = "other" }
        $eq.hardware = $hw
    }
    $meds = @($d.mediciones | Where-Object { $_ } | ForEach-Object {
        $m = RenombrarClaves $_ $MapaV1.Medida
        if ($m.nvlink -eq "si") { $m.nvlink = "yes" } elseif ($m.nvlink -eq "no aplica") { $m.nvlink = "n/a" }
        $m
    })
    return [pscustomobject][ordered]@{ schema_version = 2; machine = $eq; measurements = $meds }
}
# Lee todos los data\machines\*.json -> @{ id = documento }
function LeerDocs {
    $docs = @{}
    if (Test-Path $DirEquipos) {
        foreach ($f in Get-ChildItem $DirEquipos -Filter *.json) {
            try { $docs[$f.BaseName] = MigrarV1 ([IO.File]::ReadAllText($f.FullName, $Utf8) | ConvertFrom-Json) }
            catch { Warn "Could not read $($f.Name): $_" }
        }
    }
    return $docs
}
# $srvEq: las mediciones de llama-server (measure.py --suite server) que ya tenia el archivo; se conservan
# $ruta: por defecto data\machines\<id>.json
function GuardarEquipoArchivo ($ficha, $filasEq, $srvEq, $ruta) {
    if (-not $ruta) { $ruta = Join-Path $DirEquipos ($ficha.id + ".json") }
    $filasTxt = if ($filasEq.Count) { "[`n" + (($filasEq | ForEach-Object { "  " + (JObj $_) }) -join ",`n") + "`n ]" } else { "[]" }
    $txt = "{`n `"schema_version`": 2,`n `"machine`": " + (JPretty $ficha " ") + ",`n `"measurements`": " + $filasTxt
    $srvEq = @($srvEq | Where-Object { $_ })
    if ($srvEq.Count) { $txt += ",`n `"server_measurements`": [`n" + (($srvEq | ForEach-Object { "  " + (JObj $_) }) -join ",`n") + "`n ]" }
    $txt += "`n}`n"
    [IO.File]::WriteAllText($ruta, $txt, $Utf8)
    return $txt.Length
}
function BuscarPython {
    foreach ($c in @("python", "python3", "py")) {
        $g = Get-Command $c -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($g) { return $g.Source }
    }
    return $null
}
# Regenera data\index.json (lo que lee la pagina) con tools\build_index.py
function ActualizarIndice ([bool]$mostrar) {
    if ($NoSave) { return }
    $gen = Join-Path $PSScriptRoot "tools\build_index.py"
    $py = BuscarPython
    if (-not $py) {
        if ($mostrar) { Warn "Python not found: data\index.json was not updated. Run: python tools\build_index.py" }
        return
    }
    $out = & $py $gen --migrate --data $Data 2>&1
    if ($LASTEXITCODE -ne 0) { Warn "build_index.py failed:"; $out | ForEach-Object { Write-Host "    $_" } }
    elseif ($mostrar) { $out | ForEach-Object { Log "$_" } }
}

# --- Ubicar llama-bench.exe: -Bench / LLAMA_BENCH, LLAMA_DIR, carpeta llama.cpp
#     junto al script, el PATH, o la carpeta de llama-server.exe
function BuscarBench {
    $cands = @()
    if ($Bench) { $cands += $Bench }
    if ($env:LLAMA_DIR) { $cands += (Join-Path $env:LLAMA_DIR "llama-bench.exe"), (Join-Path $env:LLAMA_DIR "build\bin\Release\llama-bench.exe") }
    $cands += (Join-Path $PSScriptRoot "llama.cpp\llama-bench.exe"), (Join-Path $PSScriptRoot "llama.cpp\build\bin\Release\llama-bench.exe")
    foreach ($c in $cands) { if (Test-Path $c) { return (Resolve-Path $c).Path } }
    foreach ($n in @("llama-bench.exe", "llama-bench")) {
        $g = Get-Command $n -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($g) { return $g.Source }
    }
    $srv = if ($env:LLAMA_SERVER) { $env:LLAMA_SERVER } else { "llama-server.exe" }
    $g = Get-Command $srv -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($g) { $c = Join-Path (Split-Path $g.Source) "llama-bench.exe"; if (Test-Path $c) { return $c } }
    return $null
}

# --- Cache de Hugging Face (la misma que usa llama.cpp con -hf)
$Cache = if ($env:HF_HUB_CACHE) { $env:HF_HUB_CACHE } elseif ($env:HF_HOME) { Join-Path $env:HF_HOME "hub" } `
         else { Join-Path $env:USERPROFILE ".cache\huggingface\hub" }
function YaDescargado ($repoCuant) {
    $repo, $cuant = $repoCuant -split ':', 2
    # Sin ":CUANT" (ej. ggml-org/gpt-oss-20b-GGUF) llama.cpp elige el archivo
    # del repo; alcanza con que haya algun .gguf completo.
    if (-not $cuant) { $cuant = "" }
    $dir = Join-Path $Cache ("models--" + ($repo -replace '/', '--'))
    if (-not (Test-Path (Join-Path $dir "snapshots"))) { return $false }
    if (Get-ChildItem $dir -Recurse -Filter "*.incomplete" -ErrorAction SilentlyContinue | Select-Object -First 1) { return $false }
    $g = Get-ChildItem (Join-Path $dir "snapshots") -Recurse -Filter "*.gguf" -ErrorAction SilentlyContinue |
         Where-Object { $_.Name -like "*$cuant*" -and $_.Name -notmatch 'mmproj' } | Select-Object -First 1
    return [bool]$g
}

# --- Traduce los flags de llama-server de models.txt a los de llama-bench
function ArgsBench ([string]$extra) {
    $t = @($extra -split '\s+' | Where-Object { $_ -and $_ -ne "-" })
    $out = @(); $i = 0
    while ($i -lt $t.Count) {
        $a = $t[$i]
        switch -regex ($a) {
            '^(--n-cpu-moe|-ncmoe)$'          { $out += "-ncmoe", $t[$i + 1]; $i += 2; continue }
            '^(-ctk|--cache-type-k)$'         { $out += "-ctk", $t[$i + 1]; $i += 2; continue }
            '^(-ctv|--cache-type-v)$'         { $out += "-ctv", $t[$i + 1]; $i += 2; continue }
            '^(-ot|--override-tensor)$'       { $out += "-ot", $t[$i + 1]; $i += 2; continue }
            '^(--no-mmproj|--jinja)$'         { $i += 1; continue }
            default { Warn "Flag '$a' does not apply to llama-bench; ignored."; $i += 1 }
        }
    }
    return ,$out
}

# Quita -ctk/-ctv: el modo tensor no admite cache KV cuantizada
function SinKvCuant ([string[]]$a) {
    $out = @(); $salta = $false
    foreach ($x in $a) {
        if ($salta) { $salta = $false; continue }
        if ($x -in @("-ctk", "-ctv")) { $salta = $true; continue }
        $out += $x
    }
    return ,$out
}

# Lee la celda GPU<a> x GPU<b> de "nvidia-smi topo <opcion>" (ej. NV4, PHB, OK, NS)
function CeldaTopo ([string[]]$opciones, $a, $b) {
    $out = & nvidia-smi topo @opciones 2>$null
    if (-not $out) { return "-" }
    $esc = [char]27
    $lineas = @($out | ForEach-Object { $_ -replace "$esc\[[0-9;]*m", "" })
    $hdr = @($lineas[0] -split '\s+' | Where-Object { $_ })
    $col = [array]::IndexOf($hdr, "GPU$b")
    $fila = $lineas | Select-Object -Skip 1 | Where-Object { (($_ -split '\s+') | Where-Object { $_ } | Select-Object -First 1) -eq "GPU$a" } | Select-Object -First 1
    if ($col -lt 0 -or -not $fila) { return "-" }
    $campos = @($fila -split '\s+' | Where-Object { $_ })
    if ($campos.Count -le $col + 1) { return "-" }
    return $campos[$col + 1]
}

function Cuantizacion ($archivo, $repoCuant) {
    $base = [IO.Path]::GetFileNameWithoutExtension("$archivo") -replace '-\d{5}-of-\d{5}$', ''
    $ms = [regex]::Matches($base, '(?i)(UD-)?(IQ\d_[A-Z0-9]+(_[A-Z0-9]+)*|Q\d_[A-Z0-9]+(_[A-Z0-9]+)*|MXFP4(_MOE)?|BF16|F16|F32)')
    if ($ms.Count) { return $ms[$ms.Count - 1].Value.ToUpper() }
    $q = ($repoCuant -split ':', 2)[1]
    return $(if ($q) { $q } else { "?" })
}

function FlashTxt ($v) {
    if ($v -is [bool]) { return $(if ($v) { "on" } else { "off" }) }
    $s = "$v".ToLower()
    if ($s -in @("1", "true", "on", "enabled")) { return "on" }
    if ($s -in @("0", "false", "off", "disabled")) { return "off" }
    return $s
}

# Muestra lo nuevo de un archivo de log mientras otro proceso lo escribe
# $tel (opcional): telemetria en curso; cada linea de progreso se anota con su hora
function MostrarNuevo ($ruta, [ref]$pos, $tel) {
    if (-not (Test-Path $ruta)) { return }
    $fs = [IO.File]::Open($ruta, 'Open', 'Read', 'ReadWrite')
    try {
        if ($fs.Length -le $pos.Value) { return }
        [void]$fs.Seek($pos.Value, 'Begin')
        $buf = New-Object byte[] ($fs.Length - $pos.Value)
        $n = $fs.Read($buf, 0, $buf.Length)
        $pos.Value += $n
        $txt = $Utf8.GetString($buf, 0, $n) -replace "`r", ""
        $ahora = [DateTime]::Now
        foreach ($l in ($txt -split "`n")) {
            if ($l -match 'llama-bench: benchmark|error|failed|CUDA|ggml_cuda_init|Device \d') { BorrarEstado; Write-Host "    $l" -ForegroundColor DarkGray }
            if ($tel) { $f = FaseDeLinea $l; if ($f) { [void]$tel.Fases.Add([pscustomobject]@{ T = $ahora; N = $f.N; Tipo = $f.Tipo }) } }
        }
    } finally { $fs.Close() }
}

# ----------------------------- Telemetria de GPU -----------------------------
# Igual que tools\measure.py: nvidia-smi muestrea las GPUs (con su hora) unas 10 veces por
# segundo, y las lineas de --progress de llama-bench dicen en que benchmark y fase cae cada muestra.
$Inv = [Globalization.CultureInfo]::InvariantCulture
function Num ($s) {
    $v = 0.0
    if ([double]::TryParse("$s".Trim(), [Globalization.NumberStyles]::Float, $Inv, [ref]$v)) { return $v }
    return $null   # "[N/A]", "[Not Supported]"...
}
# (benchmark, 'prompt' | 'generation' | $null) de una linea de progreso, o $null si no es de progreso
function FaseDeLinea ($l) {
    if ($l -notmatch 'llama-bench: benchmark (\d+)/\d+: (.*)') { return $null }
    $resto = $Matches[2].Trim()
    $tipo = if ($resto -like "prompt run*") { "prompt" } elseif ($resto -like "generation run*") { "generation" } else { $null }
    return [pscustomobject]@{ N = [int]$Matches[1]; Tipo = $tipo }
}
function IniciarTelemetria ($indices, $ruta) {
    $ids = (@($indices) -join ',')
    foreach ($pot in @("power.draw.instant", "power.draw")) {   # el primero no existe en drivers viejos
        $q = "--query-gpu=timestamp,index,memory.used,$pot,temperature.gpu"
        $out = @(& nvidia-smi $q "--format=csv,noheader,nounits" -i $ids 2>$null)
        if ($LASTEXITCODE -ne 0 -or -not $out.Count) { continue }
        $mem = @($out | ForEach-Object { Num (($_ -split ',')[2]) })
        if ($mem -contains $null) { continue }
        $p = Start-Process nvidia-smi -ArgumentList @($q, "--format=csv,noheader,nounits", "-i", $ids, "-lms", "100") `
                           -NoNewWindow -PassThru -RedirectStandardOutput $ruta
        return [pscustomobject]@{ Proc = $p; Base = ($mem | Measure-Object -Sum).Sum; Ruta = $ruta
                                  Gpus = @($indices).Count; Fases = New-Object Collections.ArrayList }
    }
    return $null
}
function DetenerTelemetria ($tel) {
    [void]$tel.Fases.Add([pscustomobject]@{ T = [DateTime]::Now; N = 0; Tipo = $null })   # lo que sigue no es de ninguna fila
    Stop-Process -Id $tel.Proc.Id -Force -ErrorAction SilentlyContinue
    try { $tel.Proc.WaitForExit(5000) | Out-Null } catch { }
}
# Lee las muestras y les asigna la fase: @(@{ N; Tipo; Mem; W; Temp }) sumando las GPUs de cada ronda
function MuestrasDe ($tel) {
    $out = New-Object Collections.ArrayList
    if (-not (Test-Path $tel.Ruta)) { return ,$out }
    $fases = @($tel.Fases)
    $k = -1; $ronda = @{}; $t0 = $null
    $cerrar = {
        if ($ronda.Count) {
            while ($k + 1 -lt $fases.Count -and $fases[$k + 1].T -le $t0) { $k++ }
            $f = if ($k -ge 0) { $fases[$k] } else { $null }
            $v = @($ronda.Values)
            $mem = if (@($v | Where-Object { $null -eq $_.Mem }).Count) { $null } else { ($v | Measure-Object Mem -Sum).Sum }
            $w   = if (@($v | Where-Object { $null -eq $_.W }).Count) { $null } else { ($v | Measure-Object W -Sum).Sum }
            $ts  = @($v | Where-Object { $null -ne $_.Temp } | ForEach-Object { $_.Temp })
            [void]$out.Add([pscustomobject]@{ N = $(if ($f) { $f.N } else { 0 }); Tipo = $(if ($f) { $f.Tipo } else { $null })
                                              Mem = $mem; W = $w; Temp = $(if ($ts.Count) { ($ts | Measure-Object -Maximum).Maximum } else { $null }) })
        }
    }
    foreach ($l in [IO.File]::ReadAllLines($tel.Ruta)) {
        $c = $l -split ','
        if ($c.Count -lt 5) { continue }
        $t = [DateTime]::MinValue
        if (-not [DateTime]::TryParseExact($c[0].Trim(), "yyyy/MM/dd HH:mm:ss.fff", $Inv, 'None', [ref]$t)) { continue }
        $i = [int](Num $c[1])
        if ($ronda.ContainsKey($i)) { . $cerrar; $ronda = @{}; $t0 = $null }
        if ($null -eq $t0) { $t0 = $t }
        $ronda[$i] = [pscustomobject]@{ Mem = (Num $c[2]); W = (Num $c[3]); Temp = (Num $c[4]) }
        if ($ronda.Count -eq $tel.Gpus) { . $cerrar; $ronda = @{}; $t0 = $null }
    }
    . $cerrar
    return ,$out
}
# ----------------------------- Linea de estado en vivo ------------------------
# Una vez por segundo, en la misma linea: temperatura, potencia, VRAM y fase. Lee la ultima
# muestra que nvidia-smi ya escribio en el CSV de la telemetria (no consulta la GPU de nuevo).
$script:AnchoEstado = 0
function BorrarEstado {
    if ($script:AnchoEstado -gt 0) {
        Write-Host -NoNewline ("`r" + (" " * $script:AnchoEstado) + "`r")
        $script:AnchoEstado = 0
    }
}
function MostrarEstado ($tel, [double]$segundos) {
    if (-not (Test-Path $tel.Ruta)) { return }
    try {
        $fs = [IO.File]::Open($tel.Ruta, 'Open', 'Read', 'ReadWrite')
        try {
            $n = [math]::Min([long]4096, $fs.Length)
            [void]$fs.Seek(-$n, 'End')
            $buf = New-Object byte[] $n
            [void]$fs.Read($buf, 0, $n)
        } finally { $fs.Close() }
    } catch { return }
    $lineas = @(($Utf8.GetString($buf) -replace "`r", "") -split "`n" | Where-Object { $_ -match '^\d{4}/' })
    if ($lineas.Count -lt $tel.Gpus) { return }
    $ult = @($lineas | Select-Object -Last $tel.Gpus | ForEach-Object { , ($_ -split ',') })
    $mem = 0.0; $w = 0.0; $temp = 0.0
    foreach ($c in $ult) {
        if ($c.Count -lt 5) { return }
        $mem += [double](Num $c[2]); $w += [double](Num $c[3]); $temp = [math]::Max($temp, [double](Num $c[4]))
    }
    $txt = "    live: {0:00}:{1:00}  {2:N0} C  {3:N0} W  VRAM {4:N1} GiB" -f [math]::Floor($segundos / 60), ($segundos % 60),
           $temp, $w, ([math]::Max(0, $mem - $tel.Base) / 1024)
    if ($tel.Fases.Count) {
        $f = $tel.Fases[$tel.Fases.Count - 1]
        if ($f.N -gt 0) { $txt += "  benchmark $($f.N)" + $(if ($f.Tipo -eq "prompt") { " pp" } elseif ($f.Tipo) { " tg" } else { "" }) }
    }
    Write-Host -NoNewline ("`r" + $txt.PadRight($script:AnchoEstado))
    $script:AnchoEstado = $txt.Length
}
# Campos de una fila (benchmarks nPP y nTG, desde 1): vram_gib, pp_power_w, tg_power_w, temp_max_c
function ResumirTelemetria ($muestras, $base, $nPP, $nTG) {
    $r = [ordered]@{}
    $ns = @($nPP, $nTG) | Where-Object { $_ -gt 0 }
    $propias = @($muestras | Where-Object { $ns -contains $_.N })
    $mem = @($propias | Where-Object { $null -ne $_.Mem } | ForEach-Object { $_.Mem })
    if ($mem.Count -and $null -ne $base) {
        $r.vram_gib = [math]::Round([math]::Max(0, ($mem | Measure-Object -Maximum).Maximum - $base) / 1024, 2)
    }
    foreach ($par in @(@("pp_power_w", $nPP, "prompt"), @("tg_power_w", $nTG, "generation"))) {
        $w = @($propias | Where-Object { $_.N -eq $par[1] -and $_.Tipo -eq $par[2] -and $null -ne $_.W } | ForEach-Object { $_.W })
        if ($par[1] -gt 0 -and $w.Count -ge 3) { $r[$par[0]] = [math]::Round(($w | Measure-Object -Average).Average, 1) }
    }
    $ts = @($propias | Where-Object { $null -ne $_.Temp } | ForEach-Object { $_.Temp })
    if ($ts.Count) { $r.temp_max_c = [int][math]::Round(($ts | Measure-Object -Maximum).Maximum) }
    return $r
}

# ----------------------------- Verificaciones --------------------------------
$benchExe = BuscarBench
if (-not $benchExe) {
    Err "llama-bench.exe not found."
    Write-Host "  Download llama.cpp (win-cuda build) from https://github.com/ggml-org/llama.cpp/releases"
    Write-Host "  and add the folder to the PATH, or pass the path with -Bench C:\llama.cpp\llama-bench.exe"
    exit 1
}
if (-not (Test-Path $Models)) { Err "$Models does not exist"; exit 1 }
$fas = @($FlashAttn -split ',' | ForEach-Object { $_.Trim().ToLower() } | Where-Object { $_ })
foreach ($f in $fas) { if ($f -notin @("on", "off")) { Err "-FlashAttn accepts on, off or on,off (got: $FlashAttn)"; exit 1 } }
$depths = @($Depth -split '[,\s]+' | Where-Object { $_ } | ForEach-Object { [int]$_ })

# ----------------------------- Una sola medicion a la vez --------------------
# Dos mediciones a la vez comparten la GPU (las dos dan menos) y escriben el mismo
# archivo del equipo. Mismo candado que tools\runlock.py (measure.py y el panel):
# un archivo en la carpeta temporal abierto en exclusiva. Si el proceso termina o
# se corta, Windows lo libera solo. Al lado, <candado>.json dice quien mide.
$RutaCandado = Join-Path ([IO.Path]::GetTempPath()) "local-llm-bench-measure.lock"
function TomarCandado {
    try { return [IO.File]::Open($RutaCandado, [IO.FileMode]::OpenOrCreate, [IO.FileAccess]::ReadWrite, [IO.FileShare]::None) }
    catch { return $null }
}
function DescribirOtro {
    try { $d = [IO.File]::ReadAllText("$RutaCandado.json") | ConvertFrom-Json } catch { return "unknown" }
    $origen = switch ($d.source) { "panel" { "the control panel" } "measure_ps1" { "measure.ps1" } default { "the console" } }
    $txt = "from $origen"
    if ($d.started) { $txt += ", since " + ([string]$d.started).Replace("T", " ").Substring(0, [Math]::Min(16, ([string]$d.started).Length)) }
    if ($d.pid) { $txt += ", pid $($d.pid)" }
    if ($d.models) { $txt += ", models: " + (@($d.models) -join ", ") }
    return $txt
}
$candado = TomarCandado
if (-not $candado) {
    if (-not $Wait) {
        Err ("Another measurement is running ({0}). Two at once share the GPU and both come out lower. " -f (DescribirOtro))
        Write-Host "  Wait until it ends, stop it, or run again with -Wait."
        exit 3
    }
    Warn ("Another measurement is running ({0}): waiting until it ends (Ctrl+C to cancel)..." -f (DescribirOtro))
    while (-not ($candado = TomarCandado)) { Start-Sleep -Seconds 2 }
}
$pedidosTxt = if ($Only -eq "all") { @("all") } elseif ($Only) { @($Only -split ',' | ForEach-Object { $_.Trim() } | Where-Object { $_ }) } else { $GrupoHP }
$infoCandado = [ordered]@{ source = "measure_ps1"; models = @($pedidosTxt); pid = $PID; started = (Get-Date -Format "yyyy-MM-ddTHH:mm:ss") }
try { [IO.File]::WriteAllText("$RutaCandado.json", ($infoCandado | ConvertTo-Json -Compress), $Utf8) } catch { }
function SoltarCandado {
    if (-not $candado) { return }
    try {
        $d = [IO.File]::ReadAllText("$RutaCandado.json") | ConvertFrom-Json
        if ($d.pid -eq $PID) { Remove-Item "$RutaCandado.json" -ErrorAction SilentlyContinue }
    } catch { }
    $candado.Close()
    $script:candado = $null
}

# ----------------------------- Info del sistema ------------------------------
$cpuInfo = Get-CimInstance Win32_Processor | Select-Object -First 1
$cs      = Get-CimInstance Win32_ComputerSystem
$osInfo  = Get-CimInstance Win32_OperatingSystem
$modulos = @(Get-CimInstance Win32_PhysicalMemory)
$ramVel  = ($modulos | Select-Object -First 1).ConfiguredClockSpeed
$ramGB   = [math]::Round($cs.TotalPhysicalMemory / 1GB, 1)      # utilizable (para la RAM minima)
$ramInst = [math]::Round((($modulos | Measure-Object Capacity -Sum).Sum) / 1GB)   # instalada (etiqueta)
if (-not $ramInst) { $ramInst = [math]::Round($ramGB) }
$cpuNombre = $cpuInfo.Name.Trim() -replace '\s+\d+-Core Processor$', ''
$cpuCorto  = [regex]::Match($cpuInfo.Name, '\d{4}X3D|\d{4}X?').Value

# ----------------------------- GPUs y NVLink ---------------------------------
$haySmi = [bool](Get-Command nvidia-smi -ErrorAction SilentlyContinue)
if (-not $Gpus -and $haySmi) {
    $Gpus = (@(& nvidia-smi --query-gpu=index --format=csv,noheader) | Select-Object -First 2 | ForEach-Object { $_.Trim() }) -join ","
}
$listaGpus = @($Gpus -split ',' | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne "" })
if (-not $listaGpus.Count) { $listaGpus = @("0") }
$nGpus = $listaGpus.Count
$G0 = $listaGpus[0]; $G1 = if ($nGpus -ge 2) { $listaGpus[1] } else { "" }

# Datos de cada GPU (nombre, VRAM en GB, driver)
$infoGpu = @{}
foreach ($g in $listaGpus) {
    $infoGpu[$g] = [pscustomobject]@{ nombre = "GPU"; vram = 0; driver = "?" }
    if ($haySmi) {
        $gl = (& nvidia-smi -i $g --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits) -split ',\s*'
        if ($gl.Count -ge 3) { $infoGpu[$g] = [pscustomobject]@{ nombre = $gl[0].Trim(); vram = [math]::Round([double]$gl[1] / 1024); driver = $gl[2].Trim() } }
    }
}
$gpuNombre = $infoGpu[$G0].nombre; $gpuVram = $infoGpu[$G0].vram; $gpuDriver = $infoGpu[$G0].driver

if (-not $GpuModes) { $GpuModes = if ($nGpus -ge 2) { "1gpu 2gpu-layer 2gpu-tensor" } else { "1gpu" } }
$modos = @($GpuModes -split '\s+' | Where-Object { $_ })
foreach ($mo in $modos) {
    if ($mo -notin @("1gpu", "2gpu-layer", "2gpu-tensor", "2gpu-row")) { Err "Unknown GPU mode: $mo"; exit 1 }
}
if (-not $Device) { $Device = "CUDA$G0" }
$topo = "-"; $p2pEstado = "-"; $nvlinkEstado = "n/a"
if ($nGpus -ge 2) {
    $topo = CeldaTopo @("-m") $G0 $G1
    $p2pEstado = CeldaTopo @("-p2p", "r") $G0 $G1
    if ($NvLink -eq "auto") {
        $nvs = (& nvidia-smi nvlink -s -i $G0 2>$null | Out-String)
        $nvlinkEstado = if ($topo -like "NV*" -or $nvs -match 'GB/s') { "yes" } else { "no" }
    } else {
        $nvlinkEstado = if ($NvLink -eq "yes") { "yes" } else { "no" }
    }
    if ($Device -notmatch '^CUDA\d+$' -and ($modos | Where-Object { $_ -like "2gpu*" })) {
        Err "2-GPU modes use CUDA devices; -Device $Device only applies to 1gpu."; exit 1
    }
} else {
    if ($modos | Where-Object { $_ -like "2gpu*" }) { Warn "There is only 1 GPU: 2-GPU modes are skipped." }
    $modos = @("1gpu")
}
# Que CUDA0, CUDA1... coincidan con los indices de nvidia-smi
$envOriginal = @{ CUDA_DEVICE_ORDER = $env:CUDA_DEVICE_ORDER; GGML_CUDA_P2P = $env:GGML_CUDA_P2P }
$env:CUDA_DEVICE_ORDER = "PCI_BUS_ID"

if (-not $Machine) {
    $gpuCorto = ([regex]::Match($gpuNombre, '(RTX|GTX|RX)\s*\d{3,4}(\s*Ti|\s*XT)?').Value) -replace '\s', ''
    if (-not $gpuCorto) { $gpuCorto = $Device }
    $Machine = "{0}-{1}GB-{2}" -f $cpuCorto, $ramInst, $gpuCorto
}
$Machine = $Machine -replace '\s', '_'

# Cada modo de GPU es un "equipo" aparte (su propio archivo en data\machines) y en la pagina
$nvTxt = if ($nvlinkEstado -eq "yes") { "NVLink" } else { "PCIe" }
function EquipoDe ($modo) {
    $eq = if ($modo -eq "1gpu") { $Machine } else { "{0}-{1}-{2}" -f $Machine, $modo, $nvTxt }
    # Otra PC con el mismo hardware (otro uid en su ficha): esta se guarda aparte (tools\machine_uid.py)
    if ($script:docs -and $script:docs.ContainsKey($eq)) {
        $otro = $script:docs[$eq].machine.uid
        if ($otro -and $MachineUid -and $otro -ne $MachineUid) { return "{0}-{1}" -f $eq, ($MachineUid -replace '-', '').Substring(0, 6) }
    }
    return $eq
}
$ModoTxt = @{ "1gpu" = "1 GPU"; "2gpu-layer" = "reparto por capas"; "2gpu-tensor" = "paralelismo de tensores"; "2gpu-row" = "reparto por filas" }
$ModoCorto = @{ "2gpu-layer" = "capas"; "2gpu-tensor" = "tensores"; "2gpu-row" = "filas" }
function ArgsModo ($modo) {
    switch ($modo) {
        "1gpu"        { return ,@("-dev", $Device) }
        "2gpu-layer"  { return ,@("-dev", "CUDA$G0/CUDA$G1", "-sm", "layer", "-ts", "1/1") }
        "2gpu-row"    { return ,@("-dev", "CUDA$G0/CUDA$G1", "-sm", "row", "-ts", "1/1") }
        "2gpu-tensor" { return ,@("-dev", "CUDA$G0/CUDA$G1", "-sm", "tensor", "-ts", "1/1") }
    }
}

$sello = Get-Date -Format yyyyMMdd_HHmmss
$Salida = Join-Path $PSScriptRoot ("results\quick\{0}_{1}" -f $sello, $Machine)
New-Item -ItemType Directory -Force $Salida | Out-Null

Log "Machine:     $Machine"
Log ("System:      {0}, {1} GB RAM @ {2} MT/s" -f $cpuInfo.Name.Trim(), $ramGB, $ramVel)
Log ("GPUs:        {0}x {1} ({2} GB, driver {3}) - indexes {4}" -f $nGpus, $gpuNombre, $gpuVram, $gpuDriver, ($listaGpus -join ','))
if ($nGpus -ge 2) { Log "Link:        NVLink=$nvlinkEstado - topology=$topo - P2P read=$p2pEstado" }
Log "Modes:       $($modos -join ' ')"
Log "llama-bench: $benchExe"
Log "Parameters:  -fa $($fas -join ',') -p $PP -n $TG -d $($depths -join ',') -r $Reps"
Log "Output:      $Salida"

# ----------------------------- Controles antes de medir ----------------------
# RAM mas lenta que en los resultados guardados (EXPO/XMP), bateria, plan de
# energia, CPU ocupada, otros programas de LLM y estado de la GPU (temperatura,
# VRAM en uso, limite de potencia, ancho PCIe). Los hace tools\checks.py.
if (-not $NoChecks) {
    $py = BuscarPython
    if (-not $py) {
        Warn "Python not found: the checks before measuring are skipped (tools\checks.py)."
    } else {
        Write-Host ""
        $txt = (& $py (Join-Path $PSScriptRoot "tools\checks.py") --json --gpus ($listaGpus -join ',') --machine $Machine --data $Data 2>$null) -join "`n"
        $controles = @()
        # En PowerShell 5.1 un arreglo JSON llega como un solo objeto: ForEach-Object lo abre
        try { $controles = @(($txt | ConvertFrom-Json) | ForEach-Object { $_ }) } catch { Warn "tools\checks.py did not answer; checks skipped." }
        if ($controles.Count) {
            [IO.File]::WriteAllText((Join-Path $Salida "checks.json"), $txt + "`n", $Utf8)
            Log "Checks before measuring:"
            $nAvisos = 0
            foreach ($c in $controles) {
                if ($c.level -eq "warning") { Warn $c.text; $nAvisos++ } else { Log ("  ok  " + $c.text) }
            }
            if ($nAvisos) {
                Warn "$nAvisos check(s) with warnings: the results may be lower than this machine can do."
                if ($Strict) {
                    Err "Stopped by -Strict: fix the warnings above, or run without -Strict."
                    foreach ($k in $envOriginal.Keys) {
                        if ($null -eq $envOriginal[$k]) { Remove-Item "Env:$k" -ErrorAction SilentlyContinue } else { Set-Item "Env:$k" $envOriginal[$k] }
                    }
                    exit 1
                }
            }
        }
    }
}

# ----------------------------- Lista de modelos ------------------------------
$lista = @()
foreach ($linea in [IO.File]::ReadAllLines($Models, $Utf8)) {
    $t = $linea.Trim()
    if (-not $t -or $t.StartsWith('#')) { continue }
    $c = @($linea -split '\|' | ForEach-Object { $_.Trim() })
    $lista += [pscustomobject]@{
        nombre = $c[0]; repo = $c[1]; ramMin = [double]$c[4]
        extra = $(if ($c.Count -gt 5) { $c[5] } else { "" })
        gpusMin = $(if ($c.Count -gt 6 -and $c[6]) { [int]$c[6] } else { 1 })
        extra2gpu = $(if ($c.Count -gt 7) { $c[7] } else { "" })
    }
}
$pedidos = if ($Only -eq "all") { @($lista.nombre) }
           elseif ($Only) { @($Only -split ',' | ForEach-Object { $_.Trim() } | Where-Object { $_ }) }
           else { $GrupoHP }
foreach ($p in $pedidos) { if ($lista.nombre -notcontains $p) { Warn "'$p' is not in $Models; ignored." } }
$lista = @($lista | Where-Object { $pedidos -contains $_.nombre })
if (-not $lista.Count) { Err "No models to measure."; exit 1 }

# ----------------------------- Ficha de cada equipo --------------------------
# Se arma de nuevo en cada guardado (asi incluye el build de llama.cpp medido).
# Se conservan nombre, corto y notas si se editaron a mano en el archivo.
$gpuSinMarca = $gpuNombre -replace '^NVIDIA (GeForce )?', ''
$gpuNum = [regex]::Match($gpuNombre, '\d{3,4}(\s*Ti|\s*XT)?').Value -replace '\s', ''
$mismaGpu = ($nGpus -lt 2) -or ($infoGpu[$G1].nombre -eq $gpuNombre)
$soTxt = $osInfo.Caption -replace '^Microsoft ', ''
function FichaDe ($modo) {
    $eqModo = EquipoDe $modo
    $previo = if ($docs.ContainsKey($eqModo)) { $docs[$eqModo].machine } else { $null }
    if ($modo -eq "1gpu") {
        $nombre = "$cpuNombre + $gpuSinMarca"
        $corto  = ("{0} {1}" -f $cpuCorto, $gpuNum).Trim()
        $chipsGpu = @("$gpuNombre $gpuVram GB")
        $notas = @("Modelo completo en la VRAM, salvo los que tienen -ncmoe en el campo args de data/machines/*.json: esos dejan parte de los expertos MoE en la CPU y la RAM.")
        $gpusHw = @([pscustomobject][ordered]@{ name = $gpuNombre; vram_gb = $gpuVram })
    } else {
        $gpusTxt = if ($mismaGpu) { "2x $gpuSinMarca" } else { "$gpuSinMarca + $($infoGpu[$G1].nombre -replace '^NVIDIA (GeForce )?', '')" }
        $nombre = "$cpuNombre + $gpusTxt ($($ModoTxt[$modo]), $nvTxt)"
        $corto  = ("{0} 2x{1} {2} {3}" -f $cpuCorto, $gpuNum, $ModoCorto[$modo], $(if ($nvlinkEstado -eq "yes") { "NVL" } else { "PCIe" })).Trim()
        $chipsGpu = @("$gpusTxt ($gpuVram + $($infoGpu[$G1].vram) GB)", "$($ModoTxt[$modo]) (-sm $($modo -replace '^2gpu-', ''))",
                      $(if ($nvlinkEstado -eq "yes") { "NVLink ($topo)" } else { "sin NVLink: PCIe ($topo)" }),
                      $(if ($NoP2P) { "GGML_CUDA_P2P desactivado" } else { "GGML_CUDA_P2P=1" }))
        $notas = @("Mismo modelo y parametros que en 1 GPU, repartido entre dos GPUs. En el modo tensor la cache KV va siempre en f16 (no admite -ctk/-ctv).",
                   "Los flags por modelo salen de la columna args_2gpu de models.txt cuando existe.")
        $gpusHw = @([pscustomobject][ordered]@{ name = $gpuNombre; vram_gb = $gpuVram },
                    [pscustomobject][ordered]@{ name = $infoGpu[$G1].nombre; vram_gb = $infoGpu[$G1].vram })
    }
    if ($previo -and $previo.name) { $nombre = $previo.name }
    if ($previo -and $previo.short_name) { $corto = $previo.short_name }
    # Ojo: @() afuera para que una sola nota siga siendo una lista (un $() la convertiria en texto).
    if ($previo -and $previo.notes) { $notas = @($previo.notes) }
    $chips = @($cpuNombre) + $chipsGpu + @(
        "driver NVIDIA $gpuDriver"
        "$ramInst GB RAM @ $ramVel MT/s"
        $soTxt
        "llama.cpp $build - llama-bench"
    )
    $hw = [ordered]@{
        cpu       = $cpuNombre
        gpus      = $gpusHw
        ram_gb    = [double]$ramInst
        ram_mts   = [int]$ramVel
        os        = $soTxt
        backend   = "CUDA"
        driver    = "$gpuDriver"
        llama_cpp = "$build"
        gpu_mode  = $modo
    }
    if ($modo -ne "1gpu") { $hw.gpu_link = $(if ($nvlinkEstado -eq "yes") { "NVLink ($topo)" } else { "PCIe ($topo)" }) }
    # Datos de hardware cargados a mano que el script no detecta (ej. ram_channels) se conservan
    if ($previo -and $previo.hardware) {
        foreach ($pr in $previo.hardware.PSObject.Properties) { if (-not $hw.Contains($pr.Name)) { $hw[$pr.Name] = $pr.Value } }
    }
    return [pscustomobject][ordered]@{
        id         = $eqModo
        uid        = $MachineUid
        name       = $nombre
        short_name = $corto
        chips      = @($chips)
        command    = "llama-bench -hf <repo:cuant> $((ArgsModo $modo) -join ' ') -ngl 99 -fa $($fas -join ',') -p $PP -n $TG -d $($depths -join ',') -r $Reps"
        notes      = @($notas)
        repo       = "https://github.com/aabenitez/local-llm-bench"
        hardware   = [pscustomobject]$hw
    }
}
# Guarda el archivo del equipo de un modo: su ficha y todas sus mediciones
function GuardarModo ($modo) {
    $eqModo = EquipoDe $modo
    $srv = if ($docs.ContainsKey($eqModo) -and $docs[$eqModo].server_measurements) { @($docs[$eqModo].server_measurements) } else { @() }
    $null = GuardarEquipoArchivo (FichaDe $modo) @(@($filas) + @($nuevas) | Where-Object { $_.machine -eq $eqModo }) $srv
}

# ----------------------------- Bucle de modelos ------------------------------
$DirEquipos = Join-Path $Data "machines"
if (-not $NoSave) { New-Item -ItemType Directory -Force $DirEquipos | Out-Null }
$docs = LeerDocs
# Identidad de esta PC: un UUID4 al azar, el mismo archivo que usa tools\machine_uid.py
$UidRuta = if ($env:LLM_BENCH_MACHINE_ID) { $env:LLM_BENCH_MACHINE_ID } else { Join-Path $HOME ".local-llm-bench\machine_id" }
$MachineUid = ""
if (Test-Path $UidRuta) { $MachineUid = ((Get-Content $UidRuta -Raw) + "").Trim().ToLower() }
if ($MachineUid -notmatch '^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$') {
    $MachineUid = [guid]::NewGuid().ToString().ToLower()
    New-Item -ItemType Directory -Force (Split-Path $UidRuta) | Out-Null
    Set-Content -Path $UidRuta -Value $MachineUid -Encoding ascii
    Log "Machine uid: $MachineUid  (created now in $UidRuta)"
} else { Log "Machine uid: $MachineUid" }
if ((EquipoDe "1gpu") -ne $Machine) { Warn "data\machines\$Machine.json belongs to another PC with the same hardware (another uid): this one is saved as $(EquipoDe '1gpu')." }
$filas = @($docs.Values | ForEach-Object { @($_.measurements) } | Where-Object { $_ })
$nuevas = @(); $ok = 0; $fallos = 0; $saltados = 0; $build = ""
$modosMedidos = @()

foreach ($m in $(if ($Suite -ne "server") { $lista } else { @() })) {
    Write-Host ""
    Log "===================== $($m.nombre) ====================="
    $modosModelo = @($modos | Where-Object { $_ -ne "1gpu" -or $m.gpusMin -le 1 })
    if (-not $modosModelo.Count) { Warn "Needs $($m.gpusMin) GPUs and only the 1gpu mode was requested. Skipped."; $saltados++; continue }
    if ($m.gpusMin -gt 1 -and $modos -contains "1gpu") { Warn "Does not fit in 1 GPU: the 1gpu mode is skipped." }
    if ($ramGB -lt $m.ramMin * 0.9) { Warn "Needs $($m.ramMin) GB of RAM and there are $ramGB GB. Skipped."; $saltados++; continue }

    # 1) Descarga (con barra de progreso) si hace falta
    if (-not (YaDescargado $m.repo)) {
        Log "Not in the cache: downloading $($m.repo) ..."
        & $benchExe -hf $m.repo -ngl 0 -p 16 -n 0 -r 1 --no-warmup | Out-Null
        if ($LASTEXITCODE -ne 0) { Err "Download of $($m.repo) failed."; $fallos++; continue }
    }

    foreach ($modo in $modosModelo) {
        $eqModo = EquipoDe $modo
        if ($modosModelo.Count -gt 1 -or $modo -ne "1gpu") { Log "----- $($m.nombre) - $modo ($eqModo) -----" }

        # 2) Argumentos: en 2 GPUs, args_2gpu reemplaza a args_extra ("-" = ninguno)
        $extraTxt = $m.extra
        if ($modo -ne "1gpu" -and $m.extra2gpu) { $extraTxt = $m.extra2gpu }
        $extra = ArgsBench $extraTxt
        if ($modo -eq "2gpu-tensor") { $extra = SinKvCuant $extra }
        if ($modo -eq "1gpu" -or $NoP2P) { Remove-Item Env:GGML_CUDA_P2P -ErrorAction SilentlyContinue } else { $env:GGML_CUDA_P2P = "1" }

        $argsB = @("-hf", $m.repo) + (ArgsModo $modo) + @("-ngl", "99", "-fa", ($fas -join ','),
                   "-p", "$PP", "-n", "$TG", "-d", ($depths -join ','), "-r", "$Reps", "--progress", "-o", "json") + $extra
        $id    = if ($modo -eq "1gpu") { $m.nombre } else { "$($m.nombre)@$modo" }
        $crudo = Join-Path $Salida "$id.json"
        $log   = Join-Path $Salida "$id.log"
        Log "llama-bench $($argsB -join ' ')"
        $reloj = [Diagnostics.Stopwatch]::StartNew()
        $tel = $null
        if (-not $NoTelemetry) {
            $idsTel = if ($modo -ne "1gpu") { @($G0, $G1) } elseif ($Device -match '^CUDA(\d+)$') { @([int]$Matches[1]) } else { @($G0) }
            $tel = IniciarTelemetria $idsTel (Join-Path $Salida "$id.smi.csv")
            if (-not $tel) { Warn "Could not sample the GPU with nvidia-smi: no VRAM, power or temperature for this model." }
        }
        $p = Start-Process -FilePath $benchExe -ArgumentList $argsB -NoNewWindow -PassThru `
                           -RedirectStandardOutput $crudo -RedirectStandardError $log
        $null = $p.Handle   # necesario para leer ExitCode despues
        $pos = [long]0
        # Con telemetria se lee el progreso cada 50 ms, para saber bien cuando empieza cada fase
        $pausa = if ($tel) { 50 } else { 2000 }
        $vivo = $tel -and -not $NoLive -and -not [Console]::IsOutputRedirected
        $ultimoEstado = 0.0
        try {
            while (-not $p.HasExited) {
                MostrarNuevo $log ([ref]$pos) $tel
                if ($vivo -and $reloj.Elapsed.TotalSeconds - $ultimoEstado -ge 1) {
                    MostrarEstado $tel $reloj.Elapsed.TotalSeconds; $ultimoEstado = $reloj.Elapsed.TotalSeconds
                }
                Start-Sleep -Milliseconds $pausa
            }
            $p.WaitForExit(); MostrarNuevo $log ([ref]$pos) $tel
        } finally {
            BorrarEstado
            if ($tel) { DetenerTelemetria $tel }
        }
        $muestras = if ($tel) { MuestrasDe $tel } else { $null }
        Log ("Finished in {0:N0} s (exit code {1})" -f $reloj.Elapsed.TotalSeconds, $p.ExitCode)

        $res = @()
        try { $res = @(LeerJsonArray $crudo) } catch { $res = @() }
        if ($p.ExitCode -ne 0 -or -not $res.Count) {
            Err "Measurement of $id failed. Last lines of $log :"
            Get-Content $log -Tail 12 -ErrorAction SilentlyContinue | ForEach-Object { Write-Host "    $_" }
            if ($modo -eq "2gpu-tensor") { Warn "Tensor mode is experimental and does not support many MoE architectures; some failures are expected." }
            $fallos++; continue
        }

        # 3) Una fila por (flash attention, profundidad) con pp y tg juntos, como en la HP
        $r0 = $res[0]
        $visible = if ($NombreVisible.ContainsKey($m.nombre)) { $NombreVisible[$m.nombre] } else { $m.nombre }
        $cuant = Cuantizacion $r0.model_filename $m.repo
        $build = "{0} ({1})" -f $r0.build_commit, $r0.build_number
        foreach ($fa in $fas) {
            foreach ($d in $depths) {
                $sel = @($res | Where-Object { (FlashTxt $_.flash_attn) -eq $fa -and [int]$_.n_depth -eq $d })
                $ppR = $sel | Where-Object { [int]$_.n_prompt -gt 0 -and [int]$_.n_gen -eq 0 } | Select-Object -First 1
                $tgR = $sel | Where-Object { [int]$_.n_gen -gt 0 -and [int]$_.n_prompt -eq 0 } | Select-Object -First 1
                if (-not $ppR -and -not $tgR) { Warn "No data for fa=$fa depth=$d"; continue }
                $previas = @($filas + $nuevas | Where-Object { $_.machine -eq $eqModo -and $_.model -eq $visible -and
                                                              "$($_.flash_attn)" -eq $fa -and [int]$_.depth -eq $d })
                $run = $previas.Count + 1
                $fecha = if ("$($r0.test_time)" -match '^\d{4}-\d{2}-\d{2}') { $Matches[0] } else { Get-Date -Format yyyy-MM-dd }
                $nuevas += [pscustomobject][ordered]@{
                    id         = "${eqModo}:$($m.nombre)-$fa-$d-$run"
                    machine    = $eqModo
                    model      = $visible
                    quant      = $cuant
                    size_gib   = [math]::Round([double]$r0.model_size / 1GB, 2)
                    params_b   = [math]::Round([double]$r0.model_n_params / 1e9, 2)
                    flash_attn = $fa
                    depth      = $d
                    run        = $run
                    pp_tps     = $(if ($ppR) { [math]::Round([double]$ppR.avg_ts, 2) } else { $null })
                    pp_sd      = $(if ($ppR) { [math]::Round([double]$ppR.stddev_ts, 2) } else { $null })
                    tg_tps     = $(if ($tgR) { [math]::Round([double]$tgR.avg_ts, 2) } else { $null })
                    tg_sd      = $(if ($tgR) { [math]::Round([double]$tgR.stddev_ts, 2) } else { $null })
                    date       = $fecha
                    build      = $build
                    args       = ($extra -join ' ')
                    gpu_mode   = $modo
                    nvlink     = $(if ($modo -eq "1gpu") { "n/a" } else { $nvlinkEstado })
                }
                if ($muestras) {
                    $nPP = if ($ppR) { [array]::IndexOf($res, $ppR) + 1 } else { 0 }
                    $nTG = if ($tgR) { [array]::IndexOf($res, $tgR) + 1 } else { 0 }
                    $extraTel = ResumirTelemetria $muestras $tel.Base $nPP $nTG
                    foreach ($k in $extraTel.Keys) { $nuevas[-1] | Add-Member -NotePropertyName $k -NotePropertyValue $extraTel[$k] }
                }
            }
        }
        if ($modosMedidos -notcontains $modo) { $modosMedidos += $modo }
        $ultimas = @($nuevas | Where-Object { $_.machine -eq $eqModo -and $_.model -eq $visible -and $_.flash_attn -eq $fas[0] } | Select-Object -Last $depths.Count)
        Log ("OK {0} [{1}, {2} GiB, {3}]  tg: {4} tok/s  pp: {5} tok/s  (context {6})" -f $visible, $cuant, $ultimas[0].size_gib, $modo,
             (($ultimas | ForEach-Object { $_.tg_tps }) -join ' / '), (($ultimas | ForEach-Object { $_.pp_tps }) -join ' / '),
             (($ultimas | ForEach-Object { if ($_.depth) { "$($_.depth / 1024)k" } else { "0" } }) -join ' / '))
        if (@($ultimas | Where-Object { $null -ne $_.vram_gib }).Count) {
            $dash = { param($v) if ($null -eq $v) { "-" } else { "$v" } }
            Log ("   GPU: VRAM {0} GiB  tg power {1} W  pp power {2} W  max temp {3} C" -f
                 (($ultimas | ForEach-Object { & $dash $_.vram_gib }) -join ' / '),
                 (($ultimas | ForEach-Object { & $dash $_.tg_power_w }) -join ' / '),
                 (($ultimas | ForEach-Object { & $dash $_.pp_power_w }) -join ' / '),
                 (($ultimas | ForEach-Object { $_.temp_max_c } | Measure-Object -Maximum).Maximum))
        }
        $ok++

        # Guarda despues de cada medicion: si se corta a mitad, no se pierde lo medido
        if (-not $NoSave) { GuardarModo $modo; ActualizarIndice $false }
    }
}

# Restaurar variables de entorno de la sesion
foreach ($k in $envOriginal.Keys) {
    if ($null -eq $envOriginal[$k]) { Remove-Item "Env:$k" -ErrorAction SilentlyContinue } else { Set-Item "Env:$k" $envOriginal[$k] }
}

# ----------------------------- Servidor (llama-server) -----------------------
# Carga, tiempo hasta el primer token y concurrencia: lo mide tools\measure.py --suite server
# (pedidos HTTP con streaming y en paralelo), con el mismo equipo, modelos y modos.
$srvAntes = (LeerDocs).Values | ForEach-Object { @($_.server_measurements) } | Where-Object { $_ } | ForEach-Object { $_.id }
$eqsSrv = @()
if ($Suite -ne "bench") {
    Write-Host ""
    Log "===================== Server tests (tools\measure.py --suite server) ====================="
    $py = BuscarPython
    if (-not $py) {
        Err "Python not found: the server tests need it (python tools\measure.py --suite server)."
        $fallos++
    } else {
        $argsPy = @((Join-Path $PSScriptRoot "tools\measure.py"), "--suite", "server", "--only", (@($lista.nombre) -join ','),
                    "--machine", $Machine, "--data", $Data, "--modes", ($modos -join ' '), "--bench", $benchExe,
                    "--models", $Models, "--device", $Device, "--no-share")
        if ($nGpus -ge 2) { $argsPy += @("--nvlink", $(if ($nvlinkEstado -eq "yes") { "yes" } else { "no" })) }
        if ($NoP2P) { $argsPy += "--no-p2p" }
        if ($NoSave) { $argsPy += "--no-save" }
        # Este script ya tiene el candado: measure.py no lo pide de nuevo
        $env:LOCAL_LLM_BENCH_LOCK_HELD = "1"
        & $py @argsPy
        Remove-Item Env:LOCAL_LLM_BENCH_LOCK_HELD -ErrorAction SilentlyContinue
        if ($LASTEXITCODE -ne 0) { Warn "Some server tests failed (see above)."; $fallos++ }
        $eqsSrv = @((LeerDocs).Values | ForEach-Object { @($_.server_measurements) } | Where-Object { $_ -and $srvAntes -notcontains $_.id } |
                    ForEach-Object { $_.machine } | Select-Object -Unique)
    }
}

# ----------------------------- Indice para la pagina -------------------------
if (-not $NoSave -and $nuevas.Count) { ActualizarIndice $true }

Write-Host ""
Log "Done: $ok ok, $fallos failed, $saltados skipped."
Log "Raw results in: $Salida"
if (-not $NoSave) { Log "Saved in: $DirEquipos  (open index.html through a local web server, see the README)" }

# Archivo para compartir: la ficha y solo las mediciones de esta corrida. Es lo que se pega en el
# formulario de GitHub; el archivo completo de data\machines crece con cada corrida y no entra en un issue.
$eqsNuevos = @(@($nuevas | ForEach-Object { $_.machine }) + $eqsSrv | Select-Object -Unique)
if (-not $NoSave -and $eqsNuevos.Count) {
    Write-Host ""
    Log "To share the results on GitHub without git, open"
    Log "  https://github.com/aabenitez/local-llm-bench/issues/new?template=new-machine.yml"
    Log "and paste the whole content of this file (only this run's measurements):"
    $docsFin = LeerDocs
    foreach ($eqModo in $eqsNuevos) {
        if (-not $docsFin.ContainsKey($eqModo)) { continue }
        $srvNuevas = @($docsFin[$eqModo].server_measurements | Where-Object { $_ -and $srvAntes -notcontains $_.id })
        $ruta = Join-Path $Salida ($eqModo + ".share.json")
        $largo = GuardarEquipoArchivo $docsFin[$eqModo].machine @($nuevas | Where-Object { $_.machine -eq $eqModo }) $srvNuevas $ruta
        Log "  $ruta"
        if ($largo -gt 63536) {
            $msg = "{0}.share.json has {1} characters and GitHub issues allow 65536: it does not fit in the form. " -f $eqModo, $largo
            Warn ($msg + "Send it with a pull request (the files in data\machines and data\index.json) or measure fewer models per run.")
        }
    }
    Log "The full history of the machine stays in $DirEquipos."
}
SoltarCandado
