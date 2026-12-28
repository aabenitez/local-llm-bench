# Local LLM Bench: detailed guide

**English** | [Español](GUIDE.es.md)

Local LLM benchmark with llama.cpp, started on an HP 805 G9 and on 1 or 2x RTX 3090 + Ryzen X3D.

This kit measures the real speed of several models on your PC with **llama.cpp**'s `llama-bench`, always with the same
command, and shows the results of every machine on a page with tables and charts.

| File | What it is for |
|---|---|
| `models.txt` | List of models to test (editable). |
| `tools/measure.py` | Measurement on any OS (section 4). |
| `tools/panel.py` / `panel.bat` | Control panel in the browser: pick the models (with suggestions for the hardware) and follow the measurement live (section 4). |
| `measure.ps1` / `measure.bat` | The same measurement, original version for Windows + NVIDIA (section 4). |
| `index.html` + `data/` | Page and data of every machine (section 4). |
| `tools/build_index.py` | Validates the data and builds `data/index.json`, which is what the page reads. |
| `tools/quality.py` | Answer quality per model and quantization (HellaSwag, Winogrande, MMLU, ARC, perplexity); see the README, section 8. |
| `tools/hub.py` | Results hub for your network: collects the measurements of several PCs without git (section 4). |
| `server/` | Everyday server with every model (section 5). |
| `docs/ideas.md` | Features and charts to explore later (TTFT, concurrency, VRAM, power draw). |

## 1. Requirements

1. **llama.cpp** with your GPU's backend. It must include `llama-bench` (and `llama-server` for the everyday server).
   - Windows with NVIDIA: download `llama-*-bin-win-cuda-*.zip` (and the `cudart` zip) from
     [releases](https://github.com/ggml-org/llama.cpp/releases), extract both into the same folder and add it to the PATH.
     With AMD or Intel on Windows, use the `vulkan` zip.
   - Linux: download the release for your GPU or build it, for example with `cmake -B build -DGGML_CUDA=ON && cmake --build build -j`
     (`-DGGML_VULKAN=ON` or `-DGGML_HIP=ON` for AMD). Then add `build/bin` to the PATH.
   - macOS: `brew install llama.cpp` (uses Metal).
   - If it is not in the PATH, `measure.py` accepts `--bench <path>` or the `LLAMA_BENCH` and `LLAMA_DIR` variables.
2. **Python 3.8 or newer**, no extra packages.
3. An up-to-date **GPU driver**. With NVIDIA, `nvidia-smi` is used (if present) for the driver and NVLink.
4. Optional: **uv** to serve the page locally (section 4); `python -m http.server` also works.

## 2. About models and hardware

- **With the whole model in VRAM**, the CPU and RAM barely matter. A 7800X3D and a 9950X3D will give almost the same,
  and RAM speed does not change anything either (checked on the 3090 by measuring at 4800 and 6000 MT/s).
- **Hybrid models** (`qwen3-30b-a3b-q8`, `gpt-oss-120b`, `glm-4.5-air-q4`) use `--n-cpu-moe` and keep part of the MoE experts on the CPU and DDR5 RAM.
  That is where differences in CPU, core count and RAM bandwidth show.
  The `--n-cpu-moe` value in `models.txt` is an estimate. `python tools/measure.py --only qwen3-30b-a3b-q8 --tune-moe`
  first looks for the lowest value that fits in your VRAM: it runs short llama-bench probes at the longest context
  (16k), checks the peak VRAM with nvidia-smi (leaving 512 MiB free) and then measures with the value it found.
  The lower the value, the more of the model runs on the GPU and the faster it goes. It takes a few minutes per model;
  the probes are in `results/quick/<date>_<machine>/moe_tuning.json`. If the value changes, you can update `models.txt`.
- `gpt-oss-120b` and `glm-4.5-air-q4` need **64 GB of RAM**. With 32 GB they are skipped automatically.
- If a model fails for lack of memory (`out of memory` in the log at `results/quick/<date>_<machine>/<model>.log`),
  try one of these options in `models.txt`:
  - add `-ctk q8_0 -ctv q8_0`;
  - raise `--n-cpu-moe`.
- For a fair comparison, close games, browsers playing video and other apps that use the GPU.

## 3. Two GPUs, with and without NVLink

With 2 GPUs of the same backend, `measure.py` and `measure.ps1` test each model in several **GPU modes**:

| Mode | llama-bench flags | What it measures |
|---|---|---|
| `1gpu` | `-dev CUDA0` | Reference. |
| `2gpu-layer` | `-dev CUDA0/CUDA1 -sm layer -ts 1/1` | Split by layers: the GPUs work in turns. Little traffic between them, so NVLink barely matters. Lets models of up to ~45 GB fit. |
| `2gpu-tensor` | `-dev CUDA0/CUDA1 -sm tensor -ts 1/1` | Tensor parallelism (**experimental** in llama.cpp, CUDA only): both GPUs compute each layer at the same time. Lots of traffic between them: **this is where NVLink shows**. |
| `2gpu-row` | `-dev CUDA0/CUDA1 -sm row -ts 1/1` | Deprecated, optional (`--modes "... 2gpu-row"`). |

Important points:
- In 2-GPU modes with NVIDIA, `GGML_CUDA_P2P=1` is set, which allows direct copies between GPUs.
  If you see hangs or odd results, use `--no-p2p` (in `measure.ps1`: `-NoP2P`).
- Tensor mode does not support a quantized KV cache (`-ctk`/`-ctv` are removed automatically) or many MoE models.
  Those cases are logged as errors and the run continues with the rest.
- `models.txt` has models that **only** fit in 48 GB (`gpus_min = 2`): Llama 3.3 70B, Qwen3 32B Q8, Gemma 3 27B Q8 and GLM-4.5-Air.
  The `args_2gpu` column allows other flags on 2 GPUs, for example less `--n-cpu-moe`.
- For llama.cpp to use NVLink on Linux, build it with NCCL:
  `cmake -B build -DGGML_CUDA=ON -DGGML_CUDA_NCCL=ON`.

Each mode is saved as a separate machine in `data/machines/` (for example `9950X3D-96GB-RTX3090-2gpu-layer-NVLink`),
so the page shows them in the selector and the comparison table puts them side by side.

### Measuring with and without NVLink

The NVLink state is detected automatically with `nvidia-smi topo -m` and ends up at the end of the machine id (`-NVLink` or `-PCIe`).
It cannot be turned off from the script, so you need **two runs**:

1. **With NVLink** (bridge installed):
   ```bash
   python tools/measure.py --modes "1gpu 2gpu-layer 2gpu-tensor"
   ```
2. **Without NVLink**, disabling it in one of these ways and running the same command again:
   - **Remove the NVLink bridge** with the PC off. It is the safest way and works on Linux and Windows.
   - **Linux without touching the hardware:** create `/etc/modprobe.d/nvlink-off.conf` with `options nvidia NVreg_NvLinkDisable=1`, rebuild the initramfs (`sudo update-initramfs -u` on Ubuntu/Debian) and reboot.
     To enable it again, delete that file, rebuild the initramfs and reboot.
   - **Windows:** on many GeForce cards NVLink only works with SLI enabled in *NVIDIA Control Panel → Configure SLI*. Disabling SLI is usually equivalent to "without NVLink".
     Confirm it with `nvidia-smi nvlink -s`.
3. Check that the header shows `NVLink=no`. If detection fails, force it with `--nvlink no` (in `measure.ps1`: `-NvLink no`).
4. Since the ids end differently (`-NVLink` and `-PCIe`), the two runs do not overwrite each other and the page compares them.
   The `1gpu` mode works as a control: it should give almost the same in both.

## 4. Measurement, comparable across machines

### On any OS: `tools/measure.py`

`measure.py` makes the same measurement as `measure.ps1` (below) on Windows, Linux or macOS, with any llama.cpp
backend: CUDA, ROCm, Vulkan, Metal, SYCL or CPU only. It needs Python 3.8 or newer (no extra packages) and `llama-bench`.

```bash
python tools/measure.py --list                            # detected GPUs, machine id and models; measures nothing
python tools/measure.py                                   # the 11 HP models on the first GPU
python tools/measure.py --only gpt-oss-20b,lfm2.5-8b-q4
python tools/measure.py --all                             # the whole models.txt list
python tools/measure.py --device Vulkan1                  # another GPU (names shown by --list)
python tools/measure.py --device none                     # CPU only
python tools/measure.py --modes "1gpu 2gpu-layer"         # with 2 GPUs
```

The options are the same as `measure.ps1`'s, in lowercase with hyphens (`--fa`, `--reps`, `--depth`,
`--machine`, `--bench`, `--no-save`, `--no-p2p`, `--nvlink`); the full table is in the [README](README.md#usage).
It detects the GPUs with `llama-bench --list-devices`; `nvidia-smi` is only used, if present, for the driver, NVLink
and the GPU telemetry: with NVIDIA it samples the GPU about 10 times per second while `llama-bench` runs and saves,
for each row, the peak VRAM (`vram_gib`), the average power while reading and generating (`pp_power_w`, `tg_power_w`)
and the highest temperature (`temp_max_c`). It also reads why the GPU lowers its clocks (`clocks_throttle_reasons`) and
saves the share of the measured time it did so because of heat or a hardware slowdown (`thermal_throttle_pct`) and because
it reached its power limit (`power_cap_pct`, normal at full load). From 5 % of heat it warns that the result may be
low, and the page marks the model. The page shows them in **Memory and power**. `--no-telemetry` turns it off.
On Linux the same telemetry works with **AMD** GPUs (Vulkan or ROCm) without extra programs: it reads the `amdgpu`
driver's sensors in `/sys/class/drm/cardN/device` (temperature, power, GPU use, VRAM + GTT). On an iGPU like the
Radeon 780M the "VRAM" is the reserved VRAM plus the shared memory (GTT), and the power is the whole chip's (CPU included).
The `Sensors:` line at the start shows which card was matched to each llama.cpp device.
On Linux, RAM speed comes from `dmidecode`, which needs root: otherwise it is left blank and can be added by hand
to `hardware.ram_mts` in the machine file (it is kept).

Only one measurement runs at a time: `measure.py`, `measure.ps1` and the control panel take the same lock (`tools/runlock.py`, a file locked by the system in the temp folder, released on its own if the process ends). Two at once would share the GPU and both would come out lower. The second one stops and says which one is running (from where, since when, which models); with `--wait` / `-Wait` it waits until it ends. `python tools/runlock.py` shows who is measuring.

Before measuring, `tools/checks.py` looks for things that make a run slower than the machine really is, and warns about them:
RAM slower than in the machine's saved results (EXPO/XMP turned off, for example after a BIOS update), a laptop on battery or a power-saver plan, a busy CPU or little free RAM, other LLM programs open (`llama-server`, Ollama, LM Studio…) and, with NVIDIA, a GPU that is still hot, VRAM already in use, a busy GPU, a power limit below the default or a PCIe link narrower than the slot.
The results go to `checks.json` in the run folder (`results/quick/…`). The measurement continues anyway; `--strict` stops it and `--no-checks` skips them. `python tools/checks.py` runs only the checks.

With `--suite server` (or `--suite all`) it also measures through `llama-server`, the way a chat would use it
(`tools/server_bench.py`). For each model it starts `llama-server` with the same flags, `-np 8` and a unified KV cache,
and measures:
- **load time**: seconds until `/health` answers (the model file is usually already in the OS cache);
- **time to first token**: a new prompt of exactly 512, 4096 and 16384 tokens, without prompt cache, 3 times each;
- **concurrency**: 1, 2, 4 and 8 requests at once (512 input and 128 output tokens each), twice each:
  total tokens/s, tokens/s per user and average time to first token.

These numbers include the HTTP server and the sharing between slots, so they are saved apart, in
`server_measurements` of the machine file, and the page shows them in their own card.

With `--suite long` it measures **long contexts**: one llama-bench run per depth, at 32k, 64k and 128k tokens
already in the context (`-fa on -p 512 -n 128`, 3 repetitions by default). It reads from the GGUF file the context
the model was trained with (`tools/gguf_meta.py`) and skips the depths beyond it. If a depth does not fit in VRAM
with the model's KV cache (f16), it tries again with `-ctk q8_0 -ctv q8_0`; if that does not fit either, it stops
there, because the larger ones need even more. "Does not fit" also covers runs that end well but whose peak VRAM
left less than 512 MiB free: on Windows the driver spills into shared memory instead of failing, and those runs are
much slower, so they are not saved. Each repetition fills the context again: on the 3090, gpt-oss-20b (entirely
on the GPU) took under 2 minutes for the three depths; hybrids take much longer. The rows are normal measurements with a larger
`depth` (and `-ctk q8_0` in `args` when it was needed); the page shows them in **Long contexts**.
For hybrids, the `--n-cpu-moe` value in `models.txt` is tuned for 16k: at longer contexts the KV cache takes VRAM
away from the experts and it may not fit. With `--suite long --tune-moe` it looks for the lowest `--n-cpu-moe` that
fits at each context before measuring it (the same short probes as `--tune-moe`, starting from the value found for
the previous context, since a longer one never needs less), and keeps the model's f16 KV cache. Each row keeps the
value it used in `args`, and the page shows it in the `--n-cpu-moe` column.

With `--suite spec` it measures **speculative decoding** through `llama-server`, with real chat requests at
temperature 0 (256 tokens, 2 repetitions): writing new code, returning a given file with changes, and plain text. Each
variant starts its own server: without speculation (the reference), **n-gram lookup** (`--spec-type ngram-simple`,
4-token lookups proposing up to 16; it copies pieces already in the conversation, so it helps most when editing) and,
if the model has one in `BORRADORES` (`tools/measure.py`), a **draft model** of the same family (`-hfd`, up to 8
tokens per step), which `llama-server` downloads the first time (about 0.6 GB). The rows go to `server_measurements`
with `"test": "speculative"`, the method (`spec`), the request type (`prompt_kind`), the speed (`tg_tps`) and the
share of drafted tokens accepted (`accept_pct`); the page shows them in **Speculative decoding**, with how many times
faster each method is.

With `--suite kv` it compares the **KV cache** types: the same model with `-ctk`/`-ctv` in f16, q8_0 and q4_0, with
an empty context and with 32k (`-fa on`, 3 repetitions by default). The cache that the model has in `models.txt` is
replaced in each run, and hybrids keep their `--n-cpu-moe`. If a type does not fit at 32k (same rule: 512 MiB free),
only the empty context is kept for it. The rows carry `"test": "kv"` so the other tables leave them out; the page shows
them in **KV cache**, with the difference from f16 and an estimated maximum context: how much the VRAM grows per token
between 0 and 32k, until the GPU is full, and at most the model's trained context (`ctx_train`, read from the GGUF).

On the 7800X3D + RTX 3090 PC it produces the same machine (`7800X3D-32GB-RTX3090`) and the same card as `measure.ps1`,
so they can be used interchangeably. The tests are in `tools/test_*.py` (`python -m unittest discover -s tools`).

### In the browser: the control panel

`python tools/panel.py` (or `panel.bat` on Windows) opens a page to pick the models, see which ones fit in the
machine and which are suggested, and start and follow the measurement live. It runs `measure.py` underneath; see the
README, section 9.

### On Windows with NVIDIA: `measure.ps1`

`measure.ps1` repeats on this PC the measurement made on the HP Elite SFF 805 G9
(repo [llm-local-hp-805-g9](https://github.com/aabenitez/llm-local-hp-805-g9)):

```
llama-bench -hf <repo:quant> -dev CUDA0 -ngl 99 -fa on -p 512 -n 128 -d 0,4096,16384 -r 5
```

The only difference with the HP is the device: there it was `-dev Vulkan1` (the Radeon 780M).

```bat
measure.bat                                       :: the 11 HP models
measure.bat -Only "gpt-oss-20b,lfm2.5-8b-q4"      :: only those
measure.bat -Only all                             :: the whole models.txt list
measure.bat -FlashAttn "on,off"                   :: also without flash attention
measure.bat -GpuModes "2gpu-layer 2gpu-tensor"    :: with 2 GPUs, only those modes
```

| Option | Default | What it does |
|---|---|---|
| `-Machine` | built automatically, e.g. `7800X3D-32GB-RTX3090` | Machine name in the results. Use a different one per PC or configuration (for example, before and after enabling EXPO). |
| `-Only` | the HP models | Comma-separated names from `models.txt`, or `all`. |
| `-Gpus` | the first 2 | `nvidia-smi` GPU indexes, for example `"0,1"`. |
| `-GpuModes` | `1gpu` (with 2 GPUs: `"1gpu 2gpu-layer 2gpu-tensor"`) | GPU modes to test (section 3). |
| `-NvLink` | `auto` | Force `yes` or `no` if NVLink detection fails. |
| `-NoP2P` | off | Do not set `GGML_CUDA_P2P=1` in 2-GPU modes (if you see hangs or odd results). |
| `-Device` | `CUDA` + first GPU | Device for the `1gpu` mode. See the names with `llama-bench --list-devices`. |
| `-Depth` / `-PP` / `-TG` / `-Reps` | `0,4096,16384` / `512` / `128` / `5` | Better not to change them: that way results compare with the HP's. |
| `-Bench` | searched | Path to `llama-bench.exe`. It is also searched in `LLAMA_DIR`, in the PATH and next to `llama-server.exe`. |
| `-NoSave` | off | Measures without touching `data/`. |
| `-NoTelemetry` | off | Does not sample peak VRAM, power and temperature with `nvidia-smi`. |
| `-NoLive` | off | Does not show the live status line (temperature, power, VRAM and phase, every second). |
| `-NoChecks` | off | Skips the machine checks before measuring (`tools/checks.py`, needs Python; see `measure.py` above). |
| `-Strict` | off | Stops if a check before measuring gives a warning. |
| `-Wait` | off | If another measurement is running (console, panel or another `measure.ps1`), waits until it ends instead of stopping. |
| `-Suite` | `bench` | `server` or `all`: also load time, time to first token and concurrency through `llama-server` (runs `tools/measure.py --suite server`, needs Python). |

What it does with each model:

1. If it is not in the Hugging Face cache, it downloads it first showing the progress bar.
2. It takes the minimum RAM and the model's flags from `models.txt`. `--n-cpu-moe`, `-ctk` and `-ctv` are passed to
   llama-bench; `--no-mmproj` is ignored because llama-bench does not load the image projector.
   In 2-GPU modes it uses the `args_2gpu` column when present (`-` = no flags), and in `2gpu-tensor`
   it removes `-ctk`/`-ctv` because that mode does not support a quantized KV cache.
   Models with `gpus_min = 2` are only measured in 2-GPU modes.
3. It measures once per GPU mode and saves the results in `data/machines/<machine>.json`: one file per machine,
   with its card and one row per context depth (same format as the HP's plus `gpu_mode` and `nvlink`).
   If measured twice, the second one is stored as `run` 2 and the page shows the average. If the flags in `args`
   changed (for example another `--n-cpu-moe`), the page shows only the runs with the most recent flags.
4. The file's card has the CPU, GPU, driver, RAM and its speed, OS and llama.cpp version
   (as text in `chips` and structured in `hardware`), and on 2 GPUs the mode and the link.
   If you edit `name`, `short_name`, `notes` by hand, or any `hardware` field the script does not detect (for example `ram_channels`), they are kept.
5. At the end it runs `tools/build_index.py`, which validates every machine and builds `data/index.json`.
   If you change a file in `data/machines/` by hand, run `python tools/build_index.py` before committing;
   GitHub checks it on every push and pull request (format in `data/schema.json`).

The page has a language selector (Spanish, English, Portuguese, German, French, Hindi and Chinese). If you write a new note,
add its translation to `data/translations.json` (the key is the exact Spanish text); otherwise it is shown in Spanish.

The raw llama-bench JSON files and the logs stay in `results/quick/<date>_<machine>/`.

### With two GPUs

With 2 GPUs, `measure.ps1` measures each model in the modes of section 3:

| Mode | llama-bench flags | Machine in the results |
|---|---|---|
| `1gpu` | `-dev CUDA0` | `9950X3D-96GB-RTX3090` |
| `2gpu-layer` | `-dev CUDA0/CUDA1 -sm layer -ts 1/1` | `9950X3D-96GB-RTX3090-2gpu-layer-NVLink` |
| `2gpu-tensor` | `-dev CUDA0/CUDA1 -sm tensor -ts 1/1` | `9950X3D-96GB-RTX3090-2gpu-tensor-NVLink` |
| `2gpu-row` (optional) | `-dev CUDA0/CUDA1 -sm row -ts 1/1` | `...-2gpu-row-NVLink` |

Each mode is a separate machine, so the page shows them in the selector and the comparison table puts them
side by side with the HP and the single 3090. The end of the name says `-NVLink` or `-PCIe` depending on what is
detected, so to compare with and without NVLink it is enough to run twice (with and without the bridge, as section 3
explains) and the results do not overwrite each other.

The `CUDA0`/`CUDA1` indexes match `nvidia-smi`'s: the script sets `CUDA_DEVICE_ORDER=PCI_BUS_ID`.
In 2-GPU modes it sets `GGML_CUDA_P2P=1`, except with `-NoP2P`.

### Seeing the page

`index.html` reads `data/index.json` and `data/translations.json`, so it has to be opened through a web server
(when opened with a double click, the browser blocks the reads). For example, with uv:

```bat
uv run python -m http.server 8000
```

and open `http://localhost:8000`. With more than one machine there is a selector and the **Comparison between machines**
table, which shows how many times faster each machine is than the first one (the HP).

To publish it, enable GitHub Pages in the repo (`main` branch, root folder). It updates itself on every push to `data/`.

### Collecting results from several PCs: the hub

If you have several PCs at home, at the office or in a lab, one of them can be the **hub**: it serves the page with every
machine and receives the results of the others over the local network. No git or GitHub needed.

On the hub PC:

```bash
python tools/hub.py serve --lan
```

It shows its address (for example `http://192.168.0.14:8000`) and an upload **token**. On the other PCs:

```bash
python tools/measure.py --upload http://192.168.0.14:8000 --token <token>                          # measure and upload
python tools/hub.py upload data/machines/<machine>.json --to http://192.168.0.14:8000 --token <token>   # upload an existing file
```

The page is at that same address, so it can be seen from any device on the network, including a phone.

How it works:
- It stores everything in `data/` (or another folder with `--data`), in the same format as the repo. It can be committed later,
  or each file can be sent with the issue form.
- It validates every upload against the schema. If the machine already exists, it adds only the new measurements, like the GitHub form.
- Without `--lan` it only answers on this PC (`http://127.0.0.1:8000`). With `--lan` it listens on the local network and requires the token
  to upload (generated automatically, or chosen with `--token`). Reading the page does not need a token.
- Other options: `--port 8080`; `measure.py --no-save --upload ...` uploads without writing to the local folder.
- Windows asks the first time whether Python may use the network: allow it for **private networks**.
- It is meant for a trusted network, not to be exposed to the internet.

## 5. Everyday server

`server/` has the same server as the HP: `llama-server` in **router mode**, which puts every model
in a picker in the chat and loads them one at a time.

```bat
server\download-models.bat    :: downloads the models in the list (only once)
server\run.bat                :: starts the server
```

Then open `http://127.0.0.1:8080` and choose the model next to the text box. Other programs
(Continue, AnythingLLM, Aider, Open WebUI) connect to `http://127.0.0.1:8080/v1`.

Changes in `server/models.ini` compared to the HP's:

| Setting | HP (Radeon 780M) | This PC (RTX 3090) |
|---|---|---|
| `device` | `Vulkan1` | `CUDA0` |
| Default context | 16k | 32k |
| gpt-oss-20b and Nemotron Nano 9B v2 | 32k | 64k: they barely use memory for context |
| Qwen3-Coder, GLM-4.7-Flash, Qwen2.5-Coder, OpenCode | 16k | 32k |
| Nemotron 3.5 Lightning | not present (did not fit) | added, whole on the GPU (very tight; `n-cpu-moe = 2` if memory runs out) |

The contexts are estimates. If a model says `out of memory` when loading, lower its `ctx-size`.
Command-line options override `models.ini`, so context and device are only changed there.
The full explanation of each key is in the HP repo's README.

`run.bat` and `download-models.bat` look for llama.cpp in the `LLAMA_DIR` variable, in a `llama.cpp` folder
inside `server\` and in the PATH.

## 6. Preparing the 7800X3D + RTX 3090 PC (Windows 11)

1. **Enable EXPO in the BIOS.** The RAM is a DDR5-6000 C36 kit; if Windows reports 4800 MT/s, the EXPO profile is off
   (a BIOS reset, for example after changing hardware, turns it off again). It changes nothing for models that fit in VRAM,
   but it does for hybrids (`--n-cpu-moe`), such as Nemotron 3.5 Lightning, gpt-oss-120b or qwen3-30b-a3b-q8.
   Enable it before measuring and keep the same `-Machine` afterwards, or measure before and after with different names to see the difference.
2. **llama.cpp with CUDA** (section 1). The folder must contain `llama-server.exe` and `llama-bench.exe`.
3. **Python 3.8+** for `measure.py` (section 1) and, optionally, **uv** to serve the page.
4. Download the models with `server\download-models.bat` (about 135 GB with Nemotron Lightning).
5. Measure with `python tools/measure.py` or `measure.bat` and open the page (section 4).
   Time to first token, VRAM and power draw are kept as ideas in `docs/ideas.md`.
