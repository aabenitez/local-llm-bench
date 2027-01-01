# Local LLM Bench: speed of local LLMs on any PC

**English** | [Español](README.es.md)

A kit to measure the real speed of language models running on your own PC with **llama.cpp**.
It saves the results in an open format, one file per machine, and generates **analytical and comparison charts**.
It started with one or two **NVIDIA RTX 3090 (24 GB)**, with or without **NVLink**, **AMD Ryzen X3D** processors
and an HP mini PC with a **Radeon 780M** iGPU; the goal is to compare many hardware configurations and operating systems.

> **Authors:** project by **Alcides A. Benitez** together with **Claude Pro (Opus 5.5, medium effort)** by Anthropic.
> **Date:** October 23, 2026.
>
> The detailed guide is in [GUIDE.md](GUIDE.md) (also [in Spanish](GUIDE.es.md)).
> The results page has a language selector (English, Spanish, Portuguese, German, French, Hindi and Chinese).

---

## What it looks like

The results page is live at [localllmbench.io](https://localllmbench.io) and on [GitHub Pages](https://aabenitez.github.io/local-llm-bench/).

![Results page: hardware of the selected machine and comparison between two machines, in tokens per second](docs/img/overview-en.png)

![Charts of generation and prompt reading speed as the context grows, one line per model](docs/img/charts-en.png)

| Which model should I use? | Answer quality | Control panel (runs on your PC) |
|---|---|---|
| <a href="docs/img/guide-en.png"><img src="docs/img/guide-en.png" alt="Which model should I use?" width="250"></a> | <a href="docs/img/quality-en.png"><img src="docs/img/quality-en.png" alt="Answer quality" width="250"></a> | <a href="docs/img/panel-en.png"><img src="docs/img/panel-en.png" alt="Control panel (runs on your PC)" width="250"></a> |

**To add your PC** on Windows, one file is enough: [LocalLLMBench.bat](https://localllmbench.io/download/LocalLLMBench.bat). The steps, also
for Linux and macOS, are at [localllmbench.io/#join](https://localllmbench.io/#join).

Click an image to enlarge it. Screenshots from December 31, 2026, with real measurements; the site may have newer ones.

## Goal

Answer questions like these with measured data, not estimates:

- Which models fit in 24 GB (or 48 GB) of VRAM, and how fast do they respond?
- How much does each model slow down as the conversation builds up context (4K, 16K tokens)?
- Is a large quantized model better than a small one with more precision?
- How much do the CPU (7800X3D vs. 9950X3D) and DDR5 RAM matter for models that don't fully fit on the GPU?
- How much does a second RTX 3090 add? And how much does an **NVLink** bridge contribute?

## Project basis

- Measurements use [**llama.cpp**](https://github.com/ggml-org/llama.cpp)'s `llama-bench`, which downloads GGUF models directly from Hugging Face.
- The first version also measured through `llama-server` with [**llama-benchy**](https://github.com/eugr/llama-benchy)
  (time to first token, concurrency, power draw). Those features and their charts are kept as ideas in [docs/ideas.md](docs/ideas.md).
- The multi-GPU setup (`-sm layer`, `-sm tensor`, `GGML_CUDA_P2P`) follows the
  [official llama.cpp multi-GPU guide](https://github.com/ggml-org/llama.cpp/blob/master/docs/multi-gpu.md).

## Continuation of the HP 805 G9 project

This repo also continues the tests from
[llm-local-hp-805-g9](https://github.com/aabenitez/llm-local-hp-805-g9), which were run on an HP Elite SFF 805 G9
with the Radeon 780M iGPU. The following was brought over:

- **The same models**, with the same repos and quantizations: they are at the end of `models.txt`.
- **The HP measurements**, now in `data/machines/HP-805G9-780M.json`.
- **The same measurement**: `tools/measure.py` repeats on every machine the exact command used on the HP
  (`llama-bench -fa on -p 512 -n 128 -d 0,4096,16384`) and saves the results in the same format.
  That way the numbers from both machines can be compared.
- **`index.html`**, the HP chart page, now with a machine selector, a comparison table and a language selector.
  It works with GitHub Pages.
- **`server/`**, the everyday server in router mode (`models.ini` + `run.bat`), adapted to CUDA and 24 GB of VRAM.

## Compatibility

| Component | Supported |
|---|---|
| **Operating system** | Windows, Linux and macOS (`measure.py`) |
| **GPU** | Any GPU supported by llama.cpp (CUDA, ROCm, Vulkan, Metal, SYCL) or CPU only. 1 or 2 GPUs; with NVIDIA, with or without NVLink. |
| **CPU** | Any. Tested on AMD Ryzen 7 7800X3D and Ryzen 7 8700G. |
| **RAM** | Models that need more RAM than the machine has are skipped automatically. |
| **Software requirements** | llama.cpp (`llama-bench`, and `llama-server` for the everyday server) and Python 3.8+ |

## Contents

| File | Description |
|---|---|
| `models.txt` | Editable list of models, context, minimum RAM and per-model flags |
| `tools/measure.py` | **Cross-platform quick measurement** (Windows, Linux, macOS; CUDA, ROCm, Vulkan, Metal, SYCL or CPU only) with `llama-bench`, comparable across all machines |
| `data/machines/<machine>.json` | One file per machine: its card (hardware, command used, notes) and all its measurements |
| `data/schema.json` | Data format (JSON Schema), versioned |
| `data/index.json` | All machines in a single file, read by the page. Generated, do not edit by hand |
| `data/translations.json` | Translations of the machine-card notes and chips into English, Portuguese, German, French, Hindi and Chinese |
| `tools/build_index.py` | Validates `data/machines/` and builds `data/index.json` (also runs on GitHub on every push and pull request) |
| `tools/panel.py` / `panel.bat` | **Control panel in the browser**: pick the models (with suggestions for your hardware), start the measurement and follow it live |
| `LocalLLMBench.bat` / `tools/start.py` | **A single file for Windows**: gets a portable Python if missing, this kit and the right llama.cpp for the PC (SHA256 checked), and opens the panel |
| `tools/runlock.py` | Only one measurement at a time: the lock shared by `measure.py` and the panel |
| `tools/gguf_meta.py` | Reads a model's trained context from its GGUF file (for `--suite long`) |
| `tools/machine_uid.py` | This PC's random id (`~/.local-llm-bench/machine_id`), which tells apart machines with the same hardware |
| `tools/publish.py` | Publishes a run on the public results server, after showing what is sent and asking |
| `tools/moe_tune.py` | Finds the best `--n-cpu-moe` for hybrid MoE models on each machine (`measure.py --tune-moe`) |
| `tools/checks.py` | Machine checks before measuring: RAM speed (EXPO/XMP), power plan, busy CPU, other LLM programs, GPU temperature, VRAM in use, power limit and PCIe link (NVIDIA; on Linux also AMD via `amdgpu`: temperature, memory in use and GPU use) |
| `tools/hw_detail.py` | Extra hardware details for the machine card (cores, L3 cache, RAM type, GPU power limit, PCIe link, memory bus). `--update` adds them to a machine already measured |
| `tools/quality.py` | Answer quality per model and quantization (HellaSwag, Winogrande, MMLU, ARC, perplexity) with `llama-perplexity`, saved in `data/quality.json` |
| `tools/mmlu_pro.py` | MMLU-Pro with written answers through `llama-server`: optional and very long (hours per model; the full set, days) |
| `tools/hub.py` | Local results hub: one PC serves the page and receives results from the other PCs on your network, without git |
| `tools/machine_from_issue.py` | Turns an "Add my machine" issue into a machine file and a pull request (used by a GitHub Action) |
| `tools/test_*.py` | Tests for the tools, with sample outputs from every backend (run on GitHub on Linux and Windows) |
| `CONTRIBUTING.md` | How to share results and contribute |
| `THIRD_PARTY_NOTICES.md` | License of the model makers' logos and trademark notice |
| `LICENSE` / `LICENSE-DATA` | Licenses: MIT for the code, CC BY 4.0 for the data |
| `index.html` | Page with tables and charts from `data/` (GitHub Pages) |
| `server/` | Everyday server with every model and a model picker in the chat (`models.ini`, `run.bat`, `download-models.bat` and their `.sh` versions) |
| `GUIDE.md` / `GUIDE.es.md` | Detailed guide (English / Spanish): installation, usage, options and NVLink |
| `docs/ideas.md` | Features and charts to explore later (time to first token, concurrency, VRAM, power draw…) |

## Usage

All commands run from the repo folder. The tools only need **Python 3.8+** (no extra packages) and
**llama.cpp** with `llama-bench` in the `PATH` (or pass its path with `--bench`).

### 1. Measure your machine: `tools/measure.py`

Works on Windows, Linux and macOS, with any llama.cpp backend (CUDA, ROCm, Vulkan, Metal, SYCL) or CPU only.

```bash
python tools/measure.py --list                            # detected GPUs, machine id and models; measures nothing
python tools/measure.py                                   # the 11 HP models on the first GPU
python tools/measure.py --only gpt-oss-20b,lfm2.5-8b-q4   # only those models (names from models.txt)
python tools/measure.py --all                             # the whole models.txt list
python tools/measure.py --device Vulkan1                  # another GPU (names shown by --list)
python tools/measure.py --device none                     # CPU only
python tools/measure.py --modes "1gpu 2gpu-layer"         # with 2 GPUs
```

The first run of each model downloads it from Hugging Face. Results are saved in `data/machines/<machine>.json`
and `data/index.json` is rebuilt automatically.

| Option | Default | What it does |
|---|---|---|
| `--list` | | Shows GPUs, machine id and models, then exits without measuring |
| `--only a,b` | the HP models | Measures only those models (first column of `models.txt`) |
| `--all` | | Measures every model in `models.txt` |
| `--device X` | first GPU | GPU for the `1gpu` mode, e.g. `CUDA0`, `Vulkan1`, `MTL0`, or `none` for CPU only |
| `--modes "..."` | depends on the GPUs | `1gpu`, `2gpu-layer`, `2gpu-tensor`, `2gpu-row` (2-GPU modes need 2 GPUs of the same backend) |
| `--machine ID` | `CPU-RAM-GPU` | Machine id, e.g. `7800X3D-32GB-RTX3090` (also the file name) |
| `--nvlink auto\|yes\|no` | `auto` | Forces the NVLink state if detection fails (NVIDIA, 2 GPUs) |
| `--no-p2p` | | Does not set `GGML_CUDA_P2P=1` in 2-GPU modes |
| `--no-telemetry` | | Does not sample peak VRAM, power and temperature: with `nvidia-smi` (NVIDIA) or, on Linux, from the `amdgpu` driver's sensors in sysfs (AMD, iGPUs like the Radeon 780M included, with Vulkan or ROCm) |
| `--no-live` | | Does not show the live status line (time, temperature, power, GPU use on AMD, VRAM and phase, updated every second). It reuses the telemetry samples; in tests its effect was within run-to-run noise |
| `--tune-moe` | | For hybrid MoE models (`--n-cpu-moe` in `models.txt`), first finds the lowest `--n-cpu-moe` that fits in VRAM on this machine, with short probes at the longest context, and measures with it. With `--suite long`, one value per context |
| `--light` | | Light profile, for PCs with no graphics card: Qwen2.5-1.5B (1 GB) and, with 16 GB of RAM or more, LFM2.5-8B (4.8 GB), unless `--only` asks for others, and no 16k context |
| `--wait` | | If another measurement is running (console or panel), waits until it ends. Without it, it stops with a message saying which one is running |
| `--events` | | Also prints machine-readable progress lines (`@@{json}`): what `tools/panel.py` reads |
| `--no-checks` | | Skips the machine checks before measuring (`tools/checks.py`: RAM speed, power plan, busy CPU, other LLM programs, GPU temperature, VRAM in use, power limit, PCIe link). They only warn, and are saved in `checks.json` in the run folder |
| `--strict` | | Stops if a check before measuring gives a warning |
| `--suite bench\|server\|all\|long\|kv\|spec` | `bench` | `server` measures through `llama-server`: load time, time to first token (512, 4k and 16k tokens) and 1, 2, 4 and 8 users at once. `all` runs both. `long` measures with 32k, 64k and 128k of context, up to each model's trained context, with a q8_0 KV cache where f16 does not fit. `kv` measures each model with the KV cache in f16, q8_0 and q4_0, with an empty context and with 32k. `spec` measures speculative decoding through `llama-server`: without it, with n-gram lookup and with a small draft model |
| `--mmlu-pro [sample\|full]` | off | After measuring the speed, also tests the answers with MMLU-Pro (section 8). Exhaustive: `sample` asks 500 questions (one to three hours per model on an RTX 3090), `full` all 12,032 (one to three days per model). If interrupted, it continues where it left off |
| `--server PATH` | next to `llama-bench` | Path to `llama-server` (also `LLAMA_SERVER`) |
| `--no-save` | | Measures without touching `data/` |
| `--upload URL` | | When done, sends the results to a local hub (see section 3) |
| `--token T` | | Hub token, needed with `--upload` when the hub runs with `--lan` |
| `--results-server URL` | `LLM_BENCH_SERVER` | Public results server (section 10; by default https://localllmbench.io, `off` turns it off). At the end of a saved run it shows what would be sent and asks whether to publish it (`[y/N]`, no by default) |
| `--publish` / `--no-publish` | | Publish on `--results-server` without asking / never ask |
| `--bench PATH` | searched | Path to `llama-bench` (also `LLAMA_BENCH` or `LLAMA_DIR`) |
| `--models FILE` | `models.txt` | Alternative model list |
| `--data DIR` | `data/` | Alternative data folder |
| `--fa`, `--depth`, `--pp`, `--tg`, `--reps` | `on`, `0,4096,16384`, `512`, `128`, `3` with an empty context and `1` with 4k and 16k (`--suite long`: `1`; `kv`: `3`) | Benchmark parameters. **Keep the defaults** so results stay comparable |

### 2. See the results page

`index.html` reads `data/index.json`, so it has to be opened through a web server (a double click is blocked by the browser):

```bash
python -m http.server 8000        # then open http://localhost:8000
```

The published version is at <https://aabenitez.github.io/local-llm-bench/> and updates itself after every merge.

### 3. Collect results from several PCs: `tools/hub.py`

One PC acts as the **hub**: it serves the page and receives the results of the other PCs on the local network.

```bash
python tools/hub.py serve                 # only this PC: http://127.0.0.1:8000
python tools/hub.py serve --lan           # whole local network: prints its address and a token
```

On the other PCs:

```bash
python tools/measure.py --upload http://192.168.0.14:8000 --token <token>                        # measure and upload
python tools/hub.py upload data/machines/<machine>.json --to http://192.168.0.14:8000 --token <token>   # upload an existing file
```

| `serve` option | Default | What it does |
|---|---|---|
| `--lan` | off | Listens on the local network and requires a token to upload (generated if not given) |
| `--token T` | | Chooses the token instead of generating one |
| `--port N` | `8000` | Port |
| `--data DIR` | `data/` | Where results are stored, in the same format as the repo |

The hub validates every upload against the schema, adds only new measurements and never exposes other repo files.
API: `GET /api/status`, `GET /api/machines`, `POST /api/machines` (body: a machine file; header `X-Token`).
It is meant for a trusted local network, not for the internet. On Windows, allow Python on **private networks** when asked.

### 4. Validate the data: `tools/build_index.py`

```bash
python tools/build_index.py            # validates data/machines/ and rebuilds data/index.json
python tools/build_index.py --check    # only checks (what GitHub runs on every push and pull request)
python tools/build_index.py --format   # also rewrites each machine file in the canonical format
python tools/build_index.py --migrate  # converts machine files from format v1 to v2
```

Run it after editing a machine file by hand. With the `jsonschema` package installed it validates against the full
`data/schema.json`; without it, it runs the basic checks.

The data format is at version 2, with English keys (`schema_version`, `machine`, `measurements`, `name`, `notes`…).
Version 1 used the same structure with Spanish keys (`version_esquema`, `equipo`, `mediciones`, `nombre`, `notas`…).
Files in v1 are still accepted: `measure.py`, the hub and the GitHub form convert them on their own,
and `--migrate` converts the ones in `data/machines/`.

### 5. Everyday server: `server/`

`llama-server` in router mode, with every model of `server/models.ini` in a picker inside the chat:

```bat
server\download-models.bat      :: optional: downloads the models in advance
server\run.bat                  :: chat at http://127.0.0.1:8080
```

On Linux or macOS use `server/download-models.sh` and `server/run.sh`.

### 6. Two GPUs and NVLink

With two GPUs of the same backend, `measure.py` measures each model in the `1gpu`, `2gpu-layer`
and (CUDA only) `2gpu-tensor` modes, and each mode is saved as a separate machine ending in `-NVLink` or `-PCIe`.
To compare with and without NVLink, run twice: with the bridge and without it. The step-by-step is in section 3 of
[GUIDE.md](GUIDE.md).

### 7. Tests

```bash
python -m unittest discover -s tools -v
```

They use sample outputs from every backend, so they run without a GPU. GitHub runs them on Linux and Windows.

### 8. Answer quality: `tools/quality.py`

Speed depends on the machine; answer quality depends only on the model and its quantization. `tools/quality.py`
measures it once per quantization with llama.cpp's `llama-perplexity` and saves it in `data/quality.json`:

```bash
python tools/quality.py --list                     # downloaded models and what is already measured
python tools/quality.py --only qwen2.5-coder-7b-q4 # one model
python tools/quality.py                            # every downloaded model not measured yet
python tools/quality.py --tests mmlu,arc --force   # measure again
```

| Test | What it measures | Size |
|---|---|---|
| HellaSwag | Common sense: how a situation continues | 400 fixed tasks |
| Winogrande | What an ambiguous pronoun refers to | 1267 tasks |
| MMLU | General knowledge in 57 subjects (validation set) | 1548 questions |
| ARC-Challenge | Hard science questions | 299 questions |
| Perplexity | wikitext-2, lower is better; only comparable between quantizations of the same model | 144 chunks of 512 tokens |

The test files (about 13.5 MB) are downloaded the first time to `results/datasets/` and checked with SHA256.
These are multiple-choice tests scored with the model's probabilities, designed for base models: for instruct or
thinking models they are a general indicator, and they are most useful to compare quantizations of the same model.
If llama.cpp cannot run a test with a model's architecture yet (as with Qwen4-35B-A3B), it is noted without a score and the page says
why; with a newer llama.cpp, `--force` tries it again.
The page shows them in **Answer quality**, with a **speed vs. quality** chart for the selected machine that marks
the frontier: the models that no other beats in both at once. A 7B model takes about 2 minutes on an RTX 3090.

**MMLU-Pro (optional, very long): `tools/mmlu_pro.py`.** The tests above do not let the model reason. This one does:
the model gets each question in its chat format through `llama-server`, reasons (up to 4096 tokens) and writes its
answer; the chosen letter is then checked. The questions, from 14 subjects, have up to ten options. **It is an
exhaustive test**: on an RTX 3090, the sample of 500 questions takes one to three hours per model, and the full set (12,032) one to
three days per model, so with several models it can take days or weeks. It takes longer if the model does not fit in VRAM.

```bash
python tools/measure.py --only sage-a1.5-iq4 --mmlu-pro        # after measuring the speed: 500 questions
python tools/measure.py --only sage-a1.5-iq4 --mmlu-pro full   # all of them: it can take days
python tools/mmlu_pro.py --only sage-a1.5-iq4                  # only MMLU-Pro
python tools/mmlu_pro.py --compare                             # what is measured, and model vs. model
```

It is also an option in the panel. If it is interrupted, running it again continues where it left off (the answers stay
in `results/mmlu_pro/`). The questions (9 MB, [MIT license](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro)) are
downloaded once. The sample is always the same, so models can be compared; its margin is about ±4 points. The score goes to
`data/quality.json` when the model is finished, and the page shows it in its own section and in a column next to MMLU, which
appear only when there is something measured. It is not the maker's published score, nor comparable with it.

**Published scores.** `data/published.json` holds what each maker reports for its own model at full precision
(MMLU-Pro, GPQA, LiveCodeBench, AIME, IFEval, SWE-bench Verified), with the benchmark name exactly as published, the
mode (with or without reasoning) and the link to the source. They are not measured here: the page shows them in their
own table, **Scores published by the makers**, as context. To add one, copy a row, keep only numbers that the maker
publishes for that same model (not for its base model), and run `python tools/build_index.py`, which validates it.

### 9. Control panel in the browser: `tools/panel.py`

A local web page to measure without the console: it shows the machine and the checks before measuring, lists the
models of `models.txt` with their size, where they run (all in VRAM, VRAM + RAM, or they do not fit), whether they are
already downloaded and the last result on this machine, and suggests which ones to measure.

```bash
python tools/panel.py              # opens http://127.0.0.1:8770 (on Windows also: panel.bat)
```

- **Suggested models**: the reference models (the ones measured on the HP and on every machine, so they compare) that
  fit entirely in the GPU's VRAM with room for 16k of context, and that the RAM and number of GPUs allow. With no GPU,
  the small ones. The buttons pick the suggested ones, the downloaded ones or all that fit; you can add or remove any.
- Before starting it shows the estimated time and, if some model is not downloaded, asks for confirmation with the
  list and the size to download.
- While it measures: model and phase, time, temperature, power and VRAM every second, and the results as they come
  out, compared with the previous run of the same model. **Stop** cuts the measurement (and llama-bench/llama-server).
- It runs `tools/measure.py --events` with the selected models, so it saves the same files and the same way.
- Optionally tunes `--n-cpu-moe` for this machine before measuring hybrid MoE models (`--tune-moe`).
- **Add MMLU-Pro**: adds the exhaustive quality test (section 8) at the end of the measurement. It warns that it can take days, shows the
  estimated time and asks for confirmation; you can stop it and continue another day.
- **Quick test**: up to 3 small models already downloaded, llama-bench only and not saved. A couple of
  minutes to compare drivers or llama.cpp versions with the "vs. previous" column.
- **Share on GitHub**: when a saved run ends, it opens the [Add my machine](https://github.com/aabenitez/local-llm-bench/issues/new?template=new-machine.yml)
  form with `<machine>.share.json` already filled in (or copied to the clipboard if it is too long for the address).
- **Publish on the server** (https://localllmbench.io by default, see section 10): after a saved run, shows what would be sent and
  publishes it only if you confirm; then it links the run and the history of the PC.
- If another measurement is running (from the console), it says which one and offers to **wait** until it ends (it starts on its own) or to **stop** it.
- It only listens on 127.0.0.1 and does not accept requests from other pages.

### 10. Public results server (in progress)

A results server, run separately on a VPS, where each upload is a **run** with a short id assigned by the server
(`/r/a7Kx92Qe`), each PC has its history (`/m/<uid>`) and each graphics card or processor has a page with everything
measured on it (`/gpu/nvidia-geforce-rtx-3090`, `/cpu/<name>`); this same page shows them all. Publishing is always
**optional**: nothing is sent unless you choose to.

```bash
python tools/measure.py                     # at the end: shows what is sent and asks [y/N]
python tools/publish.py results/quick/<run>/<machine>.share.json      # an older run
python tools/panel.py                       # "Publish on the server" button after a saved run (with confirmation)
python tools/measure.py --results-server https://bench.example.org    # another server
```

**Which model should I use?** ([`/?pick`](https://localllmbench.io/?pick), also on [GitHub Pages](https://aabenitez.github.io/local-llm-bench/?pick)):
pick your card or its VRAM and it shows which models fit with 16k of context, with their measured speed and quality. A model fits if
the VRAM it used leaves 1 GiB free, or if it was already measured on that card. Quality is the average of HellaSwag, Winogrande,
MMLU and ARC-C; ties within the margin of error go to the fastest. For the best balance, doubling the speed is worth 5 points of
quality. For a card with no measurements, the speeds of the most measured one are shown as a reference, and labeled so.

**Side-by-side comparison** ([`/?vs=`](https://localllmbench.io/?vs=), also on [GitHub Pages](https://aabenitez.github.io/local-llm-bench/?vs=)):
pick two cards or two machines and it shows how many times faster one is than the other, with a per-model breakdown of generation, prompt
reading, efficiency, power and VRAM. Only models measured on both with the same quantization count; the summary is the geometric mean,
and a difference below 3 % is a tie. The address keeps the comparison, so it can be shared.

**Home page.** It opens on the PC with the most models measured (on a tie, the oldest), so a new upload does not change it. The buttons
choose between that one and the 5 latest different PCs, with a link to see them all. **Latest runs** (only on the server) lists the 10
newest, even if they are from the same PC. **Comparison between graphics cards** has one column per card, with the median of
the PCs that have it, instead of one per PC. PCs with the same name are told apart by the first 4 characters of their uid.

**Statistics by card** (only on the server): each card's page shows how all the uploaded runs are distributed, and each run's or PC's page
shows where yours stands ("performs at 97 % of a typical RTX 3090"). Each speed is divided by the median of that card with the same
model, so runs with different models can be compared. Every upload counts, even several from the same PC; the low, typical and high
values (percentiles 5, 50 and 95) appear from 5 runs on. The [ranking](https://localllmbench.io/machines) shows the median of each card
first.

**CSV.** Every table on the page has a **Download CSV** link, ready for a spreadsheet: numbers come without units or thousands separators,
and with the decimal separator of the chosen language.

The default server is **https://localllmbench.io** (see the [PC ranking](https://localllmbench.io/machines)); another
address goes in `--results-server` / `--server` or in the `LLM_BENCH_SERVER` variable, and `LLM_BENCH_SERVER=off` turns the
offer off. Without an
interactive console (scripts, the panel) `measure.py` does not ask and does not publish: it prints the
`publish.py` command instead. `--publish` publishes without asking, `--no-publish` never asks.

- **No accounts:** the first upload of a PC (its random `uid`, see `tools/machine_uid.py`) receives a secret token,
  kept in `~/.local-llm-bench/tokens.json` (one per server); later uploads of that uid must bring it, so nobody else can
  post as that PC. Back it up together with `machine_id`.
- **What is stored:** the machine card (hardware, OS, llama.cpp version), the PC's random uid, the measurements and the
  upload date. Of the token, only its hash.
- **What is not stored:** IP addresses, user names, serial numbers or access logs.
- **API** (the uploads use the same format and validation as the issue form, `data/schema.json`):
  `POST /api/runs` (a machine document with `machine.uid`; `Authorization: Bearer <token>` from the second upload on;
  answers the run id and its address), `GET /api/runs/<id>`, `GET /api/machines/<uid>`, `GET /api/runs?limit=N` and
  `GET /data/index.json` (every visible run, in the format of `data/index.json`).

## Adding a machine

1. Run `python tools/measure.py` on your PC. It creates or updates `data/machines/<machine>.json` and regenerates `data/index.json`.
   The machine id (e.g. `7800X3D-32GB-RTX3090`) describes the hardware, so two PCs can share it. The first run creates a random
   **uid** for the PC in `~/.local-llm-bench/machine_id` (it says nothing about the hardware or about you) and saves it in the
   card. If `data/machines/<machine>.json` already belongs to another uid, your results go to `<machine>-<6 characters of your uid>`;
   the issue bot and the hub do the same. Back that file up if you reinstall, so new runs keep adding to the same machine.
2. Check the page locally (see [Usage, section 2](#2-see-the-results-page)).
3. Share it:
   - **Without git:** paste `<machine>.share.json` in the [Add my machine](https://github.com/aabenitez/local-llm-bench/issues/new?template=new-machine.yml) form.
     `measure.py` and the panel (**Share on GitHub** button) write it for each run in `results/quick/<date>_<machine>/` and print its path: it has
     only that run's measurements, so it fits in an issue (GitHub allows 65,536 characters). A bot validates it and opens the pull request.
   - **With git:** open a pull request with those two files. GitHub validates the data against `data/schema.json`.
   - **Only on your network:** upload it to a local hub with `--upload` (see [Usage, section 3](#3-collect-results-from-several-pcs-toolshubpy)).

Details in [CONTRIBUTING.md](CONTRIBUTING.md).

`measure.py` detects the GPUs with `llama-bench --list-devices`, so it doesn't depend on vendor tools.
On Linux, RAM speed needs `dmidecode` with root permissions; without it, the speed is left blank and can be added by hand
to `hardware.ram_mts` in the machine file (it is kept on later runs).

The card also saves CPU cores, threads and L3 cache, RAM type and modules, and for each NVIDIA card its power limit, PCIe
link and memory bus width (AMD on Linux: only the power limit). What the system does not report is left out, and no serial numbers are
read. To add them to a PC you already measured, without measuring again:

```
python tools/hw_detail.py --update data/machines/<machine>.json
python tools/build_index.py
```

## What it measures and generates

Each model is measured with `llama-bench` and the same parameters on every machine
(`-fa on -p 512 -n 128 -d 0,4096,16384`), so the numbers can be compared:

- **Generation (tg, tokens/s):** how fast the model writes.
- **Prompt reading (pp, tokens/s):** how fast it processes the input.
- Both with **0, 4K and 16K tokens of prior context**, to see how much each model slows down in long conversations.
- Mean of the repetitions: 3 with an empty context and 1 with 4k and 16k (5 everywhere until December 2026). With context, the first one is
  already within 4 % of the average of 5 in 9 out of 10 cases, and each one fills it again; with an empty context, reading the prompt takes
  a fraction of a second and varies much more. `--reps N` uses the same number everywhere, and each row keeps its own in `reps`.
- The machine card: CPU, GPUs, RAM and its speed, operating system, backend, driver and llama.cpp version.

Results go to `data/machines/<machine>.json` and the page ([`index.html`](index.html)) shows them as tables, charts
and a comparison between machines. The raw llama-bench output and logs stay in `results/quick/<date>_<machine>/`.

Time to first token, concurrency, VRAM, power draw and other charts used by other benchmarks are listed in
[docs/ideas.md](docs/ideas.md) as features to explore.

## Supported models (default list)

All of them are GGUF files that llama.cpp downloads from Hugging Face. You can add or remove models, or change the quantization, in `models.txt`.

| Model | Quantization | Approx. VRAM | Requirement |
|---|---|---|---|
| Qwen3 8B | Q4_K_M and Q8_0 | 6–10 GB | 1 GPU |
| Llama 3.1 8B Instruct | Q4_K_M | ~6 GB | 1 GPU |
| Qwen3 14B | Q4_K_M | ~10 GB | 1 GPU |
| gpt-oss-20b | MXFP4 (native) | ~13 GB | 1 GPU |
| Mistral Small 3.2 24B Instruct | Q4_K_M | ~16 GB | 1 GPU |
| Gemma 3 27B IT | Q4_K_M | ~20 GB | 1 GPU (q8_0 KV cache) |
| Qwen3 32B | Q4_K_M | ~23 GB | 1 GPU (q8_0 KV cache) |
| Qwen3 30B-A3B Instruct 2507 (MoE) | Q4_K_M | ~20 GB | 1 GPU |
| Qwen3-Coder 30B-A3B Instruct (MoE) | Q4_K_M | ~20 GB | 1 GPU |
| Qwen3 30B-A3B Instruct 2507 (MoE) | Q8_0 | ~33 GB | Hybrid GPU+CPU with 1 GPU; fully on GPU with 2 GPUs |
| gpt-oss-120b (MoE) | MXFP4 (native) | ~65 GB | Hybrid GPU+CPU, 64 GB of RAM |
| Llama 3.3 70B Instruct | IQ4_XS | ~38 GB | 2 GPUs |
| Qwen3 32B | Q8_0 | ~35 GB | 2 GPUs |
| Gemma 3 27B IT | Q8_0 | ~29 GB | 2 GPUs |
| GLM-4.5-Air (MoE) | Q4_K_M | ~73 GB | 2 GPUs + CPU, 64 GB of RAM |

Models carried over from the HP 805 G9 (file size measured on the HP):

| Model | Quantization | File | Requirement |
|---|---|---|---|
| LFM2.5-8B-A1B (MoE) | Q4_K_M | 4.8 GiB | 1 GPU |
| Qwen2.5-Coder 7B Instruct | Q4_K_M | 4.4 GiB | 1 GPU |
| Nemotron Nano 9B v2 | Q4_K_M | 6.1 GiB | 1 GPU |
| Nemotron-9B-OpenCode | Q4_K_M | ~5.7 GB | 1 GPU |
| Gemma 4 E4B IT | Q4_K_M | 4.62 GiB | 1 GPU |
| Gemma 4 26B A4B IT (MoE) | UD-Q4_K_M | 15.8 GiB | 1 GPU |
| GLM-4.7-Flash (MoE) | UD-Q4_K_XL | 16.3 GiB | 1 GPU |
| Qwen3.6-35B-A3B (MoE) | IQ4_XS | 17.6 GiB | 1 GPU |
| Nemotron 3.5 Lightning 30B A3B (MoE) | UD-Q4_K_M | 23.5 GiB | 1 GPU, very tight (peak 24,223 of 24,576 MiB at 32k); use `--n-cpu-moe 2` if memory runs out |

gpt-oss-20b and Qwen3-Coder 30B-A3B were also used on the HP; they are in the table above.

Recommended models (December 2026), chosen for their score in the Artificial Analysis Intelligence Index.
All three are reasoning models, from official repos:

| Model | Quantization | File | Requirement |
|---|---|---|---|
| Apriel 1.6 15B Thinker (ServiceNow) | Q4_K_M | 8.2 GiB | 1 GPU |
| Nemotron 3 Nano 30B A3B (NVIDIA, MoE) | Q4_K_M | 20.9 GiB | 1 GPU |
| Qwen3-VL 32B Thinking (Alibaba) | Q4_K_M | 18.4 GiB | 1 GPU, tight at 16k context |

"Hybrid" models (`--n-cpu-moe`) keep part of the MoE experts on the CPU and system RAM.
They are the ones that show differences between processors and memory configurations.

## Notes

- The first run downloads the models: about 250 GB with the full list. The load time of that run includes the download.
- llama.cpp's `2gpu-tensor` mode is experimental: it does not support many MoE models or a quantized KV cache.
- The `--n-cpu-moe` values are estimates for a 24 GB GPU. `measure.py --tune-moe` finds the best one for each machine.

## License

- **Code** (scripts, tools, page): [MIT](LICENSE).
- **Data** (`data/`): [CC BY 4.0](LICENSE-DATA). You can reuse it for any purpose, including commercially,
  as long as you credit *Local LLM Bench (https://github.com/aabenitez/local-llm-bench), by Alcides A. Benitez and contributors*.
- Contributions are accepted under the same terms: code under MIT, measurements under CC BY 4.0.
- llama.cpp and each model keep their own licenses.
