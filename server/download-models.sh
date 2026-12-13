#!/usr/bin/env bash
# Downloads every model in the list to the cache, one after another, showing
# the progress bar. Models already downloaded are skipped.
# It uses llama.cpp to download, so they end up in the same cache and with the
# same names the server uses (run.sh / models.ini).
#
# Usage: ./download-models.sh
#        ./download-models.sh user/repo:QUANT [other/repo:QUANT ...]   # only those

set -uo pipefail

LLAMA_DIR="${LLAMA_DIR:-$HOME/llama.cpp}"
CACHE="${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}"

# --- Model list: add or comment out lines as you like ----------------------
MODELOS=(
  "LiquidAI/LFM2.5-8B-A1B-GGUF:Q4_K_M"
  "ggml-org/gpt-oss-20b-GGUF:MXFP4"
  "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:Q4_K_M"
  "mradermacher/Qwen3.6-35B-A3B-GGUF:IQ4_XS"
  "unsloth/GLM-4.7-Flash-GGUF:Q4_K_XL"
  "unsloth/gemma-4-26B-A4B-it-GGUF:Q4_K_M"
  "bartowski/Qwen2.5-Coder-7B-Instruct-GGUF:Q4_K_M"
  "bartowski/nvidia_NVIDIA-Nemotron-Nano-9B-v2-GGUF:Q4_K_M"
  "mradermacher/Nemotron-9B-OpenCode-GGUF:Q4_K_M"
  "unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF:UD-Q4_K_M"
  # "unsloth/gemma-4-e4b-it-GGUF:Q4_K_M"
)
# --------------------------------------------------------------------------

[ "$#" -gt 0 ] && MODELOS=("$@")

BENCH="$LLAMA_DIR/build/bin/llama-bench"
if [ ! -x "$BENCH" ]; then
  echo "Error: $BENCH not found (did you build llama.cpp?)"
  exit 1
fi

# Already in the cache? Looks for a complete .gguf of that quantization.
ya_descargado() {
  local repo="$1" quant="$2"
  local dir="$CACHE/models--${repo//\//--}"
  [ -d "$dir" ] || return 1
  # an unfinished download leaves .incomplete files
  if find "$dir" -name "*.incomplete" 2>/dev/null | grep -q .; then return 1; fi
  find -L "$dir/snapshots" -iname "*${quant}*.gguf" ! -iname "mmproj*" 2>/dev/null | grep -q .
}

echo "Cache: $CACHE"
echo "Free space: $(df -h --output=avail "$HOME" | tail -1 | tr -d ' ')"
echo

total=${#MODELOS[@]}
i=0
bajados=(); salteados=(); fallidos=()

for m in "${MODELOS[@]}"; do
  i=$((i + 1))
  repo="${m%%:*}"
  quant="${m#*:}"
  [ "$quant" = "$m" ] && quant="Q4_K_M"

  echo "=== [$i/$total] $m ==="
  if ya_descargado "$repo" "$quant"; then
    echo "    already in the cache, skipped."
    salteados+=("$m")
    echo
    continue
  fi

  # Minimal CPU run: downloads the model (with progress bar) and checks that
  # it loads. Do not redirect the output: the bar only shows in the terminal.
  if "$BENCH" -hf "$m" -ngl 0 -p 16 -n 0 -r 1 --no-warmup; then
    bajados+=("$m")
  else
    echo "    download or load FAILED for $m"
    fallidos+=("$m")
  fi
  echo
done

echo "================ Summary ================"
echo "Downloaded now    : ${#bajados[@]}"
for m in "${bajados[@]:-}"; do [ -n "$m" ] && echo "   + $m"; done
echo "Already there     : ${#salteados[@]}"
echo "Failed            : ${#fallidos[@]}"
for m in "${fallidos[@]:-}"; do [ -n "$m" ] && echo "   ! $m"; done
echo
echo "Disk usage per model:"
du -sh "$CACHE"/models--* 2>/dev/null | sort -h

[ "${#fallidos[@]}" -eq 0 ]
