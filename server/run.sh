#!/usr/bin/env bash
# Starts llama-server in router mode: every model in the cache is available
# in the chat's model picker and they are loaded one at a time.
# Each model's settings are in models.ini, looked up in the same folder as
# this script.
# Usage: ./run.sh        (also works with: sh run.sh)

set -eu

# Folder of this script (works with spaces in the name and when run from
# another folder)
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

LLAMA_DIR="${LLAMA_DIR:-$HOME/llama.cpp}"
PRESET="${PRESET:-$SCRIPT_DIR/models.ini}"
PORT="${PORT:-8080}"

SERVER="$LLAMA_DIR/build/bin/llama-server"

if [ ! -x "$SERVER" ]; then
  echo "Error: llama-server not found at $SERVER"
  echo "       If llama.cpp is in another folder, set it like this:"
  echo "       LLAMA_DIR=/path/to/llama.cpp ./run.sh"
  exit 1
fi

if [ ! -f "$PRESET" ]; then
  echo "Error: presets file not found at $PRESET"
  exit 1
fi

# If a llama-server is already listening on the port, stop it
if pgrep -f "llama-server.*--port $PORT" >/dev/null; then
  echo ">> Stopping the llama-server running on port $PORT..."
  pkill -f "llama-server.*--port $PORT"
  sleep 2
fi

echo ">> Router mode | presets: $PRESET | http://127.0.0.1:$PORT"

# Important: device, context, etc. do NOT go here. Command-line options
# override the presets, so all of that lives in models.ini.
exec "$SERVER" \
  --models-preset "$PRESET" \
  --models-max 1 \
  --host 127.0.0.1 --port "$PORT"
