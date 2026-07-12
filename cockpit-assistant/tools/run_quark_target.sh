#!/bin/sh
set -eu

root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$root"
export LD_LIBRARY_PATH="$root/lib:$root/llama/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-$HOME/tmp}

exec "$root/bin/quark-supervisor" \
  --audio "$root/bin/quark-audio" \
  --core "$root/bin/quark-core" \
  --audio-assets "$root/assets/warnings" \
  --llm "$root/llama/bin/llama-server" \
  --llm-model "$root/llama/models/qwen2.5-0.5b-instruct-q4_k_m.gguf" \
  --llm-library-path "$root/llama/bin" \
  >>"$root/quark.log" 2>&1
