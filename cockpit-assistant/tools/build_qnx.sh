#!/bin/sh
set -eu

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
root=$(CDPATH= cd -- "$script_dir/.." && pwd)
QNX_SDP=${QNX_SDP:-/var/home/waaberi/qnx800}
TFLITE_BUILD=${TFLITE_BUILD:-/var/home/waaberi/qnx_workspace/build-files/ports/tensorflow/nto-aarch64-le/build}
WHISPER_ROOT=${WHISPER_ROOT:-/var/home/waaberi/qnx_workspace/whisper-qnx/install-qnx}
LLAMA_RUNTIME=${LLAMA_RUNTIME:-/var/home/waaberi/qnx_workspace/llama-runtime-b9968}
FLITE_ROOT=${FLITE_ROOT:-/var/home/waaberi/qnx_workspace/flite-2.2-qnx}

require_file() {
  if [ ! -f "$1" ]; then
    printf '%s\n' "missing required QNX dependency: $1" >&2
    exit 1
  fi
}

require_file "$QNX_SDP/qnxsdp-env.sh"
require_file "$TFLITE_BUILD/libtensorflow-lite.so"
require_file "$WHISPER_ROOT/lib/libwhisper.a"
require_file "$LLAMA_RUNTIME/bin/llama-server"
require_file "$LLAMA_RUNTIME/models/qwen2.5-0.5b-instruct-q4_k_m.gguf"

"$root/tools/fetch_models.sh"
if [ ! -f "$FLITE_ROOT/lib/libflite.a" ]; then
  FLITE_ROOT="$FLITE_ROOT" "$root/tools/build_flite_qnx.sh"
fi

make -C "$root" all \
  QNX_SDP="$QNX_SDP" TFLITE_BUILD="$TFLITE_BUILD" \
  WHISPER_ROOT="$WHISPER_ROOT" FLITE_ROOT="$FLITE_ROOT"
