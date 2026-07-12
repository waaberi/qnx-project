#!/bin/sh
set -eu

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
root=$(CDPATH= cd -- "$script_dir/.." && pwd)
stage=${QUARK_STAGE_DIR:-$root/build/qnx-runtime}
TFLITE_BUILD=${TFLITE_BUILD:-/var/home/waaberi/qnx_workspace/build-files/ports/tensorflow/nto-aarch64-le/build}
LLAMA_RUNTIME=${LLAMA_RUNTIME:-/var/home/waaberi/qnx_workspace/llama-runtime-b9968}

require_file() {
  if [ ! -f "$1" ]; then
    printf '%s\n' "cannot stage missing artifact: $1" >&2
    exit 1
  fi
}

for artifact in \
  "$root/build/qnx-aarch64/quark-core" \
  "$root/build/qnx-aarch64/quark-audio" \
  "$root/build/qnx-aarch64/quark-supervisor" \
  "$root/models/face_landmark.tflite" \
  "$root/models/ggml-tiny.en-q5_1.bin" \
  "$root/mlModels/tflite/face_detection_full_range.tflite" \
  "$TFLITE_BUILD/libtensorflow-lite.so" \
  "$LLAMA_RUNTIME/bin/llama-server" \
  "$LLAMA_RUNTIME/models/qwen2.5-0.5b-instruct-q4_k_m.gguf"
do
  require_file "$artifact"
done

rm -rf -- "$stage"
mkdir -p "$stage/bin" "$stage/lib" "$stage/models" \
  "$stage/mlModels/tflite" "$stage/assets/warnings" "$stage/llama/bin" \
  "$stage/llama/models"

cp "$root/build/qnx-aarch64/quark-core" \
  "$root/build/qnx-aarch64/quark-audio" \
  "$root/build/qnx-aarch64/quark-supervisor" "$stage/bin/"
cp "$root/models/face_landmark.tflite" \
  "$root/models/ggml-tiny.en-q5_1.bin" "$stage/models/"
cp "$root/mlModels/tflite/face_detection_full_range.tflite" \
  "$stage/mlModels/tflite/"
cp "$root/assets/warnings/"*.wav "$stage/assets/warnings/"
cp "$LLAMA_RUNTIME/bin/"* "$stage/llama/bin/"
cp "$LLAMA_RUNTIME/models/qwen2.5-0.5b-instruct-q4_k_m.gguf" \
  "$stage/llama/models/"

find "$TFLITE_BUILD" -type f \( -name '*.so' -o -name '*.so.*' \) \
  ! -path '*/kernels/*' ! -path '*/lib/*gtest*' ! -path '*/lib/*gmock*' \
  ! -name 'libbenchmark*' -exec cp {} "$stage/lib/" \;

cp "$root/tools/run_quark_target.sh" "$stage/run-quark"
cp "$root/tools/autostart_quark_target.sh" "$stage/autostart-quark"
chmod 755 "$stage/run-quark" "$stage/autostart-quark" "$stage/bin/"* \
  "$stage/llama/bin/llama-server"
(cd "$stage" && find . -type f ! -name SHA256SUMS -print | sort | \
  xargs sha256sum > SHA256SUMS)
printf '%s\n' "QNX runtime staged at $stage"
