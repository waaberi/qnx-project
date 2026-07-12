#!/bin/sh
set -eu

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
model_dir=$(CDPATH= cd -- "$script_dir/../models" && pwd)
temporary=

cleanup() {
  if [ -n "$temporary" ]; then
    rm -f -- "$temporary"
  fi
}
trap cleanup EXIT HUP INT TERM

fetch_model() {
  destination=$1
  expected_size=$2
  expected_sha=$3
  url=$4
  temporary="$destination.part"

  if [ -f "$destination" ]; then
    actual_size=$(wc -c < "$destination" | tr -d ' ')
    actual_sha=$(sha256sum "$destination" | awk '{print $1}')
    if [ "$actual_size" = "$expected_size" ] && [ "$actual_sha" = "$expected_sha" ]; then
      printf '%s\n' "model already verified: $destination"
      temporary=
      return
    fi
  fi

  curl --fail --location --proto '=https' --tlsv1.2 --output "$temporary" "$url"
  actual_size=$(wc -c < "$temporary" | tr -d ' ')
  actual_sha=$(sha256sum "$temporary" | awk '{print $1}')

  if [ "$actual_size" != "$expected_size" ]; then
    printf '%s\n' "refusing model: expected $expected_size bytes, got $actual_size" >&2
    exit 1
  fi
  if [ "$actual_sha" != "$expected_sha" ]; then
    printf '%s\n' "refusing model: SHA-256 mismatch ($actual_sha)" >&2
    exit 1
  fi

  mv -- "$temporary" "$destination"
  temporary=
  printf '%s\n' "model verified: $destination"
}

fetch_model "$model_dir/face_landmark.tflite" 1242398 \
  1055cb9d4a9ca8b8c688902a3a5194311138ba256bcc94e336d8373a5f30c814 \
  https://storage.googleapis.com/mediapipe-assets/face_landmark.tflite
fetch_model "$model_dir/ggml-tiny.en-q5_1.bin" 32166155 \
  c77c5766f1cef09b6b7d47f21b546cbddd4157886b3b5d6d4f709e91e66c7c2b \
  https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.en-q5_1.bin

trap - EXIT HUP INT TERM
