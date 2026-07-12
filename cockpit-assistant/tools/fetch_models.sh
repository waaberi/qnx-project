#!/bin/sh
set -eu

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
model_dir=$(CDPATH= cd -- "$script_dir/../models" && pwd)
destination="$model_dir/face_landmark.tflite"
temporary="$destination.part"
expected_size=1242398
expected_sha=1055cb9d4a9ca8b8c688902a3a5194311138ba256bcc94e336d8373a5f30c814
url=https://storage.googleapis.com/mediapipe-assets/face_landmark.tflite

cleanup() {
  rm -f -- "$temporary"
}
trap cleanup EXIT HUP INT TERM

if [ -f "$destination" ]; then
  actual_size=$(wc -c < "$destination" | tr -d ' ')
  actual_sha=$(sha256sum "$destination" | awk '{print $1}')
  if [ "$actual_size" = "$expected_size" ] && [ "$actual_sha" = "$expected_sha" ]; then
    printf '%s\n' "model already verified: $destination"
    exit 0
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
trap - EXIT HUP INT TERM
printf '%s\n' "model verified: $destination"
