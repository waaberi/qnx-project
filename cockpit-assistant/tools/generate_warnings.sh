#!/bin/sh
set -eu

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
asset_dir="$script_dir/../assets/warnings"
mkdir -p -- "$asset_dir"

generate() {
  output=$1
  message=$2
  temporary="$output.source.wav"
  espeak-ng -s 155 -v en-us -w "$temporary" "$message"
  ffmpeg -hide_banner -loglevel error -y -i "$temporary" \
    -map_metadata -1 -fflags +bitexact -flags:a +bitexact \
    -ac 1 -ar 16000 -c:a pcm_s16le "$output"
  rm -f -- "$temporary"
}

generate "$asset_dir/not-focused.wav" "Please focus on the road."
generate "$asset_dir/monitor-unavailable.wav" "Driver monitor unavailable."
