#!/bin/sh
set -u

root=${QUARK_DEPLOY_ROOT:-/data/home/qnxuser/quark}
export HOME=/data/home/qnxuser
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-$HOME/tmp}

mkdir -p "$XDG_RUNTIME_DIR"
exec >>"$root/autostart.log" 2>&1

echo "Quark autostart: waiting for QNX services"
waitfor /dev/screen 30 || echo "Quark autostart: Screen wait timed out"
waitfor /dev/sensor/camera1 30 || echo "Quark autostart: camera wait timed out"
waitfor /dev/snd/pcmPreferredp 30 || echo "Quark autostart: audio wait timed out"

if pidin ar | grep "$root/bin/[q]uark-supervisor" >/dev/null 2>&1; then
  echo "Quark autostart: supervisor already running"
  exit 0
fi

echo "Quark autostart: launching supervisor"
exec "$root/run-quark"
