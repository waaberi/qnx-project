#!/bin/sh
set -eu

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
root=$(CDPATH= cd -- "$script_dir/.." && pwd)
stage=${QUARK_STAGE_DIR:-$root/build/qnx-runtime}
host=${QNX_HOSTNAME:-qnxpi}
user=${QNX_USER:-qnxuser}
target_root=${QNX_DEPLOY_ROOT:-/data/home/qnxuser/quark}
target_next=${target_root}.next

"$root/tools/stage_qnx_runtime.sh"

remote_ssh() {
  if [ -n "${QNX_PASSWORD:-}" ]; then
    sshpass -p "$QNX_PASSWORD" ssh -F none \
      -o PubkeyAuthentication=no -o PreferredAuthentications=password \
      "$user@$host" "$@"
  else
    ssh -F none -o PubkeyAuthentication=no \
      -o PreferredAuthentications=password "$user@$host" "$@"
  fi
}

remote_scp() {
  if [ -n "${QNX_PASSWORD:-}" ]; then
    sshpass -p "$QNX_PASSWORD" scp -F none \
      -o PubkeyAuthentication=no -o PreferredAuthentications=password \
      "$@"
  else
    scp -F none -o PubkeyAuthentication=no \
      -o PreferredAuthentications=password "$@"
  fi
}

remote_ssh "rm -rf '$target_next' && mkdir -p '$target_next'"
remote_scp -r "$stage/." "$user@$host:$target_next/"
remote_ssh "cd '$target_next' && sha256sum -c SHA256SUMS"
remote_ssh "slay quark-supervisor 2>/dev/null || true; sleep 2; \
  rm -rf '${target_root}.previous'; \
  if [ -d '$target_root' ]; then mv '$target_root' '${target_root}.previous'; fi; \
  mv '$target_next' '$target_root'; on -d '$target_root/run-quark'"
printf '%s\n' "Quark deployed and started at $user@$host:$target_root"
