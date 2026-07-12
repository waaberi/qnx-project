#!/bin/sh
set -eu

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
host=${QNX_HOSTNAME:-qnxpi}
user=${QNX_USER:-qnxuser}
target_root=${QNX_DEPLOY_ROOT:-/data/home/qnxuser/quark}
remote_installer=/tmp/install-quark-autostart.$$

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

remote_scp "$script_dir/install_qnx_autostart_target.sh" \
  "$user@$host:$remote_installer"
if [ -n "${QNX_PASSWORD:-}" ]; then
  printf '%s\n' "$QNX_PASSWORD" | sshpass -p "$QNX_PASSWORD" ssh -F none \
    -o PubkeyAuthentication=no -o PreferredAuthentications=password \
    "$user@$host" \
    "sudo -S QUARK_DEPLOY_ROOT='$target_root' /bin/sh '$remote_installer'"
else
  ssh -tt -F none -o PubkeyAuthentication=no \
    -o PreferredAuthentications=password "$user@$host" \
    "sudo QUARK_DEPLOY_ROOT='$target_root' /bin/sh '$remote_installer'"
fi
remote_ssh "grep -A5 -F '# BEGIN QUARK AUTOSTART' \
  /system/etc/startup/post_startup.sh"
remote_ssh "rm -f '$remote_installer'"

printf '%s\n' "Quark will launch automatically on $host after QNX startup"
