#!/bin/sh
set -eu

startup=${QUARK_STARTUP_FILE:-/system/etc/startup/post_startup.sh}
target_root=${QUARK_DEPLOY_ROOT:-/data/home/qnxuser/quark}
marker="# BEGIN QUARK AUTOSTART"

if [ ! -x "$target_root/autostart-quark" ]; then
  echo "Quark autostart launcher is missing: $target_root/autostart-quark" >&2
  exit 1
fi
if [ ! -f "$startup" ]; then
  echo "QNX startup script is missing: $startup" >&2
  exit 1
fi
backup=${startup}.pre-quark-autostart
if [ ! -f "$backup" ]; then
  cp "$startup" "$backup"
fi

temporary=${startup}.quark-new.$$
trap 'rm -f "$temporary"' EXIT HUP INT TERM
awk -v root="$target_root" '
  /^# BEGIN QUARK AUTOSTART$/ { in_quark_block = 1; next }
  /^# END QUARK AUTOSTART$/ { in_quark_block = 0; next }
  in_quark_block { next }
  /^exit 0$/ && !inserted {
    print "# BEGIN QUARK AUTOSTART"
    print "if [ -x \"" root "/autostart-quark\" ]; then"
    print "  on -d -u qnxuser \"" root "/autostart-quark\""
    print "fi"
    print "# END QUARK AUTOSTART"
    print ""
    inserted = 1
  }
  { print }
  END { if (!inserted) exit 42 }
' "$startup" >"$temporary"

if cmp "$temporary" "$startup" >/dev/null 2>&1; then
  rm -f "$temporary"
  trap - EXIT HUP INT TERM
  echo "Quark autostart is already installed in $startup"
  exit 0
fi

chmod 555 "$temporary"
chown root:root "$temporary"
mv -f "$temporary" "$startup"
trap - EXIT HUP INT TERM

grep -F "$marker" "$startup" >/dev/null
echo "Quark autostart installed in $startup"
