#!/bin/sh
set -eu

qnx_sdp=${QNX_SDP:-/var/home/waaberi/qnx800}
prefix=${FLITE_ROOT:-/var/home/waaberi/qnx_workspace/flite-2.2-qnx}
work=${FLITE_BUILD_DIR:-/tmp/quark-flite-2.2-build}
archive="$work/flite-v2.2.tar.gz"
expected=ab1555fe5adc3f99f1d4a1a0eb1596d329fd6d74f1464a0097c81f53c0cf9e5c

rm -rf "$work"
mkdir -p "$work"
curl --fail --location --proto '=https' --tlsv1.2 \
  -o "$archive" https://github.com/festvox/flite/archive/refs/tags/v2.2.tar.gz
actual=$(sha256sum "$archive" | awk '{print $1}')
[ "$actual" = "$expected" ] || { echo "Flite archive checksum mismatch" >&2; exit 1; }
tar -xzf "$archive" -C "$work"
cd "$work/flite-2.2"
. "$qnx_sdp/qnxsdp-env.sh"

CC='qcc -Vgcc_ntoaarch64le' AR=ntoaarch64-ar RANLIB=ntoaarch64-ranlib \
STRIP=ntoaarch64-strip CFLAGS='-O2 -DCST_NO_SOCKETS' ./configure \
  --build=x86_64-pc-linux-gnu --host=aarch64-unknown-nto-qnx8.0.0 \
  --target=aarch64-unknown-nto-qnx8.0.0 --prefix="$prefix" \
  --disable-shared --disable-sockets --with-audio=none --with-mmap=none
mkdir -p bin
cp -p tools/make_voice_list tools/make_lang_list bin/
(
  cd main
  ../tools/make_voice_list \
    cmu_us_kal cmu_time_awb cmu_us_kal16 cmu_us_awb cmu_us_rms cmu_us_slt
  ../tools/make_lang_list usenglish cmu_indic_lang cmu_grapheme_lang \
    cmulex cmu_indic_lex cmu_grapheme_lex
)
make -j1 AUDIOLIBS=
make -j1 AUDIOLIBS= install
mkdir -p "$prefix/share/licenses/flite"
install -m 0644 COPYING "$prefix/share/licenses/flite/COPYING"
