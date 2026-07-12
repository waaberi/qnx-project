# Flite 2.2 for QNX

Quark pins FestVox Flite `v2.2` at commit
`e9e2e37c329dbe98bfeb27a1828ef9a71fa84f88`.

- Source: `https://github.com/festvox/flite/archive/refs/tags/v2.2.tar.gz`
- Source SHA-256: `ab1555fe5adc3f99f1d4a1a0eb1596d329fd6d74f1464a0097c81f53c0cf9e5c`
- License: upstream `COPYING`, SHA-256
  `d31bceaf2823d56a8c9400f7bde3b17140e739e991eb4f203bdcf9827754ab59`

Run `tools/build_flite_qnx.sh` to install the static libraries and headers at
`/var/home/waaberi/qnx_workspace/flite-2.2-qnx`. Build artifacts are not
committed. The build disables Flite audio and sockets because `quark-audio`
alone owns the QNX playback device. It also disables mmap because Flite 2.2's
old QNX mmap implementation references a system-page member removed in QNX 8.

The resulting `cmu_us_kal16` library produces 16-bit mono 16 kHz PCM and was
verified through both the Flite CLI and library API on `qnxpi`.
