# green_lens

`green_lens` is a QNX 8.0 / Raspberry Pi graphical C program that captures camera frames through QNX Camera (`libcamapi`), keeps only the green channel, applies a circular distance-from-center magnifying lens, and posts the result to a Screen window.

## Build

```sh
make
```

The Makefile defaults to the local SDP at `/var/home/waaberi/qnx800` and builds an AArch64 QNX binary with the `gcc_ntoaarch64le` qcc variant. It links against the Pi's `libcamapi.so.1`, copied into `third_party/qnxpi/usr/lib`, because this board camera library is installed on the target image rather than in the local SDP.

Override these if needed:

```sh
make QNX_SDP=/path/to/qnx800 TARGET=gcc_ntoaarch64le
```

## Run on the QNX Pi

Copy it to the target:

```sh
make deploy
```

Run it on QNX:

```sh
./green_lens
```

Useful options:

```sh
./green_lens --list
./green_lens --unit 1 --width 640 --height 480
./green_lens --lens 0.38 --strength 2.4
./green_lens --frames 300
```

If startup fails because the active camera is not the first reported unit, run `./green_lens --list` and pass the desired camera with `--unit`.
