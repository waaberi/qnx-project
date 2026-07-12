# whisper.cpp QNX pin

Quark uses official whisper.cpp `v1.8.6` at commit
`23ee03506a91ac3d3f0071b40e66a430eebdfa1d`. The QNX AArch64 CPU-only static
build requires no source patch and is configured with examples, tests, GPU,
OpenMP, BLAS, RPC, Vulkan, Metal, and Accelerate disabled.

The installed SDK is expected at
`/var/home/waaberi/qnx_workspace/whisper-qnx/install-qnx`. Its key hashes are:

- `libwhisper.a`: `6f2f14e929be9bbc019a036687bd8d9f641fa564bad6c8cff24f4a3f6d89693f`
- `libggml.a`: `61e78882f92bc6f79e45ca122ea804e2ff8c4edcc1fe5a5149f4f08b30ebb8aa`
- `libggml-base.a`: `5bf89cd46d813712c0e1c984df811bea237285550cd856aa0aaf453d8f10f910`
- `libggml-cpu.a`: `56d6527c0822771315554192c5cc40e411561934e9af85d22eb984110d7864ab`

The quantized `tiny.en` Q5_1 model is fetched by `tools/fetch_models.sh` and
validated before use. The installed-library consumer was verified on QNX with
NEON, ARM FMA, and repacking enabled.

Configure the clean source pin with the shared QNX toolchain and these feature
flags, then build and install it:

```sh
cmake -S whisper.cpp -B build-qnx-lib \
  -DCMAKE_TOOLCHAIN_FILE=/var/home/waaberi/qnx_workspace/qnx-aarch64-toolchain.cmake \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
  -DWHISPER_BUILD_TESTS=OFF -DWHISPER_BUILD_EXAMPLES=OFF \
  -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_ACCELERATE=OFF \
  -DGGML_BLAS=OFF -DGGML_CUDA=OFF -DGGML_VULKAN=OFF \
  -DGGML_METAL=OFF -DGGML_RPC=OFF \
  -DCMAKE_INSTALL_PREFIX=/var/home/waaberi/qnx_workspace/whisper-qnx/install-qnx
cmake --build build-qnx-lib -j4
cmake --install build-qnx-lib
```
