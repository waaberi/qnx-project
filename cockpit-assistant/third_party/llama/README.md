# llama.cpp QNX pin

Quark uses llama.cpp release `b9968` at commit
`1d1d9a9ed7a4f09c4225ea4cc8fd3bd1cf2c940f`. The QNX AArch64 build disables
the web UI, OpenSSL, BLAS, OpenMP, native host tuning, accelerators, tests, and
examples. `llama-server` is localhost-only and runs at QNX priority 15.

Apply `llama-b9968-qnx.patch` to the clean pin before configuring with the QNX
toolchain. The patch selects QNX's standard `limits.h`, enables the existing
Unix memory query on QNX, and links cpp-httplib with `libsocket`.

The staged runtime is expected at
`/var/home/waaberi/qnx_workspace/llama-runtime-b9968`. Quark uses the official
[`Qwen2.5-0.5B-Instruct` Q4_K_M GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF),
491,400,032 bytes, SHA-256
`74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`.
The server binary SHA-256 is
`10622ae19cfb8765387713c4136cd4032d17b2e3a9a4378e40016d08e0d35ff3`.

```sh
git apply /path/to/llama-b9968-qnx.patch
cmake -S . -B build-qnx \
  -DCMAKE_TOOLCHAIN_FILE=/var/home/waaberi/qnx_workspace/qnx-aarch64-toolchain.cmake \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_SKIP_RPATH=ON \
  -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_COMMON=ON \
  -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
  -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_OPENSSL=OFF \
  -DGGML_OPENMP=OFF -DGGML_BLAS=OFF -DGGML_NATIVE=OFF \
  -DGGML_CPU_KLEIDIAI=OFF -DMTMD_VIDEO=OFF
cmake --build build-qnx --target llama-server -j4
```
