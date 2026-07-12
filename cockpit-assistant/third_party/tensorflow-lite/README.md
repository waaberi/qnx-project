# TensorFlow Lite QNX pin

Quark links TensorFlow Lite 2.16.1 from the QNX ports trees:

- `qnx-ports/tensorflow` commit
  `951ad6f8d5da9ee95e66e9b052cb215f6f47555b`
- `qnx-ports/build-files` commit
  `15dc86ab71d38062da8186546a7a2fe95703b9da`

Follow `ports/tensorflow/README.md` in that build-files revision for the QNX
AArch64 shared build. `tools/stage_qnx_runtime.sh` discovers and stages the
resulting `libtensorflow-lite.so` closure. Quark validates both model artifacts,
tensor names, shapes, types, and counts before attention inference starts.
