# Quark model artifacts

`face_landmark.tflite` is the pinned MediaPipe 468-point face-landmark model.
It is fetched rather than committed. Run `../tools/fetch_models.sh` from any
working directory. The script refuses an artifact whose size is not 1,242,398
bytes or whose SHA-256 does not match `face_landmark.sha256`.

The same script fetches whisper.cpp's quantized `tiny.en` Q5_1 model. Quark
requires exactly 32,166,155 bytes with SHA-256
`c77c5766f1cef09b6b7d47f21b546cbddd4157886b3b5d6d4f709e91e66c7c2b`.

The detector models under `../mlModels/tflite/` came from the QNX AI Camera App
baseline. Whisper and Qwen model files are runtime deployment artifacts and are
not committed to this repository.
