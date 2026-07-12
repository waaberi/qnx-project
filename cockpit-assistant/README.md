# Quark

Quark is a fully local QNX cockpit assistant for Raspberry Pi 4. It accepts
typed questions or wake-word speech, answers through a local Qwen model, and
speaks the normalized answer with Flite. Its camera independently monitors the
driver. Losing attention immediately cancels conversation and selects a fixed
warning; losing monitor integrity disables the assistant and warns fail-closed.

The LLM never decides whether the driver is safe and never generates warning
text.

## Target and runtime

- QNX 8.0.2, AArch64 Raspberry Pi 4
- QNX Camera plus SDL3 and Dear ImGui
- TensorFlow Lite 2.16.1 face detector and MediaPipe 468-point landmarks
- whisper.cpp v1.8.6 with quantized `tiny.en` Q5_1
- llama.cpp b9968 with Qwen2.5-0.5B-Instruct Q4_K_M
- Flite 2.2 plus predecoded fixed warning WAVs

The processes are independent:

- `quark-supervisor`: safety authority, heartbeats, audio/LLM health, restart
- `quark-audio`: sole playback owner and fixed-warning service
- `quark-core`: camera, attention, UI, VAD, STT, request routing, LLM client
- `llama-server`: localhost-only generated-text service

Safety evaluation runs at QNX `SCHED_RR` priority 30, supervisor IPC at 29,
warning audio at 28, attention inference at 24, and all conversational work at
15 or below. The latest frame/utterance replaces stale queued work.

## Build

The expected host roots are configurable but default to the paths used on the
development machine:

```sh
./tools/build_qnx.sh
```

This one command verifies/fetches model artifacts, builds Flite if necessary,
runs strict host tests, and cross-builds the three Quark binaries. It expects:

- QNX SDP at `/var/home/waaberi/qnx800`
- QNX-ports TensorFlow Lite build under `/var/home/waaberi/qnx_workspace`
- the installed whisper SDK at `.../whisper-qnx/install-qnx`
- the staged llama runtime at `.../llama-runtime-b9968`

The exact dependency pins and QNX build notes are under `third_party/`.
Generated build output and the Whisper/Qwen model binaries are intentionally
not committed.

## Deploy and run

With `qnxpi` reachable and `sshpass` installed, the current target can be
updated and started with one command:

```sh
QNX_PASSWORD=qnxuser ./tools/deploy_qnx.sh
```

Without `QNX_PASSWORD`, SSH asks interactively. Override `QNX_HOSTNAME`,
`QNX_USER`, or `QNX_DEPLOY_ROOT` when needed. Deployment stages the exact
runtime closure, verifies a SHA-256 manifest on target, stops the prior Quark
supervisor, promotes the new bundle, and starts `run-quark` with QNX `on -d`.

Target logs are written to `/data/home/qnxuser/quark/quark.log`. Health can be
checked with:

```sh
ssh qnxuser@qnxpi 'curl -sS http://127.0.0.1:8080/health; pidin ar | grep -E "quark-|llama-server"'
```

Install the persistent QNX boot hook once after the first deployment:

```sh
QNX_PASSWORD=qnxuser ./tools/install_qnx_autostart.sh
```

The idempotent installer updates QNX `post_startup.sh`, preserving its original
file as `post_startup.sh.pre-quark-autostart`. On every boot it launches the
staged `autostart-quark` wrapper as `qnxuser` after Screen, camera, and audio
devices are ready. Future deployments replace the wrapper without requiring
another root configuration change.

## Controls

- Say `hey quark` followed by a request, or type in the Question field.
- Saying only `hey quark` opens a five-second follow-up window.
- `status`, `repeat`, `mute`, `resume`, `clear`, and `recalibrate` are local
  deterministic commands.
- The UI provides Ask, Mute, Cancel, and Recalibrate buttons. After any control
  click, keyboard focus returns automatically to the Question field.
- After a distraction interruption, attention must recover continuously before
  a new request is accepted; the interrupted conversation remains cancelled.

## Verified behavior and limitations

On the QNX Pi, the live camera supplies 640x480 RGBA frames, the attention
pipeline stays fresh under supervisor control, and the fixed-warning path
submits its first PCM frames well inside the 200 ms requirement. Killing or
freezing `llama-server` restarts only the LLM; all replacement threads run at
priority 15. The linked Whisper worker transcribed the canonical JFK sample
exactly, and the local Qwen server answers while attention inference is live.

The current target has no detected capture device (`arecord -l` is empty), so
the final human `hey quark` microphone demonstration requires attaching the
USB headset. Calibration and focus-state tuning also require a driver sitting
in the deployed camera position. Both missing-hardware cases remain visible
and fail closed rather than silently enabling the assistant.
