# Quark

Quark is a fully local QNX assistant that accepts `Hey Quark` speech or typed questions and responds with on-device LLM text and TTS.
Its camera monitors whether the driver is focused; if not, it immediately interrupts the assistant and warns them.
If monitoring fails, the assistant is disabled and the driver is notified.

## Current Status

The repository is in the implementation phase:

- `PLAN.md` defines the product, architecture, implementation order, and fixed technical choices.
- `cockpit-assistant/` contains the imported QNX AI Camera App baseline with working TensorFlow Lite face detection and local NV12/RGB fixes. It still needs the cleanup and modularization described in the plan.
- `green_lens` remains a small, independently buildable camera diagnostic.

Do not assume the complete assistant, speech pipeline, attention monitor, or final UI is implemented yet.

## Product Architecture

```text
Microphone -> VAD -> Whisper STT -> wake phrase -> command router -> local LLM
                                                                  -> local TTS

Camera -> face detection -> face landmarks -> focus monitor
                                              -> interrupt assistant
                                              -> fixed safety warning
```

The focus monitor exposes only three states:

- `FOCUSED`
- `NOT_FOCUSED`
- `MONITOR_UNAVAILABLE`

The LLM is never used to classify attention or generate safety warnings.

## Repository Layout

```text
PLAN.md             implementation source of truth
AGENTS.md           target access and development rules
cockpit-assistant/  main QNX product source
src/                green_lens diagnostic sources
third_party/        target headers and libraries needed by diagnostics
Makefile            green_lens host cross-build
```

The intended clean module layout for `cockpit-assistant/` is documented in `PLAN.md`.

## Development Environment

- Host QNX SDP: `/var/home/waaberi/qnx800`
- Target: Raspberry Pi 4 running AArch64 QNX 8.0.2
- Target hostname: `qnxpi`
- Main target APIs: QNX Camera, SDL3, `libasound`, TensorFlow Lite, and `llama.cpp`

Read `AGENTS.md` before connecting to or modifying the target. Verify every new dependency and shell command against QNX rather than assuming Linux compatibility.

## Camera Diagnostic

Build `green_lens` from the repository root:

```sh
make
```

Override the local SDK when needed:

```sh
make QNX_SDP=/path/to/qnx800 TARGET=gcc_ntoaarch64le
```

Deploy the diagnostic:

```sh
make deploy
```

Useful target commands:

```sh
./green_lens --list
./green_lens --unit 1 --width 640 --height 480
./green_lens --frames 300
```

## Implementation

Follow the phases in `PLAN.md`:

1. Clean and modularize the existing camera/TensorFlow baseline.
2. Build the basic SDL3/Dear ImGui UI and complete local `Hey Quark` speech interaction.
3. Add face landmarks and the three-state focus monitor.
4. Connect deterministic preemption, fixed warnings, audio ownership, and supervision.

Use Conventional Commits at coherent stages and keep generated output out of version control.
