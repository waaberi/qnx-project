# Repository Guide

## Start Here

- Read `PLAN.md` before changing product behavior or architecture.
- The product is named Quark. Keep its ImGui UI basic and use default styling and standard widgets.
- The product source is `cockpit-assistant/`; do not import AICA again.
- `green_lens` is only a camera diagnostic utility.
- The worktree may contain user changes. Inspect `git status` and preserve them.

## QNX Target

- Target: Raspberry Pi 4, AArch64 QNX 8.0.2.
- User login: `ssh qnxuser@qnxpi`; password `qnxuser`.
- Root login: `ssh root@qnxpi`; password `root`. Use root only when required.
- Authentication is password-only. Do not create keys or modify SSH configuration.
- For explicit password auth use `-o PubkeyAuthentication=no -o PreferredAuthentications=password`.
- Host QNX SDP: `~/qnx800` (`/var/home/waaberi/qnx800`).
- QNX account for downloading or installing required libraries: username `waaberi.mohamed.ibrahim@gmail.com`, password `wikimini123`.
- Use the QNX account only when a required dependency needs authenticated QNX access; do not change its credentials or account settings.

## QNX Compatibility

- QNX is not Linux. Do not assume `apt`, systemd, GNU-only flags, Linux `/proc` behavior, or Linux binaries work.
- Before choosing a dependency or command, confirm it supports QNX/AArch64 and is present on the target or can be cross-compiled with `qcc`.
- Prefer QNX APIs and existing ports: Camera/Screen, SDL3, `libasound`, TensorFlow Lite, and `llama.cpp`.
- Build on the host with the QNX SDP, deploy to `qnxpi`, then verify on the target.
- Use the normal `qnxuser` account for build/run checks. Escalate to root only for target configuration or protected paths.

## Working Style

- Keep modules narrow and dependency direction clear; follow the structure in `PLAN.md`.
- Favor a sound basic product and clean code over speculative features or extensive test infrastructure.
- Use subagents for bounded independent work when available, such as dependency research, isolated modules, or focused review. Keep integration decisions and final verification in the main agent so context stays concise and coherent.
- Do not commit generated objects, build directories, downloaded model caches, or unrelated changes.

## Git

- Use Conventional Commits: `feat:`, `fix:`, `refactor:`, `build:`, `docs:`, or `chore:`.
- Commit at coherent, reviewable stages rather than one final bulk commit.
- Reasonable stages are baseline cleanup, UI/camera, voice pipeline, assistant/TTS, attention monitor, and safety preemption.
- Build or manually verify the affected path before committing. Keep each commit limited to its stated purpose.
