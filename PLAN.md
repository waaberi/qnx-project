# Quark

Quark is a fully local QNX assistant that accepts wake-word speech or typed questions and responds with on-device LLM text and TTS.
Its camera monitors whether the driver is focused; if not, it immediately interrupts the assistant and warns them.
If monitoring fails, the assistant is disabled and the driver is notified.

## 1. Product Definition

Build Quark, a local multimodal assistant for a driver cockpit on one Raspberry Pi running QNX.

The product has two connected functions:

1. **General assistant:** The driver can speak or type a short request, see the recognized text and answer, and hear the answer through local TTS.
2. **Driver-attention safety system:** The camera continuously checks whether the driver is present, looking toward the road, and keeping their eyes open. Unsafe attention immediately interrupts the assistant and produces a fixed warning.

The small LLM is only responsible for basic conversational answers. It does not detect distraction, decide whether the driver is safe, or generate safety warnings.

**Pitch:** "Quark is a local in-car assistant that knows when to stop talking. When the driver looks away or closes their eyes, QNX preempts the language model and delivers a deterministic warning."

## 2. User Experience

### Normal Interaction

1. The application starts with a live camera view, driver-attention status, assistant conversation, and microphone status.
2. The microphone listens continuously for speech.
3. The driver says `hey quark` followed by a request, such as `hey quark, explain mutexes simply`.
4. Local speech-to-text produces a transcript. Requests without the wake phrase are discarded.
5. A deterministic command router handles application commands; other requests go to the lightweight local LLM.
6. The answer appears on screen and is spoken through local TTS.
7. Keyboard text entry provides the same assistant functionality without speech.

If the driver says only `hey quark`, the assistant opens the five-second `FOLLOW_UP` window defined below.

### Safety Interaction

1. The camera detects prolonged eye closure, sustained looking away, or a missing driver.
2. Within 100 ms of the qualified attention-state transition, conversational playback is stopped; within 200 ms, the first warning frames are submitted to the already-open audio device.
3. The UI switches to an unmistakable warning state.
4. A fixed prerecorded warning plays immediately; the LLM is not involved.
5. Conversation remains paused until the driver is attentive again and explicitly resumes it.

Measure both deadlines from the `CLOCK_MONOTONIC` timestamp at which the attention evaluator commits `NOT_FOCUSED` or the system commits `MONITOR_UNAVAILABLE`. Log that timestamp, completion of `snd_pcm_drop`, and the first successful warning `snd_pcm_writei`; verify the deadlines on the target while the LLM is generating. The deadlines apply while the audio service and device are healthy; an audio failure instead enters the bounded restart/replay path below. Warning WAV data must already be decoded in memory and the playback device must already be open, so neither disk I/O nor TTS is on this path.

Use fixed-priority `SCHED_RR` threads: safety-state evaluation at priority 30, the supervisor IPC loop at 29, safety audio at 28, camera capture/inference at 24, and conversational audio, STT, LLM, and UI work at 15 or lower. Failure to establish these priorities at startup is `MONITOR_UNAVAILABLE`, not a silent fallback.

This bounded preemption behavior is the core demonstration of QNX scheduling and reliability.

## 3. System to Build

```text
Microphone -> speech segmentation -> Whisper STT -> wake-phrase gate
                                                    |
Keyboard --------------------------------------> request router
                                                    |
                                      deterministic command or LLM
                                                    |
                                             text answer -> TTS

Camera -> face detection -> face landmarks -> safety evaluator
                                                    |
                                      safety controller and preemption
                                                    |
                                  warning UI + fixed warning audio
```

### A. Quark Application and UI

Build the main `quark-core` application using **SDL3 + Dear ImGui**.

- Use QNX Camera (`libcamapi`) for camera capture and upload the latest frame to an SDL texture.
- Use Dear ImGui's default styling and standard widgets. Do not create a custom theme, icon set, animation system, or decorative assets.
- Present one basic 70/30 window: live driver view on the left and assistant conversation/input on the right.
- Show whether the assistant is allowed, the current block reason, microphone state, recognized transcript, assistant state, and unavailable components.
- Provide keyboard input, a visible wake/listening indicator, calibration control, mute, and cancel controls.
- On QNX, retarget SDL keyboard, mouse, and touch events that arrive without a window ID; poll pointer state as a fallback; and synthesize printable keyboard input when SDL text input is inactive. This works around the QNX SDL focus bug without changing the system HID, mouse, or keyboard configuration.
- Keep the Question field focused whenever the assistant is available, restoring it after submissions, control clicks, or clicks elsewhere so typed requests never require a manual window unfocus/refocus cycle.
- Display safety warnings as a plain, high-contrast overlay above every other UI element.

### B. Driver-Attention Engine

Build a dedicated attention module inside `quark-core`.

- Retain the TensorFlow Lite face detector already present in `cockpit-assistant/`.
- Add the pinned MediaPipe 468-point face-landmark TensorFlow Lite model defined below.
- Derive eye closure and head direction directly from normalized 2D face-landmark geometry.
- Calibrate against the current driver looking forward with open eyes.
- Produce exactly one `AttentionState`: `FOCUSED`, `NOT_FOCUSED`, or `MONITOR_UNAVAILABLE`.
- Always consume the latest frame and discard stale frames rather than allowing inference queues to grow.

#### Landmark Model Contract

- Download `https://storage.googleapis.com/mediapipe-assets/face_landmark.tflite` to `models/face_landmark.tflite`. The required artifact is 1,242,398 bytes with SHA-256 `1055cb9d4a9ca8b8c688902a3a5194311138ba256bcc94e336d8373a5f30c814`; refuse to start attention inference if the checksum or tensor contract differs.
- Run the existing detector, apply sigmoid to its raw classifier score, perform greedy NMS at IoU `0.30`, and select only the highest-confidence remaining face at or above `0.65`.
- Form a square ROI at the selected box center with side length `1.5 * max(box_width, box_height)`. Compute `eye_angle = atan2(right_eye_y - left_eye_y, right_eye_x - left_eye_x)` from the detector keypoints. Sample the square with bilinear interpolation along axes rotated by `eye_angle`, using edge replication outside the frame, so the eyes are horizontal in the model input.
- Convert the crop to RGB float32, resize it to 192x192, normalize each channel to `[0, 1]`, and supply one tensor shaped `[1, 192, 192, 3]`.
- Require output `conv2d_21` to contain 1,404 float32 values ordered as 468 consecutive `(x, y, z)` triples in 192x192 crop coordinates. Require output `conv2d_31` to contain one face-presence logit; apply sigmoid and reject the result below `0.50`.
- Normalize each landmark with `u = x / 192` and `v = y / 192`; depth is unused. Map it back to the camera frame with `dx = (u - 0.5) * roi_side`, `dy = (v - 0.5) * roi_side`, then `frame_point = roi_center + rotate(eye_angle, (dx, dy))`.
- Validate tensor names, types, shapes, and element counts once when loading the model. Any mismatch, failed inference, invalid ROI, or rejected face-presence score produces no valid landmark result and therefore follows the existing monitor timers.

#### Measurements and Calibration

- Compute left-eye EAR from landmarks `(33, 160, 158, 133, 153, 144)` and right-eye EAR from `(362, 385, 387, 263, 373, 380)` using `(vertical_1 + vertical_2) / (2 * horizontal)`.
- Compute `horizontal_pose` as `(distance(nose, left_outer_eye) - distance(nose, right_outer_eye)) / (distance(nose, left_outer_eye) + distance(nose, right_outer_eye))`, using nose `1` and eye corners `33/263`.
- Compute `vertical_pose` as `(nose_y - eye_midpoint_y) / (chin_y - eye_midpoint_y)`, using nose `1`, the midpoint of eye corners `33/263`, and chin `152`.
- During calibration, require one face with confidence at least `0.65`, both EAR values at least `0.18`, and a rolling window of 30 eligible samples whose horizontal- and vertical-pose standard deviations are each below `0.08`.
- Do not reject calibration based on absolute pose. Store the median EAR and median pose scores as the neutral baseline, allowing an off-axis camera mount to calibrate correctly.
- Ignore ineligible frames without discarding valid calibration progress. When a full pose window is unstable, discard only its oldest sample and continue rolling. An explicit recalibration still clears the window. Report `MONITOR_UNAVAILABLE` until calibration succeeds.
- Smooth EAR and both pose scores with a five-sample rolling median before evaluating transitions.

#### Attention State

| State | Meaning | Entry rule |
| --- | --- | --- |
| `MONITOR_UNAVAILABLE` | The system cannot currently make a trustworthy focus decision | Calibration is incomplete, the camera/model failed, or no fresh attention result arrived for one second |
| `NOT_FOCUSED` | The monitor works, but the driver is not currently focused | No valid face for two seconds, both eyes closed for 1.5 seconds, or calibrated pose offset outside its limits for 1.5 seconds |
| `FOCUSED` | The monitor works and the driver is focused | A valid face is present, both eyes are open, and calibrated pose offset is within its limits continuously for one second |

- Evaluate eye closure with `EAR < max(0.15, 0.65 * calibrated_EAR)` and looking away with absolute horizontal-pose offset over `0.35` or vertical-pose offset over `0.22`.
- Apply exit hysteresis: eyes count as open above the entry EAR threshold plus `0.03`; pose counts as forward below `0.30` horizontal offset and `0.18` vertical offset.
- Start condition timers from monotonic time and reset them whenever their condition stops being true; never infer duration by counting frames.
- Emit an event only when the selected `AttentionState` changes.
- Permit assistant requests only while `FOCUSED`. If conversation was interrupted by `NOT_FOCUSED`, keep it cancelled, but allow a new request automatically after attention has recovered continuously for one second.

#### Transition Rules

| Current state | Qualified condition | Next state |
| --- | --- | --- |
| Any | Camera/model failure, stale result over one second, or no completed calibration | `MONITOR_UNAVAILABLE` |
| `MONITOR_UNAVAILABLE` | Monitor healthy and calibrated, with a qualified not-focused condition | `NOT_FOCUSED` |
| `MONITOR_UNAVAILABLE` | Monitor healthy and calibrated, with all focused conditions true for one second | `FOCUSED` |
| `FOCUSED` | Any not-focused condition reaches its required duration | `NOT_FOCUSED` |
| `NOT_FOCUSED` | Face valid, both eyes open, and pose forward continuously for one second | `FOCUSED` |

- If no row qualifies, retain the current state. This applies while an entry timer is still running, while a recovery timer is still running, during a brief face loss, and when only one eye is closed.
- A single closed eye does not create `NOT_FOCUSED`; the state remains unchanged unless another transition qualifies. Recovery from `NOT_FOCUSED` still requires both eyes open.
- `MONITOR_UNAVAILABLE` has immediate precedence over the other transitions. Otherwise evaluate `NOT_FOCUSED` before `FOCUSED` when both could qualify on the same update.

### C. Always-On Voice Input

Build an audio-capture and speech-recognition module.

- Treat microphone capture and speech transcription as optional input capabilities. If either is unavailable, disable only voice input, report the degraded component clearly, and keep typed questions available whenever the attention safety gate permits them.
- Capture 16 kHz mono audio continuously with QNX `libasound` into a bounded ring buffer.
- Run VAD on 20 ms frames. In `IDLE`, retain a rolling 300 ms preroll and begin an utterance after at least three voiced frames within 100 ms.
- In `RECORDING`, finish the utterance after 600 ms of continuous non-speech. Discard utterances with less than 200 ms of voiced audio. At ten seconds, finalize the utterance and ignore further voiced frames until 600 ms of silence prevents one long utterance from becoming several requests.
- Run quantized `whisper.cpp tiny.en` only after a speech segment ends.
- Normalize the transcript and accept it only when it begins with `hey quark`, unless the assistant is already in its five-second `FOLLOW_UP` window.
- A wake-only transcript opens a five-second `FOLLOW_UP` window beginning when transcription completes. The first complete utterance in that window is accepted without another wake phrase; timeout, mute, safety preemption, or TTS playback closes the window.
- Capture and VAD continue during transcription, but retain at most one completed pending utterance. If another finishes before Whisper is free, replace the pending utterance with the newer one. Discard all captured speech while Quark TTS is playing to prevent self-triggering.
- Publish microphone states: `UNAVAILABLE`, `IDLE`, `LISTENING`, `TRANSCRIBING`, and `FOLLOW_UP`.
- Do not implement push-to-talk as the primary interaction.

### D. Basic Local Assistant

Build an assistant service around the QNX `llama.cpp` port.

- Run `Qwen2.5-0.5B-Instruct` Q4_K_M through a local `llama-server` process.
- Treat HTTP 503 during llama-server model loading as transient and retry the active request with cancellation-aware backoff for up to 45 seconds.
- Limit llama-server to two CPU threads and cap completions at 32 tokens so generation cannot starve camera inference or the safety heartbeat on the four-core Pi.
- Keep answers short: one active request, a small context, a maximum of two displayed sentences, and a maximum final size of 480 UTF-8 bytes.
- Normalize the final answer before display or speech. If it exceeds 480 bytes, truncate at the last sentence boundary or whitespace that leaves room for `...`, never split a UTF-8 code point, and append `...`. The UI and `SPEAK_TEXT` must receive this same normalized string.
- Handle `status`, `repeat`, `mute`, `resume`, `clear`, and `recalibrate` deterministically without the LLM.
- Allow basic open-ended questions while presenting the model honestly as a very small local assistant.
- Tag every request with a generation ID so safety events can cancel it and late responses can be discarded.

### E. Speech Output and Audio Arbitration

Build a separate `quark-audio` process that owns all playback and remains alive if `quark-core` fails.

- Port Flite 2.2 for local synthesis of assistant responses.
- Bundle fixed WAV files for safety warnings so critical audio never depends on TTS or the LLM.
- Support three priorities: `SAFETY`, `SYSTEM`, and `CONVERSATION`.
- Safety audio immediately stops and flushes conversational audio.
- Suppress conversational wake-phrase handling while TTS is playing so the assistant does not trigger on itself.
- Open and retain the QNX ALSA playback handle only in `quark-audio`; neither `quark-core` nor the supervisor opens the playback device.
- Expose a QNX named message endpoint `quark/audio` using `name_attach`/`name_open` and `MsgSend`/`MsgReceive`.
- Accept `SPEAK_TEXT`, `SET_SAFETY_STATE`, `CANCEL_CONVERSATION`, and `PING` messages. `SPEAK_TEXT` carries a `uint16_t text_length`, a 512-byte text field, and the assistant generation ID; reject lengths above 480 or malformed UTF-8.
- Only the supervisor may send `SET_SAFETY_STATE`. It carries the supervisor's monotonically increasing safety epoch and one of the three attention states. Audio ignores older epochs, acknowledges only after applying the state, plays the corresponding warning for `NOT_FOCUSED` or `MONITOR_UNAVAILABLE`, and clears warning repetition for `FOCUSED`.
- Every audio client owns its QNX connection ID. Use `TimerTimeout` to bound each audio `MsgSend` to 50 ms. On timeout or send failure, close the ID, resolve `quark/audio` again with `name_open`, and retry non-safety messages once; the supervisor retries safety state until acknowledged without blocking its IPC receive loop.
- Start `quark-audio` before `quark-core`. After an audio restart, the supervisor reconnects every 50 ms for up to two seconds and replays its current `SET_SAFETY_STATE` before considering audio healthy. If connection or replay still fails, it continues the restart loop and never records the warning as delivered.

#### Fixed Warning Catalog

| State | Asset | Spoken message |
| --- | --- | --- |
| `NOT_FOCUSED` | `assets/warnings/not-focused.wav` | "Please focus on the road." |
| `MONITOR_UNAVAILABLE` | `assets/warnings/monitor-unavailable.wav` | "Driver monitor unavailable." |

- On entry to `NOT_FOCUSED`, the supervisor advances the safety epoch; audio cancels conversational playback, plays its warning immediately, and repeats it every three seconds while the state remains active.
- Start a ten-second silent calibration grace period when `quark-core` launches. If calibration completes, transition normally; if it has not completed when the grace period expires, play the unavailable warning and repeat it every five seconds while the state remains `MONITOR_UNAVAILABLE`.
- Camera/model errors during the grace period end the grace period immediately and play the unavailable warning. Manual recalibration after startup is not silent.
- `MONITOR_UNAVAILABLE` takes precedence and interrupts a `NOT_FOCUSED` warning. `FOCUSED` cancels future warning repeats but does not resume an interrupted conversation automatically.
- If `quark-core` misses its heartbeat, the supervisor advances the safety epoch and sends `SET_SAFETY_STATE(MONITOR_UNAVAILABLE)` directly to `quark-audio`. A restarted core cannot clear that warning until it reports a qualified current state under its new boot ID.

### F. Reliability and Process Supervision

Build a small `quark-supervisor` process because HAM is not installed on the current QNX image.

- Start and monitor `quark-audio`, `quark-core`, and `llama-server` independently.
- Restart a failed or unresponsive LLM without interrupting camera or attention monitoring.
- Restart `quark-core` after a missed heartbeat and request the fixed monitoring-unavailable warning from the surviving `quark-audio` process during recovery.
- Give camera capture, attention processing, safety control, and warning audio higher QNX scheduling priorities than STT, the LLM, general TTS, and UI work.
- If STT or the LLM is unavailable, retain attention monitoring, fixed warnings, keyboard controls, and a clear degraded-state message.

#### Supervisor Protocol

- The supervisor owns the named QNX endpoint `quark/supervisor`. It assigns a fresh 64-bit random boot ID each time it launches `quark-core` through `QUARK_BOOT_ID`; messages with an old or unknown boot ID are ignored.
- Core sends a fixed-size `CORE_HELLO` after initialization, then a synchronous `CORE_HEARTBEAT` every 250 ms from the safety-control thread. Each heartbeat contains protocol version, boot ID, monotonic sequence number, send timestamp, current `AttentionState`, and flags for `CALIBRATING`, fresh camera data, and successful safety-loop progress.
- Core sends `ATTENTION_STATE_CHANGED` immediately after committing a state transition, with the same header and the transition's monotonic timestamp. Bound this `MsgSend` to 200 ms with `TimerTimeout`. The supervisor replies only after it has advanced its safety epoch and synchronously applied the corresponding `SET_SAFETY_STATE` to audio; this is the warning path measured by the preemption deadline.
- The supervisor uses a monotonic receive timeout and treats eight missed heartbeat periods, two seconds total, a send failure, process exit, or a heartbeat without fresh camera/safety-loop flags as core failure. It sets `MONITOR_UNAVAILABLE`, applies that state to audio, terminates the stale core if necessary, and starts a new boot ID.
- During initial calibration, valid heartbeats with `CALIBRATING` retain the ten-second silent grace period. A core fault, stale camera flag, explicit camera/model error, or grace-period expiry ends the silence immediately.
- The supervisor is the sole owner of the effective safety state and safety epoch. It accepts state changes only from the current healthy boot ID and sends all audio state changes in epoch order, so a delayed `FOCUSED` report or stale clear can never override a newer failure warning.
- `quark-audio` sends `AUDIO_READY` to `quark/supervisor` after recreating its endpoint and opening/preloading the audio device. The supervisor then reconnects, replays the current safety state, waits for its acknowledgement, and only then marks audio healthy.
- The supervisor sends `PING` to audio every 250 ms when no other audio IPC has occurred. Process exit, a send failure, or three missed replies in 750 ms marks audio unhealthy and starts the same restart/reconnect/replay sequence.

## 4. Runtime Data and Boundaries

Define small interfaces between modules instead of sharing mutable global state:

- `AttentionSnapshot`: timestamp, `AttentionState`, face confidence, eye metrics, head pose, and source frame ID.
- `SpeechSegment`: captured PCM plus start/end monotonic timestamps.
- `Transcript`: normalized text, confidence metadata, and whether it contained the wake phrase.
- `AssistantRequest`: generation ID, source text, and cancellation state.
- `AssistantResponse`: generation ID, text, completion status, and error state.
- `AudioRequest`: priority, PCM/WAV payload, and cancellation generation.
- `AudioControlMessage`: fixed-size IPC message containing command, safety epoch/state, generation ID, text length, and optional 512-byte text payload.
- `SupervisorMessage`: fixed-size versioned IPC message containing message type, boot ID, sequence, monotonic timestamp, attention state, and health flags.

Camera, audio, and model workers use bounded latest-value or single-request buffers. No slow model may block camera capture, warning selection, UI input, or safety audio.

## 5. Codebase Structure

Refactor the existing `cockpit-assistant/` source into:

```text
cockpit-assistant/
  include/quark/         shared types and module interfaces
  src/app/               lifecycle and safety controller
  src/camera/            QNX camera capture and frame conversion
  src/attention/         face/landmark inference and safety evaluator
  src/audio/             capture, VAD, TTS, playback process, and arbitration
  src/assistant/         wake-phrase routing and llama client
  src/ui/                SDL3 + Dear ImGui interface
  src/supervisor/        process launch, heartbeat, and restart logic
  models/                model download manifest and checksums
  assets/                fixed warning audio
  third_party/           pinned source dependencies and license files
```

- Preserve the existing NV12, RGB-conversion, and TensorFlow Lite fixes.
- Remove style-transfer code and the old style-selection UI.
- Keep `green_lens` as a separate camera diagnostic utility.
- Use RAII for QNX, SDL, audio, camera, and model handles; avoid new global mutable state.
- Keep platform calls behind narrow wrappers so attention logic and request routing remain readable.
- Provide one documented build command and one deploy command. Do not commit generated build output.

## 6. Implementation Order

### Phase 1: Clean Baseline

- Build the existing camera/TensorFlow application from this repository.
- Remove style transfer and reorganize the current source into the module structure above.
- Establish SDL3 + Dear ImGui with the live QNX camera and keyboard text input.

### Phase 2: Complete the Basic Assistant

- Add always-on audio capture, VAD, Whisper transcription, and wake-phrase gating.
- Add `llama-server`, deterministic commands, conversation display, Flite TTS, and audio playback.
- Finish the complete `hey quark -> transcript -> answer -> speech` path before adding safety behavior.

### Phase 3: Add Driver Attention

- Add face landmarks, calibration, eye-closure measurement, normalized 2D pose scores, and the safety evaluator.
- Display the attention state and tune defaults for the actual camera position and demo driver.

### Phase 4: Connect Safety Preemption

- Make unsafe attention cancel STT, generation, and conversational TTS.
- Add fixed warnings, assistant lockout, explicit resume behavior, monitor-unavailable handling, and process supervision.
- Remove temporary compatibility code and document the final architecture and demo controls.

## 7. Completion Criteria

The product is complete when:

- It boots into the basic Quark UI with a live camera and one of the three defined attention states.
- QNX launches `quark-supervisor` automatically as `qnxuser` from an idempotent `post_startup.sh` hook after Screen, camera, and audio startup; normal runtime deployments do not require reinstalling the root-owned hook.
- Saying `hey quark` followed by a short question results in local transcription, a visible answer, and local speech without keyboard interaction.
- Keyboard questions use the same assistant pipeline.
- Closing both eyes, looking away, or leaving the frame changes the state to `NOT_FOCUSED`, interrupts an active assistant response, and plays the single focus warning.
- With audio healthy, target logs show conversational playback stopped within 100 ms and warning PCM submitted within 200 ms of every transition to `NOT_FOCUSED` or non-grace `MONITOR_UNAVAILABLE` while the LLM is under load.
- Killing and restarting either `quark-core` or `quark-audio` produces or restores the correct warning without accepting a stale state or silently losing subsequent warnings.
- Attention monitoring and fixed warnings continue when STT or the LLM is unavailable.
- The repository contains clean source, pinned dependencies, model provenance, build/deploy instructions, controls, and honest limitations.

## 8. Fixed Technical Choices

- Target: Raspberry Pi 4, AArch64 QNX 8.0.2, supported camera, monitor, keyboard/mouse, and USB audio headset.
- UI: SDL3 + Dear ImGui.
- Vision: existing TensorFlow Lite face detector plus MediaPipe Face Mesh landmarks.
- STT: quantized `whisper.cpp tiny.en` with always-on VAD and transcript-based wake-phrase gating.
- LLM: `Qwen2.5-0.5B-Instruct` Q4_K_M through QNX `llama.cpp`.
- TTS: Flite 2.2 for conversation; bundled WAV files for safety warnings.
- General assistant behavior is noncritical; attention classification and warning selection never use generated text.
- Style transfer and neural TTS are not part of the product.
