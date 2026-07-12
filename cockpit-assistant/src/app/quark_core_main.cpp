#include <SDL3/SDL.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>

#include "imgui.h"
#include "imgui_impl_sdl3.h"
#include "imgui_impl_sdlrenderer3.h"
#include "quark/assistant/capability_policy.h"
#include "quark/assistant/command_router.h"
#include "quark/assistant/local_assistant.h"
#include "quark/assistant/transcript_gate.h"
#include "quark/assistant/voice_capture.h"
#include "quark/assistant/whisper_transcriber.h"
#include "quark/attention/attention_monitor.h"
#include "quark/camera/camera_capture.h"
#include "quark/ipc/protocol.h"
#include "quark/ipc/transport.h"
#include "quark/ui/quark_ui.h"

namespace {

int frame_limit(int argc, char** argv) {
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::strcmp(argv[i], "--frames") == 0) {
      char* end = nullptr;
      const long value = std::strtol(argv[i + 1], &end, 10);
      if (end != argv[i + 1] && *end == '\0' && value > 0 && value <= 1000000) {
        return static_cast<int>(value);
      }
      return -1;
    }
  }
  return 0;
}

bool has_flag(int argc, char** argv, const char* flag) noexcept {
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], flag) == 0) {
      return true;
    }
  }
  return false;
}

bool retarget_windowless_input_event(SDL_Event& event,
                                     SDL_Window* window) noexcept {
#if defined(__QNXNTO__)
  const SDL_WindowID window_id = SDL_GetWindowID(window);
  switch (event.type) {
    case SDL_EVENT_KEY_DOWN:
    case SDL_EVENT_KEY_UP:
      if (event.key.windowID == 0) {
        event.key.windowID = window_id;
        return true;
      }
      break;
    case SDL_EVENT_MOUSE_MOTION:
      if (event.motion.windowID == 0) {
        event.motion.windowID = window_id;
        return true;
      }
      break;
    case SDL_EVENT_MOUSE_BUTTON_DOWN:
    case SDL_EVENT_MOUSE_BUTTON_UP:
      if (event.button.windowID == 0) {
        event.button.windowID = window_id;
        return true;
      }
      break;
    case SDL_EVENT_MOUSE_WHEEL:
      if (event.wheel.windowID == 0) {
        event.wheel.windowID = window_id;
        return true;
      }
      break;
    default:
      break;
  }
#else
  (void)event;
  (void)window;
#endif
  return false;
}

void add_qnx_printable_character(const SDL_KeyboardEvent& event) noexcept {
#if defined(__QNXNTO__)
  if (event.type != SDL_EVENT_KEY_DOWN) return;
  const SDL_Keymod command_modifiers = static_cast<SDL_Keymod>(
      SDL_KMOD_CTRL | SDL_KMOD_ALT | SDL_KMOD_GUI);
  if ((event.mod & command_modifiers) != 0) return;
  const SDL_Keycode key =
      SDL_GetKeyFromScancode(event.scancode, event.mod, false);
  if (key >= 0x20 && key <= 0x7e) {
    ImGui::GetIO().AddInputCharacter(static_cast<unsigned int>(key));
  }
#else
  (void)event;
#endif
}

std::uint64_t monotonic_ms() noexcept {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

}  // namespace

int main(int argc, char** argv) {
  const int maximum_frames = frame_limit(argc, argv);
  const bool require_camera = has_flag(argc, argv, "--require-camera");
  if (maximum_frames < 0) {
    SDL_Log("usage: %s [--frames positive-integer]", argv[0]);
    return EXIT_FAILURE;
  }

  if (!SDL_Init(SDL_INIT_VIDEO)) {
    SDL_Log("SDL_Init failed: %s", SDL_GetError());
    return EXIT_FAILURE;
  }

  SDL_Window* window = SDL_CreateWindow("Quark", 1280, 720, 0);
  if (window == nullptr) {
    SDL_Log("SDL_CreateWindow failed: %s", SDL_GetError());
    SDL_Quit();
    return EXIT_FAILURE;
  }
  SDL_Renderer* renderer = SDL_CreateRenderer(window, nullptr);
  if (renderer == nullptr) {
    SDL_Log("SDL_CreateRenderer failed: %s", SDL_GetError());
    SDL_DestroyWindow(window);
    SDL_Quit();
    return EXIT_FAILURE;
  }

  IMGUI_CHECKVERSION();
  ImGui::CreateContext();
  bool imgui_sdl_ready = ImGui_ImplSDL3_InitForSDLRenderer(window, renderer);
  bool imgui_renderer_ready = false;
  if (imgui_sdl_ready) {
    imgui_renderer_ready = ImGui_ImplSDLRenderer3_Init(renderer);
  }
  if (!imgui_sdl_ready || !imgui_renderer_ready) {
    SDL_Log("Dear ImGui initialization failed");
    if (imgui_sdl_ready) {
      ImGui_ImplSDL3_Shutdown();
    }
    ImGui::DestroyContext();
    SDL_DestroyRenderer(renderer);
    SDL_DestroyWindow(window);
    SDL_Quit();
    return EXIT_FAILURE;
  }
  quark::ui::QuarkUi ui;
  quark::camera::CameraCapture camera;
  quark::attention::AttentionMonitor monitor(
      quark::attention::AttentionMonitorOptions{{
          "mlModels/tflite/face_detection_full_range.tflite",
          "models/face_landmark.tflite",
      }});
  quark::assistant::VoiceCapture voice;
  quark::assistant::WhisperTranscriber transcriber;
  quark::assistant::TranscriptGate transcript_gate;
  quark::assistant::LocalAssistant assistant;
  quark::ipc::NamedClient audio_client(quark::ipc::kAudioEndpoint);
  SDL_Texture* camera_texture = nullptr;
  std::uint64_t observed_frame_id = 0;
  quark::camera::RgbaFrame camera_frame;
  const bool camera_started = camera.start();
  const bool monitor_started = monitor.start();
  if (!camera_started) {
    monitor.report_camera_failure(camera.error());
  }
  const bool voice_started = voice.start();
  const bool transcriber_started =
      voice_started && transcriber.start("models/ggml-tiny.en-q5_1.bin");
  const bool assistant_worker_started = assistant.start();
  quark::ui::FrameState state;
  state.attention_state = quark::AttentionState::MonitorUnavailable;
  state.assistant_allowed = false;
  state.block_reason = camera_started && monitor_started
                           ? "Calibrating driver attention"
                           : monitor.status().error;
  state.assistant_status = "Disabled (fail-closed)";
  if (!monitor_started) {
    state.unavailable_components.push_back("attention monitor: " +
                                           monitor.status().error);
  }
  if (!camera_started) {
    state.unavailable_components.insert(state.unavailable_components.begin(), "camera");
  }
  if (!voice_started) {
    state.unavailable_components.insert(state.unavailable_components.begin(),
                                        "microphone: " + voice.error());
  }
  if (voice_started && !transcriber_started) {
    state.unavailable_components.push_back("speech transcription: " +
                                           transcriber.error());
  }
  if (!assistant_worker_started) {
    state.unavailable_components.push_back("assistant worker");
  }
  std::string last_answer;
  std::string stt_error;
  std::string llm_error;
  std::string audio_error;
  bool audio_conversation_active = false;
  auto next_audio_status_poll = std::chrono::steady_clock::now();
  auto next_attention_log =
      std::chrono::steady_clock::now() + std::chrono::seconds(5);
  bool resume_required = false;
  quark::AttentionState observed_attention_state = state.attention_state;
  auto cancel_conversation = [&] {
    assistant.cancel();
    transcriber.cancel();
    audio_conversation_active = false;
    voice.set_tts_playing(false);
    quark::ipc::AudioControlMessage cancel;
    cancel.command = quark::ipc::AudioCommand::CancelConversation;
    quark::ipc::AudioReply reply;
    (void)audio_client.send(cancel, reply,
                            quark::ipc::RetryPolicy::ReconnectOnce);
  };
  auto publish_answer = [&](std::string answer, quark::GenerationId generation) {
    if (answer.empty()) return;
    last_answer = answer;
    state.conversation.push_back({false, answer});
    quark::ipc::AudioControlMessage message;
    message.command = quark::ipc::AudioCommand::SpeakText;
    message.generation_id = generation == 0 ? 1 : generation;
    message.text_length = static_cast<std::uint16_t>(
        std::min(answer.size(), quark::ipc::kMaxAssistantBytes));
    std::memcpy(message.text, answer.data(), message.text_length);
    quark::ipc::AudioReply reply;
    const quark::ipc::SendResult sent = audio_client.send(
        message, reply, quark::ipc::RetryPolicy::ReconnectOnce);
    if (sent.sent && sent.reply_status == 0 &&
        reply.status == quark::ipc::ReplyStatus::Ok) {
      audio_error.clear();
      audio_conversation_active = true;
      voice.set_tts_playing(true);
      transcript_gate.on_tts_playback_started();
    } else {
      audio_error = "local audio service unavailable";
    }
  };
  auto route_request = [&](const std::string& request) {
    const auto command =
        quark::assistant::parse_deterministic_command(request);
    if (command == quark::assistant::DeterministicCommand::resume) {
      if (state.attention_state == quark::AttentionState::Focused) {
        resume_required = false;
        state.assistant_allowed = true;
        state.block_reason.clear();
      }
      return;
    }
    if (!state.assistant_allowed) return;

    state.conversation.push_back({true, request});
    if (command == quark::assistant::DeterministicCommand::status) {
      publish_answer("Driver monitor focused. Local assistant ready.", 1);
    } else if (command == quark::assistant::DeterministicCommand::repeat) {
      publish_answer(last_answer, 1);
    } else if (command == quark::assistant::DeterministicCommand::mute) {
      state.muted = true;
      transcript_gate.on_mute();
      transcriber.cancel();
      voice.set_muted(true);
    } else if (command == quark::assistant::DeterministicCommand::clear) {
      state.conversation.clear();
    } else if (command ==
               quark::assistant::DeterministicCommand::recalibrate) {
      resume_required = false;
      monitor.request_recalibration();
    } else if (command == quark::assistant::DeterministicCommand::none) {
      llm_error.clear();
      (void)assistant.submit(request);
    }
  };

  bool running = true;
  int rendered_frames = 0;
  bool keyboard_fallback_logged = false;
  while (running) {
    SDL_Event event;
    while (SDL_PollEvent(&event)) {
      const bool window_was_missing =
          retarget_windowless_input_event(event, window);
      const bool keyboard_fallback =
          (event.type == SDL_EVENT_KEY_DOWN ||
           event.type == SDL_EVENT_KEY_UP) &&
          (window_was_missing || !SDL_TextInputActive(window));
      ImGui_ImplSDL3_ProcessEvent(&event);
      if (keyboard_fallback) {
        add_qnx_printable_character(event.key);
        if (!keyboard_fallback_logged) {
          SDL_Log("QNX keyboard fallback active");
          keyboard_fallback_logged = true;
        }
      }
      if (event.type == SDL_EVENT_QUIT || event.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED) {
        running = false;
      }
    }

    if (camera.latest(observed_frame_id, camera_frame)) {
      if (!state.camera_frame_available) {
        SDL_Log("camera frame available: %dx%d", camera_frame.width,
                camera_frame.height);
      }
      if (camera_texture == nullptr || state.camera_width != camera_frame.width ||
          state.camera_height != camera_frame.height) {
        if (camera_texture != nullptr) {
          SDL_DestroyTexture(camera_texture);
        }
        camera_texture = SDL_CreateTexture(renderer, SDL_PIXELFORMAT_RGBA32,
                                           SDL_TEXTUREACCESS_STREAMING,
                                           camera_frame.width, camera_frame.height);
      }
      if (camera_texture != nullptr &&
          SDL_UpdateTexture(camera_texture, nullptr, camera_frame.pixels.data(),
                            camera_frame.width * 4)) {
        state.camera_frame_available = true;
        state.camera_texture_id = static_cast<std::uint64_t>(
            reinterpret_cast<std::uintptr_t>(camera_texture));
        state.camera_width = camera_frame.width;
        state.camera_height = camera_frame.height;
      }
      (void)monitor.submit_frame(std::move(camera_frame));
    }
    if (!camera.healthy()) {
      state.camera_frame_available = false;
      monitor.report_camera_failure(camera.error());
    }

    const quark::attention::AttentionMonitorStatus monitor_status =
        monitor.status();
    const auto attention_log_time = std::chrono::steady_clock::now();
    if (attention_log_time >= next_audio_status_poll) {
      quark::ipc::AudioControlMessage ping;
      ping.command = quark::ipc::AudioCommand::Ping;
      quark::ipc::AudioReply reply;
      const quark::ipc::SendResult sent = audio_client.send(
          ping, reply, quark::ipc::RetryPolicy::ReconnectOnce);
      if (sent.sent && sent.reply_status == 0 &&
          reply.status == quark::ipc::ReplyStatus::Ok) {
        audio_error.clear();
        const bool active =
            (reply.status_flags & quark::ipc::ConversationActive) != 0U;
        if (active && !audio_conversation_active) {
          transcript_gate.on_tts_playback_started();
        }
        audio_conversation_active = active;
        voice.set_tts_playing(active);
      } else {
        audio_error = "local audio service unavailable";
      }
      next_audio_status_poll =
          attention_log_time + std::chrono::milliseconds(100);
    }
    if (attention_log_time >= next_attention_log) {
      SDL_Log("attention health state=%s fresh=%s calibrating=%s "
              "submitted=%llu inferred=%llu samples=%llu inference=%s "
              "counts=%llu/%llu/%llu/%llu "
              "face=%.3f presence=%.3f ear=%.3f/%.3f pose=%.3f/%.3f "
              "error=%s",
              quark::to_string(monitor_status.snapshot.state),
              monitor_status.fresh_camera_data ? "yes" : "no",
              monitor_status.calibrating ? "yes" : "no",
              static_cast<unsigned long long>(
                  monitor_status.submitted_frames),
              static_cast<unsigned long long>(monitor_status.inferred_frames),
              static_cast<unsigned long long>(
                  monitor_status.calibration_samples),
              quark::attention::inference_status_name(
                  monitor_status.last_inference_status),
              static_cast<unsigned long long>(
                  monitor_status.successful_inferences),
              static_cast<unsigned long long>(
                  monitor_status.no_face_inferences),
              static_cast<unsigned long long>(
                  monitor_status.landmark_presence_rejections),
              static_cast<unsigned long long>(
                  monitor_status.invalid_landmark_inferences),
              monitor_status.last_face_confidence,
              monitor_status.last_landmark_presence,
              monitor_status.last_left_ear,
              monitor_status.last_right_ear,
              monitor_status.last_horizontal_pose,
              monitor_status.last_vertical_pose,
              monitor_status.error.empty() ? "none"
                                           : monitor_status.error.c_str());
      next_attention_log = attention_log_time + std::chrono::seconds(5);
    }
    state.attention_state = monitor_status.snapshot.state;
    if (state.attention_state != observed_attention_state) {
      observed_attention_state = state.attention_state;
      SDL_Log("attention state=%s submitted=%llu inferred=%llu error=%s",
              quark::to_string(state.attention_state),
              static_cast<unsigned long long>(
                  monitor_status.submitted_frames),
              static_cast<unsigned long long>(monitor_status.inferred_frames),
              monitor_status.error.empty() ? "none"
                                           : monitor_status.error.c_str());
      if (state.attention_state != quark::AttentionState::Focused) {
        if (state.attention_state == quark::AttentionState::NotFocused) {
          resume_required = true;
        }
        transcript_gate.on_safety_preemption();
        cancel_conversation();
      } else {
        resume_required = false;
      }
    }
    const quark::assistant::AssistantAvailability availability =
        quark::assistant::evaluate_availability(
            state.attention_state, resume_required, voice.healthy(),
            transcriber_started && transcriber.healthy());
    state.assistant_allowed = availability.typed_input_allowed;
    if (state.attention_state == quark::AttentionState::NotFocused) {
      state.block_reason = "Driver attention is not focused";
    } else if (state.attention_state ==
               quark::AttentionState::MonitorUnavailable) {
      state.block_reason = monitor_status.calibrating
                               ? "Calibrating driver attention"
                               : monitor_status.error;
      if (state.block_reason.empty()) {
        state.block_reason = "Driver monitor unavailable";
      }
    } else if (resume_required) {
      state.block_reason = "Attention restored; press Resume";
    } else {
      state.block_reason.clear();
    }
    voice.set_muted(state.muted ||
                    state.attention_state != quark::AttentionState::Focused);
    transcript_gate.expire(monotonic_ms());
    if (auto segment = voice.take_completed_segment()) {
      if (!state.muted &&
          state.attention_state == quark::AttentionState::Focused) {
        transcriber.submit(std::move(*segment));
      }
    }
    if (const auto transcription = transcriber.take_result()) {
      if (transcription->complete) {
        stt_error.clear();
        const quark::assistant::TranscriptGateResult accepted =
            transcript_gate.accept(transcription->text, monotonic_ms());
        state.transcript = accepted.normalized_transcript;
        if (accepted.contained_wake_phrase &&
            state.attention_state == quark::AttentionState::Focused) {
          resume_required = false;
          state.assistant_allowed = true;
          state.block_reason.clear();
        }
        if (accepted.disposition ==
            quark::assistant::TranscriptDisposition::request) {
          route_request(accepted.request_text);
        }
      } else {
        stt_error = transcription->error;
      }
    }
    if (!voice.healthy()) {
      state.microphone_state = quark::MicrophoneState::Unavailable;
    } else if (transcriber.busy()) {
      state.microphone_state = quark::MicrophoneState::Transcribing;
    } else if (transcript_gate.state() ==
               quark::assistant::WakeGateState::follow_up) {
      state.microphone_state = quark::MicrophoneState::FollowUp;
    } else {
      state.microphone_state = voice.state();
    }
    if (!transcriber.healthy() && !transcriber.error().empty()) {
      stt_error = transcriber.error();
    }
    if (assistant.busy()) {
      state.assistant_status = "Thinking";
    } else if (!llm_error.empty()) {
      state.assistant_status = "LLM unavailable: " + llm_error;
    } else if (!assistant_worker_started) {
      state.assistant_status = "LLM unavailable";
    } else if (resume_required &&
               state.attention_state == quark::AttentionState::Focused) {
      state.assistant_status = "Resume required";
    } else if (state.attention_state == quark::AttentionState::NotFocused) {
      state.assistant_status = "Disabled (driver not focused)";
    } else if (!state.assistant_allowed) {
      state.assistant_status = "Disabled (monitor unavailable)";
    } else if (!availability.voice_input_allowed && !audio_error.empty()) {
      state.assistant_status = "Ready (typed text only)";
    } else if (!availability.voice_input_allowed) {
      if (!voice.healthy()) {
        state.assistant_status = "Ready (typed input only; no microphone)";
      } else if (!stt_error.empty()) {
        state.assistant_status = "Ready (typed input only; STT unavailable)";
      } else {
        state.assistant_status = "Ready (typed input only; speech loading)";
      }
    } else if (!audio_error.empty()) {
      state.assistant_status = "Ready (text responses only)";
    } else {
      state.assistant_status = "Ready";
    }
    if (const auto response = assistant.take_response()) {
      if (response->complete) {
        SDL_Log("assistant response completed generation=%llu",
                static_cast<unsigned long long>(response->generation_id));
        llm_error.clear();
        publish_answer(response->text, response->generation_id);
      } else {
        SDL_Log("assistant response failed generation=%llu error=%s",
                static_cast<unsigned long long>(response->generation_id),
                response->error.c_str());
        llm_error = response->error;
      }
    }

    ImGui_ImplSDLRenderer3_NewFrame();
    ImGui_ImplSDL3_NewFrame();
    ImGui::NewFrame();
    const quark::ui::Actions actions = ui.render(state);
    if (actions.toggle_mute) {
      state.muted = !state.muted;
      if (state.muted) {
        transcript_gate.on_mute();
        transcriber.cancel();
      }
      voice.set_muted(state.muted ||
                      state.attention_state != quark::AttentionState::Focused);
    }
    if (actions.cancel) {
      transcript_gate.reset();
      cancel_conversation();
    }
    if (actions.recalibrate) {
      resume_required = false;
      monitor.request_recalibration();
    }
    if (actions.resume &&
        state.attention_state == quark::AttentionState::Focused) {
      resume_required = false;
      state.assistant_allowed = true;
      state.block_reason.clear();
    }
    if (actions.submit && state.assistant_allowed) {
      route_request(actions.submitted_text);
    }
    ImGui::Render();

    SDL_SetRenderDrawColor(renderer, 20, 20, 20, 255);
    if (!SDL_RenderClear(renderer)) {
      SDL_Log("SDL_RenderClear failed: %s", SDL_GetError());
      running = false;
    } else {
      ImGui_ImplSDLRenderer3_RenderDrawData(ImGui::GetDrawData(), renderer);
      SDL_RenderPresent(renderer);
    }

    ++rendered_frames;
    if (maximum_frames > 0 && rendered_frames >= maximum_frames) {
      running = false;
    }
  }

  ImGui_ImplSDLRenderer3_Shutdown();
  ImGui_ImplSDL3_Shutdown();
  ImGui::DestroyContext();
  voice.stop();
  transcriber.stop();
  assistant.stop();
  monitor.stop();
  camera.stop();
  if (camera_texture != nullptr) {
    SDL_DestroyTexture(camera_texture);
  }
  SDL_DestroyRenderer(renderer);
  SDL_DestroyWindow(window);
  SDL_Quit();
  if (require_camera && observed_frame_id == 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
