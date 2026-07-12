#include <SDL3/SDL.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <string>

#include "imgui.h"
#include "imgui_impl_sdl3.h"
#include "imgui_impl_sdlrenderer3.h"
#include "quark/assistant/command_router.h"
#include "quark/assistant/local_assistant.h"
#include "quark/assistant/voice_capture.h"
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
  const bool assistant_worker_started = assistant.start();
  quark::ui::FrameState state;
  state.attention_state = quark::AttentionState::MonitorUnavailable;
  state.assistant_allowed = false;
  state.block_reason = camera_started && monitor_started
                           ? "Calibrating driver attention"
                           : monitor.status().error;
  state.assistant_status = "Disabled (fail-closed)";
  state.unavailable_components = {"attention monitor", "speech transcription",
                                  "LLM", "TTS"};
  if (!camera_started) {
    state.unavailable_components.insert(state.unavailable_components.begin(), "camera");
  }
  if (!voice_started) {
    state.unavailable_components.insert(state.unavailable_components.begin(),
                                        "microphone: " + voice.error());
  }
  if (!assistant_worker_started) {
    state.unavailable_components.push_back("assistant worker");
  }
  std::string last_answer;
  auto next_attention_log =
      std::chrono::steady_clock::now() + std::chrono::seconds(5);
  bool resume_required = false;
  quark::AttentionState observed_attention_state = state.attention_state;
  auto cancel_conversation = [&] {
    assistant.cancel();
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
    (void)audio_client.send(message, reply,
                            quark::ipc::RetryPolicy::ReconnectOnce);
  };

  bool running = true;
  int rendered_frames = 0;
  while (running) {
    SDL_Event event;
    while (SDL_PollEvent(&event)) {
      ImGui_ImplSDL3_ProcessEvent(&event);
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
    if (attention_log_time >= next_attention_log) {
      SDL_Log("attention health state=%s fresh=%s calibrating=%s "
              "submitted=%llu inferred=%llu samples=%llu error=%s",
              quark::to_string(monitor_status.snapshot.state),
              monitor_status.fresh_camera_data ? "yes" : "no",
              monitor_status.calibrating ? "yes" : "no",
              static_cast<unsigned long long>(
                  monitor_status.submitted_frames),
              static_cast<unsigned long long>(monitor_status.inferred_frames),
              static_cast<unsigned long long>(
                  monitor_status.calibration_samples),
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
        cancel_conversation();
      }
    }
    state.assistant_allowed =
        state.attention_state == quark::AttentionState::Focused &&
        !resume_required;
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
    state.microphone_state = voice.state();
    state.assistant_status = assistant.busy() ? "Thinking" :
        (state.assistant_allowed ? "Ready" : "Disabled (fail-closed)");
    if (const auto response = assistant.take_response()) {
      if (response->complete) {
        publish_answer(response->text, response->generation_id);
      } else {
        state.assistant_status = "LLM unavailable: " + response->error;
      }
    }

    ImGui_ImplSDLRenderer3_NewFrame();
    ImGui_ImplSDL3_NewFrame();
    ImGui::NewFrame();
    const quark::ui::Actions actions = ui.render(state);
    if (actions.toggle_mute) {
      state.muted = !state.muted;
      voice.set_muted(state.muted ||
                      state.attention_state != quark::AttentionState::Focused);
    }
    if (actions.cancel) {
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
      state.conversation.push_back({true, actions.submitted_text});
      const auto command = quark::assistant::parse_deterministic_command(
          actions.submitted_text);
      if (command == quark::assistant::DeterministicCommand::status) {
        publish_answer("Driver monitor focused. Local assistant ready.", 1);
      } else if (command == quark::assistant::DeterministicCommand::repeat) {
        publish_answer(last_answer, 1);
      } else if (command == quark::assistant::DeterministicCommand::mute) {
        state.muted = true;
        voice.set_muted(true);
      } else if (command == quark::assistant::DeterministicCommand::clear) {
        state.conversation.clear();
      } else if (command ==
                 quark::assistant::DeterministicCommand::recalibrate) {
        resume_required = false;
        monitor.request_recalibration();
      } else if (command == quark::assistant::DeterministicCommand::none) {
        (void)assistant.submit(actions.submitted_text);
      }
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
