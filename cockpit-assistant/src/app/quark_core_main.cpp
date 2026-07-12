#include <SDL3/SDL.h>

#include <cstdlib>
#include <cstring>
#include <string>

#include "imgui.h"
#include "imgui_impl_sdl3.h"
#include "imgui_impl_sdlrenderer3.h"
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

}  // namespace

int main(int argc, char** argv) {
  const int maximum_frames = frame_limit(argc, argv);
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
  quark::ui::FrameState state;
  state.attention_state = quark::AttentionState::MonitorUnavailable;
  state.assistant_allowed = false;
  state.block_reason = "Camera and attention inference are not initialized";
  state.assistant_status = "Disabled (fail-closed)";
  state.unavailable_components = {"camera", "attention monitor", "speech", "LLM", "TTS"};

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

    ImGui_ImplSDLRenderer3_NewFrame();
    ImGui_ImplSDL3_NewFrame();
    ImGui::NewFrame();
    (void)ui.render(state);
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
  SDL_DestroyRenderer(renderer);
  SDL_DestroyWindow(window);
  SDL_Quit();
  return EXIT_SUCCESS;
}
