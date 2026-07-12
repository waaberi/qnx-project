#include "quark/ui/quark_ui.h"

#include <algorithm>
#include <cstddef>

#include "imgui.h"

namespace quark {
namespace ui {
namespace {

const char* microphone_label(MicrophoneState state) noexcept {
  switch (state) {
    case MicrophoneState::Idle:
      return "IDLE";
    case MicrophoneState::Listening:
      return "LISTENING";
    case MicrophoneState::Transcribing:
      return "TRANSCRIBING";
    case MicrophoneState::FollowUp:
      return "FOLLOW_UP";
    case MicrophoneState::Unavailable:
      return "UNAVAILABLE";
  }
  return "UNAVAILABLE";
}

ImVec2 fit_image(int width, int height, const ImVec2& available) noexcept {
  if (width <= 0 || height <= 0 || available.x <= 0.0F || available.y <= 0.0F) {
    return ImVec2(0.0F, 0.0F);
  }
  const float scale = std::min(available.x / static_cast<float>(width),
                               available.y / static_cast<float>(height));
  return ImVec2(static_cast<float>(width) * scale,
                static_cast<float>(height) * scale);
}

}  // namespace

Actions QuarkUi::render(const FrameState& state) {
  Actions actions;
  const ImGuiViewport* viewport = ImGui::GetMainViewport();
  ImGui::SetNextWindowPos(viewport->WorkPos);
  ImGui::SetNextWindowSize(viewport->WorkSize);
  ImGui::Begin("Quark", nullptr,
               ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoResize |
                   ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings);

  const float spacing = ImGui::GetStyle().ItemSpacing.x;
  const float left_width = std::max(0.0F, ImGui::GetContentRegionAvail().x * 0.70F - spacing);
  ImGui::BeginChild("Driver view", ImVec2(left_width, 0.0F),
                    ImGuiChildFlags_Borders);
  render_camera_panel(state);
  ImGui::EndChild();

  ImGui::SameLine();
  ImGui::BeginChild("Assistant", ImVec2(0.0F, 0.0F), ImGuiChildFlags_Borders);
  render_assistant_panel(state, actions);
  ImGui::EndChild();
  ImGui::End();

  render_warning_overlay(state);
  // A button or click elsewhere may deactivate the Question field. Wait until
  // every control has processed the current mouse event, then restore keyboard
  // focus on the following frame so the click itself is never swallowed.
  if (state.assistant_allowed && !ImGui::IsAnyItemActive()) {
    focus_question_next_frame_ = true;
  }
  assistant_was_allowed_ = state.assistant_allowed;
  return actions;
}

void QuarkUi::clear_input() noexcept { input_.fill('\0'); }

void QuarkUi::render_camera_panel(const FrameState& state) {
  ImGui::Text("Driver attention: %s", to_string(state.attention_state));
  if (!state.assistant_allowed && !state.block_reason.empty()) {
    ImGui::TextWrapped("Assistant blocked: %s", state.block_reason.c_str());
  }
  ImGui::Separator();

  if (state.camera_frame_available && state.camera_texture_id != 0) {
    const ImVec2 image_size = fit_image(state.camera_width, state.camera_height,
                                        ImGui::GetContentRegionAvail());
    ImGui::Image(ImTextureRef(static_cast<ImTextureID>(state.camera_texture_id)),
                 image_size);
  } else {
    ImGui::TextUnformatted("No camera frame available.");
  }
}

void QuarkUi::render_assistant_panel(const FrameState& state, Actions& actions) {
  ImGui::Text("Microphone: %s", microphone_label(state.microphone_state));
  ImGui::Text("Assistant: %s", state.assistant_status.c_str());
  if (!state.transcript.empty()) {
    ImGui::TextWrapped("Transcript: %s", state.transcript.c_str());
  }
  if (!state.unavailable_components.empty()) {
    ImGui::TextUnformatted("Unavailable:");
    for (const std::string& component : state.unavailable_components) {
      ImGui::BulletText("%s", component.c_str());
    }
  }

  ImGui::Separator();
  const float controls_height = ImGui::GetFrameHeightWithSpacing() * 4.0F;
  ImGui::BeginChild("Conversation log", ImVec2(0.0F, -controls_height),
                    ImGuiChildFlags_Borders);
  for (const ConversationLine& line : state.conversation) {
    ImGui::TextWrapped("%s: %s", line.from_driver ? "Driver" : "Quark",
                       line.text.c_str());
  }
  ImGui::EndChild();

  if (state.assistant_allowed &&
      (!assistant_was_allowed_ || focus_question_next_frame_)) {
    ImGui::SetKeyboardFocusHere();
    focus_question_next_frame_ = false;
  }
  const bool enter = ImGui::InputText("Question", input_.data(), input_.size(),
                                      ImGuiInputTextFlags_EnterReturnsTrue);
  const bool can_submit = state.assistant_allowed && input_[0] != '\0';
  ImGui::BeginDisabled(!can_submit);
  if (ImGui::Button("Ask") || (enter && can_submit)) {
    actions.submit = true;
    actions.submitted_text = input_.data();
    clear_input();
    focus_question_next_frame_ = true;
  }
  ImGui::EndDisabled();
  ImGui::SameLine();
  if (ImGui::Button(state.muted ? "Unmute" : "Mute")) {
    actions.toggle_mute = true;
    focus_question_next_frame_ = true;
  }
  ImGui::SameLine();
  if (ImGui::Button("Cancel")) {
    actions.cancel = true;
    focus_question_next_frame_ = true;
  }
  if (ImGui::Button("Recalibrate")) {
    actions.recalibrate = true;
    focus_question_next_frame_ = true;
  }
}

void QuarkUi::render_warning_overlay(const FrameState& state) {
  if (state.attention_state == AttentionState::Focused) {
    return;
  }

  const ImGuiViewport* viewport = ImGui::GetMainViewport();
  ImGui::SetNextWindowPos(ImVec2(viewport->WorkPos.x,
                                viewport->WorkPos.y + viewport->WorkSize.y * 0.35F));
  ImGui::SetNextWindowSize(ImVec2(viewport->WorkSize.x,
                                 viewport->WorkSize.y * 0.30F));
  ImGui::SetNextWindowBgAlpha(0.96F);
  ImGui::PushStyleColor(ImGuiCol_WindowBg,
                        state.attention_state == AttentionState::NotFocused
                            ? ImVec4(0.65F, 0.0F, 0.0F, 1.0F)
                            : ImVec4(0.55F, 0.30F, 0.0F, 1.0F));
  ImGui::Begin("Safety warning", nullptr,
               ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                   ImGuiWindowFlags_NoSavedSettings |
                   ImGuiWindowFlags_NoBringToFrontOnFocus);
  const char* warning = state.attention_state == AttentionState::NotFocused
                            ? "PLEASE FOCUS ON THE ROAD"
                            : "DRIVER MONITOR UNAVAILABLE\nASSISTANT DISABLED";
  const ImVec2 text_size = ImGui::CalcTextSize(warning);
  ImGui::SetCursorPos(ImVec2(
      std::max(0.0F, (ImGui::GetWindowSize().x - text_size.x) * 0.5F),
      std::max(0.0F, (ImGui::GetWindowSize().y - text_size.y) * 0.5F)));
  ImGui::TextUnformatted(warning);
  ImGui::End();
  ImGui::PopStyleColor();
}

}  // namespace ui
}  // namespace quark
