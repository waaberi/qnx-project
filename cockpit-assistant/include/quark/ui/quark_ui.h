#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "quark/types.h"

namespace quark {
namespace ui {

struct ConversationLine {
  bool from_driver{false};
  std::string text;
};

struct FrameState {
  AttentionState attention_state{AttentionState::MonitorUnavailable};
  MicrophoneState microphone_state{MicrophoneState::Idle};
  bool assistant_allowed{false};
  bool muted{false};
  bool camera_frame_available{false};
  std::uint64_t camera_texture_id{0};
  int camera_width{0};
  int camera_height{0};
  std::string block_reason{"Driver monitor unavailable"};
  std::string transcript;
  std::string assistant_status{"Disabled"};
  std::vector<std::string> unavailable_components;
  std::vector<ConversationLine> conversation;
};

struct Actions {
  bool submit{false};
  bool recalibrate{false};
  bool toggle_mute{false};
  bool cancel{false};
  std::string submitted_text;
};

class QuarkUi {
 public:
  Actions render(const FrameState& state);
  void clear_input() noexcept;

 private:
  void render_camera_panel(const FrameState& state);
  void render_assistant_panel(const FrameState& state, Actions& actions);
  void render_warning_overlay(const FrameState& state);

  std::array<char, 512> input_{};
  bool assistant_was_allowed_{false};
  bool focus_question_next_frame_{true};
};

}  // namespace ui
}  // namespace quark
