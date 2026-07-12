#pragma once

#include <cstdint>
#include <string>

namespace quark {

using MonotonicNs = std::uint64_t;
using GenerationId = std::uint64_t;
using BootId = std::uint64_t;

enum class AttentionState : std::uint8_t {
  Focused = 0,
  NotFocused = 1,
  MonitorUnavailable = 2,
};

enum class MicrophoneState : std::uint8_t {
  Idle = 0,
  Listening = 1,
  Transcribing = 2,
  FollowUp = 3,
  Unavailable = 4,
};

struct AttentionSnapshot {
  MonotonicNs timestamp_ns{0};
  AttentionState state{AttentionState::MonitorUnavailable};
  float face_confidence{0.0F};
  float left_ear{0.0F};
  float right_ear{0.0F};
  float horizontal_pose{0.0F};
  float vertical_pose{0.0F};
  std::uint64_t source_frame_id{0};
};

struct AssistantRequest {
  GenerationId generation_id{0};
  std::string source_text;
};

struct AssistantResponse {
  GenerationId generation_id{0};
  std::string text;
  bool complete{false};
  std::string error;
};

const char* to_string(AttentionState state) noexcept;

}  // namespace quark
