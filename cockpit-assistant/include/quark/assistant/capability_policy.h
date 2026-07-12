#pragma once

#include "quark/types.h"

namespace quark {
namespace assistant {

struct AssistantAvailability {
  bool typed_input_allowed{false};
  bool voice_input_allowed{false};
};

AssistantAvailability evaluate_availability(
    AttentionState attention_state, bool resume_required,
    bool microphone_healthy, bool transcriber_healthy) noexcept;

}  // namespace assistant
}  // namespace quark
