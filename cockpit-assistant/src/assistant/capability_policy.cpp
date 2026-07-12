#include "quark/assistant/capability_policy.h"

namespace quark {
namespace assistant {

AssistantAvailability evaluate_availability(
    AttentionState attention_state, bool resume_required,
    bool microphone_healthy, bool transcriber_healthy) noexcept {
  AssistantAvailability availability;
  availability.typed_input_allowed =
      attention_state == AttentionState::Focused && !resume_required;
  availability.voice_input_allowed = availability.typed_input_allowed &&
                                     microphone_healthy &&
                                     transcriber_healthy;
  return availability;
}

}  // namespace assistant
}  // namespace quark
