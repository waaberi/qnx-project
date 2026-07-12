#include "quark/ipc/protocol.h"

#include <cassert>
#include <cstring>

int main() {
  using namespace quark;
  using namespace quark::ipc;

  AudioControlMessage speak;
  speak.command = AudioCommand::SpeakText;
  const char valid[] = "Road caf\xC3\xA9";
  speak.text_length = static_cast<std::uint16_t>(sizeof(valid) - 1);
  std::memcpy(speak.text, valid, speak.text_length);
  assert(validate_audio_message(speak));

  speak.text[5] = static_cast<char>(0xC0);
  assert(!validate_audio_message(speak));

  speak.text_length = 481;
  assert(!validate_audio_message(speak));

  AudioControlMessage safety;
  safety.command = AudioCommand::SetSafetyState;
  safety.attention_state = AttentionState::NotFocused;
  safety.safety_epoch = 4;
  assert(validate_audio_message(safety));

  SupervisorMessage heartbeat;
  heartbeat.command = SupervisorCommand::CoreHeartbeat;
  heartbeat.boot_id = 42;
  heartbeat.attention_state = AttentionState::Focused;
  heartbeat.health_flags = FreshCameraData | SafetyLoopProgress;
  assert(validate_supervisor_message(heartbeat));

  heartbeat.boot_id = 0;
  assert(!validate_supervisor_message(heartbeat));
  return 0;
}
