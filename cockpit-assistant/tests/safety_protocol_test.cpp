#include "quark/audio/arbiter.h"
#include "quark/supervisor/safety_authority.h"

#include <cassert>

int main() {
  using namespace quark;

  audio::Arbiter audio;
  assert(!audio.conversation_allowed());
  assert(audio.apply_safety(1, AttentionState::Focused, 0) ==
         audio::SafetyApplyResult::Applied);
  assert(audio.begin_conversation(9));
  assert(audio.apply_safety(2, AttentionState::NotFocused, 100) ==
         audio::SafetyApplyResult::Applied);
  assert(!audio.conversation_active());
  assert(audio.last_cancelled_generation() == 9);
  assert(audio.warning_due(100));
  audio.warning_submitted(100);
  assert(!audio.warning_due(2999999999ULL));
  assert(audio.warning_due(3000000100ULL));
  assert(audio.apply_safety(1, AttentionState::Focused, 200) ==
         audio::SafetyApplyResult::StaleEpoch);
  assert(audio.apply_safety(2, AttentionState::Focused, 200) ==
         audio::SafetyApplyResult::ConflictingEpoch);

  supervisor::SafetyAuthority authority(0);
  authority.begin_core_boot(44, 0);
  ipc::SupervisorMessage hello;
  hello.command = ipc::SupervisorCommand::CoreHello;
  hello.boot_id = 44;
  hello.sequence = 1;
  assert(!authority.on_core_hello(hello, 100).send_to_audio);

  ipc::SupervisorMessage heartbeat;
  heartbeat.command = ipc::SupervisorCommand::CoreHeartbeat;
  heartbeat.boot_id = 44;
  heartbeat.sequence = 2;
  heartbeat.health_flags = ipc::Calibrating | ipc::FreshCameraData |
                           ipc::SafetyLoopProgress;
  heartbeat.attention_state = AttentionState::MonitorUnavailable;
  assert(!authority.on_heartbeat(heartbeat, 250000000ULL).send_to_audio);

  heartbeat.sequence = 3;
  heartbeat.health_flags = ipc::FreshCameraData | ipc::SafetyLoopProgress;
  heartbeat.attention_state = AttentionState::Focused;
  const auto focused = authority.on_heartbeat(heartbeat, 500000000ULL);
  assert(focused.send_to_audio);
  assert(focused.state == AttentionState::Focused);
  assert(focused.epoch == 1);

  assert(!authority.tick(2499999999ULL).send_to_audio);
  const auto failure = authority.tick(2500000000ULL);
  assert(failure.send_to_audio);
  assert(failure.core_failed);
  assert(failure.state == AttentionState::MonitorUnavailable);
  assert(failure.epoch == 2);
  assert(!authority.tick(3000000000ULL).send_to_audio);

  authority.begin_core_boot(55, 4000000000ULL);
  hello.boot_id = 44;
  hello.sequence = 1;
  assert(!authority.on_core_hello(hello, 4000000100ULL).send_to_audio);
  assert(!authority.tick(6000000000ULL).send_to_audio);
  const auto startup_failure = authority.tick(14000000000ULL);
  assert(startup_failure.send_to_audio);
  assert(startup_failure.core_failed);
  assert(startup_failure.state == AttentionState::MonitorUnavailable);
  assert(startup_failure.epoch == 3);
  return 0;
}
