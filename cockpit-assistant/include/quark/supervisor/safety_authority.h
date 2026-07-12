#pragma once

#include <cstdint>

#include "quark/ipc/protocol.h"
#include "quark/types.h"

namespace quark {
namespace supervisor {

struct SafetyDecision {
  AttentionState state{AttentionState::MonitorUnavailable};
  std::uint64_t epoch{0};
  bool send_to_audio{false};
  bool core_failed{false};
};

class SafetyAuthority {
 public:
  static constexpr MonotonicNs kHeartbeatTimeoutNs = 2000000000ULL;

  explicit SafetyAuthority(MonotonicNs now_ns = 0) noexcept;

  void begin_core_boot(BootId boot_id, MonotonicNs now_ns) noexcept;
  SafetyDecision on_core_hello(const ipc::SupervisorMessage& message,
                               MonotonicNs received_ns) noexcept;
  SafetyDecision on_heartbeat(const ipc::SupervisorMessage& message,
                              MonotonicNs received_ns) noexcept;
  SafetyDecision on_attention_change(const ipc::SupervisorMessage& message,
                                     MonotonicNs received_ns) noexcept;
  SafetyDecision tick(MonotonicNs now_ns) noexcept;

  AttentionState state() const noexcept { return state_; }
  std::uint64_t epoch() const noexcept { return epoch_; }
  BootId expected_boot_id() const noexcept { return expected_boot_id_; }
  bool core_healthy() const noexcept { return core_healthy_; }
  bool calibration_grace_active() const noexcept { return grace_active_; }

 private:
  bool valid_current_core(const ipc::SupervisorMessage& message) const noexcept;
  SafetyDecision decision(bool send, bool failed = false) const noexcept;
  SafetyDecision commit(AttentionState state, bool force_epoch) noexcept;
  SafetyDecision fail_core() noexcept;

  AttentionState state_{AttentionState::MonitorUnavailable};
  std::uint64_t epoch_{0};
  BootId expected_boot_id_{0};
  std::uint64_t last_sequence_{0};
  MonotonicNs last_heartbeat_ns_{0};
  MonotonicNs grace_deadline_ns_{0};
  bool hello_received_{false};
  bool core_healthy_{false};
  bool grace_active_{false};
  bool failure_committed_{false};
};

}  // namespace supervisor
}  // namespace quark
