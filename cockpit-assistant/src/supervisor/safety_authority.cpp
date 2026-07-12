#include "quark/supervisor/safety_authority.h"

#include <limits>

namespace quark {
namespace supervisor {
namespace {

constexpr MonotonicNs kHeartbeatTimeoutNs = 750000000ULL;
constexpr MonotonicNs kCalibrationGraceNs = 10000000000ULL;

MonotonicNs saturating_add(MonotonicNs left, MonotonicNs right) noexcept {
  if (left > std::numeric_limits<MonotonicNs>::max() - right) {
    return std::numeric_limits<MonotonicNs>::max();
  }
  return left + right;
}

}  // namespace

SafetyAuthority::SafetyAuthority(MonotonicNs now_ns) noexcept
    : last_heartbeat_ns_(now_ns) {}

void SafetyAuthority::begin_core_boot(BootId boot_id,
                                      MonotonicNs now_ns) noexcept {
  expected_boot_id_ = boot_id;
  last_sequence_ = 0;
  last_heartbeat_ns_ = now_ns;
  grace_deadline_ns_ = saturating_add(now_ns, kCalibrationGraceNs);
  hello_received_ = false;
  core_healthy_ = false;
  grace_active_ = true;
  failure_committed_ = false;
}

SafetyDecision SafetyAuthority::on_core_hello(
    const ipc::SupervisorMessage& message, MonotonicNs received_ns) noexcept {
  if (!valid_current_core(message) ||
      message.command != ipc::SupervisorCommand::CoreHello) {
    return decision(false);
  }
  hello_received_ = true;
  core_healthy_ = true;
  last_sequence_ = message.sequence;
  last_heartbeat_ns_ = received_ns;
  return decision(false);
}

SafetyDecision SafetyAuthority::on_heartbeat(
    const ipc::SupervisorMessage& message, MonotonicNs received_ns) noexcept {
  if (!valid_current_core(message) ||
      message.command != ipc::SupervisorCommand::CoreHeartbeat ||
      !hello_received_ || message.sequence <= last_sequence_) {
    return decision(false);
  }

  last_sequence_ = message.sequence;
  last_heartbeat_ns_ = received_ns;
  const std::uint32_t required = ipc::FreshCameraData | ipc::SafetyLoopProgress;
  if ((message.health_flags & ipc::ExplicitMonitorFailure) != 0U ||
      (message.health_flags & required) != required) {
    return fail_core();
  }

  core_healthy_ = true;
  failure_committed_ = false;
  const bool calibrating = (message.health_flags & ipc::Calibrating) != 0U;
  if (calibrating) {
    if (grace_active_ && received_ns >= grace_deadline_ns_) {
      grace_active_ = false;
      return commit(AttentionState::MonitorUnavailable, true);
    }
    return decision(false);
  }

  grace_active_ = false;
  if (message.attention_state != state_) {
    return commit(message.attention_state, false);
  }
  return decision(false);
}

SafetyDecision SafetyAuthority::on_attention_change(
    const ipc::SupervisorMessage& message, MonotonicNs received_ns) noexcept {
  if (!valid_current_core(message) ||
      message.command != ipc::SupervisorCommand::AttentionStateChanged ||
      !hello_received_ || message.sequence <= last_sequence_) {
    return decision(false);
  }
  last_sequence_ = message.sequence;
  last_heartbeat_ns_ = received_ns;
  core_healthy_ = true;
  failure_committed_ = false;
  grace_active_ = false;
  return commit(message.attention_state, false);
}

SafetyDecision SafetyAuthority::tick(MonotonicNs now_ns) noexcept {
  if (expected_boot_id_ == 0 || failure_committed_) {
    return decision(false);
  }
  // CORE_HELLO is intentionally delayed until the attention model and both
  // real-time workers initialize. Give that bounded startup the same grace
  // period as calibration; waitpid still reports a process that exits early.
  if (!hello_received_) {
    if (grace_active_ && now_ns >= grace_deadline_ns_) {
      return fail_core();
    }
    return decision(false);
  }
  if (now_ns >= last_heartbeat_ns_ &&
      now_ns - last_heartbeat_ns_ >= kHeartbeatTimeoutNs) {
    return fail_core();
  }
  if (grace_active_ && now_ns >= grace_deadline_ns_) {
    grace_active_ = false;
    return commit(AttentionState::MonitorUnavailable, true);
  }
  return decision(false);
}

bool SafetyAuthority::valid_current_core(
    const ipc::SupervisorMessage& message) const noexcept {
  return message.protocol_version == ipc::kProtocolVersion &&
         expected_boot_id_ != 0 && message.boot_id == expected_boot_id_;
}

SafetyDecision SafetyAuthority::decision(bool send, bool failed) const noexcept {
  return SafetyDecision{state_, epoch_, send, failed};
}

SafetyDecision SafetyAuthority::commit(AttentionState state,
                                       bool force_epoch) noexcept {
  if (force_epoch || state != state_) {
    ++epoch_;
  }
  state_ = state;
  return decision(true);
}

SafetyDecision SafetyAuthority::fail_core() noexcept {
  core_healthy_ = false;
  grace_active_ = false;
  failure_committed_ = true;
  const SafetyDecision applied = commit(AttentionState::MonitorUnavailable, true);
  return SafetyDecision{applied.state, applied.epoch, applied.send_to_audio, true};
}

}  // namespace supervisor
}  // namespace quark
