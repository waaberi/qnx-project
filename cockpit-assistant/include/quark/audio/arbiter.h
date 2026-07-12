#pragma once

#include <cstdint>

#include "quark/types.h"

namespace quark {
namespace audio {

enum class SafetyApplyResult {
  Applied,
  Idempotent,
  StaleEpoch,
  ConflictingEpoch,
};

class Arbiter {
 public:
  SafetyApplyResult apply_safety(std::uint64_t epoch,
                                 AttentionState state,
                                 MonotonicNs now_ns) noexcept;

  bool begin_conversation(GenerationId generation_id) noexcept;
  void finish_conversation(GenerationId generation_id) noexcept;
  void cancel_conversation(GenerationId generation_id = 0) noexcept;

  bool warning_due(MonotonicNs now_ns) const noexcept;
  void warning_submitted(MonotonicNs now_ns) noexcept;

  AttentionState safety_state() const noexcept { return safety_state_; }
  std::uint64_t safety_epoch() const noexcept { return safety_epoch_; }
  bool conversation_allowed() const noexcept;
  bool conversation_active() const noexcept { return active_generation_ != 0; }
  GenerationId active_generation() const noexcept { return active_generation_; }
  GenerationId last_cancelled_generation() const noexcept {
    return last_cancelled_generation_;
  }

 private:
  static MonotonicNs repeat_interval(AttentionState state) noexcept;

  AttentionState safety_state_{AttentionState::MonitorUnavailable};
  std::uint64_t safety_epoch_{0};
  bool has_safety_epoch_{false};
  GenerationId active_generation_{0};
  GenerationId last_cancelled_generation_{0};
  bool warning_pending_{false};
  MonotonicNs next_warning_ns_{0};
};

}  // namespace audio
}  // namespace quark
