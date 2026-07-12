#include "quark/audio/arbiter.h"

#include <limits>

namespace quark {
namespace audio {
namespace {

constexpr MonotonicNs kSecond = 1000000000ULL;

MonotonicNs saturating_add(MonotonicNs left, MonotonicNs right) noexcept {
  if (left > std::numeric_limits<MonotonicNs>::max() - right) {
    return std::numeric_limits<MonotonicNs>::max();
  }
  return left + right;
}

}  // namespace

SafetyApplyResult Arbiter::apply_safety(std::uint64_t epoch,
                                        AttentionState state,
                                        MonotonicNs now_ns) noexcept {
  if (has_safety_epoch_ && epoch < safety_epoch_) {
    return SafetyApplyResult::StaleEpoch;
  }
  if (has_safety_epoch_ && epoch == safety_epoch_) {
    return state == safety_state_ ? SafetyApplyResult::Idempotent
                                  : SafetyApplyResult::ConflictingEpoch;
  }

  has_safety_epoch_ = true;
  safety_epoch_ = epoch;
  safety_state_ = state;
  if (state != AttentionState::Focused) {
    cancel_conversation();
    warning_pending_ = true;
    next_warning_ns_ = now_ns;
  } else {
    warning_pending_ = false;
    next_warning_ns_ = 0;
  }
  return SafetyApplyResult::Applied;
}

bool Arbiter::begin_conversation(GenerationId generation_id) noexcept {
  if (!conversation_allowed() || generation_id == 0) {
    return false;
  }
  if (active_generation_ != 0 && active_generation_ != generation_id) {
    last_cancelled_generation_ = active_generation_;
  }
  active_generation_ = generation_id;
  return true;
}

void Arbiter::finish_conversation(GenerationId generation_id) noexcept {
  if (active_generation_ == generation_id) {
    active_generation_ = 0;
  }
}

void Arbiter::cancel_conversation(GenerationId generation_id) noexcept {
  if (active_generation_ == 0) {
    return;
  }
  if (generation_id == 0 || generation_id == active_generation_) {
    last_cancelled_generation_ = active_generation_;
    active_generation_ = 0;
  }
}

bool Arbiter::warning_due(MonotonicNs now_ns) const noexcept {
  return warning_pending_ && safety_state_ != AttentionState::Focused &&
         now_ns >= next_warning_ns_;
}

void Arbiter::warning_submitted(MonotonicNs now_ns) noexcept {
  if (safety_state_ == AttentionState::Focused) {
    warning_pending_ = false;
    next_warning_ns_ = 0;
    return;
  }
  warning_pending_ = true;
  next_warning_ns_ = saturating_add(now_ns, repeat_interval(safety_state_));
}

bool Arbiter::conversation_allowed() const noexcept {
  return has_safety_epoch_ && safety_state_ == AttentionState::Focused;
}

MonotonicNs Arbiter::repeat_interval(AttentionState state) noexcept {
  return state == AttentionState::NotFocused ? 3 * kSecond : 5 * kSecond;
}

}  // namespace audio
}  // namespace quark
