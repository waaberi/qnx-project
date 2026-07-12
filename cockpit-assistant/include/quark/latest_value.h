#pragma once

#include <cstdint>
#include <mutex>
#include <utility>

namespace quark {

// A bounded single-value mailbox. Producers overwrite stale work; consumers
// observe each published sequence at most once.
template <typename T>
class LatestValue {
 public:
  void publish(T value) {
    std::lock_guard<std::mutex> lock(mutex_);
    value_ = std::move(value);
    ++sequence_;
    has_value_ = true;
  }

  bool take_if_new(std::uint64_t& observed_sequence, T& out) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!has_value_ || sequence_ == observed_sequence) {
      return false;
    }
    out = value_;
    observed_sequence = sequence_;
    return true;
  }

  std::uint64_t sequence() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return sequence_;
  }

 private:
  mutable std::mutex mutex_;
  T value_{};
  std::uint64_t sequence_{0};
  bool has_value_{false};
};

}  // namespace quark
