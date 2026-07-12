#pragma once

#include <cstddef>
#include <cstdint>

namespace quark {
namespace assistant {

class AdaptiveEnergyVad {
 public:
  bool voiced(const std::int16_t* samples, std::size_t count) noexcept;
  double noise_floor() const noexcept { return noise_floor_; }
  double last_rms() const noexcept { return last_rms_; }
  void reset() noexcept;

 private:
  double noise_floor_{100.0};
  double last_rms_{0.0};
};

}  // namespace assistant
}  // namespace quark
