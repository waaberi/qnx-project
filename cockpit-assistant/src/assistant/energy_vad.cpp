#include "quark/assistant/energy_vad.h"

#include <algorithm>
#include <cmath>

namespace quark {
namespace assistant {

bool AdaptiveEnergyVad::voiced(const std::int16_t* samples,
                               std::size_t count) noexcept {
  if (samples == nullptr || count == 0) {
    last_rms_ = 0.0;
    return false;
  }
  long double square_sum = 0.0;
  for (std::size_t i = 0; i < count; ++i) {
    const long double sample = samples[i];
    square_sum += sample * sample;
  }
  last_rms_ = std::sqrt(static_cast<double>(square_sum / count));
  const double threshold = std::max(350.0, noise_floor_ * 3.5);
  const bool is_voiced = last_rms_ >= threshold;
  if (!is_voiced) {
    noise_floor_ = noise_floor_ * 0.95 + last_rms_ * 0.05;
    noise_floor_ = std::max(20.0, std::min(noise_floor_, 2000.0));
  }
  return is_voiced;
}

void AdaptiveEnergyVad::reset() noexcept {
  noise_floor_ = 100.0;
  last_rms_ = 0.0;
}

}  // namespace assistant
}  // namespace quark
