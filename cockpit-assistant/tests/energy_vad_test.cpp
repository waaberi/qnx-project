#include "quark/assistant/energy_vad.h"

#include <cassert>
#include <cstdint>
#include <vector>

int main() {
  quark::assistant::AdaptiveEnergyVad vad;
  std::vector<std::int16_t> silence(320, 20);
  assert(!vad.voiced(silence.data(), silence.size()));
  std::vector<std::int16_t> speech(320);
  for (std::size_t i = 0; i < speech.size(); ++i)
    speech[i] = (i & 1U) ? 3000 : -3000;
  assert(vad.voiced(speech.data(), speech.size()));
  vad.reset();
  assert(vad.noise_floor() == 100.0);
  return 0;
}
