#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace quark {
namespace audio {

struct WavPcm16Mono {
  std::uint32_t sample_rate{0};
  std::vector<std::int16_t> samples;
};

bool load_wav_pcm16_mono(const std::string& path, WavPcm16Mono& wav,
                         std::string& error);

}  // namespace audio
}  // namespace quark
