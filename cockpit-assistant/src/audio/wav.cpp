#include "quark/audio/wav.h"

#include <cstring>
#include <fstream>
#include <limits>

namespace quark {
namespace audio {
namespace {

std::uint16_t little_u16(const unsigned char* data) noexcept {
  return static_cast<std::uint16_t>(data[0]) |
         static_cast<std::uint16_t>(data[1] << 8U);
}

std::uint32_t little_u32(const unsigned char* data) noexcept {
  return static_cast<std::uint32_t>(data[0]) |
         (static_cast<std::uint32_t>(data[1]) << 8U) |
         (static_cast<std::uint32_t>(data[2]) << 16U) |
         (static_cast<std::uint32_t>(data[3]) << 24U);
}

bool read_exact(std::ifstream& stream, void* data, std::size_t size) {
  return static_cast<bool>(stream.read(static_cast<char*>(data),
                                       static_cast<std::streamsize>(size)));
}

}  // namespace

bool load_wav_pcm16_mono(const std::string& path, WavPcm16Mono& wav,
                         std::string& error) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream) {
    error = "cannot open WAV: " + path;
    return false;
  }
  unsigned char header[12]{};
  if (!read_exact(stream, header, sizeof(header)) ||
      std::memcmp(header, "RIFF", 4) != 0 ||
      std::memcmp(header + 8, "WAVE", 4) != 0) {
    error = "invalid RIFF/WAVE header";
    return false;
  }

  bool have_format = false;
  bool have_data = false;
  std::uint16_t format = 0;
  std::uint16_t channels = 0;
  std::uint16_t bits = 0;
  std::uint32_t rate = 0;
  std::vector<unsigned char> pcm;
  while (stream && (!have_format || !have_data)) {
    unsigned char chunk[8]{};
    if (!read_exact(stream, chunk, sizeof(chunk))) {
      break;
    }
    const std::uint32_t size = little_u32(chunk + 4);
    if (std::memcmp(chunk, "fmt ", 4) == 0) {
      if (size < 16 || size > 4096) {
        error = "invalid WAV format chunk";
        return false;
      }
      std::vector<unsigned char> bytes(size);
      if (!read_exact(stream, bytes.data(), bytes.size())) {
        error = "truncated WAV format chunk";
        return false;
      }
      format = little_u16(bytes.data());
      channels = little_u16(bytes.data() + 2);
      rate = little_u32(bytes.data() + 4);
      bits = little_u16(bytes.data() + 14);
      have_format = true;
    } else if (std::memcmp(chunk, "data", 4) == 0) {
      if (size > 64U * 1024U * 1024U) {
        error = "WAV data chunk is unreasonably large";
        return false;
      }
      pcm.resize(size);
      if (!read_exact(stream, pcm.data(), pcm.size())) {
        error = "truncated WAV data chunk";
        return false;
      }
      have_data = true;
    } else {
      stream.seekg(static_cast<std::streamoff>(size), std::ios::cur);
    }
    if ((size & 1U) != 0U) {
      stream.seekg(1, std::ios::cur);
    }
  }

  if (!have_format || !have_data || format != 1 || channels != 1 ||
      bits != 16 || rate != 16000 || (pcm.size() & 1U) != 0U) {
    error = "warning WAV must be PCM S16_LE mono at 16 kHz";
    return false;
  }
  WavPcm16Mono result;
  result.sample_rate = rate;
  result.samples.resize(pcm.size() / 2U);
  for (std::size_t i = 0; i < result.samples.size(); ++i) {
    result.samples[i] = static_cast<std::int16_t>(little_u16(pcm.data() + i * 2U));
  }
  wav = std::move(result);
  error.clear();
  return true;
}

}  // namespace audio
}  // namespace quark
