#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace quark {
namespace audio {

class FliteSynthesizer {
 public:
  FliteSynthesizer();
  ~FliteSynthesizer();
  FliteSynthesizer(const FliteSynthesizer&) = delete;
  FliteSynthesizer& operator=(const FliteSynthesizer&) = delete;

  bool initialize();
  bool synthesize(const std::string& text, std::vector<std::int16_t>& samples);
  std::string error() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace audio
}  // namespace quark
