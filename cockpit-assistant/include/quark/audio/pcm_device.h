#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace quark {
namespace audio {

class PcmDevice {
 public:
  PcmDevice();
  ~PcmDevice();
  PcmDevice(const PcmDevice&) = delete;
  PcmDevice& operator=(const PcmDevice&) = delete;

  bool open(const std::string& device_name = "default");
  void close() noexcept;
  bool interrupt() noexcept;
  bool play(const std::vector<std::int16_t>& samples,
            const std::function<bool()>& cancelled,
            const std::function<void(std::uint64_t)>& first_write = {});
  bool healthy() const noexcept;
  std::string error() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace audio
}  // namespace quark
