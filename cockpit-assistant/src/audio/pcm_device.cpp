#include "quark/audio/pcm_device.h"

#include <algorithm>
#include <cerrno>
#include <mutex>
#include <time.h>

#ifdef __QNXNTO__
#include <alsa/asoundlib.h>
#endif

namespace quark {
namespace audio {
namespace {

std::uint64_t monotonic_ns() noexcept {
  timespec value{};
  if (clock_gettime(CLOCK_MONOTONIC, &value) != 0) return 0;
  return static_cast<std::uint64_t>(value.tv_sec) * 1000000000ULL +
         static_cast<std::uint64_t>(value.tv_nsec);
}

}  // namespace

struct PcmDevice::Impl {
  mutable std::mutex mutex;
#ifdef __QNXNTO__
  snd_pcm_t* handle{nullptr};
#endif
  bool healthy{false};
  std::string error;
};

PcmDevice::PcmDevice() : impl_(new Impl) {}
PcmDevice::~PcmDevice() { close(); }

bool PcmDevice::open(const std::string& device_name) {
  close();
#ifdef __QNXNTO__
  std::lock_guard<std::mutex> lock(impl_->mutex);
  int result = snd_pcm_open(&impl_->handle, device_name.c_str(),
                            SND_PCM_STREAM_PLAYBACK, 0);
  if (result >= 0) {
    result = snd_pcm_set_params(impl_->handle, SND_PCM_FORMAT_S16_LE,
                                SND_PCM_ACCESS_RW_INTERLEAVED, 1, 16000, 1,
                                20000);
  }
  if (result < 0) {
    if (impl_->handle != nullptr) {
      snd_pcm_close(impl_->handle);
      impl_->handle = nullptr;
    }
    impl_->error = snd_strerror(result);
    return false;
  }
  impl_->healthy = true;
  impl_->error.clear();
  return true;
#else
  (void)device_name;
  std::lock_guard<std::mutex> lock(impl_->mutex);
  impl_->error = "QNX ALSA is unavailable on this host";
  return false;
#endif
}

void PcmDevice::close() noexcept {
  std::lock_guard<std::mutex> lock(impl_->mutex);
#ifdef __QNXNTO__
  if (impl_->handle != nullptr) {
    snd_pcm_close(impl_->handle);
    impl_->handle = nullptr;
  }
#endif
  impl_->healthy = false;
}

bool PcmDevice::interrupt() noexcept {
  std::lock_guard<std::mutex> lock(impl_->mutex);
#ifdef __QNXNTO__
  if (impl_->handle == nullptr) {
    return false;
  }
  const int dropped = snd_pcm_drop(impl_->handle);
  const int prepared = snd_pcm_prepare(impl_->handle);
  if (dropped < 0 || prepared < 0) {
    impl_->healthy = false;
    impl_->error = snd_strerror(dropped < 0 ? dropped : prepared);
    return false;
  }
  return true;
#else
  return false;
#endif
}

bool PcmDevice::play(const std::vector<std::int16_t>& samples,
                     const std::function<bool()>& cancelled,
                     const std::function<void(std::uint64_t)>& first_write) {
#ifdef __QNXNTO__
  constexpr std::size_t kFragmentFrames = 320;
  std::size_t offset = 0;
  bool first_write_reported = false;
  while (offset < samples.size() && !cancelled()) {
    const std::size_t requested =
        std::min(kFragmentFrames, samples.size() - offset);
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (impl_->handle == nullptr) {
      return false;
    }
    snd_pcm_sframes_t written =
        snd_pcm_writei(impl_->handle, samples.data() + offset, requested);
    if (written == -EPIPE) {
      (void)snd_pcm_prepare(impl_->handle);
      continue;
    }
    if (written < 0) {
      impl_->healthy = false;
      impl_->error = snd_strerror(static_cast<int>(written));
      return false;
    }
    if (written > 0 && !first_write_reported) {
      first_write_reported = true;
      if (first_write) first_write(monotonic_ns());
    }
    offset += static_cast<std::size_t>(written);
  }
  return offset == samples.size();
#else
  (void)samples;
  (void)cancelled;
  (void)first_write;
  return false;
#endif
}

bool PcmDevice::healthy() const noexcept {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  return impl_->healthy;
}

std::string PcmDevice::error() const {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  return impl_->error;
}

}  // namespace audio
}  // namespace quark
