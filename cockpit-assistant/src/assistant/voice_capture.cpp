#include "quark/assistant/voice_capture.h"

#include "quark/assistant/energy_vad.h"

#include <atomic>
#include <cerrno>
#include <chrono>
#include <mutex>
#include <thread>
#include <vector>

#include <pthread.h>
#include <sched.h>

#ifdef __QNXNTO__
#include <alsa/asoundlib.h>
#endif

namespace quark {
namespace assistant {
namespace {

#ifdef __QNXNTO__
std::uint64_t monotonic_ms() noexcept {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}
#endif

}  // namespace

struct VoiceCapture::Impl {
  mutable std::mutex mutex;
  std::thread worker;
  std::atomic<bool> running{false};
  std::atomic<bool> muted{false};
  std::atomic<bool> tts_playing{false};
  MicrophoneState state{MicrophoneState::Unavailable};
  bool healthy{false};
  std::string error;
  VadSegmenter segmenter;
  AdaptiveEnergyVad vad;
  LatestSpeechSegment completed;
#ifdef __QNXNTO__
  snd_pcm_t* handle{nullptr};
#endif

  void capture_loop() {
#ifdef __QNXNTO__
    std::vector<std::int16_t> samples(VadSegmenter::kSamplesPerFrame);
    while (running.load()) {
      const snd_pcm_sframes_t read =
          snd_pcm_readi(handle, samples.data(), samples.size());
      if (read == -EPIPE) {
        (void)snd_pcm_prepare(handle);
        continue;
      }
      if (read < 0) {
        std::lock_guard<std::mutex> lock(mutex);
        healthy = false;
        error = snd_strerror(static_cast<int>(read));
        state = MicrophoneState::Unavailable;
        break;
      }
      if (static_cast<std::size_t>(read) != samples.size()) continue;

      if (muted.load() || tts_playing.load()) {
        segmenter.reset();
        vad.reset();
        std::lock_guard<std::mutex> lock(mutex);
        state = MicrophoneState::Idle;
        continue;
      }

      VadFrame frame;
      const std::uint64_t now = monotonic_ms();
      frame.start_time_ms = now >= VadSegmenter::kFrameDurationMs
                                ? now - VadSegmenter::kFrameDurationMs
                                : now;
      frame.voiced = vad.voiced(samples.data(), samples.size());
      frame.pcm = samples;
      try {
        std::optional<SpeechSegment> segment = segmenter.push(std::move(frame));
        {
          std::lock_guard<std::mutex> lock(mutex);
          state = segmenter.state() == VadSegmenterState::recording
                      ? MicrophoneState::Listening
                      : MicrophoneState::Idle;
        }
        if (segment) completed.publish(std::move(*segment));
      } catch (...) {
        segmenter.reset();
      }
    }
#endif
  }
};

VoiceCapture::VoiceCapture() : impl_(new Impl) {}
VoiceCapture::~VoiceCapture() { stop(); }

bool VoiceCapture::start(const std::string& device_name) {
  stop();
#ifdef __QNXNTO__
  int result = snd_pcm_open(&impl_->handle, device_name.c_str(),
                            SND_PCM_STREAM_CAPTURE, 0);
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
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->healthy = false;
    impl_->state = MicrophoneState::Unavailable;
    impl_->error = snd_strerror(result);
    return false;
  }
  impl_->running.store(true);
  impl_->worker = std::thread(&Impl::capture_loop, impl_.get());
  sched_param parameters{};
  parameters.sched_priority = 12;
  if (pthread_setschedparam(impl_->worker.native_handle(), SCHED_RR,
                            &parameters) != 0) {
    impl_->running.store(false);
    snd_pcm_drop(impl_->handle);
    impl_->worker.join();
    snd_pcm_close(impl_->handle);
    impl_->handle = nullptr;
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->error = "cannot establish capture SCHED_RR priority 12";
    return false;
  }
  std::lock_guard<std::mutex> lock(impl_->mutex);
  impl_->healthy = true;
  impl_->state = MicrophoneState::Idle;
  impl_->error.clear();
  return true;
#else
  (void)device_name;
  std::lock_guard<std::mutex> lock(impl_->mutex);
  impl_->healthy = false;
  impl_->state = MicrophoneState::Unavailable;
  impl_->error = "QNX audio capture is unavailable on this host";
  return false;
#endif
}

void VoiceCapture::stop() noexcept {
  impl_->running.store(false);
#ifdef __QNXNTO__
  if (impl_->handle != nullptr) (void)snd_pcm_drop(impl_->handle);
#endif
  if (impl_->worker.joinable()) impl_->worker.join();
#ifdef __QNXNTO__
  if (impl_->handle != nullptr) {
    snd_pcm_close(impl_->handle);
    impl_->handle = nullptr;
  }
#endif
  std::lock_guard<std::mutex> lock(impl_->mutex);
  impl_->healthy = false;
  impl_->state = MicrophoneState::Unavailable;
}

void VoiceCapture::set_muted(bool muted) noexcept { impl_->muted.store(muted); }
void VoiceCapture::set_tts_playing(bool playing) noexcept {
  impl_->tts_playing.store(playing);
}

std::optional<SpeechSegment> VoiceCapture::take_completed_segment() {
  return impl_->completed.take();
}

MicrophoneState VoiceCapture::state() const noexcept {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  return impl_->state;
}

bool VoiceCapture::healthy() const noexcept {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  return impl_->healthy;
}

std::string VoiceCapture::error() const {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  return impl_->error;
}

}  // namespace assistant
}  // namespace quark
