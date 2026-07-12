#include "quark/assistant/whisper_transcriber.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#if defined(__QNXNTO__)
#include <pthread.h>
#include <sched.h>
#include <whisper.h>
#endif

namespace quark::assistant {

struct WhisperTranscriber::Impl {
  mutable std::mutex mutex;
  std::condition_variable condition;
  std::condition_variable initialized_condition;
  std::thread worker;
  std::atomic<bool> running{false};
  std::atomic<std::uint64_t> cancellation{0};
  std::optional<SpeechSegment> pending;
  std::optional<TranscriptionResult> result;
  std::string model_path;
  std::string last_error;
  bool initialized{false};
  bool worker_ready{false};
  bool healthy{false};
  bool transcribing{false};

#if defined(__QNXNTO__)
  struct AbortContext {
    const std::atomic<bool>* running{nullptr};
    const std::atomic<std::uint64_t>* cancellation{nullptr};
    std::uint64_t expected_cancellation{0};
  };

  static bool abort_inference(void* data) noexcept {
    const auto& context = *static_cast<const AbortContext*>(data);
    return !context.running->load(std::memory_order_acquire) ||
           context.cancellation->load(std::memory_order_acquire) !=
               context.expected_cancellation;
  }

  static bool establish_priority() noexcept {
    sched_param parameters{};
    parameters.sched_priority = 12;
    return pthread_setschedparam(pthread_self(), SCHED_RR, &parameters) == 0;
  }

  void loop() {
    if (!establish_priority()) {
      std::lock_guard<std::mutex> lock(mutex);
      last_error = "cannot establish Whisper SCHED_RR priority 12";
      initialized = true;
      initialized_condition.notify_all();
      return;
    }
    {
      std::lock_guard<std::mutex> lock(mutex);
      worker_ready = true;
      initialized = true;
      initialized_condition.notify_all();
    }

    whisper_context_params context_parameters =
        whisper_context_default_params();
    context_parameters.use_gpu = false;
    context_parameters.flash_attn = false;
    whisper_context* context = whisper_init_from_file_with_params(
        model_path.c_str(), context_parameters);
    {
      std::lock_guard<std::mutex> lock(mutex);
      healthy = context != nullptr;
      if (!healthy) {
        last_error = "cannot load local Whisper model '" + model_path + "'";
      }
    }
    if (context == nullptr) return;

    while (running.load(std::memory_order_acquire)) {
      SpeechSegment segment;
      std::uint64_t expected_cancellation = 0;
      {
        std::unique_lock<std::mutex> lock(mutex);
        condition.wait(lock, [&] {
          return !running.load(std::memory_order_acquire) ||
                 pending.has_value();
        });
        if (!running.load(std::memory_order_acquire)) break;
        segment = std::move(*pending);
        pending.reset();
        transcribing = true;
        expected_cancellation =
            cancellation.load(std::memory_order_acquire);
      }

      std::vector<float> samples;
      samples.reserve(segment.pcm.size());
      for (const std::int16_t sample : segment.pcm) {
        samples.push_back(static_cast<float>(sample) / 32768.0F);
      }

      whisper_full_params parameters =
          whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
      parameters.n_threads = 4;
      parameters.no_context = true;
      parameters.no_timestamps = true;
      parameters.single_segment = true;
      parameters.print_special = false;
      parameters.print_progress = false;
      parameters.print_realtime = false;
      parameters.print_timestamps = false;
      parameters.language = "en";
      parameters.detect_language = false;
      AbortContext abort_context{&running, &cancellation,
                                 expected_cancellation};
      parameters.abort_callback = &Impl::abort_inference;
      parameters.abort_callback_user_data = &abort_context;

      const int transcription_status = whisper_full(
          context, parameters, samples.data(), static_cast<int>(samples.size()));
      const bool cancelled =
          cancellation.load(std::memory_order_acquire) !=
              expected_cancellation ||
          !running.load(std::memory_order_acquire);

      TranscriptionResult completed;
      completed.speech_start_time_ms = segment.start_time_ms;
      completed.speech_end_time_ms = segment.end_time_ms;
      completed.complete = transcription_status == 0 && !cancelled;
      if (completed.complete) {
        const int segment_count = whisper_full_n_segments(context);
        for (int index = 0; index < segment_count; ++index) {
          const char* text = whisper_full_get_segment_text(context, index);
          if (text != nullptr) completed.text += text;
        }
      } else if (!cancelled) {
        completed.error = "local Whisper transcription failed";
      }

      std::lock_guard<std::mutex> lock(mutex);
      transcribing = false;
      if (!cancelled) {
        result = std::move(completed);
        last_error = result->error;
      }
    }
    whisper_free(context);
  }
#else
  void loop() {}
#endif
};

WhisperTranscriber::WhisperTranscriber() : impl_(new Impl) {}
WhisperTranscriber::~WhisperTranscriber() { stop(); }

bool WhisperTranscriber::start(const std::string& model_path) {
  stop();
#if defined(__QNXNTO__)
  {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->model_path = model_path;
    impl_->last_error.clear();
    impl_->initialized = false;
    impl_->worker_ready = false;
    impl_->healthy = false;
    impl_->transcribing = false;
    impl_->pending.reset();
    impl_->result.reset();
  }
  impl_->running.store(true, std::memory_order_release);
  try {
    impl_->worker = std::thread(&Impl::loop, impl_.get());
  } catch (...) {
    impl_->running.store(false, std::memory_order_release);
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->last_error = "cannot create Whisper worker";
    return false;
  }
  std::unique_lock<std::mutex> lock(impl_->mutex);
  impl_->initialized_condition.wait(lock, [&] { return impl_->initialized; });
  return impl_->worker_ready;
#else
  (void)model_path;
  std::lock_guard<std::mutex> lock(impl_->mutex);
  impl_->last_error = "local Whisper is unavailable on this host";
  return false;
#endif
}

void WhisperTranscriber::stop() noexcept {
  impl_->running.store(false, std::memory_order_release);
  impl_->cancellation.fetch_add(1, std::memory_order_acq_rel);
  impl_->condition.notify_all();
  if (impl_->worker.joinable()) impl_->worker.join();
  std::lock_guard<std::mutex> lock(impl_->mutex);
  impl_->healthy = false;
  impl_->transcribing = false;
  impl_->pending.reset();
}

void WhisperTranscriber::submit(SpeechSegment segment) {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  if (!impl_->healthy) return;
  impl_->pending = std::move(segment);
  impl_->condition.notify_all();
}

void WhisperTranscriber::cancel() noexcept {
  impl_->cancellation.fetch_add(1, std::memory_order_acq_rel);
  std::lock_guard<std::mutex> lock(impl_->mutex);
  impl_->pending.reset();
  impl_->result.reset();
}

std::optional<TranscriptionResult> WhisperTranscriber::take_result() {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  auto value = std::move(impl_->result);
  impl_->result.reset();
  return value;
}

bool WhisperTranscriber::busy() const noexcept {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  return impl_->transcribing || impl_->pending.has_value();
}

bool WhisperTranscriber::healthy() const noexcept {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  return impl_->healthy;
}

std::string WhisperTranscriber::error() const {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  return impl_->last_error;
}

}  // namespace quark::assistant
