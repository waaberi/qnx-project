#include "quark/audio/arbiter.h"
#include "quark/audio/flite_synthesizer.h"
#include "quark/audio/pcm_device.h"
#include "quark/audio/wav.h"
#include "quark/ipc/protocol.h"
#include "quark/ipc/transport.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>

#include <pthread.h>
#include <sched.h>
#include <time.h>

namespace {

quark::MonotonicNs monotonic_ns() noexcept {
  timespec value{};
  if (clock_gettime(CLOCK_MONOTONIC, &value) != 0) {
    return 0;
  }
  return static_cast<quark::MonotonicNs>(value.tv_sec) * 1000000000ULL +
         static_cast<quark::MonotonicNs>(value.tv_nsec);
}

bool set_realtime_priority(pthread_t thread, int priority) noexcept {
  sched_param parameters{};
  parameters.sched_priority = priority;
  return pthread_setschedparam(thread, SCHED_RR, &parameters) == 0;
}

const char* option_value(int argc, char** argv, const char* option,
                         const char* fallback) noexcept {
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::strcmp(argv[i], option) == 0) {
      return argv[i + 1];
    }
  }
  return fallback;
}

class AudioService {
 public:
  bool initialize(const std::string& asset_directory,
                  const std::string& device_name) {
    std::string error;
    if (!quark::audio::load_wav_pcm16_mono(
            asset_directory + "/not-focused.wav", not_focused_, error) ||
        !quark::audio::load_wav_pcm16_mono(
            asset_directory + "/monitor-unavailable.wav", unavailable_, error)) {
      std::fprintf(stderr, "quark-audio: %s\n", error.c_str());
      return false;
    }
    if (!device_.open(device_name)) {
      std::fprintf(stderr, "quark-audio: playback open failed: %s\n",
                   device_.error().c_str());
      return false;
    }
    running_.store(true);
    playback_ = std::thread(&AudioService::playback_loop, this);
    tts_thread_ = std::thread(&AudioService::tts_loop, this);
    if (!set_realtime_priority(playback_.native_handle(), 28)) {
      std::fprintf(stderr, "quark-audio: cannot establish SCHED_RR priority 28\n");
      shutdown();
      return false;
    }
    if (!set_realtime_priority(tts_thread_.native_handle(), 15)) {
      std::fprintf(stderr, "quark-audio: cannot establish TTS SCHED_RR priority 15\n");
      shutdown();
      return false;
    }
    if (!tts_.initialize()) {
      std::fprintf(stderr, "quark-audio: Flite unavailable: %s\n",
                   tts_.error().c_str());
    }
    return true;
  }

  void shutdown() noexcept {
    running_.store(false);
    condition_.notify_all();
    tts_condition_.notify_all();
    (void)device_.interrupt();
    if (playback_.joinable()) {
      playback_.join();
    }
    if (tts_thread_.joinable()) tts_thread_.join();
    device_.close();
  }

  quark::ipc::AudioReply handle(const quark::ipc::AudioControlMessage& message) {
    quark::ipc::AudioReply reply;
    reply.generation_id = message.generation_id;
    std::string validation_error;
    if (!quark::ipc::validate_audio_message(message, &validation_error)) {
      reply.status = quark::ipc::ReplyStatus::InvalidPayload;
      return reply;
    }

    if (message.command == quark::ipc::AudioCommand::Ping) {
      reply.status = device_.healthy() ? quark::ipc::ReplyStatus::Ok
                                       : quark::ipc::ReplyStatus::InternalError;
      std::lock_guard<std::mutex> lock(mutex_);
      reply.applied_safety_epoch = arbiter_.safety_epoch();
      if (arbiter_.conversation_active()) {
        reply.status_flags |= quark::ipc::ConversationActive;
      }
      return reply;
    }
    if (message.command == quark::ipc::AudioCommand::SpeakText) {
      std::lock_guard<std::mutex> lock(mutex_);
      if (!arbiter_.begin_conversation(message.generation_id)) {
        reply.status = quark::ipc::ReplyStatus::InvalidPayload;
        return reply;
      }
      ++playback_token_;
      pending_tts_text_.assign(message.text, message.text_length);
      pending_tts_generation_ = message.generation_id;
      conversation_samples_.clear();
      tts_condition_.notify_all();
      reply.status_flags |= quark::ipc::ConversationActive;
      return reply;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    if (message.command == quark::ipc::AudioCommand::CancelConversation) {
      arbiter_.cancel_conversation(message.generation_id);
      ++playback_token_;
      pending_tts_text_.clear();
      conversation_samples_.clear();
      (void)device_.interrupt();
      reply.applied_safety_epoch = arbiter_.safety_epoch();
      condition_.notify_all();
      return reply;
    }

    const quark::audio::SafetyApplyResult applied = arbiter_.apply_safety(
        message.safety_epoch, message.attention_state, monotonic_ns());
    reply.applied_safety_epoch = arbiter_.safety_epoch();
    if (applied == quark::audio::SafetyApplyResult::StaleEpoch) {
      reply.status = quark::ipc::ReplyStatus::StaleEpoch;
      return reply;
    }
    if (applied == quark::audio::SafetyApplyResult::ConflictingEpoch) {
      reply.status = quark::ipc::ReplyStatus::InvalidPayload;
      return reply;
    }
    if (applied == quark::audio::SafetyApplyResult::Applied) {
      ++playback_token_;
      pending_tts_text_.clear();
      conversation_samples_.clear();
      const quark::MonotonicNs drop_started = monotonic_ns();
      const bool dropped = device_.interrupt();
      const quark::MonotonicNs drop_completed = monotonic_ns();
      std::fprintf(stderr,
                   "quark-audio safety epoch=%llu state=%s drop_start_ns=%llu "
                   "drop_complete_ns=%llu result=%s\n",
                   static_cast<unsigned long long>(message.safety_epoch),
                   quark::to_string(message.attention_state),
                   static_cast<unsigned long long>(drop_started),
                   static_cast<unsigned long long>(drop_completed),
                   dropped ? "ok" : "failed");
      if (!dropped) {
        reply.status = quark::ipc::ReplyStatus::InternalError;
      }
      condition_.notify_all();
    }
    return reply;
  }

 private:
  void tts_loop() {
    while (running_.load()) {
      std::string text;
      quark::GenerationId generation = 0;
      std::uint64_t token = 0;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        tts_condition_.wait(lock, [&] {
          return !running_.load() || !pending_tts_text_.empty();
        });
        if (!running_.load()) break;
        text.swap(pending_tts_text_);
        generation = pending_tts_generation_;
        token = playback_token_;
      }
      std::vector<std::int16_t> samples;
      const bool synthesized = tts_.synthesize(text, samples);
      std::lock_guard<std::mutex> lock(mutex_);
      if (synthesized && token == playback_token_ &&
          arbiter_.active_generation() == generation) {
        conversation_samples_ = std::move(samples);
        conversation_generation_ = generation;
        condition_.notify_all();
      }
    }
  }

  void playback_loop() {
    while (running_.load()) {
      const quark::audio::WavPcm16Mono* warning = nullptr;
      std::uint64_t token = 0;
      std::uint64_t epoch = 0;
      bool conversation = false;
      quark::GenerationId conversation_generation = 0;
      std::vector<std::int16_t> conversation_samples;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        condition_.wait_for(lock, std::chrono::milliseconds(10), [&] {
          return !running_.load() || arbiter_.warning_due(monotonic_ns()) ||
                 !conversation_samples_.empty();
        });
        if (!running_.load()) {
          break;
        }
        if (!arbiter_.warning_due(monotonic_ns())) {
          if (conversation_samples_.empty()) continue;
          conversation = true;
          conversation_generation = conversation_generation_;
          conversation_samples.swap(conversation_samples_);
          token = playback_token_;
        } else {
          warning = arbiter_.safety_state() == quark::AttentionState::NotFocused
                        ? &not_focused_
                        : &unavailable_;
          token = playback_token_;
          epoch = arbiter_.safety_epoch();
        }
      }

      quark::MonotonicNs first_write_completed = 0;
      if (conversation) (void)set_realtime_priority(::pthread_self(), 15);
      const std::vector<std::int16_t>& playback_samples =
          conversation ? conversation_samples : warning->samples;
      const bool completed = device_.play(
          playback_samples,
          [&] {
            std::lock_guard<std::mutex> lock(mutex_);
            return !running_.load() || token != playback_token_;
          },
          [&](std::uint64_t timestamp_ns) { first_write_completed = timestamp_ns; });
      if (conversation) (void)set_realtime_priority(::pthread_self(), 28);
      if (conversation) {
        std::fprintf(stderr,
                     "quark-audio conversation generation=%llu first_successful_write_ns=%llu result=%s\n",
                     static_cast<unsigned long long>(conversation_generation),
                     static_cast<unsigned long long>(first_write_completed),
                     completed ? "complete" : "interrupted");
        std::lock_guard<std::mutex> lock(mutex_);
        if (completed && token == playback_token_)
          arbiter_.finish_conversation(conversation_generation);
        continue;
      }
      std::fprintf(stderr,
                   "quark-audio warning epoch=%llu first_successful_write_ns=%llu "
                   "result=%s\n",
                   static_cast<unsigned long long>(epoch),
                   static_cast<unsigned long long>(first_write_completed),
                   completed ? "complete" : "interrupted");
      std::lock_guard<std::mutex> lock(mutex_);
      if (completed && token == playback_token_ &&
          epoch == arbiter_.safety_epoch()) {
        arbiter_.warning_submitted(monotonic_ns());
      }
    }
  }

  quark::audio::PcmDevice device_;
  quark::audio::FliteSynthesizer tts_;
  quark::audio::WavPcm16Mono not_focused_;
  quark::audio::WavPcm16Mono unavailable_;
  quark::audio::Arbiter arbiter_;
  std::mutex mutex_;
  std::condition_variable condition_;
  std::condition_variable tts_condition_;
  std::thread playback_;
  std::thread tts_thread_;
  std::atomic<bool> running_{false};
  std::uint64_t playback_token_{0};
  std::string pending_tts_text_;
  quark::GenerationId pending_tts_generation_{0};
  std::vector<std::int16_t> conversation_samples_;
  quark::GenerationId conversation_generation_{0};
};

}  // namespace

int main(int argc, char** argv) {
  const std::string assets = option_value(argc, argv, "--assets", "assets/warnings");
  const std::string device = option_value(argc, argv, "--device", "default");
  if (!set_realtime_priority(pthread_self(), 28)) {
    std::fprintf(stderr, "quark-audio: cannot establish SCHED_RR priority 28\n");
    return EXIT_FAILURE;
  }

  AudioService service;
  if (!service.initialize(assets, device)) {
    return EXIT_FAILURE;
  }
  quark::ipc::NamedServer server(quark::ipc::kAudioEndpoint);
  if (!server.attached()) {
    std::fprintf(stderr, "quark-audio: name_attach failed (%d)\n", server.last_error());
    service.shutdown();
    return EXIT_FAILURE;
  }

  quark::ipc::ReceiveBuffer buffer;
  for (;;) {
    const quark::ipc::ReceiveResult received = server.receive(buffer);
    if (received.kind == quark::ipc::ReceiveKind::Pulse) {
      continue;
    }
    if (received.kind == quark::ipc::ReceiveKind::Error) {
      std::fprintf(stderr, "quark-audio: receive failed (%d)\n",
                   received.error_number);
      break;
    }
    const auto& message = *buffer.as<quark::ipc::AudioControlMessage>();
    const quark::ipc::AudioReply reply = service.handle(message);
    (void)server.reply(received.receive_id, reply);
  }
  service.shutdown();
  return EXIT_FAILURE;
}
