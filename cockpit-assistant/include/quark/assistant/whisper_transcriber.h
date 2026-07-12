#pragma once

#include <memory>
#include <optional>
#include <string>

#include "quark/assistant/vad_segmenter.h"

namespace quark::assistant {

struct TranscriptionResult {
  std::uint64_t speech_start_time_ms{0};
  std::uint64_t speech_end_time_ms{0};
  std::string text;
  bool complete{false};
  std::string error;
};

// Owns the local Whisper context and a single low-priority worker. Completed
// speech uses a latest-value mailbox, so a newer utterance replaces pending
// work while the active transcription continues.
class WhisperTranscriber {
 public:
  WhisperTranscriber();
  ~WhisperTranscriber();

  WhisperTranscriber(const WhisperTranscriber&) = delete;
  WhisperTranscriber& operator=(const WhisperTranscriber&) = delete;

  bool start(const std::string& model_path);
  void stop() noexcept;
  void submit(SpeechSegment segment);
  void cancel() noexcept;

  std::optional<TranscriptionResult> take_result();
  bool busy() const noexcept;
  bool healthy() const noexcept;
  std::string error() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace quark::assistant
