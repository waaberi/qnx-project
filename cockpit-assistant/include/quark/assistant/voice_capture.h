#pragma once

#include <memory>
#include <optional>
#include <string>

#include "quark/assistant/vad_segmenter.h"
#include "quark/types.h"

namespace quark {
namespace assistant {

class VoiceCapture {
 public:
  VoiceCapture();
  ~VoiceCapture();
  VoiceCapture(const VoiceCapture&) = delete;
  VoiceCapture& operator=(const VoiceCapture&) = delete;

  bool start(const std::string& device_name = "default");
  void stop() noexcept;
  void set_muted(bool muted) noexcept;
  void set_tts_playing(bool playing) noexcept;
  std::optional<SpeechSegment> take_completed_segment();

  MicrophoneState state() const noexcept;
  bool healthy() const noexcept;
  std::string error() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace assistant
}  // namespace quark
