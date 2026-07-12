#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace quark::assistant {

// Transcript normalization is deliberately ASCII-oriented: Whisper's English
// transcript is lower-cased, surrounding whitespace is removed, and internal
// ASCII whitespace is collapsed. UTF-8 text is otherwise preserved verbatim.
std::string normalize_transcript(std::string_view transcript);

enum class WakeGateState {
    idle,
    follow_up,
};

enum class TranscriptDisposition {
    discarded,
    request,
    follow_up_opened,
};

struct TranscriptGateResult {
    TranscriptDisposition disposition = TranscriptDisposition::discarded;
    std::string normalized_transcript;
    std::string request_text;
    bool contained_wake_phrase = false;
};

// Applies the transcript-based wake gate. Times are monotonic milliseconds and
// refer to completion of transcription, not the end of captured audio.
class TranscriptGate {
public:
    static constexpr std::uint64_t kFollowUpWindowMs = 5000;

    TranscriptGateResult accept(std::string_view transcript,
                                std::uint64_t transcription_completed_ms);

    void expire(std::uint64_t now_ms);
    void on_mute();
    void on_safety_preemption();
    void on_tts_playback_started();
    void reset();

    WakeGateState state() const noexcept;
    std::optional<std::uint64_t> follow_up_deadline_ms() const noexcept;

private:
    void close_follow_up() noexcept;

    WakeGateState state_ = WakeGateState::idle;
    std::uint64_t follow_up_deadline_ms_ = 0;
};

}  // namespace quark::assistant
