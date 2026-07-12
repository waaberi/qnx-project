#pragma once

#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <vector>

namespace quark::assistant {

struct VadFrame {
    std::uint64_t start_time_ms = 0;
    bool voiced = false;
    std::vector<std::int16_t> pcm;
};

struct SpeechSegment {
    std::uint64_t start_time_ms = 0;
    std::uint64_t end_time_ms = 0;
    std::uint32_t voiced_duration_ms = 0;
    bool forced_at_duration_limit = false;
    std::vector<std::int16_t> pcm;
};

enum class VadSegmenterState {
    idle,
    recording,
    suppress_until_silence,
};

// Deterministic state machine for 16 kHz mono, 20 ms VAD frames.
class VadSegmenter {
public:
    static constexpr std::size_t kSamplesPerFrame = 320;
    static constexpr std::uint32_t kFrameDurationMs = 20;
    static constexpr std::uint32_t kPrerollMs = 300;
    static constexpr std::uint32_t kStartWindowMs = 100;
    static constexpr std::uint32_t kStartVoicedFrames = 3;
    static constexpr std::uint32_t kEndSilenceMs = 600;
    static constexpr std::uint32_t kMinimumVoicedMs = 200;
    static constexpr std::uint32_t kMaximumUtteranceMs = 10000;

    // Returns a completed segment, or nullopt while collecting / when a short
    // utterance is discarded. Throws invalid_argument for malformed frames or
    // non-monotonic frame timestamps.
    std::optional<SpeechSegment> push(VadFrame frame);
    void reset();

    VadSegmenterState state() const noexcept;

private:
    void retain_preroll(VadFrame frame);
    bool start_condition_met() const;
    void begin_recording_from_preroll();
    std::optional<SpeechSegment> finish(bool forced);
    void remember_silence_preroll(const VadFrame& frame);

    VadSegmenterState state_ = VadSegmenterState::idle;
    std::deque<VadFrame> preroll_;
    std::vector<VadFrame> recording_;
    std::uint32_t voiced_duration_ms_ = 0;
    std::uint32_t trailing_silence_ms_ = 0;
    std::optional<std::uint64_t> last_start_time_ms_;
};

// Single-slot handoff used while transcription is busy. Publishing a second
// completed segment intentionally replaces the older pending segment.
class LatestSpeechSegment {
public:
    void publish(SpeechSegment segment);
    std::optional<SpeechSegment> take();
    bool has_pending() const;

private:
    mutable std::mutex mutex_;
    std::optional<SpeechSegment> pending_;
};

}  // namespace quark::assistant
