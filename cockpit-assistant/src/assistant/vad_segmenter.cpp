#include "quark/assistant/vad_segmenter.h"

#include <algorithm>
#include <iterator>
#include <stdexcept>
#include <utility>

namespace quark::assistant {
namespace {

constexpr std::size_t frames_for(std::uint32_t duration_ms) {
    return duration_ms / VadSegmenter::kFrameDurationMs;
}

}  // namespace

void VadSegmenter::retain_preroll(VadFrame frame) {
    preroll_.push_back(std::move(frame));
    while (preroll_.size() > frames_for(kPrerollMs)) preroll_.pop_front();
}

bool VadSegmenter::start_condition_met() const {
    const std::size_t window = frames_for(kStartWindowMs);
    const std::size_t first = preroll_.size() > window ? preroll_.size() - window : 0;
    std::size_t voiced = 0;
    for (std::size_t i = first; i < preroll_.size(); ++i) {
        if (preroll_[i].voiced) ++voiced;
    }
    return voiced >= kStartVoicedFrames;
}

void VadSegmenter::begin_recording_from_preroll() {
    recording_.assign(std::make_move_iterator(preroll_.begin()),
                      std::make_move_iterator(preroll_.end()));
    preroll_.clear();
    voiced_duration_ms_ = 0;
    trailing_silence_ms_ = 0;
    for (const auto& frame : recording_) {
        if (frame.voiced) {
            voiced_duration_ms_ += kFrameDurationMs;
            trailing_silence_ms_ = 0;
        } else {
            trailing_silence_ms_ += kFrameDurationMs;
        }
    }
    state_ = VadSegmenterState::recording;
}

std::optional<SpeechSegment> VadSegmenter::finish(bool forced) {
    SpeechSegment segment;
    segment.start_time_ms = recording_.front().start_time_ms;
    segment.end_time_ms = recording_.back().start_time_ms + kFrameDurationMs;
    segment.voiced_duration_ms = voiced_duration_ms_;
    segment.forced_at_duration_limit = forced;

    std::size_t sample_count = 0;
    for (const auto& frame : recording_) sample_count += frame.pcm.size();
    segment.pcm.reserve(sample_count);
    for (auto& frame : recording_) {
        segment.pcm.insert(segment.pcm.end(),
                           std::make_move_iterator(frame.pcm.begin()),
                           std::make_move_iterator(frame.pcm.end()));
    }

    recording_.clear();
    voiced_duration_ms_ = 0;
    trailing_silence_ms_ = 0;
    preroll_.clear();
    state_ = forced ? VadSegmenterState::suppress_until_silence
                    : VadSegmenterState::idle;

    if (segment.voiced_duration_ms < kMinimumVoicedMs) return std::nullopt;
    return segment;
}

void VadSegmenter::remember_silence_preroll(const VadFrame& frame) {
    VadFrame silence = frame;
    silence.voiced = false;
    retain_preroll(std::move(silence));
}

std::optional<SpeechSegment> VadSegmenter::push(VadFrame frame) {
    if (frame.pcm.size() != kSamplesPerFrame) {
        throw std::invalid_argument("VAD frame must contain 320 mono samples");
    }
    if (last_start_time_ms_ && frame.start_time_ms <= *last_start_time_ms_) {
        throw std::invalid_argument("VAD frame timestamps must increase");
    }
    last_start_time_ms_ = frame.start_time_ms;

    if (state_ == VadSegmenterState::suppress_until_silence) {
        if (frame.voiced) {
            trailing_silence_ms_ = 0;
            preroll_.clear();
        } else {
            trailing_silence_ms_ += kFrameDurationMs;
            remember_silence_preroll(frame);
            if (trailing_silence_ms_ >= kEndSilenceMs) {
                state_ = VadSegmenterState::idle;
                trailing_silence_ms_ = 0;
            }
        }
        return std::nullopt;
    }

    if (state_ == VadSegmenterState::idle) {
        retain_preroll(std::move(frame));
        if (start_condition_met()) begin_recording_from_preroll();
        return std::nullopt;
    }

    if (frame.voiced) {
        voiced_duration_ms_ += kFrameDurationMs;
        trailing_silence_ms_ = 0;
    } else {
        trailing_silence_ms_ += kFrameDurationMs;
    }
    recording_.push_back(std::move(frame));

    if (recording_.size() * kFrameDurationMs >= kMaximumUtteranceMs) {
        return finish(true);
    }
    if (trailing_silence_ms_ >= kEndSilenceMs) {
        return finish(false);
    }
    return std::nullopt;
}

void VadSegmenter::reset() {
    state_ = VadSegmenterState::idle;
    preroll_.clear();
    recording_.clear();
    voiced_duration_ms_ = 0;
    trailing_silence_ms_ = 0;
    last_start_time_ms_.reset();
}

VadSegmenterState VadSegmenter::state() const noexcept { return state_; }

void LatestSpeechSegment::publish(SpeechSegment segment) {
    std::lock_guard<std::mutex> lock(mutex_);
    pending_ = std::move(segment);
}

std::optional<SpeechSegment> LatestSpeechSegment::take() {
    std::lock_guard<std::mutex> lock(mutex_);
    auto result = std::move(pending_);
    pending_.reset();
    return result;
}

bool LatestSpeechSegment::has_pending() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return pending_.has_value();
}

}  // namespace quark::assistant
