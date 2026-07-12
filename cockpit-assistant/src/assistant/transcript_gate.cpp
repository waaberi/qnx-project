#include "quark/assistant/transcript_gate.h"

#include <cctype>

namespace quark::assistant {
namespace {

constexpr std::string_view kWakePhrase = "hey quark";

bool is_ascii_space(unsigned char ch) {
    return ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r' ||
           ch == '\f' || ch == '\v';
}

bool is_wake_separator(std::string_view text, std::size_t offset) {
    if (offset == text.size()) {
        return true;
    }
    const unsigned char ch = static_cast<unsigned char>(text[offset]);
    if (is_ascii_space(ch)) {
        return true;
    }
    if (ch == ',' || ch == '.' || ch == ':' || ch == ';' || ch == '!' ||
        ch == '?' || ch == '-' || ch == '(' || ch == ')') {
        return true;
    }
    // UTF-8 em dash, a punctuation mark Whisper may place after the wake word.
    return text.substr(offset, 3) == "\xE2\x80\x94";
}

bool is_request_separator(std::string_view text, std::size_t offset,
                          std::size_t* width) {
    const unsigned char ch = static_cast<unsigned char>(text[offset]);
    if (is_ascii_space(ch) || ch == ',' || ch == '.' || ch == ':' || ch == ';' ||
        ch == '!' || ch == '?' || ch == '-' || ch == '(' || ch == ')') {
        *width = 1;
        return true;
    }
    if (text.substr(offset, 3) == "\xE2\x80\x94") {
        *width = 3;
        return true;
    }
    return false;
}

std::string request_after_wake(std::string_view normalized) {
    std::size_t offset = kWakePhrase.size();
    while (offset < normalized.size()) {
        std::size_t width = 0;
        if (!is_request_separator(normalized, offset, &width)) {
            break;
        }
        offset += width;
    }
    return std::string(normalized.substr(offset));
}

}  // namespace

std::string normalize_transcript(std::string_view transcript) {
    std::string normalized;
    normalized.reserve(transcript.size());
    bool pending_space = false;

    for (const unsigned char ch : transcript) {
        if (is_ascii_space(ch)) {
            pending_space = !normalized.empty();
            continue;
        }
        if (pending_space) {
            normalized.push_back(' ');
            pending_space = false;
        }
        normalized.push_back(
            ch < 0x80 ? static_cast<char>(std::tolower(ch)) : static_cast<char>(ch));
    }
    return normalized;
}

TranscriptGateResult TranscriptGate::accept(
    std::string_view transcript, std::uint64_t transcription_completed_ms) {
    expire(transcription_completed_ms);

    TranscriptGateResult result;
    result.normalized_transcript = normalize_transcript(transcript);
    if (result.normalized_transcript.empty()) {
        return result;
    }

    const bool has_wake =
        result.normalized_transcript.compare(0, kWakePhrase.size(), kWakePhrase) == 0 &&
        is_wake_separator(result.normalized_transcript, kWakePhrase.size());
    result.contained_wake_phrase = has_wake;

    if (has_wake) {
        result.request_text = request_after_wake(result.normalized_transcript);
        if (result.request_text.empty()) {
            state_ = WakeGateState::follow_up;
            follow_up_deadline_ms_ =
                transcription_completed_ms + kFollowUpWindowMs;
            result.disposition = TranscriptDisposition::follow_up_opened;
            return result;
        }

        close_follow_up();
        result.disposition = TranscriptDisposition::request;
        return result;
    }

    if (state_ == WakeGateState::follow_up) {
        result.request_text = result.normalized_transcript;
        result.disposition = TranscriptDisposition::request;
        close_follow_up();
    }
    return result;
}

void TranscriptGate::expire(std::uint64_t now_ms) {
    if (state_ == WakeGateState::follow_up && now_ms >= follow_up_deadline_ms_) {
        close_follow_up();
    }
}

void TranscriptGate::on_mute() { close_follow_up(); }

void TranscriptGate::on_safety_preemption() { close_follow_up(); }

void TranscriptGate::on_tts_playback_started() { close_follow_up(); }

void TranscriptGate::reset() { close_follow_up(); }

WakeGateState TranscriptGate::state() const noexcept { return state_; }

std::optional<std::uint64_t> TranscriptGate::follow_up_deadline_ms() const noexcept {
    if (state_ != WakeGateState::follow_up) {
        return std::nullopt;
    }
    return follow_up_deadline_ms_;
}

void TranscriptGate::close_follow_up() noexcept {
    state_ = WakeGateState::idle;
    follow_up_deadline_ms_ = 0;
}

}  // namespace quark::assistant
