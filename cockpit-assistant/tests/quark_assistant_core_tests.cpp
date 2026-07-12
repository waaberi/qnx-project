#include "quark/assistant/capability_policy.h"
#include "quark/assistant/command_router.h"
#include "quark/assistant/generation_tracker.h"
#include "quark/assistant/response_normalizer.h"
#include "quark/assistant/transcript_gate.h"
#include "quark/assistant/vad_segmenter.h"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

namespace qa = quark::assistant;

namespace {

int failures = 0;

#define CHECK(condition)                                                        \
    do {                                                                        \
        if (!(condition)) {                                                     \
            std::cerr << __FILE__ << ':' << __LINE__ << ": CHECK failed: "    \
                      << #condition << '\n';                                    \
            ++failures;                                                         \
        }                                                                       \
    } while (false)

qa::VadFrame frame(std::uint64_t time_ms, bool voiced, std::int16_t marker = 1) {
    qa::VadFrame result;
    result.start_time_ms = time_ms;
    result.voiced = voiced;
    result.pcm.assign(qa::VadSegmenter::kSamplesPerFrame, marker);
    return result;
}

void test_transcript_gate() {
    CHECK(qa::normalize_transcript("  HEY\tQuark,   Explain Mutexes  ") ==
          "hey quark, explain mutexes");

    qa::TranscriptGate gate;
    auto result = gate.accept("background speech", 10);
    CHECK(result.disposition == qa::TranscriptDisposition::discarded);

    result = gate.accept("hey quarkle, status", 20);
    CHECK(result.disposition == qa::TranscriptDisposition::discarded);

    result = gate.accept("Hey Quark!", 100);
    CHECK(result.disposition == qa::TranscriptDisposition::follow_up_opened);
    CHECK(result.contained_wake_phrase);
    CHECK(gate.state() == qa::WakeGateState::follow_up);
    CHECK(gate.follow_up_deadline_ms() == 5100);

    result = gate.accept("   ", 200);
    CHECK(result.disposition == qa::TranscriptDisposition::discarded);
    CHECK(gate.state() == qa::WakeGateState::follow_up);

    result = gate.accept("What is a mutex?", 5099);
    CHECK(result.disposition == qa::TranscriptDisposition::request);
    CHECK(result.request_text == "what is a mutex?");
    CHECK(!result.contained_wake_phrase);
    CHECK(gate.state() == qa::WakeGateState::idle);

    gate.accept("hey quark", 6000);
    result = gate.accept("too late", 11000);
    CHECK(result.disposition == qa::TranscriptDisposition::discarded);
    CHECK(gate.state() == qa::WakeGateState::idle);

    result = gate.accept("hey quark—STATUS", 12000);
    CHECK(result.disposition == qa::TranscriptDisposition::request);
    CHECK(result.request_text == "status");

    gate.accept("hey quark", 13000);
    result = gate.accept("hey quark", 14000);
    CHECK(result.disposition == qa::TranscriptDisposition::follow_up_opened);
    CHECK(gate.follow_up_deadline_ms() == 19000);
    gate.on_mute();
    CHECK(gate.state() == qa::WakeGateState::idle);
    gate.accept("hey quark", 20000);
    gate.on_safety_preemption();
    CHECK(gate.state() == qa::WakeGateState::idle);
    gate.accept("hey quark", 21000);
    gate.on_tts_playback_started();
    CHECK(gate.state() == qa::WakeGateState::idle);
}

void test_commands() {
    CHECK(qa::parse_deterministic_command(" STATUS? ") ==
          qa::DeterministicCommand::status);
    CHECK(qa::parse_deterministic_command("repeat") ==
          qa::DeterministicCommand::repeat);
    CHECK(qa::parse_deterministic_command("mute") == qa::DeterministicCommand::mute);
    CHECK(qa::parse_deterministic_command("resume.") ==
          qa::DeterministicCommand::resume);
    CHECK(qa::parse_deterministic_command("clear!") ==
          qa::DeterministicCommand::clear);
    CHECK(qa::parse_deterministic_command("recalibrate") ==
          qa::DeterministicCommand::recalibrate);
    CHECK(qa::parse_deterministic_command("what is your status") ==
          qa::DeterministicCommand::none);
    CHECK(qa::parse_deterministic_command("mute the radio") ==
          qa::DeterministicCommand::none);
}

void test_input_capability_separation() {
    const qa::AssistantAvailability no_microphone = qa::evaluate_availability(
        quark::AttentionState::Focused, false, false, false);
    CHECK(no_microphone.typed_input_allowed);
    CHECK(!no_microphone.voice_input_allowed);

    const qa::AssistantAvailability voice_ready = qa::evaluate_availability(
        quark::AttentionState::Focused, false, true, true);
    CHECK(voice_ready.typed_input_allowed);
    CHECK(voice_ready.voice_input_allowed);

    const qa::AssistantAvailability unsafe = qa::evaluate_availability(
        quark::AttentionState::MonitorUnavailable, false, true, true);
    CHECK(!unsafe.typed_input_allowed);
    CHECK(!unsafe.voice_input_allowed);

    const qa::AssistantAvailability awaiting_resume =
        qa::evaluate_availability(quark::AttentionState::Focused, true, true,
                                  true);
    CHECK(!awaiting_resume.typed_input_allowed);
    CHECK(!awaiting_resume.voice_input_allowed);
}

void test_response_normalization() {
    CHECK(qa::normalize_response("  First line.\n Second line! Third line? ") ==
          "First line. Second line!");
    CHECK(qa::normalize_response("What?! Really?! Extra.") == "What?! Really?!");

    const std::string malformed = std::string("ok ") + '\xFF' + " text";
    const std::string repaired = qa::normalize_response(malformed);
    CHECK(qa::is_valid_utf8(repaired));
    CHECK(repaired == "ok \xEF\xBF\xBD text");

    const std::string exact(qa::kMaximumResponseBytes, 'a');
    CHECK(qa::normalize_response(exact) == exact);

    const std::string oversized(600, 'a');
    const std::string clipped = qa::normalize_response(oversized);
    CHECK(clipped.size() == qa::kMaximumResponseBytes);
    CHECK(clipped.substr(clipped.size() - 3) == "...");

    std::string unicode;
    for (int i = 0; i < 200; ++i) unicode += "\xE2\x82\xAC";
    const std::string unicode_clipped = qa::normalize_response(unicode);
    CHECK(unicode_clipped.size() <= qa::kMaximumResponseBytes);
    CHECK(qa::is_valid_utf8(unicode_clipped));
    CHECK(unicode_clipped.substr(unicode_clipped.size() - 3) == "...");

    const std::string bounded = qa::normalize_response(
        "A complete thought. " + std::string(600, 'b'));
    CHECK(bounded == "A complete thought....");
}

void test_generation_tracker() {
    qa::GenerationTracker tracker;
    const auto first = tracker.begin_request();
    CHECK(first != 0);
    CHECK(tracker.is_current(first));

    const auto second = tracker.begin_request();
    CHECK(second > first);
    CHECK(!tracker.complete_if_current(first));
    CHECK(tracker.is_current(second));
    CHECK(tracker.cancel_if_current(second));
    CHECK(!tracker.complete_if_current(second));

    const auto third = tracker.begin_request();
    CHECK(tracker.cancel_active() == third);
    CHECK(!tracker.active_generation());
    CHECK(!tracker.cancel_active());

    const auto fourth = tracker.begin_request();
    CHECK(tracker.complete_if_current(fourth));
    CHECK(!tracker.complete_if_current(fourth));
}

void test_vad_normal_and_short_segments() {
    qa::VadSegmenter segmenter;
    std::optional<qa::SpeechSegment> completed;
    for (std::uint64_t i = 0; i < 10; ++i) {
        completed = segmenter.push(frame(i * 20, true));
        CHECK(!completed);
    }
    for (std::uint64_t i = 10; i < 40; ++i) {
        completed = segmenter.push(frame(i * 20, false));
    }
    CHECK(completed.has_value());
    CHECK(completed->start_time_ms == 0);
    CHECK(completed->end_time_ms == 800);
    CHECK(completed->voiced_duration_ms == 200);
    CHECK(!completed->forced_at_duration_limit);
    CHECK(completed->pcm.size() == 40 * qa::VadSegmenter::kSamplesPerFrame);
    CHECK(segmenter.state() == qa::VadSegmenterState::idle);

    segmenter.reset();
    for (std::uint64_t i = 0; i < 9; ++i) {
        completed = segmenter.push(frame(i * 20, true));
    }
    for (std::uint64_t i = 9; i < 39; ++i) {
        completed = segmenter.push(frame(i * 20, false));
    }
    CHECK(!completed);
    CHECK(segmenter.state() == qa::VadSegmenterState::idle);
}

void test_vad_start_window_and_forced_limit() {
    qa::VadSegmenter segmenter;
    segmenter.push(frame(0, true));
    segmenter.push(frame(20, false));
    segmenter.push(frame(40, false));
    segmenter.push(frame(60, false));
    segmenter.push(frame(80, false));
    segmenter.push(frame(100, true));
    CHECK(segmenter.state() == qa::VadSegmenterState::idle);
    segmenter.push(frame(120, true));
    CHECK(segmenter.state() == qa::VadSegmenterState::idle);
    segmenter.push(frame(140, true));
    CHECK(segmenter.state() == qa::VadSegmenterState::recording);

    segmenter.reset();
    std::optional<qa::SpeechSegment> completed;
    for (std::uint64_t i = 0; i < 500; ++i) {
        completed = segmenter.push(frame(i * 20, true));
    }
    CHECK(completed.has_value());
    CHECK(completed->forced_at_duration_limit);
    CHECK(completed->end_time_ms - completed->start_time_ms == 10000);
    CHECK(segmenter.state() == qa::VadSegmenterState::suppress_until_silence);

    for (std::uint64_t i = 500; i < 529; ++i) {
        CHECK(!segmenter.push(frame(i * 20, false)));
    }
    CHECK(segmenter.state() == qa::VadSegmenterState::suppress_until_silence);
    segmenter.push(frame(529 * 20, true));
    for (std::uint64_t i = 530; i < 560; ++i) {
        CHECK(!segmenter.push(frame(i * 20, false)));
    }
    CHECK(segmenter.state() == qa::VadSegmenterState::idle);
}

void test_vad_validation_and_latest_slot() {
    qa::VadSegmenter segmenter;
    bool threw = false;
    try {
        qa::VadFrame malformed;
        malformed.start_time_ms = 1;
        malformed.pcm.assign(10, 0);
        segmenter.push(std::move(malformed));
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);

    qa::LatestSpeechSegment latest;
    qa::SpeechSegment older;
    older.start_time_ms = 1;
    qa::SpeechSegment newer;
    newer.start_time_ms = 2;
    latest.publish(std::move(older));
    latest.publish(std::move(newer));
    CHECK(latest.has_pending());
    const auto taken = latest.take();
    CHECK(taken && taken->start_time_ms == 2);
    CHECK(!latest.has_pending());
}

}  // namespace

int main() {
    test_transcript_gate();
    test_commands();
    test_input_capability_separation();
    test_response_normalization();
    test_generation_tracker();
    test_vad_normal_and_short_segments();
    test_vad_start_window_and_forced_limit();
    test_vad_validation_and_latest_slot();

    if (failures != 0) {
        std::cerr << failures << " test(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "quark assistant core tests passed\n";
    return EXIT_SUCCESS;
}
