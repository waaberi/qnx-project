#include "quark/attention/attention_evaluator.h"

#include <algorithm>
#include <cmath>

namespace quark {
namespace attention {

namespace {

MonotonicNs to_nanoseconds(MonotonicTime time) noexcept {
    return static_cast<MonotonicNs>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                    time.time_since_epoch())
                    .count());
}

}  // namespace

constexpr double AttentionEvaluator::kMinimumFaceConfidence;
constexpr double AttentionEvaluator::kMinimumEarThreshold;
constexpr double AttentionEvaluator::kEarBaselineFactor;
constexpr double AttentionEvaluator::kOpenEyeHysteresis;
constexpr double AttentionEvaluator::kAwayHorizontalOffset;
constexpr double AttentionEvaluator::kAwayVerticalOffset;
constexpr double AttentionEvaluator::kForwardHorizontalOffset;
constexpr double AttentionEvaluator::kForwardVerticalOffset;
constexpr std::chrono::milliseconds AttentionEvaluator::kStaleResultDuration;
constexpr std::chrono::milliseconds AttentionEvaluator::kNoFaceDuration;
constexpr std::chrono::milliseconds AttentionEvaluator::kEyesClosedDuration;
constexpr std::chrono::milliseconds AttentionEvaluator::kPoseAwayDuration;
constexpr std::chrono::milliseconds AttentionEvaluator::kFocusedDuration;

void MonotonicConditionTimer::update(bool condition, MonotonicTime now) noexcept {
    if (!condition) {
        reset();
        return;
    }

    if (!active_ || now < started_at_) {
        active_ = true;
        started_at_ = now;
    }
}

void MonotonicConditionTimer::reset() noexcept {
    active_ = false;
    started_at_ = MonotonicTime{};
}

bool MonotonicConditionTimer::qualified(
        MonotonicTime now, MonotonicClock::duration duration) const noexcept {
    return active_ && now >= started_at_ && now - started_at_ >= duration;
}

AttentionEvaluator::AttentionEvaluator() {
    snapshot_.state = state_;
}

AttentionEvaluation AttentionEvaluator::ingest(
        const AttentionMeasurement& measurement) {
    if (have_result_ && measurement.timestamp < last_result_time_) {
        return result(last_result_time_, false);
    }

    monitor_healthy_ = true;
    have_result_ = true;
    last_result_time_ = measurement.timestamp;
    snapshot_.timestamp_ns = to_nanoseconds(measurement.timestamp);
    snapshot_.source_frame_id = measurement.frame_id;
    snapshot_.face_confidence = static_cast<float>(measurement.face_confidence);

    if (!calibration_.complete()) {
        const bool completed_now = calibration_.add_sample(measurement);
        face_valid_ = false;
        reset_conditions();
        clear_smoothing();
        if (!completed_now) {
            return evaluate(measurement.timestamp, true);
        }
    }

    update_conditions(measurement);
    return evaluate(measurement.timestamp, true);
}

AttentionEvaluation AttentionEvaluator::poll(MonotonicTime now) {
    return evaluate(now, false);
}

AttentionEvaluation AttentionEvaluator::report_monitor_failure(MonotonicTime now) {
    monitor_healthy_ = false;
    reset_conditions();
    clear_smoothing();
    snapshot_.timestamp_ns = to_nanoseconds(now);
    face_valid_ = false;
    return evaluate(now, false);
}

AttentionEvaluation AttentionEvaluator::begin_calibration(MonotonicTime now) {
    calibration_.reset();
    monitor_healthy_ = true;
    have_result_ = false;
    reset_conditions();
    clear_smoothing();
    snapshot_ = AttentionSnapshot{};
    snapshot_.timestamp_ns = to_nanoseconds(now);
    snapshot_.state = state_;
    face_valid_ = false;
    return evaluate(now, false);
}

void AttentionEvaluator::update_conditions(const AttentionMeasurement& measurement) {
    const bool valid_face = measurement_has_valid_face(measurement);
    face_valid_ = valid_face;

    no_face_timer_.update(!valid_face, measurement.timestamp);
    if (!valid_face) {
        eyes_closed_timer_.reset();
        pose_away_timer_.reset();
        focused_timer_.reset();
        clear_smoothing();
        return;
    }

    left_ear_.push(measurement.left_ear);
    right_ear_.push(measurement.right_ear);
    horizontal_pose_.push(measurement.horizontal_pose);
    vertical_pose_.push(measurement.vertical_pose);

    snapshot_.left_ear = static_cast<float>(left_ear_.median());
    snapshot_.right_ear = static_cast<float>(right_ear_.median());
    snapshot_.horizontal_pose = static_cast<float>(horizontal_pose_.median());
    snapshot_.vertical_pose = static_cast<float>(vertical_pose_.median());

    const CalibrationBaseline& baseline = calibration_.baseline();
    const double eye_entry_threshold =
            std::max(kMinimumEarThreshold, kEarBaselineFactor * baseline.ear);
    const double horizontal_offset =
            std::abs(snapshot_.horizontal_pose - baseline.horizontal_pose);
    const double vertical_offset =
            std::abs(snapshot_.vertical_pose - baseline.vertical_pose);

    const bool both_eyes_closed =
            snapshot_.left_ear < eye_entry_threshold &&
            snapshot_.right_ear < eye_entry_threshold;
    const bool both_eyes_open =
            snapshot_.left_ear > eye_entry_threshold + kOpenEyeHysteresis &&
            snapshot_.right_ear > eye_entry_threshold + kOpenEyeHysteresis;
    const bool pose_away = horizontal_offset > kAwayHorizontalOffset ||
                           vertical_offset > kAwayVerticalOffset;
    const bool pose_forward = horizontal_offset < kForwardHorizontalOffset &&
                              vertical_offset < kForwardVerticalOffset;

    eyes_closed_timer_.update(both_eyes_closed, measurement.timestamp);
    pose_away_timer_.update(pose_away, measurement.timestamp);
    focused_timer_.update(both_eyes_open && pose_forward, measurement.timestamp);
}

AttentionEvaluation AttentionEvaluator::evaluate(MonotonicTime now,
                                                  bool sample_accepted) {
    // MONITOR_UNAVAILABLE always has precedence over every timed condition.
    if (!monitor_healthy_ || !calibration_.complete() || !result_is_fresh(now)) {
        return transition(AttentionState::MonitorUnavailable, now, sample_accepted);
    }

    // A qualified unsafe condition wins if an unsafe and recovery condition are
    // ever observed on the same evaluator update.
    const bool not_focused =
            no_face_timer_.qualified(now, kNoFaceDuration) ||
            eyes_closed_timer_.qualified(now, kEyesClosedDuration) ||
            pose_away_timer_.qualified(now, kPoseAwayDuration);
    if (not_focused) {
        return transition(AttentionState::NotFocused, now, sample_accepted);
    }

    if (focused_timer_.qualified(now, kFocusedDuration)) {
        return transition(AttentionState::Focused, now, sample_accepted);
    }

    return result(now, sample_accepted);
}

AttentionEvaluation AttentionEvaluator::result(MonotonicTime now,
                                                bool sample_accepted) const {
    AttentionEvaluation evaluation{};
    evaluation.snapshot = snapshot_;
    evaluation.snapshot.state = state_;
    evaluation.face_valid = face_valid_;
    evaluation.sample_accepted = sample_accepted;
    evaluation.previous_state = state_;
    evaluation.transition_time = now;
    return evaluation;
}

bool AttentionEvaluator::result_is_fresh(MonotonicTime now) const noexcept {
    if (!have_result_ || now < last_result_time_) {
        return false;
    }
    return now - last_result_time_ <= kStaleResultDuration;
}

bool AttentionEvaluator::measurement_has_valid_face(
        const AttentionMeasurement& measurement) const noexcept {
    return measurement.face_detected &&
           std::isfinite(measurement.face_confidence) &&
           measurement.face_confidence >= kMinimumFaceConfidence &&
           std::isfinite(measurement.left_ear) &&
           std::isfinite(measurement.right_ear) &&
           std::isfinite(measurement.horizontal_pose) &&
           std::isfinite(measurement.vertical_pose);
}

void AttentionEvaluator::reset_conditions() noexcept {
    no_face_timer_.reset();
    eyes_closed_timer_.reset();
    pose_away_timer_.reset();
    focused_timer_.reset();
}

void AttentionEvaluator::clear_smoothing() noexcept {
    left_ear_.clear();
    right_ear_.clear();
    horizontal_pose_.clear();
    vertical_pose_.clear();
}

AttentionEvaluation AttentionEvaluator::transition(AttentionState next,
                                                   MonotonicTime now,
                                                   bool sample_accepted) {
    AttentionEvaluation evaluation = result(now, sample_accepted);
    if (next == state_) {
        return evaluation;
    }

    evaluation.event_emitted = true;
    evaluation.previous_state = state_;
    evaluation.transition_time = now;
    state_ = next;
    snapshot_.state = state_;
    evaluation.snapshot = snapshot_;
    return evaluation;
}

}  // namespace attention
}  // namespace quark
