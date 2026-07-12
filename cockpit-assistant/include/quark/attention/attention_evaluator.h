#ifndef QUARK_ATTENTION_ATTENTION_EVALUATOR_H
#define QUARK_ATTENTION_ATTENTION_EVALUATOR_H

#include <chrono>

#include "quark/attention/attention_types.h"
#include "quark/attention/calibration.h"
#include "quark/attention/rolling_median.h"

namespace quark {
namespace attention {

class MonotonicConditionTimer {
public:
    void update(bool condition, MonotonicTime now) noexcept;
    void reset() noexcept;
    bool qualified(MonotonicTime now, MonotonicClock::duration duration) const noexcept;
    bool active() const noexcept { return active_; }

private:
    bool active_{false};
    MonotonicTime started_at_{};
};

class AttentionEvaluator {
public:
    static constexpr double kMinimumFaceConfidence = 0.65;
    static constexpr double kMinimumEarThreshold = 0.15;
    static constexpr double kEarBaselineFactor = 0.65;
    static constexpr double kOpenEyeHysteresis = 0.03;
    static constexpr double kAwayHorizontalOffset = 0.35;
    static constexpr double kAwayVerticalOffset = 0.22;
    static constexpr double kForwardHorizontalOffset = 0.30;
    static constexpr double kForwardVerticalOffset = 0.18;

    static constexpr std::chrono::milliseconds kStaleResultDuration{1000};
    static constexpr std::chrono::milliseconds kNoFaceDuration{2000};
    static constexpr std::chrono::milliseconds kEyesClosedDuration{1500};
    static constexpr std::chrono::milliseconds kPoseAwayDuration{1500};
    static constexpr std::chrono::milliseconds kFocusedDuration{1000};

    AttentionEvaluator();

    AttentionEvaluation ingest(const AttentionMeasurement& measurement);
    AttentionEvaluation poll(MonotonicTime now);
    AttentionEvaluation report_monitor_failure(MonotonicTime now);
    AttentionEvaluation begin_calibration(MonotonicTime now);

    AttentionState state() const noexcept { return state_; }
    bool calibrated() const noexcept { return calibration_.complete(); }
    const CalibrationBaseline& calibration_baseline() const noexcept {
        return calibration_.baseline();
    }
    std::size_t calibration_sample_count() const noexcept {
        return calibration_.sample_count();
    }

private:
    AttentionEvaluation evaluate(MonotonicTime now, bool sample_accepted);
    AttentionEvaluation result(MonotonicTime now, bool sample_accepted) const;
    void update_conditions(const AttentionMeasurement& measurement);
    void reset_conditions() noexcept;
    void clear_smoothing() noexcept;
    bool result_is_fresh(MonotonicTime now) const noexcept;
    bool measurement_has_valid_face(const AttentionMeasurement& measurement) const noexcept;
    AttentionEvaluation transition(AttentionState next, MonotonicTime now,
                                   bool sample_accepted);

    AttentionState state_{AttentionState::MonitorUnavailable};
    AttentionCalibration calibration_{};
    bool monitor_healthy_{true};
    bool have_result_{false};
    MonotonicTime last_result_time_{};
    AttentionSnapshot snapshot_{};
    bool face_valid_{false};

    RollingMedian<5> left_ear_{};
    RollingMedian<5> right_ear_{};
    RollingMedian<5> horizontal_pose_{};
    RollingMedian<5> vertical_pose_{};

    MonotonicConditionTimer no_face_timer_{};
    MonotonicConditionTimer eyes_closed_timer_{};
    MonotonicConditionTimer pose_away_timer_{};
    MonotonicConditionTimer focused_timer_{};
};

}  // namespace attention
}  // namespace quark

#endif  // QUARK_ATTENTION_ATTENTION_EVALUATOR_H
