#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>

#include "quark/attention/attention_evaluator.h"

namespace {

using quark::attention::AttentionCalibration;
using quark::attention::AttentionEvaluation;
using quark::attention::AttentionEvaluator;
using quark::attention::AttentionMeasurement;
using quark::attention::AttentionState;
using quark::attention::MonotonicTime;
using quark::attention::RollingMedian;

int failures = 0;

void check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

void check_near(double actual, double expected, double tolerance,
                const std::string& message) {
    check(std::abs(actual - expected) <= tolerance, message);
}

MonotonicTime at_ms(long long milliseconds) {
    return MonotonicTime{} + std::chrono::milliseconds(milliseconds);
}

AttentionMeasurement sample(long long milliseconds, double left_ear = 0.30,
                            double right_ear = 0.30,
                            double horizontal_pose = 0.10,
                            double vertical_pose = 0.20) {
    AttentionMeasurement measurement{};
    measurement.timestamp = at_ms(milliseconds);
    measurement.frame_id = static_cast<unsigned long long>(milliseconds + 1);
    measurement.face_detected = true;
    measurement.face_confidence = 0.90;
    measurement.left_ear = left_ear;
    measurement.right_ear = right_ear;
    measurement.horizontal_pose = horizontal_pose;
    measurement.vertical_pose = vertical_pose;
    return measurement;
}

AttentionMeasurement no_face(long long milliseconds) {
    AttentionMeasurement measurement = sample(milliseconds);
    measurement.face_detected = false;
    measurement.face_confidence = 0.0;
    return measurement;
}

long long calibrate(AttentionEvaluator& evaluator, long long start = 0,
                    double horizontal_pose = 0.10,
                    double vertical_pose = 0.20) {
    long long now = start;
    for (int index = 0; index < 30; ++index, now += 10) {
        evaluator.ingest(sample(now, 0.30, 0.30, horizontal_pose, vertical_pose));
    }
    check(evaluator.calibrated(), "evaluator completes 30-sample calibration");
    return now - 10;
}

AttentionEvaluation feed_until(AttentionEvaluator& evaluator, long long first,
                               long long last, long long step,
                               double left_ear = 0.30,
                               double right_ear = 0.30,
                               double horizontal_pose = 0.10,
                               double vertical_pose = 0.20) {
    AttentionEvaluation result{};
    for (long long now = first; now <= last; now += step) {
        result = evaluator.ingest(sample(now, left_ear, right_ear,
                                         horizontal_pose, vertical_pose));
    }
    return result;
}

long long make_focused(AttentionEvaluator& evaluator) {
    const long long calibrated_at = calibrate(evaluator);
    AttentionEvaluation evaluation = feed_until(
            evaluator, calibrated_at + 100, calibrated_at + 1000, 100);
    check(evaluation.snapshot.state == AttentionState::Focused,
          "one continuous focused second enters FOCUSED");
    check(evaluation.event_emitted,
          "the MONITOR_UNAVAILABLE to FOCUSED transition emits an event");
    return calibrated_at + 1000;
}

void test_rolling_median() {
    RollingMedian<5> median;
    check(median.empty(), "rolling median starts empty");
    median.push(9.0);
    median.push(1.0);
    median.push(5.0);
    check_near(median.median(), 5.0, 1e-9, "partial-window median is sorted");
    median.push(3.0);
    check_near(median.median(), 4.0, 1e-9, "even median averages middle values");
    median.push(7.0);
    check_near(median.median(), 5.0, 1e-9, "full five-sample median");
    median.push(11.0);
    check_near(median.median(), 5.0, 1e-9, "rolling window evicts oldest value");
    median.clear();
    check(median.empty(), "rolling median clear removes samples");
}

void test_calibration_contract() {
    AttentionCalibration calibration;
    for (int index = 0; index < 10; ++index) {
        calibration.add_sample(sample(index));
    }
    AttentionMeasurement closed = sample(11);
    closed.left_ear = 0.17;
    calibration.add_sample(closed);
    check(calibration.sample_count() == 10,
          "an ineligible frame preserves valid calibration progress");

    calibration.reset();

    for (int index = 0; index < 29; ++index) {
        calibration.add_sample(sample(20 + index, 0.28, 0.32,
                                      (index % 2 == 0) ? 0.0 : 0.20, 0.20));
    }
    calibration.add_sample(sample(50, 0.28, 0.32, 0.20, 0.20));
    check(!calibration.complete(), "unstable pose cannot complete calibration");
    check(calibration.sample_count() == 29,
          "unstable pose advances a rolling calibration window");

    calibration.reset();

    for (int index = 0; index < 30; ++index) {
        const double jitter = static_cast<double>((index % 3) - 1) * 0.005;
        calibration.add_sample(sample(100 + index, 0.28, 0.32,
                                      0.42 + jitter, -0.17 + jitter));
    }
    check(calibration.complete(), "stable open-eye calibration completes");
    check_near(calibration.baseline().ear, 0.30, 1e-9,
               "calibration stores median combined EAR");
    check_near(calibration.baseline().horizontal_pose, 0.42, 1e-9,
               "off-axis horizontal pose is accepted as neutral");
    check_near(calibration.baseline().vertical_pose, -0.17, 1e-9,
               "off-axis vertical pose is accepted as neutral");
}

void test_calibration_and_event_rules() {
    AttentionEvaluator evaluator;
    check(evaluator.state() == AttentionState::MonitorUnavailable,
          "attention starts unavailable before calibration");
    AttentionEvaluation early = evaluator.ingest(sample(0));
    check(!early.event_emitted, "repeated unavailable state emits no event");

    const long long focused_at = make_focused(evaluator);
    AttentionEvaluation repeated = evaluator.ingest(sample(focused_at + 100));
    check(!repeated.event_emitted, "unchanged focused state emits no event");

    AttentionEvaluation recalibrating = evaluator.begin_calibration(at_ms(focused_at + 101));
    check(recalibrating.event_emitted,
          "beginning calibration immediately emits unavailable transition");
    check(recalibrating.snapshot.state == AttentionState::MonitorUnavailable,
          "calibration remains monitor unavailable");
}

void test_eye_closure_and_recovery_hysteresis() {
    AttentionEvaluator evaluator;
    long long now = make_focused(evaluator);

    // The shared entry threshold is max(0.15, 0.65 * 0.30) = 0.195.
    feed_until(evaluator, now + 100, now + 1900, 100, 0.10, 0.30);
    now += 1900;
    check(evaluator.state() == AttentionState::Focused,
          "one closed eye never enters NOT_FOCUSED");

    feed_until(evaluator, now + 100, now + 1500, 100, 0.10, 0.10);
    now += 1500;
    check(evaluator.state() == AttentionState::Focused,
          "rolling median delays the start of the closed-eye condition");
    AttentionEvaluation closed = feed_until(evaluator, now + 100, now + 300, 100,
                                            0.10, 0.10);
    now += 300;
    check(closed.snapshot.state == AttentionState::NotFocused,
          "both eyes closed for 1.5 seconds enters NOT_FOCUSED");
    check(closed.event_emitted, "eye closure emits one transition event");

    // 0.21 is above the entry threshold but below the strict open threshold
    // of 0.225, so it cannot recover.
    feed_until(evaluator, now + 100, now + 1500, 100, 0.21, 0.21);
    now += 1500;
    check(evaluator.state() == AttentionState::NotFocused,
          "eye hysteresis deadband does not count as recovered");

    AttentionEvaluation recovered = feed_until(evaluator, now + 100, now + 1300,
                                               100, 0.30, 0.30);
    check(recovered.snapshot.state == AttentionState::Focused,
          "both eyes above exit threshold for one second recover focus");
    check(recovered.event_emitted, "focus recovery emits a transition event");
}

void test_pose_thresholds_and_hysteresis() {
    AttentionEvaluator evaluator;
    long long now = make_focused(evaluator);

    // Neutral horizontal pose is 0.10. An offset just under 0.35 is not outside.
    feed_until(evaluator, now + 100, now + 2000, 100, 0.30, 0.30, 0.449, 0.20);
    now += 2000;
    check(evaluator.state() == AttentionState::Focused,
          "pose at entry boundary remains focused");

    feed_until(evaluator, now + 100, now + 1800, 100, 0.30, 0.30, 0.46, 0.20);
    now += 1800;
    check(evaluator.state() == AttentionState::NotFocused,
          "pose outside horizontal limit for 1.5 seconds enters NOT_FOCUSED");

    // Offset 0.32 is below the entry boundary but not below the 0.30 recovery
    // boundary, so it is in the hysteresis deadband.
    feed_until(evaluator, now + 100, now + 1500, 100, 0.30, 0.30, 0.42, 0.20);
    now += 1500;
    check(evaluator.state() == AttentionState::NotFocused,
          "pose hysteresis deadband does not recover focus");

    feed_until(evaluator, now + 100, now + 1300, 100, 0.30, 0.30, 0.30, 0.20);
    check(evaluator.state() == AttentionState::Focused,
          "forward pose continuously for one second recovers focus");
}

void test_no_face_and_stale_result_rules() {
    AttentionEvaluator evaluator;
    long long now = make_focused(evaluator);

    for (long long elapsed = 100; elapsed < 2000; elapsed += 100) {
        evaluator.ingest(no_face(now + elapsed));
    }
    check(evaluator.state() == AttentionState::Focused,
          "brief face loss retains FOCUSED while timer runs");
    AttentionEvaluation missing = evaluator.ingest(no_face(now + 2100));
    now += 2100;
    check(missing.snapshot.state == AttentionState::NotFocused,
          "no valid face for two seconds enters NOT_FOCUSED");

    AttentionEvaluation at_boundary = evaluator.poll(at_ms(now + 1000));
    check(at_boundary.snapshot.state == AttentionState::NotFocused,
          "result is still fresh at exactly one second");
    AttentionEvaluation stale = evaluator.poll(at_ms(now + 1001));
    check(stale.snapshot.state == AttentionState::MonitorUnavailable,
          "result older than one second immediately becomes unavailable");
    check(stale.event_emitted, "stale result emits unavailable event");
}

void test_monitor_failure_and_out_of_order_samples() {
    AttentionEvaluator evaluator;
    long long now = make_focused(evaluator);

    AttentionEvaluation failure = evaluator.report_monitor_failure(at_ms(now + 1));
    check(failure.snapshot.state == AttentionState::MonitorUnavailable,
          "camera or model failure immediately becomes unavailable");
    check(failure.event_emitted, "monitor failure emits transition event");

    AttentionEvaluation healthy = evaluator.ingest(sample(now + 2));
    check(healthy.snapshot.state == AttentionState::MonitorUnavailable,
          "one healthy sample does not skip one-second recovery");

    AttentionEvaluation old = evaluator.ingest(sample(now));
    check(!old.sample_accepted, "out-of-order attention samples are discarded");
    check(old.snapshot.state == AttentionState::MonitorUnavailable,
          "discarded older sample cannot change state");
}

void test_condition_timer_uses_elapsed_monotonic_time() {
    quark::attention::MonotonicConditionTimer timer;
    timer.update(true, at_ms(100));
    check(!timer.qualified(at_ms(1599), std::chrono::milliseconds(1500)),
          "timer does not qualify before elapsed duration");
    check(timer.qualified(at_ms(1600), std::chrono::milliseconds(1500)),
          "timer qualifies at exact elapsed duration independent of frame count");
    timer.update(false, at_ms(1700));
    check(!timer.qualified(at_ms(4000), std::chrono::milliseconds(1500)),
          "timer reset prevents non-continuous time from accumulating");
    timer.update(true, at_ms(5000));
    timer.update(true, at_ms(4900));
    check(!timer.qualified(at_ms(6399), std::chrono::milliseconds(1500)),
          "clock regression safely restarts a condition timer");
}

}  // namespace

int main() {
    test_rolling_median();
    test_calibration_contract();
    test_calibration_and_event_rules();
    test_eye_closure_and_recovery_hysteresis();
    test_pose_thresholds_and_hysteresis();
    test_no_face_and_stale_result_rules();
    test_monitor_failure_and_out_of_order_samples();
    test_condition_timer_uses_elapsed_monotonic_time();

    if (failures != 0) {
        std::cerr << failures << " attention core test(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "All attention core tests passed\n";
    return EXIT_SUCCESS;
}
