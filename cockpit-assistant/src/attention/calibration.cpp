#include "quark/attention/calibration.h"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace quark {
namespace attention {

constexpr std::size_t AttentionCalibration::kRequiredSamples;
constexpr double AttentionCalibration::kMinimumFaceConfidence;
constexpr double AttentionCalibration::kMinimumEyeAspectRatio;
constexpr double AttentionCalibration::kMaximumPoseStandardDeviation;

namespace {

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const std::size_t middle = values.size() / 2;
    if ((values.size() % 2) != 0) {
        return values[middle];
    }
    return (values[middle - 1] + values[middle]) / 2.0;
}

double population_standard_deviation(const std::vector<double>& values) {
    const double sum = std::accumulate(values.begin(), values.end(), 0.0);
    const double mean = sum / static_cast<double>(values.size());
    double squared_distance_sum = 0.0;
    for (double value : values) {
        const double distance = value - mean;
        squared_distance_sum += distance * distance;
    }
    return std::sqrt(squared_distance_sum / static_cast<double>(values.size()));
}

}  // namespace

AttentionCalibration::AttentionCalibration() {
    ear_.reserve(kRequiredSamples);
    horizontal_pose_.reserve(kRequiredSamples);
    vertical_pose_.reserve(kRequiredSamples);
}

void AttentionCalibration::reset() {
    clear_window();
    complete_ = false;
    baseline_ = CalibrationBaseline{};
}

bool AttentionCalibration::sample_is_eligible(
        const AttentionMeasurement& measurement) const noexcept {
    return measurement.face_detected &&
           std::isfinite(measurement.face_confidence) &&
           measurement.face_confidence >= kMinimumFaceConfidence &&
           std::isfinite(measurement.left_ear) &&
           std::isfinite(measurement.right_ear) &&
           measurement.left_ear >= kMinimumEyeAspectRatio &&
           measurement.right_ear >= kMinimumEyeAspectRatio &&
           std::isfinite(measurement.horizontal_pose) &&
           std::isfinite(measurement.vertical_pose);
}

bool AttentionCalibration::add_sample(const AttentionMeasurement& measurement) {
    if (complete_) {
        return true;
    }

    if (!sample_is_eligible(measurement)) {
        return false;
    }

    ear_.push_back((measurement.left_ear + measurement.right_ear) / 2.0);
    horizontal_pose_.push_back(measurement.horizontal_pose);
    vertical_pose_.push_back(measurement.vertical_pose);

    if (horizontal_pose_.size() < kRequiredSamples) {
        return false;
    }

    const bool stable =
            population_standard_deviation(horizontal_pose_) <
                    kMaximumPoseStandardDeviation &&
            population_standard_deviation(vertical_pose_) <
                    kMaximumPoseStandardDeviation;
    if (!stable) {
        ear_.erase(ear_.begin());
        horizontal_pose_.erase(horizontal_pose_.begin());
        vertical_pose_.erase(vertical_pose_.begin());
        return false;
    }

    baseline_.ear = median(ear_);
    baseline_.horizontal_pose = median(horizontal_pose_);
    baseline_.vertical_pose = median(vertical_pose_);
    complete_ = true;
    return true;
}

void AttentionCalibration::clear_window() {
    ear_.clear();
    horizontal_pose_.clear();
    vertical_pose_.clear();
}

}  // namespace attention
}  // namespace quark
