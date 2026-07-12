#ifndef QUARK_ATTENTION_CALIBRATION_H
#define QUARK_ATTENTION_CALIBRATION_H

#include <cstddef>
#include <vector>

#include "quark/attention/attention_types.h"

namespace quark {
namespace attention {

class AttentionCalibration {
public:
    static constexpr std::size_t kRequiredSamples = 30;
    static constexpr double kMinimumFaceConfidence = 0.70;
    static constexpr double kMinimumEyeAspectRatio = 0.18;
    static constexpr double kMaximumPoseStandardDeviation = 0.03;

    AttentionCalibration();

    void reset();
    bool add_sample(const AttentionMeasurement& measurement);

    bool complete() const noexcept { return complete_; }
    std::size_t sample_count() const noexcept { return horizontal_pose_.size(); }
    const CalibrationBaseline& baseline() const noexcept { return baseline_; }

private:
    bool sample_is_eligible(const AttentionMeasurement& measurement) const noexcept;
    void clear_window();

    std::vector<double> ear_;
    std::vector<double> horizontal_pose_;
    std::vector<double> vertical_pose_;
    bool complete_{false};
    CalibrationBaseline baseline_{};
};

}  // namespace attention
}  // namespace quark

#endif  // QUARK_ATTENTION_CALIBRATION_H
