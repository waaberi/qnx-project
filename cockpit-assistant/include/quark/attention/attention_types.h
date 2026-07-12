#ifndef QUARK_ATTENTION_ATTENTION_TYPES_H
#define QUARK_ATTENTION_ATTENTION_TYPES_H

#include <chrono>
#include <cstdint>

#include "quark/types.h"

namespace quark {
namespace attention {

using MonotonicClock = std::chrono::steady_clock;
using MonotonicTime = MonotonicClock::time_point;
using ::quark::AttentionSnapshot;
using ::quark::AttentionState;

struct AttentionMeasurement {
    MonotonicTime timestamp{};
    std::uint64_t frame_id{0};
    bool face_detected{false};
    double face_confidence{0.0};
    double left_ear{0.0};
    double right_ear{0.0};
    double horizontal_pose{0.0};
    double vertical_pose{0.0};
};

struct CalibrationBaseline {
    double ear{0.0};
    double horizontal_pose{0.0};
    double vertical_pose{0.0};
};

struct AttentionEvaluation {
    AttentionSnapshot snapshot{};
    bool face_valid{false};
    bool sample_accepted{false};
    bool event_emitted{false};
    AttentionState previous_state{AttentionState::MonitorUnavailable};
    MonotonicTime transition_time{};
};

}  // namespace attention
}  // namespace quark

#endif  // QUARK_ATTENTION_ATTENTION_TYPES_H
