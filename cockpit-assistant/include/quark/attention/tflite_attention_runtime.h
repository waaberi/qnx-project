#ifndef QUARK_ATTENTION_TFLITE_ATTENTION_RUNTIME_H
#define QUARK_ATTENTION_TFLITE_ATTENTION_RUNTIME_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "quark/attention/attention_types.h"

namespace quark {
namespace attention {

constexpr std::size_t kFaceDetectorModelSize = 1083786U;
constexpr std::size_t kFaceLandmarkModelSize = 1242398U;
extern const char kFaceDetectorModelSha256[];
extern const char kFaceLandmarkModelSha256[];

struct RgbaFrameView {
    const std::uint8_t* data{nullptr};
    int width{0};
    int height{0};
    std::size_t row_stride_bytes{0};
};

enum class AttentionInferenceStatus {
    Success,
    NoFace,
    LandmarkPresenceRejected,
    InvalidLandmarks,
    InvalidFrame,
    NotInitialized,
    ModelArtifactMismatch,
    TensorContractMismatch,
    DetectorInferenceFailed,
    LandmarkInferenceFailed,
    InvalidModelOutput,
};

// The first four statuses contain a fresh measurement suitable for
// AttentionEvaluator::ingest(); rejected/invalid landmarks are represented as
// face_detected=false so the evaluator's no-face timer remains authoritative.
// Other statuses indicate a monitor failure and must be reported with
// AttentionEvaluator::report_monitor_failure().
struct AttentionInferenceResult {
    AttentionInferenceStatus status{AttentionInferenceStatus::NotInitialized};
    AttentionMeasurement measurement{};
    float landmark_presence{0.0F};
    std::string error;

    bool has_measurement() const noexcept {
        return status == AttentionInferenceStatus::Success ||
               status == AttentionInferenceStatus::NoFace ||
               status == AttentionInferenceStatus::LandmarkPresenceRejected ||
               status == AttentionInferenceStatus::InvalidLandmarks;
    }
};

struct AttentionModelPaths {
    std::string detector;
    std::string landmark;
};

// Owns one detector interpreter and one landmark interpreter. The object is
// intended to live on the single latest-frame inference worker.
class TfliteAttentionRuntime {
public:
    explicit TfliteAttentionRuntime(AttentionModelPaths paths);
    ~TfliteAttentionRuntime();

    TfliteAttentionRuntime(const TfliteAttentionRuntime&) = delete;
    TfliteAttentionRuntime& operator=(const TfliteAttentionRuntime&) = delete;
    TfliteAttentionRuntime(TfliteAttentionRuntime&&) = delete;
    TfliteAttentionRuntime& operator=(TfliteAttentionRuntime&&) = delete;

    AttentionInferenceStatus initialize(std::string* error = nullptr);
    bool ready() const noexcept;

    AttentionInferenceResult process_rgba(const RgbaFrameView& frame,
                                          std::uint64_t frame_id,
                                          MonotonicTime timestamp);

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace attention
}  // namespace quark

#endif  // QUARK_ATTENTION_TFLITE_ATTENTION_RUNTIME_H
