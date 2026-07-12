#ifndef QUARK_ATTENTION_LANDMARK_PIPELINE_H
#define QUARK_ATTENTION_LANDMARK_PIPELINE_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace quark {
namespace attention {

constexpr std::size_t kDetectorKeypointCount = 6;
constexpr std::size_t kLandmarkCount = 468;
constexpr std::size_t kLandmarkCoordinateCount = 3;
constexpr std::size_t kLandmarkOutputElementCount =
        kLandmarkCount * kLandmarkCoordinateCount;
constexpr int kLandmarkInputWidth = 192;
constexpr int kLandmarkInputHeight = 192;
constexpr int kLandmarkInputChannels = 3;
constexpr float kDetectorConfidenceThreshold = 0.70F;
constexpr float kDetectorNmsIouThreshold = 0.30F;
constexpr float kLandmarkPresenceThreshold = 0.50F;
constexpr float kLandmarkRoiScale = 1.50F;

struct Point2f {
    float x{0.0F};
    float y{0.0F};
};

struct RectF {
    float left{0.0F};
    float top{0.0F};
    float right{0.0F};
    float bottom{0.0F};

    float width() const noexcept { return right - left; }
    float height() const noexcept { return bottom - top; }
};

enum DetectorKeypointIndex : std::size_t {
    kLeftEyeKeypoint = 0,
    kRightEyeKeypoint = 1,
    kNoseTipKeypoint = 2,
    kMouthKeypoint = 3,
    kLeftEyeTragionKeypoint = 4,
    kRightEyeTragionKeypoint = 5,
};

// The detector emits a classifier logit, a box in frame coordinates, and six
// keypoints in the order described by DetectorKeypointIndex.
struct RawFaceDetection {
    float classifier_logit{0.0F};
    RectF box{};
    std::array<Point2f, kDetectorKeypointCount> keypoints{};
};

struct FaceDetection {
    float confidence{0.0F};
    RectF box{};
    std::array<Point2f, kDetectorKeypointCount> keypoints{};
};

struct RotatedFaceRoi {
    Point2f center{};
    float side{0.0F};
    float rotation_radians{0.0F};
};

struct RgbFrameView {
    const std::uint8_t* data{nullptr};
    int width{0};
    int height{0};
    std::size_t row_stride_bytes{0};
};

// Coordinates x/y are in camera-frame pixels. crop_z is retained only for
// diagnostics; the attention geometry intentionally does not use depth.
struct FaceLandmark {
    float x{0.0F};
    float y{0.0F};
    float crop_z{0.0F};
};

struct FaceGeometryMeasurements {
    double left_ear{0.0};
    double right_ear{0.0};
    double horizontal_pose{0.0};
    double vertical_pose{0.0};
};

float sigmoid(float value) noexcept;
bool landmark_presence_accepted(float presence_logit) noexcept;
float intersection_over_union(const RectF& first, const RectF& second) noexcept;

// Applies sigmoid, rejects scores below confidence_threshold, then performs
// confidence-ordered greedy NMS. Returned detections are ordered highest first.
std::vector<FaceDetection> postprocess_face_detections(
        const std::vector<RawFaceDetection>& raw_detections,
        float confidence_threshold = kDetectorConfidenceThreshold,
        float nms_iou_threshold = kDetectorNmsIouThreshold);

bool select_highest_confidence_face(
        const std::vector<RawFaceDetection>& raw_detections,
        FaceDetection* selected,
        float confidence_threshold = kDetectorConfidenceThreshold,
        float nms_iou_threshold = kDetectorNmsIouThreshold);

bool make_rotated_face_roi(const FaceDetection& detection,
                           RotatedFaceRoi* roi) noexcept;

// Produces a tightly packed [1, 192, 192, 3] RGB float tensor in [0, 1].
// Samples outside the frame are replicated from the nearest edge pixel.
bool make_landmark_input(const RgbFrameView& frame,
                         const RotatedFaceRoi& roi,
                         std::vector<float>* input);

// Maps 468 consecutive crop-space (x, y, z) triples back into frame space.
bool map_landmarks_to_frame(const float* landmark_output,
                            std::size_t element_count,
                            const RotatedFaceRoi& roi,
                            std::vector<FaceLandmark>* landmarks);

bool map_landmarks_to_frame(const std::vector<float>& landmark_output,
                            const RotatedFaceRoi& roi,
                            std::vector<FaceLandmark>* landmarks);

double eye_aspect_ratio(
        const std::vector<FaceLandmark>& landmarks,
        const std::array<std::size_t, 6>& indices) noexcept;

bool compute_face_geometry_measurements(
        const std::vector<FaceLandmark>& landmarks,
        FaceGeometryMeasurements* measurements) noexcept;

}  // namespace attention
}  // namespace quark

#endif  // QUARK_ATTENTION_LANDMARK_PIPELINE_H
