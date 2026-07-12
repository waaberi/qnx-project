#include "quark/attention/landmark_pipeline.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace quark {
namespace attention {
namespace {

constexpr std::array<std::size_t, 6> kLeftEyeLandmarks =
        {{33, 160, 158, 133, 153, 144}};
constexpr std::array<std::size_t, 6> kRightEyeLandmarks =
        {{362, 385, 387, 263, 373, 380}};
constexpr std::size_t kNoseLandmark = 1;
constexpr std::size_t kLeftOuterEyeLandmark = 33;
constexpr std::size_t kRightOuterEyeLandmark = 263;
constexpr std::size_t kChinLandmark = 152;

bool finite(float value) noexcept { return std::isfinite(value); }

bool valid_point(const Point2f& point) noexcept {
    return finite(point.x) && finite(point.y);
}

bool valid_rect(const RectF& rect) noexcept {
    return finite(rect.left) && finite(rect.top) && finite(rect.right) &&
           finite(rect.bottom) && rect.width() > 0.0F && rect.height() > 0.0F;
}

bool valid_roi(const RotatedFaceRoi& roi) noexcept {
    return valid_point(roi.center) && finite(roi.side) && roi.side > 0.0F &&
           finite(roi.rotation_radians);
}

float clamp(float value, float minimum, float maximum) noexcept {
    return std::max(minimum, std::min(value, maximum));
}

double landmark_distance(const FaceLandmark& first,
                         const FaceLandmark& second) noexcept {
    return std::hypot(static_cast<double>(first.x) - second.x,
                      static_cast<double>(first.y) - second.y);
}

bool valid_landmark(const FaceLandmark& landmark) noexcept {
    return finite(landmark.x) && finite(landmark.y) && finite(landmark.crop_z);
}

}  // namespace

float sigmoid(float value) noexcept {
    if (value >= 0.0F) {
        const float exponential = std::exp(-value);
        return 1.0F / (1.0F + exponential);
    }
    const float exponential = std::exp(value);
    return exponential / (1.0F + exponential);
}

bool landmark_presence_accepted(float presence_logit) noexcept {
    return finite(presence_logit) &&
           sigmoid(presence_logit) >= kLandmarkPresenceThreshold;
}

float intersection_over_union(const RectF& first, const RectF& second) noexcept {
    if (!valid_rect(first) || !valid_rect(second)) return 0.0F;

    const float intersection_width =
            std::max(0.0F, std::min(first.right, second.right) -
                                   std::max(first.left, second.left));
    const float intersection_height =
            std::max(0.0F, std::min(first.bottom, second.bottom) -
                                   std::max(first.top, second.top));
    const float intersection = intersection_width * intersection_height;
    const float union_area = first.width() * first.height() +
                             second.width() * second.height() - intersection;
    return union_area > 0.0F ? intersection / union_area : 0.0F;
}

std::vector<FaceDetection> postprocess_face_detections(
        const std::vector<RawFaceDetection>& raw_detections,
        float confidence_threshold, float nms_iou_threshold) {
    std::vector<FaceDetection> candidates;
    if (!finite(confidence_threshold) || !finite(nms_iou_threshold) ||
        confidence_threshold < 0.0F || confidence_threshold > 1.0F ||
        nms_iou_threshold < 0.0F || nms_iou_threshold > 1.0F) {
        return candidates;
    }

    candidates.reserve(raw_detections.size());
    for (const RawFaceDetection& raw : raw_detections) {
        if (!finite(raw.classifier_logit) || !valid_rect(raw.box)) continue;
        bool keypoints_valid = true;
        for (const Point2f& keypoint : raw.keypoints) {
            if (!valid_point(keypoint)) {
                keypoints_valid = false;
                break;
            }
        }
        if (!keypoints_valid) continue;

        const float confidence = sigmoid(raw.classifier_logit);
        if (confidence < confidence_threshold) continue;
        candidates.push_back(FaceDetection{confidence, raw.box, raw.keypoints});
    }

    std::stable_sort(candidates.begin(), candidates.end(),
                     [](const FaceDetection& first, const FaceDetection& second) {
                         return first.confidence > second.confidence;
                     });

    std::vector<FaceDetection> selected;
    selected.reserve(candidates.size());
    for (const FaceDetection& candidate : candidates) {
        bool suppressed = false;
        for (const FaceDetection& retained : selected) {
            if (intersection_over_union(candidate.box, retained.box) >
                nms_iou_threshold) {
                suppressed = true;
                break;
            }
        }
        if (!suppressed) selected.push_back(candidate);
    }
    return selected;
}

bool select_highest_confidence_face(
        const std::vector<RawFaceDetection>& raw_detections,
        FaceDetection* selected, float confidence_threshold,
        float nms_iou_threshold) {
    if (selected == nullptr) return false;
    const std::vector<FaceDetection> detections = postprocess_face_detections(
            raw_detections, confidence_threshold, nms_iou_threshold);
    if (detections.empty()) return false;
    *selected = detections.front();
    return true;
}

bool make_rotated_face_roi(const FaceDetection& detection,
                           RotatedFaceRoi* roi) noexcept {
    if (roi == nullptr || !valid_rect(detection.box) ||
        !valid_point(detection.keypoints[kLeftEyeKeypoint]) ||
        !valid_point(detection.keypoints[kRightEyeKeypoint])) {
        return false;
    }

    const Point2f& left_eye = detection.keypoints[kLeftEyeKeypoint];
    const Point2f& right_eye = detection.keypoints[kRightEyeKeypoint];
    const float eye_dx = right_eye.x - left_eye.x;
    const float eye_dy = right_eye.y - left_eye.y;
    if (eye_dx == 0.0F && eye_dy == 0.0F) return false;
    RotatedFaceRoi result{};
    result.center.x = (detection.box.left + detection.box.right) * 0.5F;
    result.center.y = (detection.box.top + detection.box.bottom) * 0.5F;
    result.side = kLandmarkRoiScale *
                  std::max(detection.box.width(), detection.box.height());
    result.rotation_radians = std::atan2(eye_dy, eye_dx);
    if (!valid_roi(result)) return false;
    *roi = result;
    return true;
}

bool make_landmark_input(const RgbFrameView& frame,
                         const RotatedFaceRoi& roi,
                         std::vector<float>* input) {
    if (input == nullptr || frame.data == nullptr || frame.width <= 0 ||
        frame.height <= 0 ||
        frame.row_stride_bytes < static_cast<std::size_t>(frame.width) * 3U ||
        !valid_roi(roi)) {
        return false;
    }

    std::vector<float> result(
            static_cast<std::size_t>(kLandmarkInputWidth) *
            kLandmarkInputHeight * kLandmarkInputChannels);
    const float cosine = std::cos(roi.rotation_radians);
    const float sine = std::sin(roi.rotation_radians);
    const float max_x = static_cast<float>(frame.width - 1);
    const float max_y = static_cast<float>(frame.height - 1);

    for (int output_y = 0; output_y < kLandmarkInputHeight; ++output_y) {
        const float crop_y =
                ((static_cast<float>(output_y) + 0.5F) /
                         static_cast<float>(kLandmarkInputHeight) -
                 0.5F) * roi.side;
        for (int output_x = 0; output_x < kLandmarkInputWidth; ++output_x) {
            const float crop_x =
                    ((static_cast<float>(output_x) + 0.5F) /
                             static_cast<float>(kLandmarkInputWidth) -
                     0.5F) * roi.side;
            const float source_x = clamp(
                    roi.center.x + cosine * crop_x - sine * crop_y,
                    0.0F, max_x);
            const float source_y = clamp(
                    roi.center.y + sine * crop_x + cosine * crop_y,
                    0.0F, max_y);
            const int x0 = static_cast<int>(std::floor(source_x));
            const int y0 = static_cast<int>(std::floor(source_y));
            const int x1 = std::min(x0 + 1, frame.width - 1);
            const int y1 = std::min(y0 + 1, frame.height - 1);
            const float x_fraction = source_x - static_cast<float>(x0);
            const float y_fraction = source_y - static_cast<float>(y0);
            const std::size_t destination =
                    (static_cast<std::size_t>(output_y) * kLandmarkInputWidth +
                     static_cast<std::size_t>(output_x)) * 3U;

            for (int channel = 0; channel < kLandmarkInputChannels; ++channel) {
                const auto sample = [&](int x, int y) {
                    const std::size_t offset =
                            static_cast<std::size_t>(y) * frame.row_stride_bytes +
                            static_cast<std::size_t>(x) * 3U +
                            static_cast<std::size_t>(channel);
                    return static_cast<float>(frame.data[offset]);
                };
                const float top = sample(x0, y0) * (1.0F - x_fraction) +
                                  sample(x1, y0) * x_fraction;
                const float bottom = sample(x0, y1) * (1.0F - x_fraction) +
                                     sample(x1, y1) * x_fraction;
                result[destination + static_cast<std::size_t>(channel)] =
                        (top * (1.0F - y_fraction) + bottom * y_fraction) /
                        255.0F;
            }
        }
    }

    *input = std::move(result);
    return true;
}

bool map_landmarks_to_frame(const float* landmark_output,
                            std::size_t element_count,
                            const RotatedFaceRoi& roi,
                            std::vector<FaceLandmark>* landmarks) {
    if (landmark_output == nullptr || landmarks == nullptr ||
        element_count != kLandmarkOutputElementCount || !valid_roi(roi)) {
        return false;
    }

    const float cosine = std::cos(roi.rotation_radians);
    const float sine = std::sin(roi.rotation_radians);
    std::vector<FaceLandmark> result;
    result.reserve(kLandmarkCount);
    for (std::size_t index = 0; index < kLandmarkCount; ++index) {
        const float x = landmark_output[index * 3U];
        const float y = landmark_output[index * 3U + 1U];
        const float z = landmark_output[index * 3U + 2U];
        if (!finite(x) || !finite(y) || !finite(z)) return false;
        const float dx =
                (x / static_cast<float>(kLandmarkInputWidth) - 0.5F) * roi.side;
        const float dy =
                (y / static_cast<float>(kLandmarkInputHeight) - 0.5F) * roi.side;
        result.push_back(FaceLandmark{
                roi.center.x + cosine * dx - sine * dy,
                roi.center.y + sine * dx + cosine * dy,
                z,
        });
    }
    *landmarks = std::move(result);
    return true;
}

bool map_landmarks_to_frame(const std::vector<float>& landmark_output,
                            const RotatedFaceRoi& roi,
                            std::vector<FaceLandmark>* landmarks) {
    return map_landmarks_to_frame(landmark_output.data(), landmark_output.size(),
                                  roi, landmarks);
}

double eye_aspect_ratio(
        const std::vector<FaceLandmark>& landmarks,
        const std::array<std::size_t, 6>& indices) noexcept {
    for (std::size_t index : indices) {
        if (index >= landmarks.size() || !valid_landmark(landmarks[index])) {
            return std::numeric_limits<double>::quiet_NaN();
        }
    }
    const double horizontal =
            landmark_distance(landmarks[indices[0]], landmarks[indices[3]]);
    if (!(horizontal > 0.0) || !std::isfinite(horizontal)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const double vertical_1 =
            landmark_distance(landmarks[indices[1]], landmarks[indices[5]]);
    const double vertical_2 =
            landmark_distance(landmarks[indices[2]], landmarks[indices[4]]);
    return (vertical_1 + vertical_2) / (2.0 * horizontal);
}

bool compute_face_geometry_measurements(
        const std::vector<FaceLandmark>& landmarks,
        FaceGeometryMeasurements* measurements) noexcept {
    if (measurements == nullptr || landmarks.size() != kLandmarkCount) return false;

    const std::array<std::size_t, 4> pose_indices = {{
            kNoseLandmark, kLeftOuterEyeLandmark,
            kRightOuterEyeLandmark, kChinLandmark,
    }};
    for (std::size_t index : pose_indices) {
        if (!valid_landmark(landmarks[index])) return false;
    }

    FaceGeometryMeasurements result{};
    result.left_ear = eye_aspect_ratio(landmarks, kLeftEyeLandmarks);
    result.right_ear = eye_aspect_ratio(landmarks, kRightEyeLandmarks);

    const FaceLandmark& nose = landmarks[kNoseLandmark];
    const FaceLandmark& left_eye = landmarks[kLeftOuterEyeLandmark];
    const FaceLandmark& right_eye = landmarks[kRightOuterEyeLandmark];
    const FaceLandmark& chin = landmarks[kChinLandmark];
    const double nose_to_left = landmark_distance(nose, left_eye);
    const double nose_to_right = landmark_distance(nose, right_eye);
    const double horizontal_denominator = nose_to_left + nose_to_right;
    const double eye_midpoint_y =
            (static_cast<double>(left_eye.y) + right_eye.y) * 0.5;
    const double vertical_denominator =
            static_cast<double>(chin.y) - eye_midpoint_y;
    if (!(horizontal_denominator > 0.0) || vertical_denominator == 0.0 ||
        !std::isfinite(result.left_ear) || !std::isfinite(result.right_ear)) {
        return false;
    }
    result.horizontal_pose =
            (nose_to_left - nose_to_right) / horizontal_denominator;
    result.vertical_pose =
            (static_cast<double>(nose.y) - eye_midpoint_y) /
            vertical_denominator;
    if (!std::isfinite(result.horizontal_pose) ||
        !std::isfinite(result.vertical_pose)) {
        return false;
    }
    *measurements = result;
    return true;
}

}  // namespace attention
}  // namespace quark
