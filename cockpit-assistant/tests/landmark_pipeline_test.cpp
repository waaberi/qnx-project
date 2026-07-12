#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "quark/attention/landmark_pipeline.h"
#include "quark/attention/landmark_tensor_contract.h"

namespace {

using namespace quark::attention;

int failures = 0;

void check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

void check_near(double actual, double expected, double tolerance,
                const std::string& message) {
    check(std::isfinite(actual) && std::abs(actual - expected) <= tolerance,
          message);
}

float logit(float probability) {
    return std::log(probability / (1.0F - probability));
}

RawFaceDetection detection(float probability, RectF box) {
    RawFaceDetection raw{};
    raw.classifier_logit = logit(probability);
    raw.box = box;
    raw.keypoints[kLeftEyeKeypoint] =
            Point2f{box.left + box.width() * 0.25F,
                    box.top + box.height() * 0.40F};
    raw.keypoints[kRightEyeKeypoint] =
            Point2f{box.left + box.width() * 0.75F,
                    box.top + box.height() * 0.40F};
    for (std::size_t index = 2; index < raw.keypoints.size(); ++index) {
        raw.keypoints[index] = Point2f{
                (box.left + box.right) * 0.5F,
                (box.top + box.bottom) * 0.5F,
        };
    }
    return raw;
}

void test_detector_postprocessing() {
    check_near(sigmoid(0.0F), 0.5, 1e-7, "sigmoid maps zero to one half");
    check_near(sigmoid(100.0F), 1.0, 1e-7,
               "sigmoid remains stable for a large positive logit");
    check_near(sigmoid(-100.0F), 0.0, 1e-7,
               "sigmoid remains stable for a large negative logit");
    check(landmark_presence_accepted(0.0F),
          "face presence accepts the inclusive 0.50 boundary");
    check(!landmark_presence_accepted(-0.01F),
          "face presence rejects a score below 0.50");

    const RawFaceDetection low = detection(0.64F, RectF{40, 40, 50, 50});
    const RawFaceDetection overlapping_low =
            detection(0.80F, RectF{1, 1, 11, 11});
    const RawFaceDetection highest =
            detection(0.95F, RectF{0, 0, 10, 10});
    const RawFaceDetection separate =
            detection(0.75F, RectF{20, 20, 30, 30});
    std::vector<FaceDetection> result = postprocess_face_detections(
            {low, overlapping_low, separate, highest});
    check(result.size() == 2,
          "0.65 threshold and greedy IoU 0.30 NMS retain two faces");
    check_near(result[0].confidence, 0.95, 1e-6,
               "NMS sorts confidence before suppressing overlap");
    check_near(result[1].confidence, 0.75, 1e-6,
               "NMS retains a disjoint qualifying face");

    FaceDetection selected{};
    check(select_highest_confidence_face(
                  {overlapping_low, separate, highest}, &selected),
          "a qualifying face can be selected");
    check_near(selected.confidence, 0.95, 1e-6,
               "only the highest-confidence remaining face is selected");
    check(!select_highest_confidence_face({low}, &selected),
          "a face below 0.65 is rejected");
    check_near(intersection_over_union(RectF{0, 0, 10, 10},
                                       RectF{5, 0, 15, 10}),
               1.0 / 3.0, 1e-6, "IoU uses intersection over union area");
}

void test_roi_crop_and_edge_replication() {
    FaceDetection face{};
    face.confidence = 0.9F;
    face.box = RectF{10, 20, 30, 30};
    face.keypoints[kLeftEyeKeypoint] = Point2f{14, 22};
    face.keypoints[kRightEyeKeypoint] = Point2f{14, 28};
    RotatedFaceRoi roi{};
    check(make_rotated_face_roi(face, &roi), "a valid detection produces an ROI");
    check_near(roi.center.x, 20.0, 1e-6, "ROI uses the box center x");
    check_near(roi.center.y, 25.0, 1e-6, "ROI uses the box center y");
    check_near(roi.side, 30.0, 1e-6,
               "ROI is 1.5 times the larger box dimension");
    check_near(roi.rotation_radians, std::acos(-1.0) * 0.5, 1e-6,
               "ROI angle follows the detector eye line");
    face.keypoints[kRightEyeKeypoint] = face.keypoints[kLeftEyeKeypoint];
    check(!make_rotated_face_roi(face, &roi),
          "coincident eye points reject an undefined rotated ROI");

    face.keypoints[kRightEyeKeypoint] = Point2f{14, 28};
    check(make_rotated_face_roi(face, &roi),
          "restoring distinct eyes restores the valid ROI");

    const std::array<std::uint8_t, 3> pixel = {{64, 128, 255}};
    const RgbFrameView one_pixel{pixel.data(), 1, 1, 3};
    std::vector<float> tensor;
    check(make_landmark_input(one_pixel, roi, &tensor),
          "a rotated crop can be sampled from a frame");
    check(tensor.size() == 1U * 192U * 192U * 3U,
          "crop has the [1,192,192,3] element count");
    for (std::size_t offset : {std::size_t{0}, tensor.size() / 2U,
                               tensor.size() - 3U}) {
        check_near(tensor[offset], 64.0 / 255.0, 1e-6,
                   "edge replication preserves red outside the frame");
        check_near(tensor[offset + 1U], 128.0 / 255.0, 1e-6,
                   "edge replication preserves green outside the frame");
        check_near(tensor[offset + 2U], 1.0, 1e-6,
                   "RGB crop is normalized to [0,1]");
    }

    const std::array<std::uint8_t, 12> grid = {{
            0, 0, 0, 100, 0, 0,
            200, 0, 0, 255, 0, 0,
    }};
    RotatedFaceRoi small_roi{Point2f{0.5F, 0.5F}, 2.0F, 0.0F};
    check(make_landmark_input(RgbFrameView{grid.data(), 2, 2, 6}, small_roi,
                              &tensor),
          "bilinear crop accepts tightly packed RGB input");
    const int x = 95;
    const int y = 95;
    const float source = 0.5F - 1.0F / 192.0F;
    const double expected_red =
            ((100.0 * source) * (1.0 - source) +
             (200.0 * (1.0 - source) + 255.0 * source) * source) /
            255.0;
    const std::size_t offset =
            (static_cast<std::size_t>(y) * 192U + x) * 3U;
    check_near(tensor[offset], expected_red, 1e-6,
               "crop uses bilinear interpolation at subpixel coordinates");
}

void test_landmark_mapping_and_geometry() {
    RotatedFaceRoi roi{Point2f{100, 200}, 40.0F,
                       static_cast<float>(std::acos(-1.0) * 0.5)};
    std::vector<float> output(kLandmarkOutputElementCount, 0.0F);
    for (std::size_t index = 0; index < kLandmarkCount; ++index) {
        output[index * 3U] = 96.0F;
        output[index * 3U + 1U] = 96.0F;
        output[index * 3U + 2U] = static_cast<float>(index);
    }
    output[0] = 192.0F;
    std::vector<FaceLandmark> landmarks;
    check(map_landmarks_to_frame(output, roi, &landmarks),
          "exactly 1404 xyz values map to frame landmarks");
    check(landmarks.size() == 468U, "mapping produces 468 frame points");
    check_near(landmarks[0].x, 100.0, 1e-5,
               "rotated crop x offset maps into frame x");
    check_near(landmarks[0].y, 220.0, 1e-5,
               "rotated crop x offset maps into frame y");
    check_near(landmarks[1].x, 100.0, 1e-6,
               "crop center maps to ROI center x");
    check_near(landmarks[1].y, 200.0, 1e-6,
               "crop center maps to ROI center y");
    check_near(landmarks[1].crop_z, 1.0, 1e-6,
               "z is retained but does not affect frame mapping");
    check(!map_landmarks_to_frame(output.data(), output.size() - 1U, roi,
                                  &landmarks),
          "an output count other than 1404 is rejected");

    landmarks.assign(kLandmarkCount, FaceLandmark{});
    landmarks[33] = FaceLandmark{0, 0, 0};
    landmarks[160] = FaceLandmark{2, -2, 0};
    landmarks[158] = FaceLandmark{8, -3, 0};
    landmarks[133] = FaceLandmark{10, 0, 0};
    landmarks[153] = FaceLandmark{8, 3, 0};
    landmarks[144] = FaceLandmark{2, 2, 0};
    landmarks[362] = FaceLandmark{20, 0, 0};
    landmarks[385] = FaceLandmark{22, -2, 0};
    landmarks[387] = FaceLandmark{28, -3, 0};
    landmarks[263] = FaceLandmark{30, 0, 0};
    landmarks[373] = FaceLandmark{28, 3, 0};
    landmarks[380] = FaceLandmark{22, 2, 0};
    landmarks[1] = FaceLandmark{12, 6, 0};
    landmarks[152] = FaceLandmark{15, 20, 0};

    FaceGeometryMeasurements measurements{};
    check(compute_face_geometry_measurements(landmarks, &measurements),
          "valid landmarks produce EAR and normalized pose");
    check_near(measurements.left_ear, 0.5, 1e-9,
               "left EAR uses the specified six points");
    check_near(measurements.right_ear, 0.5, 1e-9,
               "right EAR uses the specified six points");
    const double left_distance = std::hypot(12.0, 6.0);
    const double right_distance = std::hypot(18.0, 6.0);
    check_near(measurements.horizontal_pose,
               (left_distance - right_distance) /
                       (left_distance + right_distance),
               1e-9, "horizontal pose uses nose-to-eye distance balance");
    check_near(measurements.vertical_pose, 0.3, 1e-9,
               "vertical pose normalizes nose y by eye-to-chin y");
}

TensorDescriptor descriptor(std::string name, std::vector<int> shape,
                            std::size_t count) {
    return TensorDescriptor{
            std::move(name), TensorElementType::Float32, std::move(shape), count};
}

void test_tensor_contract() {
    std::vector<TensorDescriptor> inputs = {
            descriptor(kLandmarkInputTensorName, {1, 192, 192, 3},
                       1U * 192U * 192U * 3U),
    };
    std::vector<TensorDescriptor> outputs = {
            descriptor(kLandmarkPresenceTensorName, {1, 1, 1, 1}, 1),
            descriptor(kLandmarkCoordinatesTensorName, {1, 1, 1, 1404}, 1404),
    };
    check(validate_landmark_tensor_contract(inputs, outputs).valid,
          "the pinned input and output tensor contract is accepted");

    outputs[1].type = TensorElementType::UInt8;
    check(!validate_landmark_tensor_contract(inputs, outputs).valid,
          "a non-float32 landmark output is rejected");
    outputs[1].type = TensorElementType::Float32;
    outputs[1].element_count = 468;
    check(!validate_landmark_tensor_contract(inputs, outputs).valid,
          "a mismatched landmark output element count is rejected");
    outputs[1].element_count = 1404;
    outputs[1].shape = {1, 1404};
    check(!validate_landmark_tensor_contract(inputs, outputs).valid,
          "a shape mismatch is rejected even when element count matches");
    outputs[1].shape = {1, 1, 1, 1404};
    outputs[1].name = "wrong_output";
    check(!validate_landmark_tensor_contract(inputs, outputs).valid,
          "a required tensor-name mismatch is rejected");
}

}  // namespace

int main() {
    test_detector_postprocessing();
    test_roi_crop_and_edge_replication();
    test_landmark_mapping_and_geometry();
    test_tensor_contract();

    if (failures != 0) {
        std::cerr << failures << " landmark pipeline test(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "All landmark pipeline tests passed\n";
    return EXIT_SUCCESS;
}
