#include "quark/attention/tflite_attention_runtime.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <utility>
#include <vector>

#include <tensorflow/lite/interpreter.h>
#include <tensorflow/lite/kernels/register.h>
#include <tensorflow/lite/model.h>
#include <tensorflow/lite/version.h>

#include "quark/attention/landmark_pipeline.h"
#include "quark/attention/landmark_tensor_contract.h"

namespace quark {
namespace attention {

const char kFaceDetectorModelSha256[] =
        "3698b18f063835bc609069ef052228fbe86d9c9a6dc8dcb7c7c2d69aed2b181b";
const char kFaceLandmarkModelSha256[] =
        "1055cb9d4a9ca8b8c688902a3a5194311138ba256bcc94e336d8373a5f30c814";

namespace {

static_assert(TF_MAJOR_VERSION == 2 && TF_MINOR_VERSION == 16 &&
                      TF_PATCH_VERSION == 1,
              "Quark attention requires the pinned TensorFlow Lite 2.16.1");

constexpr int kDetectorInputWidth = 192;
constexpr int kDetectorInputHeight = 192;
constexpr int kDetectorInputChannels = 3;
constexpr int kDetectorGridWidth = 48;
constexpr int kDetectorGridHeight = 48;
constexpr int kDetectorStride = 4;
constexpr std::size_t kDetectorAnchorCount = 2304U;
constexpr std::size_t kDetectorRegressionElements = 16U;
constexpr char kDetectorInputName[] = "input";
constexpr char kDetectorRegressionName[] = "reshaped_regressor_face_4";
constexpr char kDetectorClassifierName[] = "reshaped_classifier_face_4";
static_assert(kDetectorGridWidth * kDetectorGridHeight ==
                      static_cast<int>(kDetectorAnchorCount),
              "detector grid must account for every output anchor");
static_assert(4U + kDetectorKeypointCount * 2U ==
                      kDetectorRegressionElements,
              "detector regression layout must contain box plus six points");

std::uint32_t rotate_right(std::uint32_t value, unsigned amount) noexcept {
    return (value >> amount) | (value << (32U - amount));
}

class Sha256 {
public:
    Sha256() = default;

    void update(const std::uint8_t* data, std::size_t size) noexcept {
        for (std::size_t index = 0; index < size; ++index) {
            block_[block_size_++] = data[index];
            if (block_size_ == block_.size()) {
                transform();
                bit_count_ += 512U;
                block_size_ = 0;
            }
        }
    }

    std::array<std::uint8_t, 32> finish() noexcept {
        std::array<std::uint8_t, 32> digest{};
        const std::uint64_t total_bits = bit_count_ + block_size_ * 8U;
        block_[block_size_++] = 0x80U;
        if (block_size_ > 56U) {
            while (block_size_ < block_.size()) block_[block_size_++] = 0U;
            transform();
            block_size_ = 0;
        }
        while (block_size_ < 56U) block_[block_size_++] = 0U;
        for (int shift = 56; shift >= 0; shift -= 8) {
            block_[block_size_++] =
                    static_cast<std::uint8_t>((total_bits >> shift) & 0xffU);
        }
        transform();
        for (std::size_t word = 0; word < state_.size(); ++word) {
            digest[word * 4U] = static_cast<std::uint8_t>(state_[word] >> 24U);
            digest[word * 4U + 1U] =
                    static_cast<std::uint8_t>(state_[word] >> 16U);
            digest[word * 4U + 2U] =
                    static_cast<std::uint8_t>(state_[word] >> 8U);
            digest[word * 4U + 3U] = static_cast<std::uint8_t>(state_[word]);
        }
        return digest;
    }

private:
    void transform() noexcept {
        static constexpr std::array<std::uint32_t, 64> constants{{
                0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U,
                0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
                0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
                0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
                0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU,
                0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
                0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
                0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
                0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
                0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
                0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U,
                0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
                0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U,
                0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
                0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
                0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U,
        }};
        std::array<std::uint32_t, 64> words{};
        for (std::size_t index = 0; index < 16U; ++index) {
            words[index] =
                    (static_cast<std::uint32_t>(block_[index * 4U]) << 24U) |
                    (static_cast<std::uint32_t>(block_[index * 4U + 1U]) << 16U) |
                    (static_cast<std::uint32_t>(block_[index * 4U + 2U]) << 8U) |
                    static_cast<std::uint32_t>(block_[index * 4U + 3U]);
        }
        for (std::size_t index = 16U; index < words.size(); ++index) {
            const std::uint32_t a = words[index - 15U];
            const std::uint32_t b = words[index - 2U];
            const std::uint32_t s0 =
                    rotate_right(a, 7U) ^ rotate_right(a, 18U) ^ (a >> 3U);
            const std::uint32_t s1 =
                    rotate_right(b, 17U) ^ rotate_right(b, 19U) ^ (b >> 10U);
            words[index] = words[index - 16U] + s0 + words[index - 7U] + s1;
        }
        std::uint32_t a = state_[0];
        std::uint32_t b = state_[1];
        std::uint32_t c = state_[2];
        std::uint32_t d = state_[3];
        std::uint32_t e = state_[4];
        std::uint32_t f = state_[5];
        std::uint32_t g = state_[6];
        std::uint32_t h = state_[7];
        for (std::size_t index = 0; index < words.size(); ++index) {
            const std::uint32_t sum1 = rotate_right(e, 6U) ^
                                       rotate_right(e, 11U) ^
                                       rotate_right(e, 25U);
            const std::uint32_t choice = (e & f) ^ ((~e) & g);
            const std::uint32_t temp1 =
                    h + sum1 + choice + constants[index] + words[index];
            const std::uint32_t sum0 = rotate_right(a, 2U) ^
                                       rotate_right(a, 13U) ^
                                       rotate_right(a, 22U);
            const std::uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
            const std::uint32_t temp2 = sum0 + majority;
            h = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }
        state_[0] += a;
        state_[1] += b;
        state_[2] += c;
        state_[3] += d;
        state_[4] += e;
        state_[5] += f;
        state_[6] += g;
        state_[7] += h;
    }

    std::array<std::uint8_t, 64> block_{};
    std::size_t block_size_{0};
    std::uint64_t bit_count_{0};
    std::array<std::uint32_t, 8> state_{{
            0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
            0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U,
    }};
};

bool hash_file(const std::string& path, std::size_t* size, std::string* digest,
               std::string* error) {
    std::ifstream stream(path.c_str(), std::ios::binary);
    if (!stream) {
        if (error != nullptr) *error = "cannot open model file '" + path + "'";
        return false;
    }
    Sha256 sha;
    std::array<char, 32768> buffer{};
    std::size_t total = 0;
    while (stream) {
        stream.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
        const std::streamsize count = stream.gcount();
        if (count > 0) {
            sha.update(reinterpret_cast<const std::uint8_t*>(buffer.data()),
                       static_cast<std::size_t>(count));
            total += static_cast<std::size_t>(count);
        }
    }
    if (!stream.eof()) {
        if (error != nullptr) *error = "cannot read model file '" + path + "'";
        return false;
    }
    std::ostringstream hexadecimal;
    hexadecimal << std::hex << std::setfill('0');
    for (std::uint8_t byte : sha.finish()) {
        hexadecimal << std::setw(2) << static_cast<unsigned>(byte);
    }
    *size = total;
    *digest = hexadecimal.str();
    return true;
}

bool validate_artifact(const std::string& path, std::size_t expected_size,
                       const char* expected_digest, std::string* error) {
    std::size_t actual_size = 0;
    std::string actual_digest;
    if (!hash_file(path, &actual_size, &actual_digest, error)) return false;
    if (actual_size != expected_size) {
        if (error != nullptr) {
            *error = "model '" + path + "' has size " +
                     std::to_string(actual_size) + ", expected " +
                     std::to_string(expected_size);
        }
        return false;
    }
    if (actual_digest != expected_digest) {
        if (error != nullptr) {
            *error = "model '" + path + "' has SHA-256 " + actual_digest +
                     ", expected " + expected_digest;
        }
        return false;
    }
    return true;
}

TensorElementType tensor_type(TfLiteType type) noexcept {
    switch (type) {
        case kTfLiteFloat32:
            return TensorElementType::Float32;
        case kTfLiteInt8:
            return TensorElementType::Int8;
        case kTfLiteUInt8:
            return TensorElementType::UInt8;
        case kTfLiteInt32:
            return TensorElementType::Int32;
        default:
            return TensorElementType::Unknown;
    }
}

std::size_t tensor_element_size(TfLiteType type) noexcept {
    switch (type) {
        case kTfLiteFloat32:
        case kTfLiteInt32:
            return 4U;
        case kTfLiteInt8:
        case kTfLiteUInt8:
            return 1U;
        default:
            return 0U;
    }
}

TensorDescriptor describe_tensor(const TfLiteTensor* tensor) {
    TensorDescriptor descriptor{};
    if (tensor == nullptr) return descriptor;
    descriptor.name = tensor->name == nullptr ? "" : tensor->name;
    descriptor.type = tensor_type(tensor->type);
    if (tensor->dims != nullptr && tensor->dims->size > 0) {
        descriptor.shape.reserve(static_cast<std::size_t>(tensor->dims->size));
        for (int index = 0; index < tensor->dims->size; ++index) {
            descriptor.shape.push_back(tensor->dims->data[index]);
        }
    }
    const std::size_t element_size = tensor_element_size(tensor->type);
    descriptor.element_count =
            element_size != 0U && tensor->bytes % element_size == 0U
                    ? tensor->bytes / element_size
                    : 0U;
    return descriptor;
}

bool tensor_matches(const TensorDescriptor& tensor, const char* name,
                    const std::vector<int>& shape, std::size_t count) {
    return tensor.name == name && tensor.type == TensorElementType::Float32 &&
           tensor.shape == shape && tensor.element_count == count;
}

bool validate_detector_contract(const tflite::Interpreter& interpreter,
                                std::string* error) {
    if (interpreter.inputs().size() != 1U || interpreter.outputs().size() != 2U) {
        if (error != nullptr) {
            *error = "face detector must have exactly one input and two outputs";
        }
        return false;
    }
    const TensorDescriptor input = describe_tensor(interpreter.input_tensor(0));
    if (!tensor_matches(input, kDetectorInputName, {1, 192, 192, 3},
                        1U * 192U * 192U * 3U)) {
        if (error != nullptr) *error = "face detector input tensor contract mismatch";
        return false;
    }
    bool found_regression = false;
    bool found_classifier = false;
    for (int output = 0; output < 2; ++output) {
        const TensorDescriptor descriptor =
                describe_tensor(interpreter.output_tensor(output));
        found_regression = found_regression ||
                           tensor_matches(descriptor, kDetectorRegressionName,
                                          {1, 2304, 16}, 2304U * 16U);
        found_classifier = found_classifier ||
                           tensor_matches(descriptor, kDetectorClassifierName,
                                          {1, 2304, 1}, 2304U);
    }
    if (!found_regression || !found_classifier) {
        if (error != nullptr) *error = "face detector output tensor contract mismatch";
        return false;
    }
    return true;
}

std::vector<TensorDescriptor> describe_inputs(const tflite::Interpreter& interpreter) {
    std::vector<TensorDescriptor> result;
    result.reserve(interpreter.inputs().size());
    for (std::size_t index = 0; index < interpreter.inputs().size(); ++index) {
        result.push_back(interpreter.input_tensor(static_cast<int>(index)) == nullptr
                                 ? TensorDescriptor{}
                                 : describe_tensor(interpreter.input_tensor(
                                           static_cast<int>(index))));
    }
    return result;
}

std::vector<TensorDescriptor> describe_outputs(const tflite::Interpreter& interpreter) {
    std::vector<TensorDescriptor> result;
    result.reserve(interpreter.outputs().size());
    for (std::size_t index = 0; index < interpreter.outputs().size(); ++index) {
        result.push_back(describe_tensor(
                interpreter.output_tensor(static_cast<int>(index))));
    }
    return result;
}

const TfLiteTensor* find_output(const tflite::Interpreter& interpreter,
                                const char* name) noexcept {
    for (std::size_t index = 0; index < interpreter.outputs().size(); ++index) {
        const TfLiteTensor* tensor =
                interpreter.output_tensor(static_cast<int>(index));
        if (tensor != nullptr && tensor->name != nullptr &&
            std::strcmp(tensor->name, name) == 0) {
            return tensor;
        }
    }
    return nullptr;
}

bool valid_frame(const RgbaFrameView& frame) noexcept {
    return frame.data != nullptr && frame.width > 0 && frame.height > 0 &&
           frame.row_stride_bytes >= static_cast<std::size_t>(frame.width) * 4U;
}

float clamp(float value, float low, float high) noexcept {
    return std::max(low, std::min(value, high));
}

struct DetectorTransform {
    float scale{0.0F};
    float padding_x{0.0F};
    float padding_y{0.0F};
};

bool make_detector_input(const RgbaFrameView& frame, float* output,
                         std::vector<std::uint8_t>* rgb,
                         DetectorTransform* transform) {
    if (!valid_frame(frame) || output == nullptr || rgb == nullptr ||
        transform == nullptr) {
        return false;
    }
    rgb->resize(static_cast<std::size_t>(frame.width) * frame.height * 3U);
    for (int y = 0; y < frame.height; ++y) {
        for (int x = 0; x < frame.width; ++x) {
            const std::size_t source =
                    static_cast<std::size_t>(y) * frame.row_stride_bytes +
                    static_cast<std::size_t>(x) * 4U;
            const std::size_t destination =
                    (static_cast<std::size_t>(y) * frame.width +
                     static_cast<std::size_t>(x)) * 3U;
            (*rgb)[destination] = frame.data[source];
            (*rgb)[destination + 1U] = frame.data[source + 1U];
            (*rgb)[destination + 2U] = frame.data[source + 2U];
        }
    }

    const float scale = std::min(
            static_cast<float>(kDetectorInputWidth) / frame.width,
            static_cast<float>(kDetectorInputHeight) / frame.height);
    if (!std::isfinite(scale) || scale <= 0.0F) return false;
    const float scaled_width = frame.width * scale;
    const float scaled_height = frame.height * scale;
    transform->scale = scale;
    transform->padding_x = (kDetectorInputWidth - scaled_width) * 0.5F;
    transform->padding_y = (kDetectorInputHeight - scaled_height) * 0.5F;

    const float max_x = static_cast<float>(frame.width - 1);
    const float max_y = static_cast<float>(frame.height - 1);
    for (int y = 0; y < kDetectorInputHeight; ++y) {
        const float detector_y = static_cast<float>(y) + 0.5F;
        for (int x = 0; x < kDetectorInputWidth; ++x) {
            const float detector_x = static_cast<float>(x) + 0.5F;
            const std::size_t destination =
                    (static_cast<std::size_t>(y) * kDetectorInputWidth +
                     static_cast<std::size_t>(x)) * 3U;
            if (detector_x < transform->padding_x ||
                detector_x >= transform->padding_x + scaled_width ||
                detector_y < transform->padding_y ||
                detector_y >= transform->padding_y + scaled_height) {
                for (int channel = 0; channel < kDetectorInputChannels;
                     ++channel) {
                    output[destination + static_cast<std::size_t>(channel)] =
                            -1.0F;
                }
                continue;
            }
            const float source_y = clamp(
                    (detector_y - transform->padding_y) / scale - 0.5F,
                    0.0F, max_y);
            const int y0 = static_cast<int>(std::floor(source_y));
            const int y1 = std::min(y0 + 1, frame.height - 1);
            const float fy = source_y - y0;
            const float source_x = clamp(
                    (detector_x - transform->padding_x) / scale - 0.5F,
                    0.0F, max_x);
            const int x0 = static_cast<int>(std::floor(source_x));
            const int x1 = std::min(x0 + 1, frame.width - 1);
            const float fx = source_x - x0;
            for (int channel = 0; channel < kDetectorInputChannels; ++channel) {
                const auto sample = [&](int sample_x, int sample_y) {
                    const std::size_t offset =
                            (static_cast<std::size_t>(sample_y) * frame.width +
                             static_cast<std::size_t>(sample_x)) * 3U +
                            static_cast<std::size_t>(channel);
                    return static_cast<float>((*rgb)[offset]);
                };
                const float top = sample(x0, y0) * (1.0F - fx) +
                                  sample(x1, y0) * fx;
                const float bottom = sample(x0, y1) * (1.0F - fx) +
                                     sample(x1, y1) * fx;
                output[destination + static_cast<std::size_t>(channel)] =
                        (top * (1.0F - fy) + bottom * fy) / 127.5F - 1.0F;
            }
        }
    }
    return true;
}

std::vector<RawFaceDetection> decode_detector(const float* regression,
                                              const float* classifier,
                                              const DetectorTransform& transform) {
    std::vector<RawFaceDetection> decoded;
    decoded.reserve(kDetectorAnchorCount);
    const auto frame_x = [&](float detector_x) {
        return (detector_x - transform.padding_x) / transform.scale;
    };
    const auto frame_y = [&](float detector_y) {
        return (detector_y - transform.padding_y) / transform.scale;
    };
    for (std::size_t index = 0; index < kDetectorAnchorCount; ++index) {
        const int row = static_cast<int>(index) / kDetectorGridWidth;
        const int column = static_cast<int>(index) % kDetectorGridWidth;
        const float anchor_x = column * kDetectorStride + kDetectorStride * 0.5F;
        const float anchor_y = row * kDetectorStride + kDetectorStride * 0.5F;
        const float* values = regression + index * kDetectorRegressionElements;
        const float center_x = anchor_x + values[0];
        const float center_y = anchor_y + values[1];
        RawFaceDetection detection{};
        detection.classifier_logit = classifier[index];
        detection.box.left = frame_x(center_x - values[2] * 0.5F);
        detection.box.top = frame_y(center_y - values[3] * 0.5F);
        detection.box.right = frame_x(center_x + values[2] * 0.5F);
        detection.box.bottom = frame_y(center_y + values[3] * 0.5F);
        for (std::size_t keypoint = 0; keypoint < kDetectorKeypointCount;
             ++keypoint) {
            detection.keypoints[keypoint].x =
                    frame_x(anchor_x + values[4U + keypoint * 2U]);
            detection.keypoints[keypoint].y =
                    frame_y(anchor_y + values[5U + keypoint * 2U]);
        }
        decoded.push_back(detection);
    }
    return decoded;
}

AttentionInferenceResult result_with_status(AttentionInferenceStatus status,
                                            std::uint64_t frame_id,
                                            MonotonicTime timestamp,
                                            const std::string& error = {}) {
    AttentionInferenceResult result{};
    result.status = status;
    result.measurement.timestamp = timestamp;
    result.measurement.frame_id = frame_id;
    result.error = error;
    return result;
}

}  // namespace

class TfliteAttentionRuntime::Impl {
public:
    explicit Impl(AttentionModelPaths model_paths)
        : paths(std::move(model_paths)) {}

    AttentionInferenceStatus initialize(std::string* output_error) {
        ready = false;
        detector_interpreter.reset();
        landmark_interpreter.reset();
        detector_model.reset();
        landmark_model.reset();
        std::string detail;
        if (!validate_artifact(paths.detector, kFaceDetectorModelSize,
                               kFaceDetectorModelSha256, &detail) ||
            !validate_artifact(paths.landmark, kFaceLandmarkModelSize,
                               kFaceLandmarkModelSha256, &detail)) {
            return fail(AttentionInferenceStatus::ModelArtifactMismatch, detail,
                        output_error);
        }

        detector_model =
                tflite::FlatBufferModel::BuildFromFile(paths.detector.c_str());
        landmark_model =
                tflite::FlatBufferModel::BuildFromFile(paths.landmark.c_str());
        if (!detector_model || !landmark_model) {
            return fail(AttentionInferenceStatus::ModelArtifactMismatch,
                        "TensorFlow Lite rejected a pinned model artifact",
                        output_error);
        }
        tflite::InterpreterBuilder detector_builder(*detector_model, resolver);
        tflite::InterpreterBuilder landmark_builder(*landmark_model, resolver);
        if (detector_builder(&detector_interpreter) != kTfLiteOk ||
            landmark_builder(&landmark_interpreter) != kTfLiteOk ||
            !detector_interpreter || !landmark_interpreter) {
            return fail(AttentionInferenceStatus::TensorContractMismatch,
                        "could not build TensorFlow Lite interpreters",
                        output_error);
        }
        if (detector_interpreter->SetNumThreads(2) != kTfLiteOk ||
            landmark_interpreter->SetNumThreads(2) != kTfLiteOk) {
            return fail(AttentionInferenceStatus::TensorContractMismatch,
                        "could not configure TensorFlow Lite worker threads",
                        output_error);
        }
        if (detector_interpreter->AllocateTensors() != kTfLiteOk ||
            landmark_interpreter->AllocateTensors() != kTfLiteOk) {
            return fail(AttentionInferenceStatus::TensorContractMismatch,
                        "could not allocate TensorFlow Lite tensors",
                        output_error);
        }
        if (!validate_detector_contract(*detector_interpreter, &detail)) {
            return fail(AttentionInferenceStatus::TensorContractMismatch,
                        detail, output_error);
        }
        const TensorContractValidation landmark_validation =
                validate_landmark_tensor_contract(
                        describe_inputs(*landmark_interpreter),
                        describe_outputs(*landmark_interpreter));
        if (!landmark_validation.valid) {
            return fail(AttentionInferenceStatus::TensorContractMismatch,
                        landmark_validation.error, output_error);
        }
        ready = true;
        error.clear();
        if (output_error != nullptr) output_error->clear();
        return AttentionInferenceStatus::Success;
    }

    AttentionInferenceStatus fail(AttentionInferenceStatus status,
                                  const std::string& detail,
                                  std::string* output_error) {
        error = detail;
        if (output_error != nullptr) *output_error = detail;
        return status;
    }

    AttentionModelPaths paths;
    tflite::ops::builtin::BuiltinOpResolver resolver;
    std::unique_ptr<tflite::FlatBufferModel> detector_model;
    std::unique_ptr<tflite::FlatBufferModel> landmark_model;
    std::unique_ptr<tflite::Interpreter> detector_interpreter;
    std::unique_ptr<tflite::Interpreter> landmark_interpreter;
    bool ready{false};
    std::string error;
};

TfliteAttentionRuntime::TfliteAttentionRuntime(AttentionModelPaths paths)
    : impl_(new Impl(std::move(paths))) {}

TfliteAttentionRuntime::~TfliteAttentionRuntime() = default;

AttentionInferenceStatus TfliteAttentionRuntime::initialize(std::string* error) {
    return impl_->initialize(error);
}

bool TfliteAttentionRuntime::ready() const noexcept { return impl_->ready; }

AttentionInferenceResult TfliteAttentionRuntime::process_rgba(
        const RgbaFrameView& frame, std::uint64_t frame_id,
        MonotonicTime timestamp) {
    if (!ready()) {
        return result_with_status(AttentionInferenceStatus::NotInitialized,
                                  frame_id, timestamp, impl_->error);
    }
    if (!valid_frame(frame)) {
        return result_with_status(AttentionInferenceStatus::InvalidFrame,
                                  frame_id, timestamp, "invalid RGBA frame");
    }

    TfLiteTensor* detector_input = impl_->detector_interpreter->input_tensor(0);
    std::vector<std::uint8_t> rgb;
    DetectorTransform detector_transform;
    if (detector_input == nullptr || detector_input->data.f == nullptr ||
        !make_detector_input(frame, detector_input->data.f, &rgb,
                             &detector_transform)) {
        return result_with_status(AttentionInferenceStatus::InvalidFrame,
                                  frame_id, timestamp,
                                  "could not form face-detector input");
    }
    if (impl_->detector_interpreter->Invoke() != kTfLiteOk) {
        return result_with_status(
                AttentionInferenceStatus::DetectorInferenceFailed, frame_id,
                timestamp, "face-detector invocation failed");
    }
    const TfLiteTensor* regression =
            find_output(*impl_->detector_interpreter, kDetectorRegressionName);
    const TfLiteTensor* classifier =
            find_output(*impl_->detector_interpreter, kDetectorClassifierName);
    if (regression == nullptr || classifier == nullptr ||
        regression->data.f == nullptr || classifier->data.f == nullptr) {
        return result_with_status(AttentionInferenceStatus::InvalidModelOutput,
                                  frame_id, timestamp,
                                  "face-detector output is unavailable");
    }
    const std::vector<RawFaceDetection> decoded =
            decode_detector(regression->data.f, classifier->data.f,
                            detector_transform);
    float maximum_face_confidence = 0.0F;
    for (const RawFaceDetection& detection : decoded) {
        if (std::isfinite(detection.classifier_logit)) {
            maximum_face_confidence =
                    std::max(maximum_face_confidence,
                             sigmoid(detection.classifier_logit));
        }
    }
    FaceDetection selected{};
    if (!select_highest_confidence_face(decoded, &selected)) {
        AttentionInferenceResult result = result_with_status(
                AttentionInferenceStatus::NoFace, frame_id, timestamp);
        result.measurement.face_confidence = maximum_face_confidence;
        return result;
    }
    RotatedFaceRoi roi{};
    if (!make_rotated_face_roi(selected, &roi)) {
        AttentionInferenceResult result = result_with_status(
                AttentionInferenceStatus::InvalidLandmarks, frame_id,
                timestamp, "face detector produced an invalid ROI");
        result.measurement.face_confidence = selected.confidence;
        return result;
    }
    std::vector<float> landmark_input;
    const RgbFrameView rgb_view{rgb.data(), frame.width, frame.height,
                                static_cast<std::size_t>(frame.width) * 3U};
    if (!make_landmark_input(rgb_view, roi, &landmark_input)) {
        AttentionInferenceResult result = result_with_status(
                AttentionInferenceStatus::InvalidLandmarks, frame_id,
                timestamp, "could not form landmark input");
        result.measurement.face_confidence = selected.confidence;
        return result;
    }
    TfLiteTensor* landmark_tensor =
            impl_->landmark_interpreter->input_tensor(0);
    if (landmark_tensor == nullptr || landmark_tensor->data.f == nullptr ||
        landmark_input.size() !=
                static_cast<std::size_t>(landmark_tensor->bytes) / sizeof(float)) {
        return result_with_status(AttentionInferenceStatus::InvalidModelOutput,
                                  frame_id, timestamp,
                                  "landmark input tensor is unavailable");
    }
    std::memcpy(landmark_tensor->data.f, landmark_input.data(),
                landmark_input.size() * sizeof(float));
    if (impl_->landmark_interpreter->Invoke() != kTfLiteOk) {
        return result_with_status(
                AttentionInferenceStatus::LandmarkInferenceFailed, frame_id,
                timestamp, "landmark invocation failed");
    }
    const TfLiteTensor* coordinates =
            find_output(*impl_->landmark_interpreter,
                        kLandmarkCoordinatesTensorName);
    const TfLiteTensor* presence =
            find_output(*impl_->landmark_interpreter,
                        kLandmarkPresenceTensorName);
    if (coordinates == nullptr || presence == nullptr ||
        coordinates->data.f == nullptr || presence->data.f == nullptr) {
        return result_with_status(AttentionInferenceStatus::InvalidModelOutput,
                                  frame_id, timestamp,
                                  "landmark output is unavailable");
    }
    AttentionInferenceResult result = result_with_status(
            AttentionInferenceStatus::LandmarkPresenceRejected, frame_id,
            timestamp);
    result.measurement.face_confidence = selected.confidence;
    if (!std::isfinite(presence->data.f[0])) {
        result.status = AttentionInferenceStatus::InvalidLandmarks;
        result.error = "landmark presence logit is not finite";
        return result;
    }
    result.landmark_presence = sigmoid(presence->data.f[0]);
    if (!landmark_presence_accepted(presence->data.f[0])) return result;

    std::vector<FaceLandmark> landmarks;
    if (!map_landmarks_to_frame(coordinates->data.f,
                                kLandmarkOutputElementCount, roi, &landmarks)) {
        result.status = AttentionInferenceStatus::InvalidLandmarks;
        result.error = "landmark coordinates are invalid";
        return result;
    }
    FaceGeometryMeasurements geometry{};
    if (!compute_face_geometry_measurements(landmarks, &geometry)) {
        result.status = AttentionInferenceStatus::InvalidLandmarks;
        result.error = "landmark geometry is invalid";
        return result;
    }
    result.status = AttentionInferenceStatus::Success;
    result.measurement.face_detected = true;
    result.measurement.left_ear = geometry.left_ear;
    result.measurement.right_ear = geometry.right_ear;
    result.measurement.horizontal_pose = geometry.horizontal_pose;
    result.measurement.vertical_pose = geometry.vertical_pose;
    return result;
}

}  // namespace attention
}  // namespace quark
