#include "quark/attention/landmark_tensor_contract.h"

#include <algorithm>
#include <limits>

namespace quark {
namespace attention {

const char kLandmarkInputTensorName[] = "input_1";
const char kLandmarkCoordinatesTensorName[] = "conv2d_21";
const char kLandmarkPresenceTensorName[] = "conv2d_31";

namespace {

std::size_t shape_element_count(const std::vector<int>& shape) noexcept {
    if (shape.empty()) return 0;
    std::size_t count = 1;
    for (int dimension : shape) {
        if (dimension <= 0 ||
            count > std::numeric_limits<std::size_t>::max() /
                            static_cast<std::size_t>(dimension)) {
            return 0;
        }
        count *= static_cast<std::size_t>(dimension);
    }
    return count;
}

TensorContractValidation invalid(const std::string& error) {
    return TensorContractValidation{false, error};
}

TensorContractValidation check_tensor(const TensorDescriptor& descriptor,
                                      const char* expected_name,
                                      const std::vector<int>& expected_shape,
                                      std::size_t expected_count) {
    if (descriptor.name != expected_name) {
        return invalid(std::string("expected tensor '") + expected_name +
                       "', got '" + descriptor.name + "'");
    }
    if (descriptor.type != TensorElementType::Float32) {
        return invalid(std::string("tensor '") + expected_name +
                       "' must be float32");
    }
    if (descriptor.shape != expected_shape) {
        return invalid(std::string("tensor '") + expected_name +
                       "' has an unexpected shape");
    }
    if (shape_element_count(descriptor.shape) != expected_count ||
        descriptor.element_count != expected_count) {
        return invalid(std::string("tensor '") + expected_name +
                       "' has an unexpected element count");
    }
    return TensorContractValidation{true, std::string{}};
}

const TensorDescriptor* find_tensor(const std::vector<TensorDescriptor>& tensors,
                                    const char* name) {
    const auto iterator = std::find_if(
            tensors.begin(), tensors.end(),
            [name](const TensorDescriptor& tensor) { return tensor.name == name; });
    return iterator == tensors.end() ? nullptr : &*iterator;
}

}  // namespace

TensorContractValidation validate_landmark_tensor_contract(
        const std::vector<TensorDescriptor>& inputs,
        const std::vector<TensorDescriptor>& outputs) {
    if (inputs.size() != 1U) {
        return invalid("landmark model must have exactly one input tensor");
    }
    if (outputs.size() != 2U) {
        return invalid("landmark model must have exactly two output tensors");
    }

    TensorContractValidation validation = check_tensor(
            inputs.front(), kLandmarkInputTensorName, {1, 192, 192, 3},
            1U * 192U * 192U * 3U);
    if (!validation.valid) return validation;

    const TensorDescriptor* coordinates =
            find_tensor(outputs, kLandmarkCoordinatesTensorName);
    const TensorDescriptor* presence =
            find_tensor(outputs, kLandmarkPresenceTensorName);
    if (coordinates == nullptr || presence == nullptr) {
        return invalid("landmark model output tensor names do not match");
    }
    validation = check_tensor(*coordinates, kLandmarkCoordinatesTensorName,
                              {1, 1, 1, 1404}, 1404U);
    if (!validation.valid) return validation;
    return check_tensor(*presence, kLandmarkPresenceTensorName,
                        {1, 1, 1, 1}, 1U);
}

}  // namespace attention
}  // namespace quark
