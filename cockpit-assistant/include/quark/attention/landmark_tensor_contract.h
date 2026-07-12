#ifndef QUARK_ATTENTION_LANDMARK_TENSOR_CONTRACT_H
#define QUARK_ATTENTION_LANDMARK_TENSOR_CONTRACT_H

#include <cstddef>
#include <string>
#include <vector>

namespace quark {
namespace attention {

extern const char kLandmarkInputTensorName[];
extern const char kLandmarkCoordinatesTensorName[];
extern const char kLandmarkPresenceTensorName[];

enum class TensorElementType {
    Float32,
    Int8,
    UInt8,
    Int32,
    Unknown,
};

struct TensorDescriptor {
    std::string name;
    TensorElementType type{TensorElementType::Unknown};
    std::vector<int> shape;
    std::size_t element_count{0};
};

struct TensorContractValidation {
    bool valid{false};
    std::string error;
};

// This accepts plain descriptors so model loading can enforce the pinned
// contract without coupling geometry code to a particular TFLite runtime.
TensorContractValidation validate_landmark_tensor_contract(
        const std::vector<TensorDescriptor>& inputs,
        const std::vector<TensorDescriptor>& outputs);

}  // namespace attention
}  // namespace quark

#endif  // QUARK_ATTENTION_LANDMARK_TENSOR_CONTRACT_H
