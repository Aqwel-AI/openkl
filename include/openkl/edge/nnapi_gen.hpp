#pragma once

#include "openkl/core/types.hpp"
#include "openkl/jit/ir.hpp"

#include <cstdint>
#include <string>
#include <vector>
#include <unordered_map>
#include <memory>

namespace openkl {
namespace edge {

enum class NNAPIDevicePreference {
    FastSingleAnswer = 0, // Qualcomm Hexagon NPU / DSP, Google Tensor TPU
    SustainedSpeed = 1,    // Mobile GPU
    LowPower = 2          // Efficient CPU / Low Power DSP
};

enum class NNAPIOperandType {
    Float32 = 0,
    Int32 = 1,
    UInt32 = 2,
    TensorFloat32 = 3,
    TensorQuant8Asymm = 4,
    TensorInt32 = 5,
    TensorFloat16 = 6,
    Bool = 7,
    TensorQuant8Signed = 8
};

inline const char* nnapi_type_to_string(NNAPIOperandType t) {
    switch (t) {
        case NNAPIOperandType::Float32: return "ANEURALNETWORKS_FLOAT32";
        case NNAPIOperandType::Int32: return "ANEURALNETWORKS_INT32";
        case NNAPIOperandType::TensorFloat32: return "ANEURALNETWORKS_TENSOR_FLOAT32";
        case NNAPIOperandType::TensorQuant8Asymm: return "ANEURALNETWORKS_TENSOR_QUANT8_ASYMM";
        case NNAPIOperandType::TensorInt32: return "ANEURALNETWORKS_TENSOR_INT32";
        case NNAPIOperandType::TensorFloat16: return "ANEURALNETWORKS_TENSOR_FLOAT16";
        case NNAPIOperandType::Bool: return "ANEURALNETWORKS_BOOL";
        case NNAPIOperandType::TensorQuant8Signed: return "ANEURALNETWORKS_TENSOR_QUANT8_ASYMM_SIGNED";
        default: return "ANEURALNETWORKS_TENSOR_FLOAT32";
    }
}

struct NNAPIOperand {
    uint32_t index{0};
    std::string name;
    NNAPIOperandType type{NNAPIOperandType::TensorFloat32};
    std::vector<uint32_t> dimensions;
    float scale{0.0f};
    int32_t zero_point{0};
    bool is_constant{false};
    std::vector<uint8_t> constant_data;
};

struct NNAPIOperation {
    int32_t op_type{0}; // e.g. ANEURALNETWORKS_ADD = 0, ANEURALNETWORKS_MUL = 18, etc.
    std::string op_name;
    std::vector<uint32_t> input_indices;
    std::vector<uint32_t> output_indices;
};

struct NNAPIModelDescription {
    std::vector<NNAPIOperand> operands;
    std::vector<NNAPIOperation> operations;
    std::vector<uint32_t> input_indices;
    std::vector<uint32_t> output_indices;
    NNAPIDevicePreference preference{NNAPIDevicePreference::FastSingleAnswer};
    bool use_hardware_buffer{true};
};

class NNAPICodeGenerator {
public:
    explicit NNAPICodeGenerator(NNAPIDevicePreference preference = NNAPIDevicePreference::FastSingleAnswer,
                                bool use_hardware_buffer = true);
    ~NNAPICodeGenerator() = default;

    // Lower GraphIR to NNAPI Model Description
    NNAPIModelDescription lower_graph(const jit::GraphIR& graph);

    // Emit compilable C++ source implementing NNAPI model execution
    std::string emit_nnapi_c_source(const NNAPIModelDescription& model,
                                    const std::string& class_name = "OpenKLNNAPIModel") const;

    // Emit header file declaring OpenKLNNAPIModel
    std::string emit_nnapi_header(const std::string& class_name = "OpenKLNNAPIModel") const;

private:
    NNAPIDevicePreference preference_{NNAPIDevicePreference::FastSingleAnswer};
    bool use_hardware_buffer_{true};
};

} // namespace edge
} // namespace openkl
