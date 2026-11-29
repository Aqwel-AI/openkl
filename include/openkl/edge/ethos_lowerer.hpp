#pragma once

#include "openkl/core/types.hpp"
#include "openkl/jit/ir.hpp"

#include <cstdint>
#include <string>
#include <vector>
#include <unordered_map>
#include <memory>
#include <cmath>

namespace openkl {
namespace edge {

struct QuantizationParams {
    double scale{1.0};
    int32_t zero_point{0};
    int32_t qmin{-128};
    int32_t qmax{127};
    int32_t quantized_multiplier{1073741824}; // M_0 in [2^30, 2^31-1]
    int32_t shift{0};                         // right shift n >= 0

    void compute_multiplier_and_shift(double real_multiplier);

    inline int8_t quantize(float val) const {
        double q = std::round(val / scale) + zero_point;
        if (q < qmin) q = qmin;
        if (q > qmax) q = qmax;
        return static_cast<int8_t>(q);
    }

    inline float dequantize(int8_t qval) const {
        return static_cast<float>(scale * (static_cast<int32_t>(qval) - zero_point));
    }
};

enum class EthosOpCode {
    Conv2D = 0,
    DepthwiseConv2D,
    FullyConnected,
    Add,
    Sub,
    Mul,
    Relu,
    Relu6,
    Softmax,
    Reshape,
    AveragePool2D,
    MaxPool2D,
    Identity
};

inline const char* ethos_op_to_string(EthosOpCode op) {
    switch (op) {
        case EthosOpCode::Conv2D: return "Conv2D";
        case EthosOpCode::DepthwiseConv2D: return "DepthwiseConv2D";
        case EthosOpCode::FullyConnected: return "FullyConnected";
        case EthosOpCode::Add: return "Add";
        case EthosOpCode::Sub: return "Sub";
        case EthosOpCode::Mul: return "Mul";
        case EthosOpCode::Relu: return "Relu";
        case EthosOpCode::Relu6: return "Relu6";
        case EthosOpCode::Softmax: return "Softmax";
        case EthosOpCode::Reshape: return "Reshape";
        case EthosOpCode::AveragePool2D: return "AveragePool2D";
        case EthosOpCode::MaxPool2D: return "MaxPool2D";
        default: return "Identity";
    }
}

struct EthosQuantizedOp {
    EthosOpCode opcode{EthosOpCode::Identity};
    std::string name;
    std::vector<std::string> inputs;
    std::string output;
    QuantizationParams input_quant;
    QuantizationParams weight_quant;
    QuantizationParams output_quant;
    std::vector<int64_t> output_shape;

    // Convolution / Pool parameters
    int32_t stride_h{1};
    int32_t stride_w{1};
    int32_t pad_h{0};
    int32_t pad_w{0};
    int32_t dilation_h{1};
    int32_t dilation_w{1};
};

struct EthosQuantizedGraph {
    std::vector<std::pair<std::string, QuantizationParams>> inputs;
    std::vector<std::pair<std::string, QuantizationParams>> outputs;
    std::vector<EthosQuantizedOp> operations;
    std::unordered_map<std::string, std::vector<int8_t>> static_weights;
};

class EthosLowerer {
public:
    explicit EthosLowerer(bool symmetric = true, bool use_int8 = true);
    ~EthosLowerer() = default;

    // Calibrate quantization parameters from min/max or data samples
    QuantizationParams calibrate_from_minmax(double min_val, double max_val) const;
    QuantizationParams calibrate_tensor(const float* data, size_t count) const;

    // Lower GraphIR into Quantized Arm Ethos Graph
    EthosQuantizedGraph lower_graph(const jit::GraphIR& graph,
                                   const std::unordered_map<std::string, QuantizationParams>& tensor_calibrations = {});

    // Emit CMSIS-NN C Code for embedded microcontrollers
    std::string emit_cmsis_nn_c_code(const EthosQuantizedGraph& qgraph,
                                     const std::string& function_name = "openkl_ethos_inference") const;

    // Emit FlatBuffer binary representation compatible with TFLite / Ethos compiler
    std::vector<uint8_t> emit_tflite_flatbuffer(const EthosQuantizedGraph& qgraph) const;

private:
    bool symmetric_{true};
    bool use_int8_{true};
};

} // namespace edge
} // namespace openkl
