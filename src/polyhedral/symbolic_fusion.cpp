#include "openkl/polyhedral/symbolic_fusion.hpp"
#include <cmath>
#include <stdexcept>
#include <iostream>
#include <algorithm>

namespace openkl {
namespace polyhedral {

std::string SymbolicGraph::add_placeholder(const std::string& name, const std::vector<SymDim>& shape) {
    placeholders_[name] = shape;
    return name;
}

std::string SymbolicGraph::add_op(FusedOpType type,
                                  const std::vector<std::string>& inputs,
                                  const std::vector<SymDim>& output_shape,
                                  const std::vector<float>& weights,
                                  const std::vector<float>& bias) {
    std::string id = "op_" + std::to_string(nodes_.size());
    FusedOpNode node;
    node.id = id;
    node.op_type = type;
    node.input_ids = inputs;
    node.output_shape = output_shape;
    node.static_weights = weights;
    node.static_bias = bias;
    nodes_.push_back(std::move(node));
    return id;
}

ParameterizedFusedKernel::ParameterizedFusedKernel(const SymbolicGraph& graph)
    : graph_(graph), compilation_count_(1), execution_count_(0) {
    // Construct polyhedral iteration space from placeholder and op shapes
    for (const auto& kv : graph_.placeholders()) {
        for (size_t d = 0; d < kv.second.size(); ++d) {
            const auto& dim = kv.second[d];
            if (dim.is_variable) {
                iter_space_.loop_vars.push_back(dim.var_name);
                iter_space_.loop_bounds.push_back(dim);
            } else {
                iter_space_.loop_bounds.push_back(dim);
            }
        }
    }
}

static inline float eval_gelu(float x) {
    // Fast tanh approximation of GELU: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    constexpr float kSqrt2OverPi = 0.7978845608f;
    float cube = 0.044715f * x * x * x;
    return 0.5f * x * (1.0f + std::tanh(kSqrt2OverPi * (x + cube)));
}

static inline float eval_silu(float x) {
    return x / (1.0f + std::exp(-x));
}

std::vector<float> ParameterizedFusedKernel::execute(
    const std::unordered_map<std::string, const float*>& input_buffers,
    const std::unordered_map<std::string, int64_t>& dynamic_bindings) {
    
    execution_count_++;

    // Resolve symbolic shapes for all placeholders
    std::unordered_map<std::string, std::vector<int64_t>> resolved_shapes;
    for (const auto& kv : graph_.placeholders()) {
        std::vector<int64_t> cshape;
        for (const auto& dim : kv.second) {
            if (dim.is_variable) {
                auto it = dynamic_bindings.find(dim.var_name);
                if (it != dynamic_bindings.end()) {
                    cshape.push_back(it->second);
                } else {
                    cshape.push_back(1); // Default fallback
                }
            } else {
                cshape.push_back(dim.constant_val);
            }
        }
        resolved_shapes[kv.first] = cshape;
    }

    // Dynamic intermediate memory map
    std::unordered_map<std::string, std::vector<float>> node_outputs;

    for (const auto& node : graph_.nodes()) {
        std::vector<int64_t> out_shape;
        for (const auto& dim : node.output_shape) {
            if (dim.is_variable) {
                auto it = dynamic_bindings.find(dim.var_name);
                if (it != dynamic_bindings.end()) {
                    out_shape.push_back(it->second);
                } else {
                    out_shape.push_back(1);
                }
            } else {
                out_shape.push_back(dim.constant_val);
            }
        }

        int64_t total_elems = 1;
        for (auto d : out_shape) total_elems *= d;

        std::vector<float> out_data(total_elems, 0.0f);

        // Fetch inputs
        const float* in0 = nullptr;
        if (!node.input_ids.empty()) {
            const std::string& in_id = node.input_ids[0];
            auto it_buf = input_buffers.find(in_id);
            if (it_buf != input_buffers.end()) {
                in0 = it_buf->second;
            } else {
                auto it_prev = node_outputs.find(in_id);
                if (it_prev != node_outputs.end()) {
                    in0 = it_prev->second.data();
                }
            }
        }

        switch (node.op_type) {
            case FusedOpType::ReLU: {
                if (in0) {
                    for (int64_t i = 0; i < total_elems; ++i) {
                        out_data[i] = std::max(0.0f, in0[i]);
                    }
                }
                break;
            }
            case FusedOpType::GELU: {
                if (in0) {
                    for (int64_t i = 0; i < total_elems; ++i) {
                        out_data[i] = eval_gelu(in0[i]);
                    }
                }
                break;
            }
            case FusedOpType::SiLU: {
                if (in0) {
                    for (int64_t i = 0; i < total_elems; ++i) {
                        out_data[i] = eval_silu(in0[i]);
                    }
                }
                break;
            }
            case FusedOpType::Add: {
                const float* in1 = nullptr;
                if (node.input_ids.size() > 1) {
                    const std::string& in_id2 = node.input_ids[1];
                    auto it_buf = input_buffers.find(in_id2);
                    if (it_buf != input_buffers.end()) {
                        in1 = it_buf->second;
                    } else {
                        auto it_prev = node_outputs.find(in_id2);
                        if (it_prev != node_outputs.end()) {
                            in1 = it_prev->second.data();
                        }
                    }
                }
                if (in0 && in1) {
                    for (int64_t i = 0; i < total_elems; ++i) {
                        out_data[i] = in0[i] + in1[i];
                    }
                }
                break;
            }
            case FusedOpType::BiasAdd: {
                if (in0 && !node.static_bias.empty()) {
                    size_t bias_len = node.static_bias.size();
                    for (int64_t i = 0; i < total_elems; ++i) {
                        out_data[i] = in0[i] + node.static_bias[i % bias_len];
                    }
                }
                break;
            }
            case FusedOpType::Linear: {
                if (in0 && !node.static_weights.empty()) {
                    // Linear projection: Y = X * W^T
                    int64_t in_features = node.static_weights.size() / out_shape.back();
                    int64_t out_features = out_shape.back();
                    int64_t batch_seq = total_elems / out_features;

                    for (int64_t b = 0; b < batch_seq; ++b) {
                        for (int64_t o = 0; o < out_features; ++o) {
                            float sum = 0.0f;
                            for (int64_t k = 0; k < in_features; ++k) {
                                sum += in0[b * in_features + k] * node.static_weights[o * in_features + k];
                            }
                            if (!node.static_bias.empty() && static_cast<size_t>(o) < node.static_bias.size()) {
                                sum += node.static_bias[o];
                            }
                            out_data[b * out_features + o] = sum;
                        }
                    }
                }
                break;
            }
            default:
                break;
        }

        node_outputs[node.id] = std::move(out_data);
    }

    if (!graph_.nodes().empty()) {
        const std::string& last_id = graph_.nodes().back().id;
        return node_outputs[last_id];
    }

    return {};
}

SymbolicFusionEngine::SymbolicFusionEngine() = default;
SymbolicFusionEngine::~SymbolicFusionEngine() = default;

std::shared_ptr<ParameterizedFusedKernel> SymbolicFusionEngine::compile(const SymbolicGraph& graph) {
    total_compilations_++;
    return std::make_shared<ParameterizedFusedKernel>(graph);
}

} // namespace polyhedral
} // namespace openkl
