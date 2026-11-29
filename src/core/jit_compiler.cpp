#include "openkl/jit/compiler.hpp"
#include <cmath>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <algorithm>

namespace openkl {
namespace jit {

static inline float fast_gelu(float x) {
    constexpr float kAlpha = 0.7978845608028654f; // sqrt(2/pi)
    return 0.5f * x * (1.0f + std::tanh(kAlpha * (x + 0.044715f * x * x * x)));
}

static inline float fast_silu(float x) {
    return x / (1.0f + std::exp(-x));
}

static inline float fast_sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

CompiledKernel::CompiledKernel(GraphIR graph,
                               std::vector<FusedGroup> groups,
                               StaticMemoryPlanner planner)
    : graph_(std::move(graph)),
      groups_(std::move(groups)),
      planner_(std::move(planner)) {
    arena_.init(planner_.allocations());
}

std::shared_ptr<NDArray> CompiledKernel::execute_single(const std::vector<std::shared_ptr<NDArray>>& inputs) {
    auto results = execute(inputs);
    if (results.empty()) {
        throw std::runtime_error("CompiledKernel execution returned no outputs");
    }
    return results[0];
}

std::vector<std::shared_ptr<NDArray>> CompiledKernel::execute(const std::vector<std::shared_ptr<NDArray>>& inputs) {
    if (inputs.size() != graph_.get_inputs().size()) {
        throw std::invalid_argument("CompiledKernel expected " + std::to_string(graph_.get_inputs().size()) +
                                    " inputs, got " + std::to_string(inputs.size()));
    }

    auto start_time = std::chrono::high_resolution_clock::now();

    // Map graph input nodes to raw pointers
    std::unordered_map<int64_t, const void*> input_ptrs;
    for (size_t i = 0; i < inputs.size(); ++i) {
        int64_t in_id = graph_.get_inputs()[i];
        input_ptrs[in_id] = inputs[i]->raw_data();
    }

    // Map output nodes to pre-allocated memory arena pointers
    std::unordered_map<int64_t, void*> output_ptrs;
    for (const auto& g : groups_) {
        for (int64_t out_id : g.output_node_ids) {
            int64_t buf_id = planner_.get_buffer_id(out_id);
            if (buf_id >= 0) {
                output_ptrs[out_id] = arena_.get_buffer_ptr(buf_id);
            }
        }
    }

    // Execute each fused group sequentially
    for (const auto& group : groups_) {
        execute_group(group, input_ptrs, output_ptrs);

        // Make outputs of this group available as inputs to subsequent groups
        for (int64_t out_id : group.output_node_ids) {
            input_ptrs[out_id] = output_ptrs[out_id];
        }
    }

    // Construct return NDArrays for marked graph outputs
    std::vector<std::shared_ptr<NDArray>> results;
    results.reserve(graph_.get_outputs().size());

    for (int64_t out_id : graph_.get_outputs()) {
        const auto& node = graph_.get_node(out_id);
        auto out_arr = NDArray::create(node.shape, node.dtype);
        void* src_ptr = output_ptrs[out_id];
        size_t bytes = static_cast<size_t>(node.num_elements()) * data_type_size(node.dtype);
        if (src_ptr && out_arr->raw_data()) {
            std::memcpy(out_arr->raw_data(), src_ptr, bytes);
        }
        results.push_back(out_arr);
    }

    auto end_time = std::chrono::high_resolution_clock::now();
    last_execution_time_ms_ = std::chrono::duration<double, std::milli>(end_time - start_time).count();

    return results;
}

void CompiledKernel::execute_group(const FusedGroup& group,
                                   const std::unordered_map<int64_t, const void*>& input_ptrs,
                                   std::unordered_map<int64_t, void*>& output_ptrs) {
    if (group.node_ids.empty()) return;

    // Determine iteration count N
    int64_t N = 1;
    for (auto d : group.output_shape) N *= (d > 0 ? d : 1);

    // If terminal op is a reduction, N comes from the reduction's input shape
    if (group.pattern == FusionPattern::FusedReduction) {
        int64_t term_id = group.terminal_node_id();
        const auto& term_node = graph_.get_node(term_id);
        if (!term_node.inputs.empty()) {
            int64_t red_in_id = term_node.inputs[0];
            N = graph_.get_node(red_in_id).num_elements();
        }
    }

    // Build local register mapping
    std::unordered_map<int64_t, size_t> node_to_reg;
    for (size_t i = 0; i < group.node_ids.size(); ++i) {
        node_to_reg[group.node_ids[i]] = i;
    }

    std::vector<float> registers(group.node_ids.size(), 0.0f);

    if (group.pattern == FusionPattern::Elementwise) {
        // Fast register-tiled loop over elements
        for (int64_t i = 0; i < N; ++i) {
            for (size_t k = 0; k < group.node_ids.size(); ++k) {
                int64_t nid = group.node_ids[k];
                const auto& node = graph_.get_node(nid);

                auto get_val = [&](int64_t in_id) -> float {
                    auto reg_it = node_to_reg.find(in_id);
                    if (reg_it != node_to_reg.end()) {
                        return registers[reg_it->second];
                    }
                    const auto& in_node = graph_.get_node(in_id);
                    if (in_node.op == JITOpCode::Constant) {
                        return static_cast<float>(in_node.const_val);
                    }
                    auto ptr_it = input_ptrs.find(in_id);
                    if (ptr_it != input_ptrs.end() && ptr_it->second) {
                        const float* fptr = reinterpret_cast<const float*>(ptr_it->second);
                        int64_t idx = (in_node.num_elements() == 1) ? 0 : i;
                        return fptr[idx];
                    }
                    return 0.0f;
                };

                float res = 0.0f;
                switch (node.op) {
                    case JITOpCode::Add:     res = get_val(node.inputs[0]) + get_val(node.inputs[1]); break;
                    case JITOpCode::Sub:     res = get_val(node.inputs[0]) - get_val(node.inputs[1]); break;
                    case JITOpCode::Mul:     res = get_val(node.inputs[0]) * get_val(node.inputs[1]); break;
                    case JITOpCode::Div:     {
                        float denom = get_val(node.inputs[1]);
                        res = denom != 0.0f ? (get_val(node.inputs[0]) / denom) : 0.0f;
                        break;
                    }
                    case JITOpCode::Mod:     res = std::fmod(get_val(node.inputs[0]), get_val(node.inputs[1])); break;
                    case JITOpCode::Pow:     res = std::pow(get_val(node.inputs[0]), get_val(node.inputs[1])); break;
                    case JITOpCode::Maximum: res = std::max(get_val(node.inputs[0]), get_val(node.inputs[1])); break;
                    case JITOpCode::Minimum: res = std::min(get_val(node.inputs[0]), get_val(node.inputs[1])); break;
                    case JITOpCode::Neg:     res = -get_val(node.inputs[0]); break;
                    case JITOpCode::Abs:     res = std::abs(get_val(node.inputs[0])); break;
                    case JITOpCode::Exp:     res = std::exp(get_val(node.inputs[0])); break;
                    case JITOpCode::Log:     {
                        float v = get_val(node.inputs[0]);
                        res = v > 0.0f ? std::log(v) : -1e9f;
                        break;
                    }
                    case JITOpCode::Sqrt:    {
                        float v = get_val(node.inputs[0]);
                        res = v >= 0.0f ? std::sqrt(v) : 0.0f;
                        break;
                    }
                    case JITOpCode::Sin:     res = std::sin(get_val(node.inputs[0])); break;
                    case JITOpCode::Cos:     res = std::cos(get_val(node.inputs[0])); break;
                    case JITOpCode::Tanh:    res = std::tanh(get_val(node.inputs[0])); break;
                    case JITOpCode::Relu:    res = std::max(0.0f, get_val(node.inputs[0])); break;
                    case JITOpCode::Gelu:    res = fast_gelu(get_val(node.inputs[0])); break;
                    case JITOpCode::Silu:    res = fast_silu(get_val(node.inputs[0])); break;
                    case JITOpCode::Sigmoid: res = fast_sigmoid(get_val(node.inputs[0])); break;
                    case JITOpCode::FMA:     res = get_val(node.inputs[0]) * get_val(node.inputs[1]) + get_val(node.inputs[2]); break;
                    case JITOpCode::Clamp:   res = std::clamp(get_val(node.inputs[0]), get_val(node.inputs[1]), get_val(node.inputs[2])); break;
                    case JITOpCode::Where:   res = (get_val(node.inputs[0]) != 0.0f) ? get_val(node.inputs[1]) : get_val(node.inputs[2]); break;
                    default:                 res = get_val(node.inputs[0]); break;
                }
                registers[k] = res;

                // Write to external outputs if marked
                auto out_it = output_ptrs.find(nid);
                if (out_it != output_ptrs.end() && out_it->second) {
                    float* out_fptr = reinterpret_cast<float*>(out_it->second);
                    out_fptr[i] = res;
                }
            }
        }
    } else if (group.pattern == FusionPattern::FusedReduction) {
        int64_t term_id = group.terminal_node_id();
        const auto& term_node = graph_.get_node(term_id);

        float acc = 0.0f;
        if (term_node.op == JITOpCode::Min) acc = std::numeric_limits<float>::infinity();
        else if (term_node.op == JITOpCode::Max) acc = -std::numeric_limits<float>::infinity();

        for (int64_t i = 0; i < N; ++i) {
            // Evaluate elementwise pipeline up to terminal node
            for (size_t k = 0; k < group.node_ids.size() - 1; ++k) {
                int64_t nid = group.node_ids[k];
                const auto& node = graph_.get_node(nid);

                auto get_val = [&](int64_t in_id) -> float {
                    auto reg_it = node_to_reg.find(in_id);
                    if (reg_it != node_to_reg.end()) {
                        return registers[reg_it->second];
                    }
                    const auto& in_node = graph_.get_node(in_id);
                    if (in_node.op == JITOpCode::Constant) {
                        return static_cast<float>(in_node.const_val);
                    }
                    auto ptr_it = input_ptrs.find(in_id);
                    if (ptr_it != input_ptrs.end() && ptr_it->second) {
                        const float* fptr = reinterpret_cast<const float*>(ptr_it->second);
                        int64_t idx = (in_node.num_elements() == 1) ? 0 : i;
                        return fptr[idx];
                    }
                    return 0.0f;
                };

                float res = 0.0f;
                switch (node.op) {
                    case JITOpCode::Add:     res = get_val(node.inputs[0]) + get_val(node.inputs[1]); break;
                    case JITOpCode::Sub:     res = get_val(node.inputs[0]) - get_val(node.inputs[1]); break;
                    case JITOpCode::Mul:     res = get_val(node.inputs[0]) * get_val(node.inputs[1]); break;
                    case JITOpCode::Div:     {
                        float d = get_val(node.inputs[1]);
                        res = d != 0.0f ? (get_val(node.inputs[0]) / d) : 0.0f;
                        break;
                    }
                    case JITOpCode::Abs:     res = std::abs(get_val(node.inputs[0])); break;
                    case JITOpCode::Exp:     res = std::exp(get_val(node.inputs[0])); break;
                    case JITOpCode::Sqrt:    res = std::sqrt(std::max(0.0f, get_val(node.inputs[0]))); break;
                    case JITOpCode::Relu:    res = std::max(0.0f, get_val(node.inputs[0])); break;
                    case JITOpCode::Gelu:    res = fast_gelu(get_val(node.inputs[0])); break;
                    case JITOpCode::FMA:     res = get_val(node.inputs[0]) * get_val(node.inputs[1]) + get_val(node.inputs[2]); break;
                    default:                 res = get_val(node.inputs[0]); break;
                }
                registers[k] = res;
            }

            // Fetch input to reduction
            float val_to_reduce = 0.0f;
            if (!term_node.inputs.empty()) {
                int64_t in_id = term_node.inputs[0];
                auto reg_it = node_to_reg.find(in_id);
                if (reg_it != node_to_reg.end()) {
                    val_to_reduce = registers[reg_it->second];
                } else {
                    auto ptr_it = input_ptrs.find(in_id);
                    if (ptr_it != input_ptrs.end() && ptr_it->second) {
                        val_to_reduce = reinterpret_cast<const float*>(ptr_it->second)[i];
                    }
                }
            }

            switch (term_node.op) {
                case JITOpCode::Sum:
                case JITOpCode::Mean: acc += val_to_reduce; break;
                case JITOpCode::Min:  acc = std::min(acc, val_to_reduce); break;
                case JITOpCode::Max:  acc = std::max(acc, val_to_reduce); break;
                default: break;
            }
        }

        if (term_node.op == JITOpCode::Mean && N > 0) {
            acc /= static_cast<float>(N);
        }

        auto out_it = output_ptrs.find(term_id);
        if (out_it != output_ptrs.end() && out_it->second) {
            reinterpret_cast<float*>(out_it->second)[0] = acc;
        }
    }
}

std::string CompiledKernel::emit_cpp_code() const {
    std::ostringstream ss;
    ss << "// Generated OpenKL Fused C++20 Kernel\n";
    ss << "#include <cmath>\n#include <algorithm>\n\n";
    ss << "extern \"C\" void openkl_fused_kernel(\n";
    for (size_t i = 0; i < graph_.get_inputs().size(); ++i) {
        ss << "    const float* __restrict__ in_" << graph_.get_inputs()[i] << ",\n";
    }
    for (size_t i = 0; i < graph_.get_outputs().size(); ++i) {
        ss << "    float* __restrict__ out_" << graph_.get_outputs()[i] << (i + 1 < graph_.get_outputs().size() ? ",\n" : ",\n");
    }
    ss << "    int64_t N) {\n";
    ss << "    #pragma clang loop vectorize(enable) interleave(enable)\n";
    ss << "    for (int64_t i = 0; i < N; ++i) {\n";
    for (const auto& g : groups_) {
        if (g.pattern == FusionPattern::Elementwise) {
            for (int64_t nid : g.node_ids) {
                const auto& node = graph_.get_node(nid);
                ss << "        float v_" << nid << " = ";
                if (node.op == JITOpCode::Add) {
                    ss << "v_" << node.inputs[0] << " + v_" << node.inputs[1];
                } else if (node.op == JITOpCode::Mul) {
                    ss << "v_" << node.inputs[0] << " * v_" << node.inputs[1];
                } else if (node.op == JITOpCode::Exp) {
                    ss << "std::exp(v_" << node.inputs[0] << ")";
                } else if (node.op == JITOpCode::Relu) {
                    ss << "std::max(0.0f, v_" << node.inputs[0] << ")";
                } else {
                    ss << "v_" << node.inputs[0];
                }
                ss << ";\n";
                if (node.is_output) {
                    ss << "        out_" << nid << "[i] = v_" << nid << ";\n";
                }
            }
        }
    }
    ss << "    }\n";
    ss << "}\n";
    return ss.str();
}

std::string CompiledKernel::emit_metal_msl() const {
    std::ostringstream ss;
    ss << "#include <metal_stdlib>\nusing namespace metal;\n\n";
    ss << "kernel void openkl_fused_kernel(\n";
    size_t buf_idx = 0;
    for (size_t i = 0; i < graph_.get_inputs().size(); ++i) {
        ss << "    device const float* in_" << graph_.get_inputs()[i] << " [[buffer(" << buf_idx++ << ")]],\n";
    }
    for (size_t i = 0; i < graph_.get_outputs().size(); ++i) {
        ss << "    device float* out_" << graph_.get_outputs()[i] << " [[buffer(" << buf_idx++ << ")]],\n";
    }
    ss << "    constant uint& N [[buffer(" << buf_idx++ << ")]],\n";
    ss << "    uint id [[thread_position_in_grid]]) {\n";
    ss << "    if (id >= N) return;\n";
    for (const auto& g : groups_) {
        if (g.pattern == FusionPattern::Elementwise) {
            for (int64_t nid : g.node_ids) {
                const auto& node = graph_.get_node(nid);
                ss << "    float v_" << nid << " = ";
                if (node.op == JITOpCode::Add) {
                    ss << "v_" << node.inputs[0] << " + v_" << node.inputs[1];
                } else if (node.op == JITOpCode::Mul) {
                    ss << "v_" << node.inputs[0] << " * v_" << node.inputs[1];
                } else if (node.op == JITOpCode::Exp) {
                    ss << "exp(v_" << node.inputs[0] << ")";
                } else if (node.op == JITOpCode::Relu) {
                    ss << "max(0.0f, v_" << node.inputs[0] << ")";
                } else {
                    ss << "v_" << node.inputs[0];
                }
                ss << ";\n";
                if (node.is_output) {
                    ss << "    out_" << nid << "[id] = v_" << nid << ";\n";
                }
            }
        }
    }
    ss << "}\n";
    return ss.str();
}

std::shared_ptr<CompiledKernel> JITCompiler::compile(const GraphIR& graph) {
    GraphIR opt_graph = graph;
    opt_graph.dead_code_elimination();

    FusionPass fusion_pass;
    auto groups = fusion_pass.partition(opt_graph);

    StaticMemoryPlanner planner;
    planner.plan(opt_graph, groups);

    return std::make_shared<CompiledKernel>(std::move(opt_graph), std::move(groups), std::move(planner));
}

std::string JITCompiler::emit_cpp(const GraphIR& graph) {
    auto kernel = compile(graph);
    return kernel->emit_cpp_code();
}

std::string JITCompiler::emit_metal_msl(const GraphIR& graph) {
    auto kernel = compile(graph);
    return kernel->emit_metal_msl();
}

} // namespace jit
} // namespace openkl
