#pragma once

#include "openkl/core/types.hpp"
#include <string>
#include <vector>
#include <unordered_map>
#include <memory>
#include <variant>
#include <functional>
#include <cstdint>

namespace openkl {
namespace polyhedral {

// Symbolic dimension: either a fixed integer constant or a symbolic variable name
struct SymDim {
    bool is_variable = false;
    std::string var_name;
    int64_t constant_val = 0;

    SymDim() : is_variable(false), constant_val(0) {}
    SymDim(int64_t val) : is_variable(false), constant_val(val) {}
    SymDim(const std::string& name) : is_variable(true), var_name(name) {}
    SymDim(const char* name) : is_variable(true), var_name(name) {}

    bool operator==(const SymDim& other) const {
        if (is_variable != other.is_variable) return false;
        if (is_variable) return var_name == other.var_name;
        return constant_val == other.constant_val;
    }
};

enum class FusedOpType {
    Add,
    Sub,
    Mul,
    Div,
    ReLU,
    GELU,
    SiLU,
    Linear,
    BiasAdd,
    LayerNorm
};

struct FusedOpNode {
    std::string id;
    FusedOpType op_type;
    std::vector<std::string> input_ids;
    std::vector<SymDim> output_shape;
    std::vector<float> static_weights;
    std::vector<float> static_bias;
};

class SymbolicGraph {
public:
    SymbolicGraph() = default;

    std::string add_placeholder(const std::string& name, const std::vector<SymDim>& shape);
    std::string add_op(FusedOpType type,
                       const std::vector<std::string>& inputs,
                       const std::vector<SymDim>& output_shape,
                       const std::vector<float>& weights = {},
                       const std::vector<float>& bias = {});

    const std::vector<FusedOpNode>& nodes() const { return nodes_; }
    const std::unordered_map<std::string, std::vector<SymDim>>& placeholders() const { return placeholders_; }

private:
    std::unordered_map<std::string, std::vector<SymDim>> placeholders_;
    std::vector<FusedOpNode> nodes_;
};

struct PolyhedralIterationSpace {
    std::vector<std::string> loop_vars;
    std::vector<SymDim> loop_bounds;
    bool is_vectorizable = true;
    size_t vector_width = 8;
};

class ParameterizedFusedKernel {
public:
    ParameterizedFusedKernel(const SymbolicGraph& graph);

    // Evaluates dynamic concrete shapes, binds symbolic variables, and executes fused kernels
    std::vector<float> execute(const std::unordered_map<std::string, const float*>& input_buffers,
                               const std::unordered_map<std::string, int64_t>& dynamic_bindings);

    uint64_t compilation_count() const { return compilation_count_; }
    uint64_t execution_count() const { return execution_count_; }
    const PolyhedralIterationSpace& iteration_space() const { return iter_space_; }

private:
    SymbolicGraph graph_;
    PolyhedralIterationSpace iter_space_;
    uint64_t compilation_count_ = 0;
    uint64_t execution_count_ = 0;
};

class SymbolicFusionEngine {
public:
    SymbolicFusionEngine();
    ~SymbolicFusionEngine();

    // Compiles a symbolic graph into a single parameterized polyhedral kernel (compilation count = 1)
    std::shared_ptr<ParameterizedFusedKernel> compile(const SymbolicGraph& graph);

    uint64_t total_compilations() const { return total_compilations_; }
    uint64_t total_recompilations() const { return total_recompilations_; }

private:
    uint64_t total_compilations_ = 0;
    uint64_t total_recompilations_ = 0;
};

} // namespace polyhedral
} // namespace openkl
