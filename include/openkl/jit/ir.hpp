#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <memory>
#include "openkl/core/types.hpp"

namespace openkl {
namespace jit {

enum class JITOpCode {
    Input = 0,
    Constant,
    // Binary elementwise
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Pow,
    Maximum,
    Minimum,
    // Unary elementwise
    Neg,
    Abs,
    Exp,
    Log,
    Sqrt,
    Sin,
    Cos,
    Tanh,
    Relu,
    Gelu,
    Silu,
    Sigmoid,
    // Ternary / Special elementwise
    Where,
    FMA,       // a * b + c
    Clamp,     // clamp(x, min, max)
    // Reductions
    Sum,
    Mean,
    Min,
    Max,
    // Structural
    Reshape,
    BroadcastTo
};

std::string op_to_string(JITOpCode op);
bool is_elementwise(JITOpCode op);
bool is_unary(JITOpCode op);
bool is_binary(JITOpCode op);
bool is_ternary(JITOpCode op);
bool is_reduction(JITOpCode op);

struct JITNode {
    int64_t id = -1;
    JITOpCode op = JITOpCode::Input;
    std::string name;
    std::vector<int64_t> inputs;
    std::vector<int64_t> outputs;
    std::vector<int64_t> shape;
    DataType dtype = DataType::Float32;
    double const_val = 0.0;
    bool is_output = false;
    int64_t buffer_id = -1; // Assigned by static memory planner

    int64_t num_elements() const {
        if (shape.empty()) return 1;
        int64_t n = 1;
        for (auto d : shape) n *= (d > 0 ? d : 1);
        return n;
    }
};

class GraphIR {
public:
    GraphIR() = default;

    int64_t add_input(const std::string& name, const std::vector<int64_t>& shape, DataType dtype = DataType::Float32);
    int64_t add_constant(double val, const std::vector<int64_t>& shape = {}, DataType dtype = DataType::Float32);
    int64_t add_op(JITOpCode op, const std::vector<int64_t>& inputs, const std::vector<int64_t>& shape = {}, DataType dtype = DataType::Float32);

    void mark_output(int64_t node_id);
    const std::vector<int64_t>& get_outputs() const { return output_ids_; }
    const std::vector<int64_t>& get_inputs() const { return input_ids_; }

    const JITNode& get_node(int64_t id) const;
    JITNode& get_node_mut(int64_t id);
    size_t num_nodes() const { return nodes_.size(); }
    const std::vector<JITNode>& all_nodes() const { return nodes_; }

    std::vector<int64_t> topological_sort() const;
    void dead_code_elimination();
    std::string dump_ir() const;

private:
    std::vector<JITNode> nodes_;
    std::vector<int64_t> input_ids_;
    std::vector<int64_t> output_ids_;
};

} // namespace jit
} // namespace openkl
