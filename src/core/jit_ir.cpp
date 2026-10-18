#include "openkl/jit/ir.hpp"
#include <sstream>
#include <stdexcept>
#include <queue>
#include <algorithm>

namespace openkl {
namespace jit {

std::string op_to_string(JITOpCode op) {
    switch (op) {
        case JITOpCode::Input:       return "Input";
        case JITOpCode::Constant:    return "Constant";
        case JITOpCode::Add:         return "Add";
        case JITOpCode::Sub:         return "Sub";
        case JITOpCode::Mul:         return "Mul";
        case JITOpCode::Div:         return "Div";
        case JITOpCode::Mod:         return "Mod";
        case JITOpCode::Pow:         return "Pow";
        case JITOpCode::Maximum:     return "Maximum";
        case JITOpCode::Minimum:     return "Minimum";
        case JITOpCode::Neg:         return "Neg";
        case JITOpCode::Abs:         return "Abs";
        case JITOpCode::Exp:         return "Exp";
        case JITOpCode::Log:         return "Log";
        case JITOpCode::Sqrt:        return "Sqrt";
        case JITOpCode::Sin:         return "Sin";
        case JITOpCode::Cos:         return "Cos";
        case JITOpCode::Tanh:        return "Tanh";
        case JITOpCode::Relu:        return "Relu";
        case JITOpCode::Gelu:        return "Gelu";
        case JITOpCode::Silu:        return "Silu";
        case JITOpCode::Sigmoid:     return "Sigmoid";
        case JITOpCode::Where:       return "Where";
        case JITOpCode::FMA:         return "FMA";
        case JITOpCode::Clamp:       return "Clamp";
        case JITOpCode::Sum:         return "Sum";
        case JITOpCode::Mean:        return "Mean";
        case JITOpCode::Min:         return "Min";
        case JITOpCode::Max:         return "Max";
        case JITOpCode::Reshape:     return "Reshape";
        case JITOpCode::BroadcastTo: return "BroadcastTo";
        default:                     return "Unknown";
    }
}

bool is_elementwise(JITOpCode op) {
    return is_unary(op) || is_binary(op) || is_ternary(op);
}

bool is_unary(JITOpCode op) {
    switch (op) {
        case JITOpCode::Neg:
        case JITOpCode::Abs:
        case JITOpCode::Exp:
        case JITOpCode::Log:
        case JITOpCode::Sqrt:
        case JITOpCode::Sin:
        case JITOpCode::Cos:
        case JITOpCode::Tanh:
        case JITOpCode::Relu:
        case JITOpCode::Gelu:
        case JITOpCode::Silu:
        case JITOpCode::Sigmoid:
            return true;
        default:
            return false;
    }
}

bool is_binary(JITOpCode op) {
    switch (op) {
        case JITOpCode::Add:
        case JITOpCode::Sub:
        case JITOpCode::Mul:
        case JITOpCode::Div:
        case JITOpCode::Mod:
        case JITOpCode::Pow:
        case JITOpCode::Maximum:
        case JITOpCode::Minimum:
            return true;
        default:
            return false;
    }
}

bool is_ternary(JITOpCode op) {
    switch (op) {
        case JITOpCode::Where:
        case JITOpCode::FMA:
        case JITOpCode::Clamp:
            return true;
        default:
            return false;
    }
}

bool is_reduction(JITOpCode op) {
    switch (op) {
        case JITOpCode::Sum:
        case JITOpCode::Mean:
        case JITOpCode::Min:
        case JITOpCode::Max:
            return true;
        default:
            return false;
    }
}

int64_t GraphIR::add_input(const std::string& name, const std::vector<int64_t>& shape, DataType dtype) {
    int64_t id = static_cast<int64_t>(nodes_.size());
    JITNode node;
    node.id = id;
    node.op = JITOpCode::Input;
    node.name = name.empty() ? ("input_" + std::to_string(id)) : name;
    node.shape = shape;
    node.dtype = dtype;
    nodes_.push_back(node);
    input_ids_.push_back(id);
    return id;
}

int64_t GraphIR::add_constant(double val, const std::vector<int64_t>& shape, DataType dtype) {
    int64_t id = static_cast<int64_t>(nodes_.size());
    JITNode node;
    node.id = id;
    node.op = JITOpCode::Constant;
    node.name = "c_" + std::to_string(id);
    node.shape = shape.empty() ? std::vector<int64_t>{1} : shape;
    node.dtype = dtype;
    node.const_val = val;
    nodes_.push_back(node);
    return id;
}

int64_t GraphIR::add_op(JITOpCode op, const std::vector<int64_t>& inputs, const std::vector<int64_t>& shape, DataType dtype) {
    int64_t id = static_cast<int64_t>(nodes_.size());
    JITNode node;
    node.id = id;
    node.op = op;
    node.name = op_to_string(op) + "_" + std::to_string(id);
    node.inputs = inputs;
    node.dtype = dtype;

    if (!shape.empty()) {
        node.shape = shape;
    } else if (is_reduction(op)) {
        node.shape = {1}; // Default scalar reduction
    } else if (!inputs.empty()) {
        node.shape = nodes_[inputs[0]].shape;
    } else {
        node.shape = {1};
    }

    for (int64_t in_id : inputs) {
        if (in_id >= 0 && in_id < static_cast<int64_t>(nodes_.size())) {
            nodes_[in_id].outputs.push_back(id);
        }
    }

    nodes_.push_back(node);
    return id;
}

void GraphIR::mark_output(int64_t node_id) {
    if (node_id >= 0 && node_id < static_cast<int64_t>(nodes_.size())) {
        nodes_[node_id].is_output = true;
        if (std::find(output_ids_.begin(), output_ids_.end(), node_id) == output_ids_.end()) {
            output_ids_.push_back(node_id);
        }
    }
}

const JITNode& GraphIR::get_node(int64_t id) const {
    if (id < 0 || id >= static_cast<int64_t>(nodes_.size())) {
        throw std::out_of_range("JITNode ID out of range: " + std::to_string(id));
    }
    return nodes_[id];
}

JITNode& GraphIR::get_node_mut(int64_t id) {
    if (id < 0 || id >= static_cast<int64_t>(nodes_.size())) {
        throw std::out_of_range("JITNode ID out of range: " + std::to_string(id));
    }
    return nodes_[id];
}

std::vector<int64_t> GraphIR::topological_sort() const {
    size_t n = nodes_.size();
    std::vector<int64_t> in_degree(n, 0);
    for (size_t i = 0; i < n; ++i) {
        in_degree[i] = static_cast<int64_t>(nodes_[i].inputs.size());
    }

    std::queue<int64_t> q;
    for (size_t i = 0; i < n; ++i) {
        if (in_degree[i] == 0) {
            q.push(static_cast<int64_t>(i));
        }
    }

    std::vector<int64_t> order;
    order.reserve(n);
    while (!q.empty()) {
        int64_t curr = q.front();
        q.pop();
        order.push_back(curr);

        for (int64_t out : nodes_[curr].outputs) {
            in_degree[out]--;
            if (in_degree[out] == 0) {
                q.push(out);
            }
        }
    }

    if (order.size() != n) {
        // Cyclic graph or disconnected cycle
        throw std::runtime_error("GraphIR contains cycles; topological sort failed");
    }
    return order;
}

void GraphIR::dead_code_elimination() {
    if (output_ids_.empty()) return;

    std::unordered_set<int64_t> alive;
    std::queue<int64_t> q;
    for (int64_t out_id : output_ids_) {
        alive.insert(out_id);
        q.push(out_id);
    }

    while (!q.empty()) {
        int64_t curr = q.front();
        q.pop();
        for (int64_t in_id : nodes_[curr].inputs) {
            if (alive.find(in_id) == alive.end()) {
                alive.insert(in_id);
                q.push(in_id);
            }
        }
    }

    // Remap remaining live nodes to contiguous IDs
    std::vector<int64_t> old_to_new(nodes_.size(), -1);
    std::vector<JITNode> new_nodes;
    new_nodes.reserve(alive.size());

    for (size_t i = 0; i < nodes_.size(); ++i) {
        if (alive.find(static_cast<int64_t>(i)) != alive.end()) {
            old_to_new[i] = static_cast<int64_t>(new_nodes.size());
            new_nodes.push_back(nodes_[i]);
        }
    }

    // Update node IDs, inputs, and outputs in new_nodes
    for (size_t i = 0; i < new_nodes.size(); ++i) {
        new_nodes[i].id = static_cast<int64_t>(i);
        std::vector<int64_t> new_inputs;
        for (int64_t in : new_nodes[i].inputs) {
            if (old_to_new[in] >= 0) new_inputs.push_back(old_to_new[in]);
        }
        new_nodes[i].inputs = new_inputs;

        std::vector<int64_t> new_outputs;
        for (int64_t out : new_nodes[i].outputs) {
            if (old_to_new[out] >= 0) new_outputs.push_back(old_to_new[out]);
        }
        new_nodes[i].outputs = new_outputs;
    }

    std::vector<int64_t> new_input_ids;
    for (int64_t in_id : input_ids_) {
        if (old_to_new[in_id] >= 0) new_input_ids.push_back(old_to_new[in_id]);
    }

    std::vector<int64_t> new_output_ids;
    for (int64_t out_id : output_ids_) {
        if (old_to_new[out_id] >= 0) new_output_ids.push_back(old_to_new[out_id]);
    }

    nodes_ = std::move(new_nodes);
    input_ids_ = std::move(new_input_ids);
    output_ids_ = std::move(new_output_ids);
}

std::string GraphIR::dump_ir() const {
    std::ostringstream ss;
    ss << "; OpenKL JIT Computational Graph (Nodes: " << nodes_.size() << ")\n";
    for (const auto& node : nodes_) {
        ss << "%" << node.id << " = ";
        if (node.op == JITOpCode::Input) {
            ss << "Input(\"" << node.name << "\"";
        } else if (node.op == JITOpCode::Constant) {
            ss << "Constant(" << node.const_val;
        } else {
            ss << op_to_string(node.op) << "(";
            for (size_t i = 0; i < node.inputs.size(); ++i) {
                if (i > 0) ss << ", ";
                ss << "%" << node.inputs[i];
            }
        }
        ss << ") : [";
        for (size_t i = 0; i < node.shape.size(); ++i) {
            if (i > 0) ss << "x";
            ss << node.shape[i];
        }
        ss << "], " << data_type_name(node.dtype);
        if (node.is_output) {
            ss << " -> (OUTPUT)";
        }
        ss << "\n";
    }
    return ss.str();
}

} // namespace jit
} // namespace openkl
