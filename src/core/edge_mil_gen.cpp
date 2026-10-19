#include "openkl/edge/mil_gen.hpp"
#include <sstream>
#include <iomanip>

namespace openkl {
namespace edge {

std::string MILOp::to_string(int indent_level) const {
    std::string indent(indent_level * 4, ' ');
    std::ostringstream oss;
    oss << indent << "%" << output_name << " = " << op_type << "(";
    bool first = true;
    for (const auto& in : inputs) {
        if (!first) oss << ", ";
        if (in.find('=') != std::string::npos) {
            oss << in;
        } else {
            oss << "x=%" << in;
        }
        first = false;
    }
    for (const auto& kv : attributes) {
        if (!first) oss << ", ";
        oss << kv.first << "=" << kv.second;
        first = false;
    }
    oss << ") : (" << output_type.to_string() << ");";
    return oss.str();
}

std::string MILFunction::to_string(int indent_level) const {
    std::string indent(indent_level * 4, ' ');
    std::ostringstream oss;
    oss << indent << "func " << name << "(";
    for (size_t i = 0; i < inputs.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << inputs[i].second.to_string() << " %" << inputs[i].first;
    }
    oss << ") -> (";
    for (size_t i = 0; i < outputs.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << outputs[i].second.to_string() << " %" << outputs[i].first;
    }
    oss << ") {\n";

    for (const auto& op : operations) {
        oss << op.to_string(indent_level + 1) << "\n";
    }

    oss << indent << "}\n";
    return oss.str();
}

MILProgram::MILProgram(const std::string& version)
    : version_(version) {}

void MILProgram::set_main_function(MILFunction func) {
    main_func_ = std::move(func);
}

std::string MILProgram::emit_mil_text() const {
    std::ostringstream oss;
    oss << "program(" << version_ << ")\n";
    oss << "[build_info = \"openkl-ane-codegen-v1.0\"]\n";
    oss << "{\n";
    oss << main_func_.to_string(1);
    oss << "}\n";
    return oss.str();
}

ANECodeGenerator::ANECodeGenerator(bool force_fp16, bool remap_linear_to_conv)
    : force_fp16_(force_fp16), remap_linear_to_conv_(remap_linear_to_conv) {}

std::vector<int64_t> ANECodeGenerator::to_ane_4d_shape(const std::vector<int64_t>& shape) {
    if (shape.empty()) {
        return {1, 1, 1, 1};
    }
    if (shape.size() == 1) {
        return {1, shape[0], 1, 1};
    }
    if (shape.size() == 2) {
        return {shape[0], shape[1], 1, 1};
    }
    if (shape.size() == 3) {
        return {shape[0], shape[2], shape[1], 1};
    }
    if (shape.size() == 4) {
        return shape;
    }
    // High-dimensional fallback: collapse leading dimensions to batch
    int64_t batch = 1;
    for (size_t i = 0; i < shape.size() - 3; ++i) {
        batch *= shape[i];
    }
    return {batch, shape[shape.size() - 3], shape[shape.size() - 2], shape[shape.size() - 1]};
}

MILProgram ANECodeGenerator::lower_to_mil(const jit::GraphIR& graph, const std::string& function_name) {
    MILProgram prog("1.0");
    MILFunction func;
    func.name = function_name;

    auto topo_ids = graph.topological_sort();
    std::unordered_map<int64_t, std::string> node_names;

    MILDataType default_dtype = force_fp16_ ? MILDataType::Float16 : MILDataType::Float32;

    // 1. Process inputs
    for (int64_t nid : graph.get_inputs()) {
        const auto& node = graph.get_node(nid);
        std::string vname = node.name.empty() ? ("in_" + std::to_string(nid)) : node.name;
        node_names[nid] = vname;

        MILTensorType ttype;
        ttype.dtype = force_fp16_ ? MILDataType::Float16 : dtype_to_mil(node.dtype);
        ttype.shape = remap_linear_to_conv_ ? to_ane_4d_shape(node.shape) : node.shape;

        func.inputs.push_back({vname, ttype});
    }

    // 2. Process all nodes in topological sort
    for (int64_t nid : topo_ids) {
        const auto& node = graph.get_node(nid);
        if (node.op == jit::JITOpCode::Input) {
            continue; // Already in func.inputs
        }

        std::string out_name = node.name.empty() ? ("v_" + std::to_string(nid)) : node.name;
        node_names[nid] = out_name;

        MILOp op;
        op.output_name = out_name;
        op.output_type.dtype = force_fp16_ ? MILDataType::Float16 : dtype_to_mil(node.dtype);
        op.output_type.shape = remap_linear_to_conv_ ? to_ane_4d_shape(node.shape) : node.shape;

        switch (node.op) {
            case jit::JITOpCode::Constant: {
                op.op_type = "const";
                std::ostringstream val_ss;
                val_ss << node.const_val;
                op.attributes["val"] = val_ss.str();
                break;
            }
            case jit::JITOpCode::Add: {
                op.op_type = "add";
                if (node.inputs.size() >= 2) {
                    op.inputs.push_back("x=%" + node_names[node.inputs[0]]);
                    op.inputs.push_back("y=%" + node_names[node.inputs[1]]);
                }
                break;
            }
            case jit::JITOpCode::Sub: {
                op.op_type = "sub";
                if (node.inputs.size() >= 2) {
                    op.inputs.push_back("x=%" + node_names[node.inputs[0]]);
                    op.inputs.push_back("y=%" + node_names[node.inputs[1]]);
                }
                break;
            }
            case jit::JITOpCode::Mul: {
                op.op_type = "mul";
                if (node.inputs.size() >= 2) {
                    op.inputs.push_back("x=%" + node_names[node.inputs[0]]);
                    op.inputs.push_back("y=%" + node_names[node.inputs[1]]);
                }
                break;
            }
            case jit::JITOpCode::Div: {
                op.op_type = "real_div";
                if (node.inputs.size() >= 2) {
                    op.inputs.push_back("x=%" + node_names[node.inputs[0]]);
                    op.inputs.push_back("y=%" + node_names[node.inputs[1]]);
                }
                break;
            }
            case jit::JITOpCode::Relu: {
                op.op_type = "relu";
                if (!node.inputs.empty()) {
                    op.inputs.push_back("x=%" + node_names[node.inputs[0]]);
                }
                break;
            }
            case jit::JITOpCode::Gelu: {
                op.op_type = "gelu";
                if (!node.inputs.empty()) {
                    op.inputs.push_back("x=%" + node_names[node.inputs[0]]);
                }
                op.attributes["mode"] = "\"EXACT\"";
                break;
            }
            case jit::JITOpCode::Silu: {
                op.op_type = "silu";
                if (!node.inputs.empty()) {
                    op.inputs.push_back("x=%" + node_names[node.inputs[0]]);
                }
                break;
            }
            case jit::JITOpCode::Sigmoid: {
                op.op_type = "sigmoid";
                if (!node.inputs.empty()) {
                    op.inputs.push_back("x=%" + node_names[node.inputs[0]]);
                }
                break;
            }
            case jit::JITOpCode::Tanh: {
                op.op_type = "tanh";
                if (!node.inputs.empty()) {
                    op.inputs.push_back("x=%" + node_names[node.inputs[0]]);
                }
                break;
            }
            case jit::JITOpCode::Exp: {
                op.op_type = "exp";
                if (!node.inputs.empty()) {
                    op.inputs.push_back("x=%" + node_names[node.inputs[0]]);
                }
                break;
            }
            case jit::JITOpCode::Log: {
                op.op_type = "log";
                if (!node.inputs.empty()) {
                    op.inputs.push_back("x=%" + node_names[node.inputs[0]]);
                }
                break;
            }
            case jit::JITOpCode::Sqrt: {
                op.op_type = "sqrt";
                if (!node.inputs.empty()) {
                    op.inputs.push_back("x=%" + node_names[node.inputs[0]]);
                }
                break;
            }
            case jit::JITOpCode::Clamp: {
                op.op_type = "clip";
                if (!node.inputs.empty()) {
                    op.inputs.push_back("x=%" + node_names[node.inputs[0]]);
                }
                op.attributes["min_val"] = "0.0";
                op.attributes["max_val"] = "6.0";
                break;
            }
            case jit::JITOpCode::Maximum: {
                op.op_type = "maximum";
                if (node.inputs.size() >= 2) {
                    op.inputs.push_back("x=%" + node_names[node.inputs[0]]);
                    op.inputs.push_back("y=%" + node_names[node.inputs[1]]);
                }
                break;
            }
            case jit::JITOpCode::Minimum: {
                op.op_type = "minimum";
                if (node.inputs.size() >= 2) {
                    op.inputs.push_back("x=%" + node_names[node.inputs[0]]);
                    op.inputs.push_back("y=%" + node_names[node.inputs[1]]);
                }
                break;
            }
            case jit::JITOpCode::Sum: {
                op.op_type = "reduce_sum";
                if (!node.inputs.empty()) {
                    op.inputs.push_back("x=%" + node_names[node.inputs[0]]);
                }
                op.attributes["axes"] = "[-1]";
                op.attributes["keep_dims"] = "true";
                break;
            }
            case jit::JITOpCode::Mean: {
                op.op_type = "reduce_mean";
                if (!node.inputs.empty()) {
                    op.inputs.push_back("x=%" + node_names[node.inputs[0]]);
                }
                op.attributes["axes"] = "[-1]";
                op.attributes["keep_dims"] = "true";
                break;
            }
            case jit::JITOpCode::Reshape: {
                op.op_type = "reshape";
                if (!node.inputs.empty()) {
                    op.inputs.push_back("x=%" + node_names[node.inputs[0]]);
                }
                std::ostringstream s_ss;
                s_ss << "[";
                for (size_t s_i = 0; s_i < op.output_type.shape.size(); ++s_i) {
                    if (s_i > 0) s_ss << ", ";
                    s_ss << op.output_type.shape[s_i];
                }
                s_ss << "]";
                op.attributes["shape"] = s_ss.str();
                break;
            }
            default: {
                op.op_type = "identity";
                if (!node.inputs.empty()) {
                    op.inputs.push_back("x=%" + node_names[node.inputs[0]]);
                }
                break;
            }
        }

        func.operations.push_back(std::move(op));
    }

    // 3. Mark outputs
    for (int64_t out_id : graph.get_outputs()) {
        const auto& node = graph.get_node(out_id);
        std::string vname = node_names[out_id];

        MILTensorType ttype;
        ttype.dtype = force_fp16_ ? MILDataType::Float16 : dtype_to_mil(node.dtype);
        ttype.shape = remap_linear_to_conv_ ? to_ane_4d_shape(node.shape) : node.shape;

        func.outputs.push_back({vname, ttype});
    }

    // Fallback: if no outputs marked, mark the last node
    if (func.outputs.empty() && !func.operations.empty()) {
        const auto& last_op = func.operations.back();
        func.outputs.push_back({last_op.output_name, last_op.output_type});
    }

    prog.set_main_function(std::move(func));
    return prog;
}

} // namespace edge
} // namespace openkl
