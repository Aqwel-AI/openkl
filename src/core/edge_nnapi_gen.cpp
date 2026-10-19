#include "openkl/edge/nnapi_gen.hpp"
#include <sstream>

namespace openkl {
namespace edge {

NNAPICodeGenerator::NNAPICodeGenerator(NNAPIDevicePreference preference, bool use_hardware_buffer)
    : preference_(preference), use_hardware_buffer_(use_hardware_buffer) {}

NNAPIModelDescription NNAPICodeGenerator::lower_graph(const jit::GraphIR& graph) {
    NNAPIModelDescription desc;
    desc.preference = preference_;
    desc.use_hardware_buffer = use_hardware_buffer_;

    std::unordered_map<int64_t, uint32_t> node_to_operand;
    uint32_t op_counter = 0;

    // Helper: add an int32 constant operand (e.g. for activation fusion code)
    auto add_int32_constant = [&](int32_t val) -> uint32_t {
        NNAPIOperand op;
        op.index = op_counter++;
        op.name = "const_i32_" + std::to_string(val);
        op.type = NNAPIOperandType::Int32;
        op.dimensions = {};
        op.is_constant = true;
        op.constant_data.resize(sizeof(int32_t));
        std::memcpy(op.constant_data.data(), &val, sizeof(int32_t));
        desc.operands.push_back(std::move(op));
        return op.index;
    };

    uint32_t fuse_none = add_int32_constant(0); // ANEURALNETWORKS_FUSED_NONE = 0

    // 1. Process inputs
    for (int64_t in_id : graph.get_inputs()) {
        const auto& node = graph.get_node(in_id);
        NNAPIOperand op;
        op.index = op_counter++;
        op.name = node.name.empty() ? ("in_" + std::to_string(in_id)) : node.name;
        op.type = NNAPIOperandType::TensorFloat32;
        for (auto d : node.shape) {
            op.dimensions.push_back(static_cast<uint32_t>(d > 0 ? d : 1));
        }
        if (op.dimensions.empty()) {
            op.dimensions = {1};
        }
        desc.input_indices.push_back(op.index);
        node_to_operand[in_id] = op.index;
        desc.operands.push_back(std::move(op));
    }

    // 2. Process all nodes in topological sort
    auto topo = graph.topological_sort();
    for (int64_t nid : topo) {
        const auto& node = graph.get_node(nid);
        if (node.op == jit::JITOpCode::Input) continue;

        NNAPIOperand out_op;
        out_op.index = op_counter++;
        out_op.name = node.name.empty() ? ("v_" + std::to_string(nid)) : node.name;
        out_op.type = NNAPIOperandType::TensorFloat32;
        for (auto d : node.shape) {
            out_op.dimensions.push_back(static_cast<uint32_t>(d > 0 ? d : 1));
        }
        if (out_op.dimensions.empty()) {
            out_op.dimensions = {1};
        }

        if (node.op == jit::JITOpCode::Constant) {
            out_op.is_constant = true;
            float fval = static_cast<float>(node.const_val);
            out_op.constant_data.resize(sizeof(float));
            std::memcpy(out_op.constant_data.data(), &fval, sizeof(float));
            node_to_operand[nid] = out_op.index;
            desc.operands.push_back(std::move(out_op));
            continue;
        }

        NNAPIOperation operation;
        operation.output_indices.push_back(out_op.index);

        switch (node.op) {
            case jit::JITOpCode::Add:
                operation.op_type = 0; // ANEURALNETWORKS_ADD
                operation.op_name = "ADD";
                if (node.inputs.size() >= 2) {
                    operation.input_indices = {node_to_operand[node.inputs[0]], node_to_operand[node.inputs[1]], fuse_none};
                }
                break;
            case jit::JITOpCode::Sub:
                operation.op_type = 27; // ANEURALNETWORKS_SUB
                operation.op_name = "SUB";
                if (node.inputs.size() >= 2) {
                    operation.input_indices = {node_to_operand[node.inputs[0]], node_to_operand[node.inputs[1]], fuse_none};
                }
                break;
            case jit::JITOpCode::Mul:
                operation.op_type = 18; // ANEURALNETWORKS_MUL
                operation.op_name = "MUL";
                if (node.inputs.size() >= 2) {
                    operation.input_indices = {node_to_operand[node.inputs[0]], node_to_operand[node.inputs[1]], fuse_none};
                }
                break;
            case jit::JITOpCode::Relu:
                operation.op_type = 19; // ANEURALNETWORKS_RELU
                operation.op_name = "RELU";
                if (!node.inputs.empty()) {
                    operation.input_indices = {node_to_operand[node.inputs[0]]};
                }
                break;
            case jit::JITOpCode::Clamp:
                operation.op_type = 21; // ANEURALNETWORKS_RELU6
                operation.op_name = "RELU6";
                if (!node.inputs.empty()) {
                    operation.input_indices = {node_to_operand[node.inputs[0]]};
                }
                break;
            case jit::JITOpCode::Tanh:
                operation.op_type = 28; // ANEURALNETWORKS_TANH
                operation.op_name = "TANH";
                if (!node.inputs.empty()) {
                    operation.input_indices = {node_to_operand[node.inputs[0]]};
                }
                break;
            case jit::JITOpCode::Sigmoid:
                operation.op_type = 14; // ANEURALNETWORKS_LOGISTIC
                operation.op_name = "LOGISTIC";
                if (!node.inputs.empty()) {
                    operation.input_indices = {node_to_operand[node.inputs[0]]};
                }
                break;
            case jit::JITOpCode::Reshape:
                operation.op_type = 22; // ANEURALNETWORKS_RESHAPE
                operation.op_name = "RESHAPE";
                if (!node.inputs.empty()) {
                    operation.input_indices = {node_to_operand[node.inputs[0]]};
                }
                break;
            default:
                operation.op_type = 19; // RELU fallback
                operation.op_name = "IDENTITY";
                if (!node.inputs.empty()) {
                    operation.input_indices = {node_to_operand[node.inputs[0]]};
                }
                break;
        }

        node_to_operand[nid] = out_op.index;
        desc.operands.push_back(std::move(out_op));
        desc.operations.push_back(std::move(operation));
    }

    // 3. Mark outputs
    for (int64_t out_id : graph.get_outputs()) {
        desc.output_indices.push_back(node_to_operand[out_id]);
    }
    if (desc.output_indices.empty() && !desc.operands.empty()) {
        desc.output_indices.push_back(desc.operands.back().index);
    }

    return desc;
}

std::string NNAPICodeGenerator::emit_nnapi_header(const std::string& class_name) const {
    std::ostringstream oss;
    oss << "#pragma once\n\n";
    oss << "#include <cstdint>\n";
    oss << "#include <vector>\n";
    oss << "#include <NeuralNetworks.h>\n";
    if (use_hardware_buffer_) {
        oss << "#include <android/hardware_buffer.h>\n";
    }
    oss << "\n";
    oss << "class " << class_name << " {\n";
    oss << "public:\n";
    oss << "    " << class_name << "();\n";
    oss << "    ~" << class_name << "();\n\n";
    oss << "    bool initialize();\n";
    oss << "    bool execute(const float* in_data, size_t in_elements, float* out_data, size_t out_elements);\n";
    oss << "    void release();\n\n";
    oss << "private:\n";
    oss << "    ANeuralNetworksModel* model_{nullptr};\n";
    oss << "    ANeuralNetworksCompilation* compilation_{nullptr};\n";
    oss << "    bool initialized_{false};\n";
    oss << "};\n";
    return oss.str();
}

std::string NNAPICodeGenerator::emit_nnapi_c_source(const NNAPIModelDescription& model,
                                                    const std::string& class_name) const {
    std::ostringstream oss;
    oss << "/* Autogenerated OpenKL Android NNAPI & Qualcomm Hexagon NPU Code Generator */\n";
    oss << "#include \"" << class_name << ".h\"\n";
    oss << "#include <iostream>\n\n";

    oss << class_name << "::" << class_name << "() {}\n\n";
    oss << class_name << "::~" << class_name << "() {\n";
    oss << "    release();\n";
    oss << "}\n\n";

    oss << "void " << class_name << "::release() {\n";
    oss << "    if (compilation_) { ANeuralNetworksCompilation_free(compilation_); compilation_ = nullptr; }\n";
    oss << "    if (model_) { ANeuralNetworksModel_free(model_); model_ = nullptr; }\n";
    oss << "    initialized_ = false;\n";
    oss << "}\n\n";

    oss << "bool " << class_name << "::initialize() {\n";
    oss << "    int res = ANeuralNetworksModel_create(&model_);\n";
    oss << "    if (res != ANEURALNETWORKS_NO_ERROR) return false;\n\n";

    // Operands
    for (const auto& op : model.operands) {
        oss << "    {\n";
        oss << "        ANeuralNetworksOperandType type;\n";
        oss << "        type.type = " << nnapi_type_to_string(op.type) << ";\n";
        oss << "        type.dimensionCount = " << op.dimensions.size() << ";\n";
        if (op.dimensions.empty()) {
            oss << "        type.dimensions = nullptr;\n";
        } else {
            oss << "        static const uint32_t dims[] = {";
            for (size_t di = 0; di < op.dimensions.size(); ++di) {
                if (di > 0) oss << ", ";
                oss << op.dimensions[di];
            }
            oss << "};\n";
            oss << "        type.dimensions = dims;\n";
        }
        oss << "        type.scale = " << op.scale << "f;\n";
        oss << "        type.zeroPoint = " << op.zero_point << ";\n";
        oss << "        ANeuralNetworksModel_addOperand(model_, &type);\n";

        if (op.is_constant && !op.constant_data.empty()) {
            oss << "        static const uint8_t const_buf_" << op.index << "[] = {";
            for (size_t ci = 0; ci < op.constant_data.size(); ++ci) {
                if (ci > 0) oss << ", ";
                oss << "0x" << std::hex << static_cast<int>(op.constant_data[ci]) << std::dec;
            }
            oss << "};\n";
            oss << "        ANeuralNetworksModel_setOperandValue(model_, " << op.index
                << ", const_buf_" << op.index << ", sizeof(const_buf_" << op.index << "));\n";
        }
        oss << "    }\n";
    }

    oss << "\n";
    // Operations
    for (const auto& operation : model.operations) {
        oss << "    {\n";
        oss << "        static const uint32_t in_indices[] = {";
        for (size_t ii = 0; ii < operation.input_indices.size(); ++ii) {
            if (ii > 0) oss << ", ";
            oss << operation.input_indices[ii];
        }
        oss << "};\n";
        oss << "        static const uint32_t out_indices[] = {";
        for (size_t oi = 0; oi < operation.output_indices.size(); ++oi) {
            if (oi > 0) oss << ", ";
            oss << operation.output_indices[oi];
        }
        oss << "};\n";
        oss << "        ANeuralNetworksModel_addOperation(model_, " << operation.op_type
            << ", " << operation.input_indices.size() << ", in_indices, "
            << operation.output_indices.size() << ", out_indices);\n";
        oss << "    }\n";
    }

    // Identify inputs and outputs
    oss << "\n";
    oss << "    static const uint32_t model_inputs[] = {";
    for (size_t i = 0; i < model.input_indices.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << model.input_indices[i];
    }
    oss << "};\n";
    oss << "    static const uint32_t model_outputs[] = {";
    for (size_t i = 0; i < model.output_indices.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << model.output_indices[i];
    }
    oss << "};\n";
    oss << "    ANeuralNetworksModel_identifyInputsAndOutputs(model_, "
        << model.input_indices.size() << ", model_inputs, "
        << model.output_indices.size() << ", model_outputs);\n";

    oss << "    ANeuralNetworksModel_finish(model_);\n\n";

    // Compilation
    oss << "    ANeuralNetworksCompilation_create(model_, &compilation_);\n";
    int pref_code = (model.preference == NNAPIDevicePreference::FastSingleAnswer) ? 0 :
                    (model.preference == NNAPIDevicePreference::SustainedSpeed) ? 1 : 2;
    oss << "    /* Preference: 0=FastSingleAnswer (Hexagon NPU), 1=SustainedSpeed (GPU), 2=LowPower */\n";
    oss << "    ANeuralNetworksCompilation_setPreference(compilation_, " << pref_code << ");\n";
    oss << "    ANeuralNetworksCompilation_finish(compilation_);\n\n";
    oss << "    initialized_ = true;\n";
    oss << "    return true;\n";
    oss << "}\n\n";

    // Execution
    oss << "bool " << class_name << "::execute(const float* in_data, size_t in_elements, float* out_data, size_t out_elements) {\n";
    oss << "    if (!initialized_) return false;\n";
    oss << "    ANeuralNetworksExecution* execution = nullptr;\n";
    oss << "    ANeuralNetworksExecution_create(compilation_, &execution);\n";
    oss << "    ANeuralNetworksExecution_setInput(execution, 0, nullptr, in_data, in_elements * sizeof(float));\n";
    oss << "    ANeuralNetworksExecution_setOutput(execution, 0, nullptr, out_data, out_elements * sizeof(float));\n";
    oss << "    ANeuralNetworksEvent* event = nullptr;\n";
    oss << "    ANeuralNetworksExecution_startCompute(execution, &event);\n";
    oss << "    ANeuralNetworksEvent_wait(event);\n";
    oss << "    ANeuralNetworksEvent_free(event);\n";
    oss << "    ANeuralNetworksExecution_free(execution);\n";
    oss << "    return true;\n";
    oss << "}\n";

    return oss.str();
}

} // namespace edge
} // namespace openkl
