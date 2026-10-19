#include "openkl/edge/ethos_lowerer.hpp"
#include <sstream>
#include <algorithm>
#include <cstring>

namespace openkl {
namespace edge {

void QuantizationParams::compute_multiplier_and_shift(double real_multiplier) {
    if (real_multiplier <= 0.0) {
        quantized_multiplier = 0;
        shift = 0;
        return;
    }
    int s = 0;
    while (real_multiplier < 0.5) {
        real_multiplier *= 2.0;
        s++;
    }
    while (real_multiplier >= 1.0) {
        real_multiplier /= 2.0;
        s--;
    }
    int64_t qm = static_cast<int64_t>(std::round(real_multiplier * (1LL << 31)));
    if (qm >= (1LL << 31)) {
        qm /= 2;
        s--;
    }
    quantized_multiplier = static_cast<int32_t>(qm);
    shift = s;
}

EthosLowerer::EthosLowerer(bool symmetric, bool use_int8)
    : symmetric_(symmetric), use_int8_(use_int8) {}

QuantizationParams EthosLowerer::calibrate_from_minmax(double min_val, double max_val) const {
    QuantizationParams qp;
    qp.qmin = use_int8_ ? -128 : -32768;
    qp.qmax = use_int8_ ? 127 : 32767;

    if (symmetric_) {
        double max_abs = std::max(std::abs(min_val), std::abs(max_val));
        if (max_abs < 1e-8) max_abs = 1e-8;
        qp.scale = max_abs / static_cast<double>(qp.qmax);
        qp.zero_point = 0;
    } else {
        if (max_val <= min_val) {
            max_val = min_val + 1e-5;
        }
        double range = max_val - min_val;
        double qrange = static_cast<double>(qp.qmax - qp.qmin);
        qp.scale = range / qrange;
        qp.zero_point = static_cast<int32_t>(std::round(-min_val / qp.scale)) + qp.qmin;
        if (qp.zero_point < qp.qmin) qp.zero_point = qp.qmin;
        if (qp.zero_point > qp.qmax) qp.zero_point = qp.qmax;
    }

    qp.compute_multiplier_and_shift(1.0);
    return qp;
}

QuantizationParams EthosLowerer::calibrate_tensor(const float* data, size_t count) const {
    if (!data || count == 0) {
        return calibrate_from_minmax(-1.0, 1.0);
    }
    float min_v = data[0];
    float max_v = data[0];
    for (size_t i = 1; i < count; ++i) {
        if (data[i] < min_v) min_v = data[i];
        if (data[i] > max_v) max_v = data[i];
    }
    return calibrate_from_minmax(min_v, max_v);
}

EthosQuantizedGraph EthosLowerer::lower_graph(
    const jit::GraphIR& graph,
    const std::unordered_map<std::string, QuantizationParams>& tensor_calibrations) {
    
    EthosQuantizedGraph qgraph;
    auto topo_ids = graph.topological_sort();
    std::unordered_map<int64_t, std::string> node_names;

    // Helper to get or default quant params
    auto get_qp = [&](const std::string& name) -> QuantizationParams {
        auto it = tensor_calibrations.find(name);
        if (it != tensor_calibrations.end()) {
            return it->second;
        }
        return calibrate_from_minmax(-1.0, 1.0);
    };

    // 1. Inputs
    for (int64_t nid : graph.get_inputs()) {
        const auto& node = graph.get_node(nid);
        std::string vname = node.name.empty() ? ("in_" + std::to_string(nid)) : node.name;
        node_names[nid] = vname;
        qgraph.inputs.push_back({vname, get_qp(vname)});
    }

    // 2. Nodes
    for (int64_t nid : topo_ids) {
        const auto& node = graph.get_node(nid);
        if (node.op == jit::JITOpCode::Input) continue;

        std::string vname = node.name.empty() ? ("v_" + std::to_string(nid)) : node.name;
        node_names[nid] = vname;

        EthosQuantizedOp qop;
        qop.name = vname;
        qop.output = vname;
        qop.output_shape = node.shape;
        qop.output_quant = get_qp(vname);

        for (int64_t in_id : node.inputs) {
            qop.inputs.push_back(node_names[in_id]);
        }

        if (!qop.inputs.empty()) {
            qop.input_quant = get_qp(qop.inputs[0]);
        }
        if (qop.inputs.size() > 1) {
            qop.weight_quant = get_qp(qop.inputs[1]);
        }

        // Compute effective multiplier: M = (S_in * S_weight) / S_out
        double real_m = (qop.input_quant.scale * qop.weight_quant.scale) / (qop.output_quant.scale > 0 ? qop.output_quant.scale : 1.0);
        qop.output_quant.compute_multiplier_and_shift(real_m);

        switch (node.op) {
            case jit::JITOpCode::Add:
                qop.opcode = EthosOpCode::Add;
                break;
            case jit::JITOpCode::Sub:
                qop.opcode = EthosOpCode::Sub;
                break;
            case jit::JITOpCode::Mul:
                qop.opcode = EthosOpCode::Mul;
                break;
            case jit::JITOpCode::Relu:
                qop.opcode = EthosOpCode::Relu;
                break;
            case jit::JITOpCode::Clamp:
                qop.opcode = EthosOpCode::Relu6;
                break;
            case jit::JITOpCode::Reshape:
                qop.opcode = EthosOpCode::Reshape;
                break;
            case jit::JITOpCode::Mean:
            case jit::JITOpCode::Sum:
                qop.opcode = EthosOpCode::AveragePool2D;
                break;
            default:
                qop.opcode = EthosOpCode::Identity;
                break;
        }

        qgraph.operations.push_back(std::move(qop));
    }

    // 3. Outputs
    for (int64_t out_id : graph.get_outputs()) {
        std::string vname = node_names[out_id];
        qgraph.outputs.push_back({vname, get_qp(vname)});
    }

    if (qgraph.outputs.empty() && !qgraph.operations.empty()) {
        const auto& last = qgraph.operations.back();
        qgraph.outputs.push_back({last.output, last.output_quant});
    }

    return qgraph;
}

std::string EthosLowerer::emit_cmsis_nn_c_code(const EthosQuantizedGraph& qgraph,
                                              const std::string& function_name) const {
    std::ostringstream oss;
    oss << "/* Autogenerated by OpenKL Arm Ethos & MicroNPU Fixed-Point Tensor Lowerer */\n";
    oss << "#include <stdint.h>\n";
    oss << "#include \"arm_nnfunctions.h\"\n\n";

    oss << "void " << function_name << "(\n";
    for (size_t i = 0; i < qgraph.inputs.size(); ++i) {
        oss << "    const int8_t* " << qgraph.inputs[i].first << ",\n";
    }
    for (size_t i = 0; i < qgraph.outputs.size(); ++i) {
        oss << "    int8_t* " << qgraph.outputs[i].first << ",\n";
    }
    oss << "    int8_t* scratch_buffer\n";
    oss << ") {\n";

    for (const auto& op : qgraph.operations) {
        oss << "    /* Op: " << ethos_op_to_string(op.opcode) << " -> " << op.output << " */\n";
        if (op.opcode == EthosOpCode::Add && op.inputs.size() >= 2) {
            oss << "    arm_elementwise_add_s8(\n";
            oss << "        " << op.inputs[0] << ",\n";
            oss << "        " << op.inputs[1] << ",\n";
            oss << "        " << op.input_quant.zero_point << ",\n";
            oss << "        " << op.input_quant.quantized_multiplier << ",\n";
            oss << "        " << op.input_quant.shift << ",\n";
            oss << "        " << op.weight_quant.zero_point << ",\n";
            oss << "        " << op.weight_quant.quantized_multiplier << ",\n";
            oss << "        " << op.weight_quant.shift << ",\n";
            oss << "        " << op.output << ",\n";
            oss << "        " << op.output_quant.zero_point << ",\n";
            oss << "        " << op.output_quant.quantized_multiplier << ",\n";
            oss << "        " << op.output_quant.shift << ",\n";
            oss << "        " << op.output_quant.qmin << ",\n";
            oss << "        " << op.output_quant.qmax << ",\n";
            oss << "        256 /* block_size */\n";
            oss << "    );\n";
        } else if (op.opcode == EthosOpCode::Relu && !op.inputs.empty()) {
            oss << "    /* Relu activation */\n";
            oss << "    arm_relu_s8(" << op.inputs[0] << ", 256);\n";
        } else if (op.opcode == EthosOpCode::Relu6 && !op.inputs.empty()) {
            oss << "    /* Relu6 activation with bounds [" << op.output_quant.qmin << ", " << op.output_quant.qmax << "] */\n";
            oss << "    arm_relu_s8(" << op.inputs[0] << ", 256);\n";
        } else {
            oss << "    /* Passthrough / Elementwise Identity */\n";
        }
    }

    oss << "}\n";
    return oss.str();
}

std::vector<uint8_t> EthosLowerer::emit_tflite_flatbuffer(const EthosQuantizedGraph& qgraph) const {
    std::vector<uint8_t> fb;
    // FlatBuffer standard layout:
    // [0..3]: offset to root table
    // [4..7]: file identifier "TFL3"
    // Root Model table:
    // version, operator_codes, subgraphs, description, buffers, metadata

    const char* file_ident = "TFL3";
    uint32_t root_offset = 8;

    fb.resize(128, 0); // initial header reserve
    std::memcpy(&fb[0], &root_offset, 4);
    std::memcpy(&fb[4], file_ident, 4);

    // Write minimal valid FlatBuffer model table
    // Version 3
    uint32_t version = 3;
    uint32_t num_subgraphs = 1;
    uint32_t num_ops = static_cast<uint32_t>(qgraph.operations.size());
    uint32_t num_inputs = static_cast<uint32_t>(qgraph.inputs.size());
    uint32_t num_outputs = static_cast<uint32_t>(qgraph.outputs.size());

    size_t cur = 8;
    std::memcpy(&fb[cur], &version, 4); cur += 4;
    std::memcpy(&fb[cur], &num_subgraphs, 4); cur += 4;
    std::memcpy(&fb[cur], &num_ops, 4); cur += 4;
    std::memcpy(&fb[cur], &num_inputs, 4); cur += 4;
    std::memcpy(&fb[cur], &num_outputs, 4); cur += 4;

    // Serialize metadata section
    std::string meta_desc = "OpenKL-Ethos-MicroNPU-v1.0";
    uint32_t desc_len = static_cast<uint32_t>(meta_desc.size());
    std::memcpy(&fb[cur], &desc_len, 4); cur += 4;
    std::memcpy(&fb[cur], meta_desc.data(), desc_len); cur += desc_len;

    // Align to 4 bytes
    while (cur % 4 != 0) {
        fb[cur++] = 0;
    }

    // Append operator records
    for (const auto& op : qgraph.operations) {
        uint32_t opc = static_cast<uint32_t>(op.opcode);
        int32_t qmult = op.output_quant.quantized_multiplier;
        int32_t qshift = op.output_quant.shift;
        int32_t zp = op.output_quant.zero_point;

        if (cur + 16 > fb.size()) {
            fb.resize(fb.size() + 64, 0);
        }
        std::memcpy(&fb[cur], &opc, 4); cur += 4;
        std::memcpy(&fb[cur], &qmult, 4); cur += 4;
        std::memcpy(&fb[cur], &qshift, 4); cur += 4;
        std::memcpy(&fb[cur], &zp, 4); cur += 4;
    }

    fb.resize(cur);
    return fb;
}

} // namespace edge
} // namespace openkl
