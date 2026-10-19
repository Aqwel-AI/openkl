#pragma once

#include "openkl/core/types.hpp"
#include "openkl/jit/ir.hpp"

#include <cstdint>
#include <string>
#include <vector>
#include <unordered_map>
#include <memory>
#include <sstream>

namespace openkl {
namespace edge {

enum class MILDataType {
    Float16 = 0,
    Float32,
    Int8,
    Int32,
    Bool
};

inline const char* mil_dtype_to_string(MILDataType dt) {
    switch (dt) {
        case MILDataType::Float16: return "fp16";
        case MILDataType::Float32: return "fp32";
        case MILDataType::Int8: return "int8";
        case MILDataType::Int32: return "int32";
        case MILDataType::Bool: return "bool";
        default: return "fp32";
    }
}

inline MILDataType dtype_to_mil(DataType dt) {
    switch (dt) {
        case DataType::Float16: return MILDataType::Float16;
        case DataType::BFloat16: return MILDataType::Float16;
        case DataType::Float32: return MILDataType::Float32;
        case DataType::Int8: return MILDataType::Int8;
        case DataType::Int32: return MILDataType::Int32;
        case DataType::Bool: return MILDataType::Bool;
        default: return MILDataType::Float32;
    }
}

struct MILTensorType {
    std::vector<int64_t> shape;
    MILDataType dtype{MILDataType::Float16};

    std::string to_string() const {
        std::ostringstream oss;
        oss << "tensor<" << mil_dtype_to_string(dtype) << ", [";
        for (size_t i = 0; i < shape.size(); ++i) {
            if (i > 0) oss << ", ";
            oss << shape[i];
        }
        oss << "]>";
        return oss.str();
    }
};

struct MILOp {
    std::string op_type;
    std::string output_name;
    MILTensorType output_type;
    std::vector<std::string> inputs;
    std::unordered_map<std::string, std::string> attributes;

    std::string to_string(int indent_level = 2) const;
};

struct MILFunction {
    std::string name{"main"};
    std::vector<std::pair<std::string, MILTensorType>> inputs;
    std::vector<std::pair<std::string, MILTensorType>> outputs;
    std::vector<MILOp> operations;

    std::string to_string(int indent_level = 1) const;
};

class MILProgram {
public:
    explicit MILProgram(const std::string& version = "1.0");
    ~MILProgram() = default;

    void set_main_function(MILFunction func);
    const MILFunction& main_function() const { return main_func_; }
    MILFunction& main_function_mut() { return main_func_; }

    // Emit complete compilable Apple MIL program text
    std::string emit_mil_text() const;

private:
    std::string version_{"1.0"};
    MILFunction main_func_;
};

/**
 * Lowers an OpenKL GraphIR into an ANE-optimized Apple MIL Program.
 */
class ANECodeGenerator {
public:
    explicit ANECodeGenerator(bool force_fp16 = true, bool remap_linear_to_conv = true);
    ~ANECodeGenerator() = default;

    // Lower GraphIR to MILProgram
    MILProgram lower_to_mil(const jit::GraphIR& graph, const std::string& function_name = "main");

    // Helper: remap 2D shape [B, D] to 4D ANE-friendly [B, D, 1, 1]
    static std::vector<int64_t> to_ane_4d_shape(const std::vector<int64_t>& shape);

private:
    bool force_fp16_{true};
    bool remap_linear_to_conv_{true};
};

} // namespace edge
} // namespace openkl
