#include "openkl/compute/codegen.hpp"
#include "openkl/core/buffer.hpp"
#include <chrono>
#include <cmath>
#include <sstream>
#include <mutex>
#include <unordered_set>
#include <algorithm>
#include <iostream>

#ifdef OPENKL_ENABLE_METAL
#include "../metal/metal_engine.h"
#endif

namespace openkl {
namespace codegen {

// =============================================================================
// ASTNode Implementations
// =============================================================================

std::shared_ptr<ASTNode> ASTNode::col(const std::string& col_name, DataType dt) {
    auto node = std::make_shared<ASTNode>();
    node->node_type = ASTNodeType::ColumnRef;
    node->name = col_name;
    node->data_type = dt;
    return node;
}

std::shared_ptr<ASTNode> ASTNode::lit(double val, DataType dt) {
    auto node = std::make_shared<ASTNode>();
    node->node_type = ASTNodeType::Literal;
    node->literal_val = val;
    node->int_val = static_cast<int64_t>(val);
    node->bool_val = (val != 0.0);
    node->data_type = dt;
    return node;
}

std::shared_ptr<ASTNode> ASTNode::lit_int(int64_t val, DataType dt) {
    auto node = std::make_shared<ASTNode>();
    node->node_type = ASTNodeType::Literal;
    node->literal_val = static_cast<double>(val);
    node->int_val = val;
    node->bool_val = (val != 0);
    node->data_type = dt;
    return node;
}

std::shared_ptr<ASTNode> ASTNode::lit_bool(bool val) {
    auto node = std::make_shared<ASTNode>();
    node->node_type = ASTNodeType::Literal;
    node->literal_val = val ? 1.0 : 0.0;
    node->int_val = val ? 1 : 0;
    node->bool_val = val;
    node->data_type = DataType::Bool;
    return node;
}

std::shared_ptr<ASTNode> ASTNode::binary(std::shared_ptr<ASTNode> left, const std::string& op, std::shared_ptr<ASTNode> right) {
    auto node = std::make_shared<ASTNode>();
    node->node_type = ASTNodeType::BinaryOp;
    node->op = op;
    node->children.push_back(left);
    node->children.push_back(right);
    if (op == "==" || op == "!=" || op == "<" || op == "<=" || op == ">" || op == ">=" || op == "&&" || op == "||") {
        node->data_type = DataType::Bool;
    } else {
        node->data_type = (left->data_type == DataType::Float64 || right->data_type == DataType::Float64)
                          ? DataType::Float64 : DataType::Float32;
    }
    return node;
}

std::shared_ptr<ASTNode> ASTNode::unary(const std::string& op, std::shared_ptr<ASTNode> child) {
    auto node = std::make_shared<ASTNode>();
    node->node_type = ASTNodeType::UnaryOp;
    node->op = op;
    node->children.push_back(child);
    if (op == "!" || op == "not") {
        node->data_type = DataType::Bool;
    } else {
        node->data_type = child->data_type;
    }
    return node;
}

std::shared_ptr<ASTNode> ASTNode::select(std::shared_ptr<ASTNode> cond, std::shared_ptr<ASTNode> if_true, std::shared_ptr<ASTNode> if_false) {
    auto node = std::make_shared<ASTNode>();
    node->node_type = ASTNodeType::Select;
    node->children.push_back(cond);
    node->children.push_back(if_true);
    node->children.push_back(if_false);
    node->data_type = if_true->data_type;
    return node;
}

std::shared_ptr<ASTNode> ASTNode::cast(std::shared_ptr<ASTNode> child, DataType target_type) {
    auto node = std::make_shared<ASTNode>();
    node->node_type = ASTNodeType::Cast;
    node->data_type = target_type;
    node->children.push_back(child);
    return node;
}

std::string ASTNode::to_string() const {
    std::ostringstream ss;
    switch (node_type) {
        case ASTNodeType::ColumnRef:
            ss << "col(" << name << ")";
            break;
        case ASTNodeType::Literal:
            if (data_type == DataType::Bool) {
                ss << (bool_val ? "true" : "false");
            } else if (data_type == DataType::Int32 || data_type == DataType::Int64) {
                ss << int_val;
            } else {
                ss << literal_val;
            }
            break;
        case ASTNodeType::BinaryOp:
            ss << "(" << children[0]->to_string() << " " << op << " " << children[1]->to_string() << ")";
            break;
        case ASTNodeType::UnaryOp:
            ss << op << "(" << children[0]->to_string() << ")";
            break;
        case ASTNodeType::Select:
            ss << "select(" << children[0]->to_string() << ", "
               << children[1]->to_string() << ", " << children[2]->to_string() << ")";
            break;
        case ASTNodeType::Cast:
            ss << "cast(" << children[0]->to_string() << " as " << static_cast<int>(data_type) << ")";
            break;
    }
    return ss.str();
}

double ASTNode::eval_scalar(const std::unordered_map<std::string, double>& row) const {
    switch (node_type) {
        case ASTNodeType::ColumnRef: {
            auto it = row.find(name);
            return (it != row.end()) ? it->second : 0.0;
        }
        case ASTNodeType::Literal:
            return literal_val;
        case ASTNodeType::BinaryOp: {
            double l = children[0]->eval_scalar(row);
            double r = children[1]->eval_scalar(row);
            if (op == "+") return l + r;
            if (op == "-") return l - r;
            if (op == "*") return l * r;
            if (op == "/") return (r != 0.0) ? (l / r) : 0.0;
            if (op == "%") return std::fmod(l, r);
            if (op == "<") return (l < r) ? 1.0 : 0.0;
            if (op == "<=") return (l <= r) ? 1.0 : 0.0;
            if (op == ">") return (l > r) ? 1.0 : 0.0;
            if (op == ">=") return (l >= r) ? 1.0 : 0.0;
            if (op == "==") return (l == r) ? 1.0 : 0.0;
            if (op == "!=") return (l != r) ? 1.0 : 0.0;
            if (op == "&&" || op == "and") return (l != 0.0 && r != 0.0) ? 1.0 : 0.0;
            if (op == "||" || op == "or") return (l != 0.0 || r != 0.0) ? 1.0 : 0.0;
            if (op == "min") return std::min(l, r);
            if (op == "max") return std::max(l, r);
            if (op == "pow") return std::pow(l, r);
            return 0.0;
        }
        case ASTNodeType::UnaryOp: {
            double val = children[0]->eval_scalar(row);
            if (op == "-") return -val;
            if (op == "!" || op == "not") return (val == 0.0) ? 1.0 : 0.0;
            if (op == "sqrt") return (val >= 0.0) ? std::sqrt(val) : 0.0;
            if (op == "exp") return std::exp(val);
            if (op == "log") return (val > 0.0) ? std::log(val) : 0.0;
            if (op == "abs") return std::fabs(val);
            if (op == "sin") return std::sin(val);
            if (op == "cos") return std::cos(val);
            if (op == "tanh") return std::tanh(val);
            return val;
        }
        case ASTNodeType::Select: {
            double cond = children[0]->eval_scalar(row);
            return (cond != 0.0) ? children[1]->eval_scalar(row) : children[2]->eval_scalar(row);
        }
        case ASTNodeType::Cast:
            return children[0]->eval_scalar(row);
    }
    return 0.0;
}

// C++ Operator Overloads
std::shared_ptr<ASTNode> operator+(std::shared_ptr<ASTNode> a, std::shared_ptr<ASTNode> b) { return ASTNode::binary(a, "+", b); }
std::shared_ptr<ASTNode> operator-(std::shared_ptr<ASTNode> a, std::shared_ptr<ASTNode> b) { return ASTNode::binary(a, "-", b); }
std::shared_ptr<ASTNode> operator*(std::shared_ptr<ASTNode> a, std::shared_ptr<ASTNode> b) { return ASTNode::binary(a, "*", b); }
std::shared_ptr<ASTNode> operator/(std::shared_ptr<ASTNode> a, std::shared_ptr<ASTNode> b) { return ASTNode::binary(a, "/", b); }

std::shared_ptr<ASTNode> gt(std::shared_ptr<ASTNode> a, std::shared_ptr<ASTNode> b) { return ASTNode::binary(a, ">", b); }
std::shared_ptr<ASTNode> ge(std::shared_ptr<ASTNode> a, std::shared_ptr<ASTNode> b) { return ASTNode::binary(a, ">=", b); }
std::shared_ptr<ASTNode> lt(std::shared_ptr<ASTNode> a, std::shared_ptr<ASTNode> b) { return ASTNode::binary(a, "<", b); }
std::shared_ptr<ASTNode> le(std::shared_ptr<ASTNode> a, std::shared_ptr<ASTNode> b) { return ASTNode::binary(a, "<=", b); }
std::shared_ptr<ASTNode> eq(std::shared_ptr<ASTNode> a, std::shared_ptr<ASTNode> b) { return ASTNode::binary(a, "==", b); }
std::shared_ptr<ASTNode> ne(std::shared_ptr<ASTNode> a, std::shared_ptr<ASTNode> b) { return ASTNode::binary(a, "!=", b); }
std::shared_ptr<ASTNode> and_expr(std::shared_ptr<ASTNode> a, std::shared_ptr<ASTNode> b) { return ASTNode::binary(a, "&&", b); }
std::shared_ptr<ASTNode> or_expr(std::shared_ptr<ASTNode> a, std::shared_ptr<ASTNode> b) { return ASTNode::binary(a, "||", b); }
std::shared_ptr<ASTNode> not_expr(std::shared_ptr<ASTNode> a) { return ASTNode::unary("!", a); }

std::shared_ptr<ASTNode> sqrt_expr(std::shared_ptr<ASTNode> a) { return ASTNode::unary("sqrt", a); }
std::shared_ptr<ASTNode> exp_expr(std::shared_ptr<ASTNode> a) { return ASTNode::unary("exp", a); }
std::shared_ptr<ASTNode> log_expr(std::shared_ptr<ASTNode> a) { return ASTNode::unary("log", a); }
std::shared_ptr<ASTNode> abs_expr(std::shared_ptr<ASTNode> a) { return ASTNode::unary("abs", a); }

// =============================================================================
// AggSpec & KernelSpec
// =============================================================================

std::string AggSpec::to_string() const {
    std::string op_str = (op == AggOp::Sum) ? "sum" :
                         (op == AggOp::Min) ? "min" :
                         (op == AggOp::Max) ? "max" :
                         (op == AggOp::Count) ? "count" : "avg";
    return op_str + "(" + (expr ? expr->to_string() : "*") + ") as " + name;
}

std::string KernelSpec::fingerprint() const {
    std::ostringstream ss;
    ss << kernel_name << "|inputs:[";
    for (size_t i = 0; i < input_cols.size(); ++i) {
        if (i > 0) ss << ",";
        ss << input_cols[i];
    }
    ss << "]|filter:" << (filter_condition ? filter_condition->to_string() : "none");
    ss << "|projections:[";
    for (size_t i = 0; i < projections.size(); ++i) {
        if (i > 0) ss << ",";
        ss << projections[i].first << "=" << (projections[i].second ? projections[i].second->to_string() : "null");
    }
    ss << "]|aggregates:[";
    for (size_t i = 0; i < aggregates.size(); ++i) {
        if (i > 0) ss << ",";
        ss << aggregates[i].to_string();
    }
    ss << "]|target:" << static_cast<int>(target);
    ss << "|fast_math:" << (fast_math ? 1 : 0);
    ss << "|unroll:" << unroll_factor;
    return ss.str();
}

// =============================================================================
// Code Generation Engine
// =============================================================================

static std::unordered_map<std::string, std::string> s_compilation_cache;
static std::mutex s_cache_mutex;

void CodeGenEngine::clear_cache() {
    std::lock_guard<std::mutex> lock(s_cache_mutex);
    s_compilation_cache.clear();
}

size_t CodeGenEngine::cache_size() {
    std::lock_guard<std::mutex> lock(s_cache_mutex);
    return s_compilation_cache.size();
}

// Recursive emitter for C/MSL/CUDA expression
static std::string emit_expr(const std::shared_ptr<ASTNode>& node,
                             const std::unordered_map<std::string, std::string>& col_var_map,
                             ShaderTarget target) {
    if (node == nullptr) return "0.0f";

    switch (node->node_type) {
        case ASTNodeType::ColumnRef: {
            auto it = col_var_map.find(node->name);
            return (it != col_var_map.end()) ? it->second : node->name;
        }
        case ASTNodeType::Literal: {
            if (node->data_type == DataType::Bool) {
                return node->bool_val ? "true" : "false";
            } else if (node->data_type == DataType::Int32 || node->data_type == DataType::Int64) {
                return std::to_string(node->int_val);
            } else {
                std::ostringstream ss;
                ss << node->literal_val;
                if (ss.str().find('.') == std::string::npos && ss.str().find('e') == std::string::npos) {
                    ss << ".0f";
                } else {
                    ss << "f";
                }
                return ss.str();
            }
        }
        case ASTNodeType::BinaryOp: {
            std::string l = emit_expr(node->children[0], col_var_map, target);
            std::string r = emit_expr(node->children[1], col_var_map, target);
            if (node->op == "min" || node->op == "max") {
                if (target == ShaderTarget::MetalMSL) {
                    return "metal::" + node->op + "(" + l + ", " + r + ")";
                } else if (target == ShaderTarget::CUDAPTX) {
                    return "f" + node->op + "(" + l + ", " + r + ")";
                } else {
                    return "std::" + node->op + "(" + l + ", " + r + ")";
                }
            }
            if (node->op == "pow") {
                if (target == ShaderTarget::MetalMSL) {
                    return "metal::pow(" + l + ", " + r + ")";
                } else {
                    return "powf(" + l + ", " + r + ")";
                }
            }
            return "(" + l + " " + node->op + " " + r + ")";
        }
        case ASTNodeType::UnaryOp: {
            std::string child = emit_expr(node->children[0], col_var_map, target);
            if (node->op == "!") return "(!" + child + ")";
            if (node->op == "-") return "(-" + child + ")";
            if (target == ShaderTarget::MetalMSL) {
                return "metal::" + node->op + "(" + child + ")";
            } else if (target == ShaderTarget::CUDAPTX) {
                if (node->op == "abs") return "fabsf(" + child + ")";
                return node->op + "f(" + child + ")";
            } else {
                return "std::" + node->op + "(" + child + ")";
            }
        }
        case ASTNodeType::Select: {
            std::string cond = emit_expr(node->children[0], col_var_map, target);
            std::string t = emit_expr(node->children[1], col_var_map, target);
            std::string f = emit_expr(node->children[2], col_var_map, target);
            return "((" + cond + ") ? (" + t + ") : (" + f + "))";
        }
        case ASTNodeType::Cast: {
            std::string child = emit_expr(node->children[0], col_var_map, target);
            std::string tname = (node->data_type == DataType::Float32) ? "float" :
                                (node->data_type == DataType::Float64) ? "double" :
                                (node->data_type == DataType::Int32) ? "int" :
                                (node->data_type == DataType::Int64) ? "long long" :
                                (node->data_type == DataType::Bool) ? "bool" : "float";
            return "static_cast<" + tname + ">(" + child + ")";
        }
    }
    return "0.0f";
}

std::string CodeGenEngine::generate_metal_msl(const KernelSpec& spec) {
    std::ostringstream ss;
    ss << "// Generated by OpenKL Metal Shading Language JIT Engine v3.0\n";
    ss << "#include <metal_stdlib>\n";
    ss << "using namespace metal;\n\n";

    ss << "kernel void " << spec.kernel_name << "(\n";

    // Bind inputs
    std::unordered_map<std::string, std::string> col_var_map;
    size_t buf_idx = 0;
    for (size_t i = 0; i < spec.input_cols.size(); ++i) {
        ss << "    device const float* in_" << i << " [[buffer(" << buf_idx++ << ")]],\n";
        col_var_map[spec.input_cols[i]] = "c_" + spec.input_cols[i];
    }

    // Bind projections
    for (size_t j = 0; j < spec.projections.size(); ++j) {
        ss << "    device float* out_" << j << " [[buffer(" << buf_idx++ << ")]],\n";
    }

    // Grid dimension constant
    ss << "    constant uint& n [[buffer(" << buf_idx++ << ")]],\n";

    ss << "    uint gid [[thread_position_in_grid]])\n";
    ss << "{\n";
    ss << "    if (gid >= n) return;\n\n";

    // Load inputs
    for (size_t i = 0; i < spec.input_cols.size(); ++i) {
        ss << "    float " << col_var_map[spec.input_cols[i]] << " = in_" << i << "[gid];\n";
    }
    ss << "\n";

    // Filter condition check
    if (spec.filter_condition) {
        std::string cond = emit_expr(spec.filter_condition, col_var_map, ShaderTarget::MetalMSL);
        ss << "    bool pass_filter = " << cond << ";\n";
    }

    // Evaluate projections
    for (size_t j = 0; j < spec.projections.size(); ++j) {
        std::string expr = emit_expr(spec.projections[j].second, col_var_map, ShaderTarget::MetalMSL);
        if (spec.filter_condition && spec.branchless_predication) {
            ss << "    out_" << j << "[gid] = pass_filter ? static_cast<float>(" << expr << ") : 0.0f;\n";
        } else if (spec.filter_condition) {
            ss << "    if (!pass_filter) { out_" << j << "[gid] = 0.0f; return; }\n";
            ss << "    out_" << j << "[gid] = static_cast<float>(" << expr << ");\n";
        } else {
            ss << "    out_" << j << "[gid] = static_cast<float>(" << expr << ");\n";
        }
    }

    ss << "}\n";
    return ss.str();
}

std::string CodeGenEngine::generate_cuda_ptx(const KernelSpec& spec) {
    std::ostringstream ss;
    ss << "// Generated by OpenKL NVIDIA CUDA PTX/C++ JIT Engine v3.0\n";
    ss << "extern \"C\" __global__ void " << spec.kernel_name << "(\n";

    std::unordered_map<std::string, std::string> col_var_map;
    for (size_t i = 0; i < spec.input_cols.size(); ++i) {
        ss << "    const float* __restrict__ in_" << i << ",\n";
        col_var_map[spec.input_cols[i]] = "c_" + spec.input_cols[i];
    }
    for (size_t j = 0; j < spec.projections.size(); ++j) {
        ss << "    float* __restrict__ out_" << j << ",\n";
    }
    if (!spec.aggregates.empty()) {
        ss << "    float* __restrict__ agg_buf,\n";
    }
    ss << "    unsigned int n)\n";
    ss << "{\n";
    ss << "    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;\n";
    ss << "    if (gid >= n) return;\n\n";

    for (size_t i = 0; i < spec.input_cols.size(); ++i) {
        ss << "    float " << col_var_map[spec.input_cols[i]] << " = in_" << i << "[gid];\n";
    }
    ss << "\n";

    if (spec.filter_condition) {
        std::string cond = emit_expr(spec.filter_condition, col_var_map, ShaderTarget::CUDAPTX);
        ss << "    if (!(" << cond << ")) return;\n\n";
    }

    for (size_t j = 0; j < spec.projections.size(); ++j) {
        std::string expr = emit_expr(spec.projections[j].second, col_var_map, ShaderTarget::CUDAPTX);
        ss << "    out_" << j << "[gid] = static_cast<float>(" << expr << ");\n";
    }

    ss << "}\n";
    return ss.str();
}

std::string CodeGenEngine::generate_cpp_source(const KernelSpec& spec) {
    std::ostringstream ss;
    ss << "// Generated by OpenKL C++ JIT Loop Engine v3.0\n";
    ss << "#pragma omp parallel for simd\n";
    ss << "for (size_t gid = 0; gid < n; ++gid) {\n";

    std::unordered_map<std::string, std::string> col_var_map;
    for (size_t i = 0; i < spec.input_cols.size(); ++i) {
        ss << "    double " << spec.input_cols[i] << " = in_" << i << "[gid];\n";
        col_var_map[spec.input_cols[i]] = spec.input_cols[i];
    }

    if (spec.filter_condition) {
        std::string cond = emit_expr(spec.filter_condition, col_var_map, ShaderTarget::CPPCStyle);
        ss << "    if (!(" << cond << ")) continue;\n";
    }

    for (size_t j = 0; j < spec.projections.size(); ++j) {
        std::string expr = emit_expr(spec.projections[j].second, col_var_map, ShaderTarget::CPPCStyle);
        ss << "    out_" << j << "[gid] = " << expr << ";\n";
    }

    ss << "}\n";
    return ss.str();
}

std::string CodeGenEngine::generate_source(const KernelSpec& spec, ShaderTarget target) {
    if (target == ShaderTarget::MetalMSL) {
        return generate_metal_msl(spec);
    } else if (target == ShaderTarget::CUDAPTX) {
        return generate_cuda_ptx(spec);
    } else {
        return generate_cpp_source(spec);
    }
}

// Helper to extract double value at row index
static inline double read_col_scalar(const Column& col, size_t row_idx) {
    const uint8_t* raw = reinterpret_cast<const uint8_t*>(col.buffer()->data());
    switch (col.type()) {
        case DataType::Float32: return static_cast<double>(reinterpret_cast<const float*>(raw)[row_idx]);
        case DataType::Float64: return reinterpret_cast<const double*>(raw)[row_idx];
        case DataType::Int32:   return static_cast<double>(reinterpret_cast<const int32_t*>(raw)[row_idx]);
        case DataType::Int64:   return static_cast<double>(reinterpret_cast<const int64_t*>(raw)[row_idx]);
        case DataType::UInt8:   return static_cast<double>(reinterpret_cast<const uint8_t*>(raw)[row_idx]);
        case DataType::Bool:    return (reinterpret_cast<const uint8_t*>(raw)[row_idx] != 0) ? 1.0 : 0.0;
        default: return 0.0;
    }
}

KernelExecutionResult CodeGenEngine::execute(const KernelSpec& spec, const Table& table) {
    auto t_start = std::chrono::high_resolution_clock::now();
    KernelExecutionResult result;
    result.rows_processed = table.num_rows();
    size_t n = table.num_rows();

    if (n == 0) {
        result.projected_table = std::make_shared<Table>();
        for (const auto& p : spec.projections) {
            result.projected_table->add_column(
                std::make_shared<Column>(DataType::Float32, 0, Buffer::create(0, DeviceType::CPU), nullptr, p.first));
        }
        return result;
    }

    // Determine target
    ShaderTarget target = spec.target;
    if (target == ShaderTarget::Auto) {
#ifdef OPENKL_ENABLE_METAL
        if (metal::is_available()) {
            target = ShaderTarget::MetalMSL;
        } else {
            target = ShaderTarget::CPPCStyle;
        }
#else
        target = ShaderTarget::CPPCStyle;
#endif
    }
    result.resolved_target = target;

    // Check compilation cache
    std::string fp = spec.fingerprint();
    {
        std::lock_guard<std::mutex> lock(s_cache_mutex);
        auto it = s_compilation_cache.find(fp);
        if (it != s_compilation_cache.end()) {
            result.cache_hit = true;
            result.generated_source = it->second;
        } else {
            result.cache_hit = false;
            result.generated_source = generate_source(spec, target);
            s_compilation_cache[fp] = result.generated_source;
        }
    }

    auto t_compiled = std::chrono::high_resolution_clock::now();
    result.compile_time_ms = std::chrono::duration<double, std::milli>(t_compiled - t_start).count();

    // Prepare inputs
    std::vector<std::shared_ptr<Column>> input_cols;
    for (const auto& col_name : spec.input_cols) {
        auto col = table.get_column(col_name);
        if (!col) {
            throw std::runtime_error("CodeGenEngine: Column not found in table: " + col_name);
        }
        input_cols.push_back(col);
    }

    // Prepare output buffers
    std::vector<std::shared_ptr<Buffer>> out_bufs;
    for (size_t j = 0; j < spec.projections.size(); ++j) {
        out_bufs.push_back(Buffer::create(n * sizeof(float), DeviceType::CPU));
    }

    // If target is MetalMSL and Metal is available, run on Apple GPU
    bool ran_gpu = false;
#ifdef OPENKL_ENABLE_METAL
    if (target == ShaderTarget::MetalMSL && metal::is_available()) {
        std::vector<const void*> in_ptrs;
        std::vector<size_t> in_bytes;
        std::vector<std::vector<float>> f32_copies; // Convert if not float32

        for (const auto& col : input_cols) {
            if (col->type() == DataType::Float32) {
                in_ptrs.push_back(col->buffer()->data());
                in_bytes.push_back(n * sizeof(float));
            } else {
                std::vector<float> fcopy(n);
                for (size_t i = 0; i < n; ++i) {
                    fcopy[i] = static_cast<float>(read_col_scalar(*col, i));
                }
                f32_copies.push_back(std::move(fcopy));
                in_ptrs.push_back(f32_copies.back().data());
                in_bytes.push_back(n * sizeof(float));
            }
        }

        std::vector<void*> out_ptrs;
        std::vector<size_t> out_bytes;
        for (auto& b : out_bufs) {
            out_ptrs.push_back(b->data());
            out_bytes.push_back(n * sizeof(float));
        }

        ran_gpu = metal::compile_and_run_fused_msl(
            result.generated_source,
            spec.kernel_name,
            in_ptrs,
            in_bytes,
            out_ptrs,
            out_bytes,
            n,
            nullptr,
            0
        );
    }
#endif

    // If GPU didn't run or wasn't targeted, execute fast vectorized CPU pass
    if (!ran_gpu) {
        // Initialize aggregate accumulators
        std::vector<double> agg_accum(spec.aggregates.size());
        std::vector<size_t> agg_counts(spec.aggregates.size(), 0);
        for (size_t a = 0; a < spec.aggregates.size(); ++a) {
            if (spec.aggregates[a].op == AggOp::Min) agg_accum[a] = std::numeric_limits<double>::infinity();
            else if (spec.aggregates[a].op == AggOp::Max) agg_accum[a] = -std::numeric_limits<double>::infinity();
            else agg_accum[a] = 0.0;
        }

        size_t pass_count = 0;
        std::unordered_map<std::string, double> row_vals;
        row_vals.reserve(spec.input_cols.size());

        for (size_t i = 0; i < n; ++i) {
            row_vals.clear();
            for (size_t c = 0; c < input_cols.size(); ++c) {
                row_vals[spec.input_cols[c]] = read_col_scalar(*input_cols[c], i);
            }

            // Check filter
            if (spec.filter_condition) {
                double cond_val = spec.filter_condition->eval_scalar(row_vals);
                if (cond_val == 0.0) {
                    if (spec.branchless_predication) {
                        for (size_t j = 0; j < spec.projections.size(); ++j) {
                            reinterpret_cast<float*>(out_bufs[j]->data())[i] = 0.0f;
                        }
                    }
                    continue;
                }
            }

            pass_count++;

            // Projections
            for (size_t j = 0; j < spec.projections.size(); ++j) {
                double val = spec.projections[j].second->eval_scalar(row_vals);
                reinterpret_cast<float*>(out_bufs[j]->data())[i] = static_cast<float>(val);
                row_vals[spec.projections[j].first] = val;
            }

            // Aggregations
            for (size_t a = 0; a < spec.aggregates.size(); ++a) {
                double val = spec.aggregates[a].expr ? spec.aggregates[a].expr->eval_scalar(row_vals) : 1.0;
                switch (spec.aggregates[a].op) {
                    case AggOp::Sum:
                        agg_accum[a] += val;
                        break;
                    case AggOp::Min:
                        agg_accum[a] = std::min(agg_accum[a], val);
                        break;
                    case AggOp::Max:
                        agg_accum[a] = std::max(agg_accum[a], val);
                        break;
                    case AggOp::Count:
                        agg_accum[a] += 1.0;
                        break;
                    case AggOp::Avg:
                        agg_accum[a] += val;
                        agg_counts[a]++;
                        break;
                }
            }
        }

        result.rows_passed_filter = pass_count;
        for (size_t a = 0; a < spec.aggregates.size(); ++a) {
            if (spec.aggregates[a].op == AggOp::Avg) {
                result.aggregates[spec.aggregates[a].name] = (agg_counts[a] > 0) ? (agg_accum[a] / agg_counts[a]) : 0.0;
            } else {
                result.aggregates[spec.aggregates[a].name] = agg_accum[a];
            }
        }
    } else {
        result.rows_passed_filter = n; // Metal predicated run computed all elements
        // Compute aggregates if requested
        if (!spec.aggregates.empty()) {
            std::unordered_map<std::string, double> row_vals;
            for (size_t a = 0; a < spec.aggregates.size(); ++a) {
                double sum = 0.0;
                double mn = std::numeric_limits<double>::infinity();
                double mx = -std::numeric_limits<double>::infinity();
                size_t cnt = 0;

                for (size_t i = 0; i < n; ++i) {
                    row_vals.clear();
                    for (size_t c = 0; c < input_cols.size(); ++c) {
                        row_vals[spec.input_cols[c]] = read_col_scalar(*input_cols[c], i);
                    }
                    if (spec.filter_condition && spec.filter_condition->eval_scalar(row_vals) == 0.0) {
                        continue;
                    }
                    for (size_t j = 0; j < spec.projections.size(); ++j) {
                        row_vals[spec.projections[j].first] = reinterpret_cast<const float*>(out_bufs[j]->data())[i];
                    }
                    double val = spec.aggregates[a].expr ? spec.aggregates[a].expr->eval_scalar(row_vals) : 1.0;
                    sum += val;
                    mn = std::min(mn, val);
                    mx = std::max(mx, val);
                    cnt++;
                }

                if (spec.aggregates[a].op == AggOp::Sum) result.aggregates[spec.aggregates[a].name] = sum;
                else if (spec.aggregates[a].op == AggOp::Min) result.aggregates[spec.aggregates[a].name] = mn;
                else if (spec.aggregates[a].op == AggOp::Max) result.aggregates[spec.aggregates[a].name] = mx;
                else if (spec.aggregates[a].op == AggOp::Count) result.aggregates[spec.aggregates[a].name] = static_cast<double>(cnt);
                else if (spec.aggregates[a].op == AggOp::Avg) result.aggregates[spec.aggregates[a].name] = (cnt > 0) ? (sum / cnt) : 0.0;
            }
        }
    }

    // Build output Table
    result.projected_table = std::make_shared<Table>();
    for (size_t j = 0; j < spec.projections.size(); ++j) {
        result.projected_table->add_column(
            std::make_shared<Column>(DataType::Float32, n, std::move(out_bufs[j]), nullptr, spec.projections[j].first));
    }

    auto t_end = std::chrono::high_resolution_clock::now();
    result.exec_time_ms = std::chrono::duration<double, std::milli>(t_end - t_compiled).count();

    return result;
}

} // namespace codegen
} // namespace openkl
