#pragma once

#include <string>
#include <vector>
#include <memory>
#include <unordered_map>
#include "openkl/core/types.hpp"
#include "openkl/core/column.hpp"
#include "openkl/core/table.hpp"

namespace openkl {
namespace codegen {

enum class ShaderTarget {
    Auto,
    MetalMSL,
    CUDAPTX,
    CPPCStyle
};

enum class ASTNodeType {
    ColumnRef,
    Literal,
    BinaryOp,
    UnaryOp,
    Select,
    Cast
};

enum class AggOp {
    Sum,
    Min,
    Max,
    Count,
    Avg
};

struct ASTNode : public std::enable_shared_from_this<ASTNode> {
    ASTNodeType node_type;
    std::string name;             // Column name or identifier
    double literal_val = 0.0;     // Numeric literal value
    int64_t int_val = 0;          // Integer literal value
    bool bool_val = false;        // Boolean literal
    DataType data_type = DataType::Float32;
    std::string op;               // Operator (+, -, *, /, <, >, ==, sqrt, exp, etc.)
    std::vector<std::shared_ptr<ASTNode>> children;

    // Evaluator helper for CPU scalar interpretation
    double eval_scalar(const std::unordered_map<std::string, double>& row) const;

    // Serialize node to canonical string representation for hashing & debugging
    std::string to_string() const;

    // Factory methods
    static std::shared_ptr<ASTNode> col(const std::string& col_name, DataType dt = DataType::Float32);
    static std::shared_ptr<ASTNode> lit(double val, DataType dt = DataType::Float64);
    static std::shared_ptr<ASTNode> lit_int(int64_t val, DataType dt = DataType::Int64);
    static std::shared_ptr<ASTNode> lit_bool(bool val);
    static std::shared_ptr<ASTNode> binary(std::shared_ptr<ASTNode> left, const std::string& op, std::shared_ptr<ASTNode> right);
    static std::shared_ptr<ASTNode> unary(const std::string& op, std::shared_ptr<ASTNode> child);
    static std::shared_ptr<ASTNode> select(std::shared_ptr<ASTNode> cond, std::shared_ptr<ASTNode> if_true, std::shared_ptr<ASTNode> if_false);
    static std::shared_ptr<ASTNode> cast(std::shared_ptr<ASTNode> child, DataType target_type);
};

// Operator overloads for clean C++ AST generation
std::shared_ptr<ASTNode> operator+(std::shared_ptr<ASTNode> a, std::shared_ptr<ASTNode> b);
std::shared_ptr<ASTNode> operator-(std::shared_ptr<ASTNode> a, std::shared_ptr<ASTNode> b);
std::shared_ptr<ASTNode> operator*(std::shared_ptr<ASTNode> a, std::shared_ptr<ASTNode> b);
std::shared_ptr<ASTNode> operator/(std::shared_ptr<ASTNode> a, std::shared_ptr<ASTNode> b);

std::shared_ptr<ASTNode> gt(std::shared_ptr<ASTNode> a, std::shared_ptr<ASTNode> b);
std::shared_ptr<ASTNode> ge(std::shared_ptr<ASTNode> a, std::shared_ptr<ASTNode> b);
std::shared_ptr<ASTNode> lt(std::shared_ptr<ASTNode> a, std::shared_ptr<ASTNode> b);
std::shared_ptr<ASTNode> le(std::shared_ptr<ASTNode> a, std::shared_ptr<ASTNode> b);
std::shared_ptr<ASTNode> eq(std::shared_ptr<ASTNode> a, std::shared_ptr<ASTNode> b);
std::shared_ptr<ASTNode> ne(std::shared_ptr<ASTNode> a, std::shared_ptr<ASTNode> b);
std::shared_ptr<ASTNode> and_expr(std::shared_ptr<ASTNode> a, std::shared_ptr<ASTNode> b);
std::shared_ptr<ASTNode> or_expr(std::shared_ptr<ASTNode> a, std::shared_ptr<ASTNode> b);
std::shared_ptr<ASTNode> not_expr(std::shared_ptr<ASTNode> a);

std::shared_ptr<ASTNode> sqrt_expr(std::shared_ptr<ASTNode> a);
std::shared_ptr<ASTNode> exp_expr(std::shared_ptr<ASTNode> a);
std::shared_ptr<ASTNode> log_expr(std::shared_ptr<ASTNode> a);
std::shared_ptr<ASTNode> abs_expr(std::shared_ptr<ASTNode> a);

struct AggSpec {
    std::string name;
    AggOp op = AggOp::Sum;
    std::shared_ptr<ASTNode> expr;
    DataType result_type = DataType::Float64;

    std::string to_string() const;
};

struct KernelSpec {
    std::string kernel_name = "fused_pipeline_kernel";
    std::vector<std::string> input_cols;
    std::shared_ptr<ASTNode> filter_condition = nullptr;
    std::vector<std::pair<std::string, std::shared_ptr<ASTNode>>> projections;
    std::vector<AggSpec> aggregates;
    ShaderTarget target = ShaderTarget::Auto;
    bool fast_math = true;
    int unroll_factor = 1;
    bool branchless_predication = true;

    std::string fingerprint() const;
};

struct KernelExecutionResult {
    std::shared_ptr<Table> projected_table;
    std::unordered_map<std::string, double> aggregates;
    std::string generated_source;
    ShaderTarget resolved_target = ShaderTarget::CPPCStyle;
    double compile_time_ms = 0.0;
    double exec_time_ms = 0.0;
    bool cache_hit = false;
    size_t rows_processed = 0;
    size_t rows_passed_filter = 0;
};

class CodeGenEngine {
public:
    static std::string generate_source(const KernelSpec& spec, ShaderTarget target);
    static std::string generate_metal_msl(const KernelSpec& spec);
    static std::string generate_cuda_ptx(const KernelSpec& spec);
    static std::string generate_cpp_source(const KernelSpec& spec);

    static KernelExecutionResult execute(const KernelSpec& spec, const Table& table);

    static void clear_cache();
    static size_t cache_size();
};

} // namespace codegen
} // namespace openkl
