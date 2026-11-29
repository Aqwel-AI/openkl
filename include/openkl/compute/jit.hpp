#pragma once

#include <functional>
#include <string>
#include <vector>
#include <memory>
#include <unordered_map>
#include "openkl/core/types.hpp"
#include "openkl/core/column.hpp"
#include "openkl/core/table.hpp"

namespace openkl {
namespace jit {

/**
 * Apply a unary scalar function to each element of a Column using CPU execution.
 */
Column apply_udf(const Column& input,
                 const std::function<double(double)>& func,
                 DataType out_type = DataType::Float64);

/**
 * Apply a binary scalar function to corresponding elements of two Columns.
 */
Column apply_udf_binary(const Column& a,
                        const Column& b,
                        const std::function<double(double, double)>& func,
                        DataType out_type = DataType::Float64);

/**
 * Apply a row-wise function over selected columns of a Table.
 */
Column apply_row_udf(const Table& table,
                     const std::vector<std::string>& col_names,
                     const std::function<double(const std::vector<double>&)>& row_func,
                     DataType out_type = DataType::Float64);

/**
 * Apple Metal GPU JIT: Dynamic compilation of a unary Metal MSL expression string.
 * Example msl_expr: "x * 2.5f + 1.0f" or "sqrt(x) * exp(0.1f * x)"
 */
Column compile_and_eval_metal_unary(const Column& input,
                                    const std::string& msl_expr,
                                    DataType out_type = DataType::Float32);

/**
 * Apple Metal GPU JIT: Dynamic compilation of a binary Metal MSL expression string.
 * Example msl_expr: "a * 2.0f + b" or "pow(a, 2.0f) + pow(b, 2.0f)"
 */
Column compile_and_eval_metal_binary(const Column& a,
                                     const Column& b,
                                     const std::string& msl_expr,
                                     DataType out_type = DataType::Float32);

/**
 * Apple Metal GPU JIT: Dynamic compilation of a multi-column Metal MSL expression string.
 * Example col_names: ["x", "y", "z"], msl_expr: "x * y + sqrt(z)"
 */
Column compile_and_eval_metal_multi(const Table& table,
                                    const std::vector<std::string>& col_names,
                                    const std::string& msl_expr,
                                    DataType out_type = DataType::Float32);

} // namespace jit
} // namespace openkl
