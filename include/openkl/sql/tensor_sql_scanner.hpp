#pragma once

#include <string>
#include <vector>
#include <sstream>
#include <cstdint>
#include <regex>

namespace openkl {
namespace sql {

struct TensorSliceDim {
    int64_t start = 0;
    int64_t stop = -1; // -1 means to end
    int64_t step = 1;
    bool is_full = true; // ':'
    bool is_scalar = false;
};

struct TensorSliceSpec {
    std::string tensor_name;
    std::string alias;
    std::string original_expression; // e.g., "T[0:10, 2:5]"
    std::vector<TensorSliceDim> dims;
};

struct TensorQueryPlan {
    bool is_fast_path = false;
    std::string op_type; // "dot", "sum", "mean", "general_sql"
    std::string primary_tensor;
    std::string secondary_tensor;
    int64_t primary_col = -1;
    int64_t secondary_col = -1;
    int64_t row_start = 0;
    int64_t row_stop = -1;
    std::string rewritten_sql;
    std::vector<TensorSliceSpec> slices;
};

class TensorSqlScanner {
public:
    // Scans query for tensor slice tokens like "A[0:50, :]" or "tensor[:, 3]"
    static std::vector<TensorSliceSpec> scan_slices(const std::string& query);

    // Analyzes query to determine if it matches a fast-path SIMD reduction or dot-product
    static TensorQueryPlan analyze_query(const std::string& query);

    // Replaces tensor slice tokens with clean valid SQL table identifiers
    static std::string rewrite_query(const std::string& query, const std::vector<TensorSliceSpec>& slices);
};

} // namespace sql
} // namespace openkl
