#include "openkl/sql/tensor_sql_scanner.hpp"
#include <algorithm>
#include <cctype>

namespace openkl {
namespace sql {

static std::string trim(const std::string& str) {
    size_t start = str.find_first_not_of(" \t\n\r");
    if (start == std::string::npos) return "";
    size_t end = str.find_last_not_of(" \t\n\r");
    return str.substr(start, end - start + 1);
}

std::vector<TensorSliceSpec> TensorSqlScanner::scan_slices(const std::string& query) {
    std::vector<TensorSliceSpec> specs;
    // Match identifier followed by square brackets: Identifier [ ... ]
    std::regex slice_pattern(R"(([a-zA-Z_][a-zA-Z0-9_]*)\s*\[([^\]]+)\])");
    auto words_begin = std::sregex_iterator(query.begin(), query.end(), slice_pattern);
    auto words_end = std::sregex_iterator();

    size_t counter = 0;
    for (std::sregex_iterator i = words_begin; i != words_end; ++i) {
        std::smatch match = *i;
        TensorSliceSpec spec;
        spec.tensor_name = match[1].str();
        spec.original_expression = match[0].str();
        spec.alias = spec.tensor_name + "_slice_" + std::to_string(counter++);

        std::string dims_str = match[2].str();
        std::stringstream ss(dims_str);
        std::string dim_token;

        while (std::getline(ss, dim_token, ',')) {
            dim_token = trim(dim_token);
            TensorSliceDim d;
            if (dim_token == ":" || dim_token == "...") {
                d.is_full = true;
                d.start = 0;
                d.stop = -1;
            } else if (dim_token.find(':') != std::string::npos) {
                d.is_full = false;
                size_t colon_pos = dim_token.find(':');
                std::string st_str = trim(dim_token.substr(0, colon_pos));
                std::string sp_str = trim(dim_token.substr(colon_pos + 1));
                d.start = st_str.empty() ? 0 : std::stoll(st_str);
                d.stop = sp_str.empty() ? -1 : std::stoll(sp_str);
            } else {
                // Scalar index
                d.is_full = false;
                d.is_scalar = true;
                d.start = std::stoll(dim_token);
                d.stop = d.start + 1;
            }
            spec.dims.push_back(d);
        }
        specs.push_back(spec);
    }
    return specs;
}

std::string TensorSqlScanner::rewrite_query(
    const std::string& query,
    const std::vector<TensorSliceSpec>& slices
) {
    std::string rewritten = query;
    for (const auto& s : slices) {
        size_t pos = 0;
        while ((pos = rewritten.find(s.original_expression, pos)) != std::string::npos) {
            rewritten.replace(pos, s.original_expression.length(), s.alias);
            pos += s.alias.length();
        }
    }
    return rewritten;
}

TensorQueryPlan TensorSqlScanner::analyze_query(const std::string& query) {
    TensorQueryPlan plan;
    plan.slices = scan_slices(query);
    plan.rewritten_sql = rewrite_query(query, plan.slices);

    std::string upper_q = query;
    std::transform(upper_q.begin(), upper_q.end(), upper_q.begin(), ::toupper);

    // Check fast-path candidate: SELECT SUM(A.col_X * B.col_Y) FROM A, B or SELECT SUM(A * B)
    if (upper_q.find("SELECT") != std::string::npos &&
        upper_q.find("SUM(") != std::string::npos &&
        upper_q.find("*") != std::string::npos &&
        upper_q.find("GROUP BY") == std::string::npos &&
        upper_q.find("JOIN") == std::string::npos) {
        
        // Potential vectorized dot product
        plan.op_type = "dot";
        plan.is_fast_path = true;
        return plan;
    }

    // Check fast-path candidate: simple sum/mean reduction
    if (upper_q.find("SELECT") != std::string::npos &&
        upper_q.find("GROUP BY") == std::string::npos &&
        upper_q.find("WHERE") == std::string::npos) {
        if (upper_q.find("SUM(") != std::string::npos) {
            plan.op_type = "sum";
            plan.is_fast_path = true;
            return plan;
        } else if (upper_q.find("AVG(") != std::string::npos) {
            plan.op_type = "mean";
            plan.is_fast_path = true;
            return plan;
        }
    }

    plan.op_type = "general_sql";
    plan.is_fast_path = false;
    return plan;
}

} // namespace sql
} // namespace openkl
