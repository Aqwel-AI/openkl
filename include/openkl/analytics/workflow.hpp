#pragma once

#include "openkl/core/column.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace openkl {
namespace workflow {

struct ColumnSummary {
    bool supported = false;
    bool numeric = false;
    int64_t count = 0;
    int64_t missing_count = 0;
    int64_t distinct_count = 0;
    int64_t nonfinite_count = 0;
    bool has_range = false;
    bool range_is_float = false;
    bool range_is_unsigned = false;
    double float_min = 0;
    double float_max = 0;
    int64_t int_min = 0;
    int64_t int_max = 0;
    uint64_t uint_min = 0;
    uint64_t uint_max = 0;
};

struct NumericParse {
    std::vector<double> values;
    std::vector<uint8_t> is_null;
    std::vector<int64_t> invalid_rows;
    std::vector<int64_t> deferred_rows;
    int64_t first_invalid_row = -1;
    std::string first_invalid_text;
};

ColumnSummary summarize_column(const Column& column);
NumericParse parse_numeric_text(const Column& column, char decimal, char thousands);

} // namespace workflow
} // namespace openkl
