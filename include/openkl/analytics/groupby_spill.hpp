#pragma once

#include "openkl/core/types.hpp"
#include "openkl/core/column.hpp"
#include "openkl/core/table.hpp"
#include <string>
#include <vector>
#include <memory>
#include <cstdint>

namespace openkl {
namespace groupby_spill {

struct SpillableGroupByOptions {
    size_t max_in_memory_keys = 10000;
    size_t num_radix_bits = 8; // 256 radix buckets
    std::string spill_dir = "";
    size_t memory_budget_bytes = 32 * 1024 * 1024; // 32MB default
    bool cleanup_temp = true;
};

struct AggregationSpec {
    std::string col_name;
    std::string agg_op; // "sum", "mean", "min", "max", "count"
    std::string out_name;
};

class SpillableGroupByEngine {
public:
    static std::shared_ptr<Table> aggregate(
        const Table& table,
        const std::vector<std::string>& group_keys,
        const std::vector<AggregationSpec>& aggregations,
        const SpillableGroupByOptions& options = {}
    );
};

} // namespace groupby_spill
} // namespace openkl
