#pragma once

#include "openkl/core/types.hpp"
#include "openkl/core/column.hpp"
#include "openkl/core/table.hpp"

#include <cstdint>
#include <string>
#include <vector>
#include <memory>
#include <unordered_map>
#include <algorithm>

namespace openkl {
namespace optimizer {

/**
 * Phase 284: Bit-Sliced Index (BSI) for integer columns.
 * Slices columnar integers into B bit-vectors for SIMD bitwise range evaluation and fast popcount sum.
 */
class BitSlicedIndex {
public:
    explicit BitSlicedIndex(uint8_t bit_width = 32);
    ~BitSlicedIndex() = default;

    // Construction
    void build(const Column& col);
    void build_from_uint32(const uint32_t* data, size_t num_rows);

    // Bitwise Range Evaluations -> returns row mask vector (1 = match, 0 = no match)
    std::vector<uint8_t> evaluate_equal(uint32_t value) const;
    std::vector<uint8_t> evaluate_less_than(uint32_t value) const;
    std::vector<uint8_t> evaluate_less_equal(uint32_t value) const;
    std::vector<uint8_t> evaluate_greater_than(uint32_t value) const;
    std::vector<uint8_t> evaluate_greater_equal(uint32_t value) const;
    std::vector<uint8_t> evaluate_between(uint32_t low, uint32_t high) const;

    // Bit-Sliced Aggregation: sum directly from slice popcounts on masked rows
    uint64_t compute_sum(const std::vector<uint8_t>& mask) const;
    uint64_t compute_sum_all() const;

    // Properties
    size_t num_rows() const { return num_rows_; }
    uint8_t bit_width() const { return bit_width_; }
    size_t memory_bytes() const;

private:
    uint8_t bit_width_{32};
    size_t num_rows_{0};
    size_t num_words_{0}; // 64-bit words per slice: ceil(num_rows / 64)
    std::vector<std::vector<uint64_t>> slices_; // [bit_width][num_words]
};

/**
 * Workload Access Telemetry & Pattern Analyzer.
 */
struct QueryFilterPattern {
    std::string table_name;
    std::string column_name;
    std::string op;
    double selectivity{0.1};
    uint64_t frequency{1};
};

struct GroupByPattern {
    std::string table_name;
    std::string group_col;
    std::string agg_col;
    std::string agg_op; // "SUM", "COUNT", "AVG", "MIN", "MAX"
    uint64_t frequency{1};
};

class WorkloadAnalyzer {
public:
    WorkloadAnalyzer() = default;
    ~WorkloadAnalyzer() = default;

    void record_filter(const std::string& table, const std::string& col, const std::string& op, double sel);
    void record_group_by(const std::string& table, const std::string& group_col,
                         const std::string& agg_col, const std::string& agg_op);

    // Recommends columns that would benefit most from Bit-Sliced or Zonemap indices
    std::vector<std::string> recommend_indices(const std::string& table, uint64_t min_frequency = 5) const;

    // Recommends candidate materialized views based on frequent aggregations
    std::vector<GroupByPattern> recommend_materialized_views(const std::string& table, uint64_t min_frequency = 3) const;

    void clear();

private:
    std::vector<QueryFilterPattern> filter_history_;
    std::vector<GroupByPattern> groupby_history_;
};

/**
 * Phase 284: Incremental Materialized View.
 */
struct ViewDefinition {
    std::string view_name;
    std::string source_table;
    std::string group_by_col;
    std::string agg_col;
    std::string agg_op; // "SUM", "COUNT", "MIN", "MAX", "AVG"
};

class MaterializedView {
public:
    explicit MaterializedView(ViewDefinition def);
    ~MaterializedView() = default;

    // Initial build from complete base table
    void build_initial(const Table& base_table);

    // Incremental maintenance on newly inserted delta table
    void apply_delta(const Table& delta_table);

    // Current materialized data
    const std::shared_ptr<Table>& data() const { return view_table_; }
    const ViewDefinition& definition() const { return def_; }
    uint64_t num_rows() const;
    uint64_t total_delta_rows_applied() const { return delta_rows_applied_; }

private:
    ViewDefinition def_;
    std::shared_ptr<Table> view_table_;
    uint64_t delta_rows_applied_{0};

    // Internal aggregation map: key -> {sum, count, min, max}
    struct AggState {
        double sum{0.0};
        uint64_t count{0};
        double min{1e300};
        double max{-1e300};
    };
    std::unordered_map<std::string, AggState> agg_store_;

    void rebuild_table_from_store();
};

class MaterializedViewEngine {
public:
    MaterializedViewEngine() = default;
    ~MaterializedViewEngine() = default;

    void register_view(const ViewDefinition& def, const Table& base_table);
    void propagate_delta(const std::string& source_table, const Table& delta_table);

    std::shared_ptr<MaterializedView> get_view(const std::string& view_name) const;
    bool can_rewrite_query(const std::string& table, const std::string& group_col,
                           const std::string& agg_col, const std::string& agg_op,
                           std::string& out_view_name) const;

    const std::vector<std::string>& view_names() const { return registered_names_; }

private:
    std::unordered_map<std::string, std::shared_ptr<MaterializedView>> views_;
    std::vector<std::string> registered_names_;
};

} // namespace optimizer
} // namespace openkl
