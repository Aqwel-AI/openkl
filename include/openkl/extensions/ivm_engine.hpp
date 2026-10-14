#pragma once

#include "openkl/core/table.hpp"
#include "openkl/core/column.hpp"
#include "openkl/core/types.hpp"
#include <string>
#include <vector>
#include <memory>
#include <unordered_map>
#include <set>
#include <chrono>
#include <mutex>
#include <algorithm>
#include <sstream>

namespace openkl {
namespace ivm {

// ==============================================================================
// Delta Representation
// ==============================================================================
enum class DeltaKind {
    Insert,
    Delete,
    Update
};

inline std::string delta_kind_to_string(DeltaKind kind) {
    switch (kind) {
        case DeltaKind::Insert: return "INSERT";
        case DeltaKind::Delete: return "DELETE";
        case DeltaKind::Update: return "UPDATE";
    }
    return "UNKNOWN";
}

// ==============================================================================
// Aggregation Specification for Materialized Views
// ==============================================================================
enum class AggOp {
    Count,
    Sum,
    Avg,
    Min,
    Max
};

inline AggOp parse_agg_op(const std::string& op_str) {
    std::string s = op_str;
    std::transform(s.begin(), s.end(), s.begin(), ::tolower);
    if (s == "count") return AggOp::Count;
    if (s == "sum") return AggOp::Sum;
    if (s == "avg" || s == "mean") return AggOp::Avg;
    if (s == "min") return AggOp::Min;
    if (s == "max") return AggOp::Max;
    throw std::invalid_argument("Unknown aggregation operation: " + op_str);
}

inline std::string agg_op_to_string(AggOp op) {
    switch (op) {
        case AggOp::Count: return "count";
        case AggOp::Sum: return "sum";
        case AggOp::Avg: return "avg";
        case AggOp::Min: return "min";
        case AggOp::Max: return "max";
    }
    return "unknown";
}

struct AggSpec {
    AggOp op = AggOp::Count;
    std::string input_col;   // Empty for count(*)
    std::string output_col;  // Column name in materialized view
};

// ==============================================================================
// Materialized View Specification
// ==============================================================================
struct MaterializedViewSpec {
    std::string view_name;
    std::string base_table;
    std::vector<std::string> group_by_cols;
    std::vector<AggSpec> aggs;

    // Optional 2-way join maintenance:
    // Base table joins with join_table on base_join_key = join_key
    std::string join_table = "";
    std::string base_join_key = "";
    std::string join_key = "";
    std::vector<std::string> join_select_cols = {};
};

// ==============================================================================
// IVM Internal Performance & Refresh Telemetry
// ==============================================================================
struct IVMStats {
    uint64_t total_deltas_applied = 0;
    uint64_t total_rows_processed = 0;
    double last_refresh_duration_us = 0.0;
    double total_refresh_duration_us = 0.0;
    uint64_t full_recomputes_avoided = 0;
    double speedup_vs_full_recompute = 1.0;
};

// Internal per-group aggregation state
struct SingleAggState {
    int64_t count = 0;
    double sum = 0.0;
    std::multiset<double> values; // Exact tracking for min/max across deletes
};

struct GroupState {
    std::vector<std::string> key_values;
    std::vector<SingleAggState> agg_states;
};

// Internal storage for row data in Join views
struct JoinRowData {
    std::unordered_map<std::string, std::string> str_fields;
    std::unordered_map<std::string, double> num_fields;
};

// ==============================================================================
// Materialized View
// ==============================================================================
class MaterializedView {
public:
    explicit MaterializedView(MaterializedViewSpec spec);
    ~MaterializedView() = default;

    const MaterializedViewSpec& spec() const { return spec_; }
    const std::string& name() const { return spec_.view_name; }

    // Apply incremental delta batch to the view
    void apply_delta(const Table& delta_table, DeltaKind kind = DeltaKind::Insert);
    void apply_delta(const std::string& table_name, const Table& delta_table, DeltaKind kind = DeltaKind::Insert);

    // Apply an update as old row delete + new row insert
    void apply_update(const Table& old_batch, const Table& new_batch);
    void apply_update(const std::string& table_name, const Table& old_batch, const Table& new_batch);

    // Snapshot current state as an immutable OpenKL Table
    std::shared_ptr<Table> snapshot() const;

    // Dimension inspection
    size_t num_rows() const;
    bool empty() const;
    void clear();

    // Telemetry & metrics
    IVMStats get_stats() const;
    double last_refresh_latency_us() const;
    double avg_refresh_latency_us() const;

private:
    void apply_aggregation_delta_locked(const Table& delta, DeltaKind kind);
    void apply_join_delta_locked(const std::string& table_name, const Table& delta, DeltaKind kind);

    MaterializedViewSpec spec_;
    mutable std::mutex mutex_;

    // GroupBy Aggregation state: composite_key -> GroupState
    std::unordered_map<std::string, GroupState> groups_;

    // Join view state:
    // base_key -> list of base rows
    std::unordered_map<std::string, std::vector<JoinRowData>> base_rows_;
    // join_key -> list of dimension rows
    std::unordered_map<std::string, std::vector<JoinRowData>> join_rows_;
    // Materialized joined rows
    std::vector<JoinRowData> materialized_joined_rows_;

    // Performance telemetry
    IVMStats stats_;
};

// ==============================================================================
// Continuous View Engine (IVM Manager)
// ==============================================================================
class ContinuousViewEngine {
public:
    ContinuousViewEngine() = default;
    ~ContinuousViewEngine() = default;

    // View lifecycle
    std::shared_ptr<MaterializedView> create_view(const MaterializedViewSpec& spec);
    void register_view(std::shared_ptr<MaterializedView> view);
    std::shared_ptr<MaterializedView> get_view(const std::string& name) const;
    bool has_view(const std::string& name) const;
    void drop_view(const std::string& name);
    std::vector<std::string> list_views() const;
    void clear();

    // Propagate streaming deltas across all matching registered views
    void propagate_delta(const std::string& table_name, const Table& delta, DeltaKind kind = DeltaKind::Insert);
    void propagate_insert(const std::string& table_name, const Table& delta);
    void propagate_delete(const std::string& table_name, const Table& delta);
    void propagate_update(const std::string& table_name, const Table& old_batch, const Table& new_batch);

    // Global performance stats
    IVMStats get_aggregated_stats() const;

private:
    mutable std::mutex mutex_;
    std::unordered_map<std::string, std::shared_ptr<MaterializedView>> views_;
};

} // namespace ivm
} // namespace openkl
