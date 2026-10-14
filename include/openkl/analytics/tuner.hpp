#pragma once

#include "openkl/core/column.hpp"
#include "openkl/core/table.hpp"
#include <string>
#include <vector>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <chrono>
#include <utility>
#include <algorithm>

namespace openkl {
namespace tuner {

enum class IndexType {
    None = 0,
    Zonemap = 1,
    Bitmap = 2,
    BTree = 3,
    InvertedHash = 4
};

std::string index_type_to_string(IndexType type);
IndexType string_to_index_type(const std::string& str);

struct ColumnAccessStats {
    std::string table_name;
    std::string column_name;
    uint64_t scan_count{0};
    uint64_t filter_count{0};
    uint64_t sort_count{0};
    uint64_t join_count{0};
    double total_selectivity{0.0};
    double total_runtime_ms{0.0};

    double average_selectivity() const {
        return filter_count > 0 ? (total_selectivity / filter_count) : 1.0;
    }
};

struct IndexRecommendation {
    std::string column_name;
    IndexType recommended_index{IndexType::None};
    double estimated_benefit{0.0};
    double estimated_storage_kb{0.0};
    double net_utility{0.0};
    std::string rationale;
};

/**
 * QueryTelemetryCollector:
 * Non-blocking query event recorder capturing scan, filter, join, and order-by traces.
 */
class QueryTelemetryCollector {
public:
    static QueryTelemetryCollector& instance();

    void record_scan(const std::string& table, const std::string& col, size_t rows, double runtime_ms);
    void record_filter(const std::string& table, const std::string& col, const std::string& op, double selectivity, double runtime_ms);
    void record_sort(const std::string& table, const std::string& col, double runtime_ms);
    void record_join(const std::string& table, const std::string& col, const std::string& partner_table, const std::string& partner_col);

    ColumnAccessStats get_stats(const std::string& table, const std::string& col) const;
    std::vector<ColumnAccessStats> all_stats() const;
    void reset();

private:
    QueryTelemetryCollector() = default;
    mutable std::unordered_map<std::string, ColumnAccessStats> stats_map_;
};

/**
 * ZonemapBlock:
 * Min/max/null bounds metadata for a chunk of rows (e.g. 1024 rows).
 */
struct ZonemapBlock {
    size_t start_row{0};
    size_t end_row{0};
    double min_val{0.0};
    double max_val{0.0};
    bool has_nulls{false};

    bool can_prune(const std::string& op, double val) const {
        if (op == "==" || op == "=") {
            return (val < min_val || val > max_val);
        } else if (op == ">") {
            return (max_val <= val);
        } else if (op == ">=") {
            return (max_val < val);
        } else if (op == "<") {
            return (min_val >= val);
        } else if (op == "<=") {
            return (min_val > val);
        }
        return false;
    }
};

/**
 * Secondary Index Base Interface
 */
class BaseSecondaryIndex {
public:
    virtual ~BaseSecondaryIndex() = default;
    virtual IndexType type() const = 0;
    virtual const std::string& column_name() const = 0;
    virtual size_t size_bytes() const = 0;
    virtual std::vector<uint32_t> lookup(const std::string& op, double val) const = 0;
};

/**
 * Zonemap Index:
 * Block-level min/max pruning index.
 */
class ZonemapIndex : public BaseSecondaryIndex {
public:
    ZonemapIndex(const Column& col, size_t block_size = 1024);
    IndexType type() const override { return IndexType::Zonemap; }
    const std::string& column_name() const override { return col_name_; }
    size_t size_bytes() const override { return blocks_.size() * sizeof(ZonemapBlock); }

    std::vector<uint32_t> lookup(const std::string& op, double val) const override;
    size_t blocks_count() const { return blocks_.size(); }
    size_t pruned_blocks_count(const std::string& op, double val) const;

    const std::vector<ZonemapBlock>& blocks() const { return blocks_; }

private:
    std::string col_name_;
    size_t block_size_{1024};
    std::vector<ZonemapBlock> blocks_;
    std::shared_ptr<Column> col_ref_;
};

/**
 * Bitmap Index:
 * Vectorized bitset index for low/medium-cardinality discrete columns.
 */
class BitmapIndex : public BaseSecondaryIndex {
public:
    BitmapIndex(const Column& col);
    IndexType type() const override { return IndexType::Bitmap; }
    const std::string& column_name() const override { return col_name_; }
    size_t size_bytes() const override;

    std::vector<uint32_t> lookup(const std::string& op, double val) const override;
    size_t distinct_cardinality() const { return bitmaps_.size(); }

private:
    std::string col_name_;
    size_t num_rows_{0};
    std::unordered_map<int64_t, std::vector<uint64_t>> bitmaps_; // val -> bitset
};

/**
 * BTree / Sorted Index:
 * High-speed sorted key-row array with binary search for selective point/range queries.
 */
class BTreeIndex : public BaseSecondaryIndex {
public:
    BTreeIndex(const Column& col);
    IndexType type() const override { return IndexType::BTree; }
    const std::string& column_name() const override { return col_name_; }
    size_t size_bytes() const override { return sorted_entries_.size() * sizeof(std::pair<int64_t, uint32_t>); }

    std::vector<uint32_t> lookup(const std::string& op, double val) const override;

private:
    std::string col_name_;
    std::vector<std::pair<int64_t, uint32_t>> sorted_entries_; // (value, original_row_id)
};

/**
 * WorkloadAutoTuner:
 * Evaluates historical query access patterns, calculates benefit/cost utility metrics,
 * and recommends the optimal secondary indices and clustering/sort keys.
 */
class WorkloadAutoTuner {
public:
    WorkloadAutoTuner() = default;

    /**
     * Analyze access patterns for a table and return ranked index recommendations.
     */
    static std::vector<IndexRecommendation> recommend_indices(
        const Table& table,
        double min_utility_threshold = 1.0,
        const std::string& table_name = "default"
    );

    /**
     * Identify the primary clustering sort key that maximizes overall scan pruning benefit.
     */
    static std::string recommend_sort_key(
        const Table& table,
        const std::string& table_name = "default"
    );
};

/**
 * SelfDrivingTable:
 * Autonomous table manager that executes queries with automatic secondary index acceleration,
 * background index maintenance, and self-tuning physical re-clustering.
 */
class SelfDrivingTable {
public:
    SelfDrivingTable(std::shared_ptr<Table> table, std::string table_name = "default");
    ~SelfDrivingTable() = default;

    std::shared_ptr<Table> table() const { return table_; }
    const std::string& table_name() const { return table_name_; }

    void add_index(std::shared_ptr<BaseSecondaryIndex> idx);
    bool has_index(const std::string& col) const;
    std::shared_ptr<BaseSecondaryIndex> get_index(const std::string& col) const;
    void drop_index(const std::string& col);
    std::vector<std::string> indexed_columns() const;

    /**
     * Filter table using secondary index if available, falling back to sequential scan.
     * Automatically logs query access telemetry to the auto-tuner.
     */
    std::shared_ptr<Table> indexed_filter(const std::string& col, const std::string& op, double val);

    /**
     * Autonomous tuning pass: builds top-recommended indices and physically clusters table by sort key.
     */
    size_t auto_tune(double min_utility = 1.0);

private:
    std::shared_ptr<Table> table_;
    std::string table_name_;
    std::unordered_map<std::string, std::shared_ptr<BaseSecondaryIndex>> indices_;
};

} // namespace tuner
} // namespace openkl
