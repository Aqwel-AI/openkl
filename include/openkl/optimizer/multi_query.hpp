#pragma once

#include "openkl/core/types.hpp"
#include "openkl/core/table.hpp"
#include "openkl/core/column.hpp"

#include <cstdint>
#include <string>
#include <vector>
#include <memory>
#include <unordered_map>
#include <sstream>
#include <functional>

namespace openkl {
namespace optimizer {

enum class QueryOpType {
    Scan = 0,
    Filter,
    Project,
    Aggregate,
    Join
};

inline const char* query_op_type_to_string(QueryOpType type) {
    switch (type) {
        case QueryOpType::Scan: return "Scan";
        case QueryOpType::Filter: return "Filter";
        case QueryOpType::Project: return "Project";
        case QueryOpType::Aggregate: return "Aggregate";
        case QueryOpType::Join: return "Join";
        default: return "Unknown";
    }
}

/**
 * Logical Query Expression Node with canonical fingerprinting.
 */
struct QueryExprNode {
    uint32_t node_id{0};
    QueryOpType op{QueryOpType::Scan};
    std::string table_name;
    std::string expression; // Predicate or Projection or Aggregation specification
    std::vector<std::shared_ptr<QueryExprNode>> children;

    // Computed canonical fingerprint (deterministic string hash)
    std::string canonical_fingerprint() const;
    std::string explain(int depth = 0) const;
};

/**
 * Multi-Query Optimization (MQO) Result.
 */
struct MergedPlanDAG {
    std::vector<std::shared_ptr<QueryExprNode>> root_nodes;
    size_t total_original_nodes{0};
    size_t merged_nodes_count{0};
    size_t shared_subexpressions_found{0};
    double estimated_bandwidth_savings_pct{0.0};
};

class MultiQueryOptimizer {
public:
    MultiQueryOptimizer() = default;
    ~MultiQueryOptimizer() = default;

    // Register independent query plans
    uint32_t add_query(const std::shared_ptr<QueryExprNode>& root);

    // Merge shared subexpressions into a unified DAG
    MergedPlanDAG optimize();

    void clear();

    size_t num_queries() const { return queries_.size(); }

private:
    std::vector<std::shared_ptr<QueryExprNode>> queries_;
    uint32_t node_id_gen_{0};

    std::shared_ptr<QueryExprNode> deduplicate_recursive(
        const std::shared_ptr<QueryExprNode>& node,
        std::unordered_map<std::string, std::shared_ptr<QueryExprNode>>& fingerprint_cache,
        size_t& shared_count);
};

/**
 * Phase 285: Shared Memory Scan Pipeline.
 * Single producer thread streaming data chunks to K consumer queries with differing filters.
 */
struct ConsumerFilter {
    uint32_t consumer_id{0};
    std::string col_name;
    std::string op;
    double threshold{0.0};
    uint64_t matched_rows{0};
};

class SharedScanPipeline {
public:
    explicit SharedScanPipeline(size_t chunk_size = 1024);
    ~SharedScanPipeline() = default;

    // Register query consumer
    uint32_t add_consumer(const std::string& col_name, const std::string& op, double threshold);

    // Run unified scan over source table
    void execute_scan(const Table& source_table);

    // Consumer results
    const std::vector<ConsumerFilter>& consumers() const { return consumers_; }
    size_t total_chunks_processed() const { return chunks_processed_; }
    size_t total_physical_bytes_read() const { return physical_bytes_read_; }
    size_t total_logical_bytes_consumed() const { return physical_bytes_read_ * consumers_.size(); }
    double bandwidth_reduction_factor() const {
        return consumers_.empty() ? 1.0 : static_cast<double>(consumers_.size());
    }

private:
    size_t chunk_size_{1024};
    std::vector<ConsumerFilter> consumers_;
    size_t chunks_processed_{0};
    size_t physical_bytes_read_{0};
};

} // namespace optimizer
} // namespace openkl
