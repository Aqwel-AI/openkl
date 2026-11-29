#pragma once

#include "openkl/core/table.hpp"
#include "openkl/core/column.hpp"
#include <string>
#include <vector>
#include <memory>
#include <unordered_map>
#include <cstdint>

namespace openkl {
namespace graph {

// ==============================================================================
// Compressed Sparse Row (CSR) Columnar Graph Representation
// ==============================================================================

class CSRGraph {
public:
    CSRGraph() = default;
    ~CSRGraph() = default;

    // Build CSR Graph from edge list columns
    static std::shared_ptr<CSRGraph> from_table(const Table& edge_table,
                                                const std::string& src_col,
                                                const std::string& dst_col,
                                                const std::string& weight_col = "",
                                                bool directed = true);

    size_t num_nodes() const { return num_nodes_; }
    size_t num_edges() const { return col_indices_.size(); }

    const std::vector<uint64_t>& row_offsets() const { return row_offsets_; }
    const std::vector<uint64_t>& col_indices() const { return col_indices_; }
    const std::vector<double>& weights() const { return weights_; }

    int64_t node_to_id(uint64_t internal_idx) const;
    int64_t id_to_node(int64_t external_id) const;

    // Graph Algorithms
    std::shared_ptr<Table> pagerank(double damping = 0.85, int max_iter = 50, double tol = 1e-5) const;
    std::shared_ptr<Table> bfs(int64_t source_node) const;
    std::shared_ptr<Table> connected_components() const;
    double shortest_path(int64_t source_node, int64_t target_node, std::vector<int64_t>& path_out) const;

private:
    size_t num_nodes_{0};
    bool directed_{true};
    std::vector<uint64_t> row_offsets_;
    std::vector<uint64_t> col_indices_;
    std::vector<double> weights_;

    // ID translation maps
    std::vector<int64_t> internal_to_external_;
    std::unordered_map<int64_t, uint64_t> external_to_internal_;
};

} // namespace graph
} // namespace openkl
