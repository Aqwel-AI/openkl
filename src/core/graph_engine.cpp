#include "openkl/extensions/graph_engine.hpp"
#include <queue>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <iostream>

namespace openkl {
namespace graph {

static std::vector<int64_t> get_int64_values(const Column& col) {
    size_t n = col.size();
    std::vector<int64_t> res(n);
    if (col.type() == DataType::Int64) {
        const int64_t* p = col.data<int64_t>();
        std::copy(p, p + n, res.begin());
    } else if (col.type() == DataType::Int32) {
        const int32_t* p = col.data<int32_t>();
        for (size_t i = 0; i < n; ++i) res[i] = static_cast<int64_t>(p[i]);
    } else if (col.type() == DataType::Float64) {
        const double* p = col.data<double>();
        for (size_t i = 0; i < n; ++i) res[i] = static_cast<int64_t>(p[i]);
    } else {
        throw std::invalid_argument("Column '" + col.name() + "' must be integer or numeric ID");
    }
    return res;
}

std::shared_ptr<CSRGraph> CSRGraph::from_table(const Table& edge_table,
                                              const std::string& src_col,
                                              const std::string& dst_col,
                                              const std::string& weight_col,
                                              bool directed) {
    auto c_src = edge_table.get_column(src_col);
    auto c_dst = edge_table.get_column(dst_col);
    if (!c_src || !c_dst) {
        throw std::invalid_argument("Edge table must contain src and dst columns");
    }

    size_t num_edges_in = edge_table.num_rows();
    auto src_vals = get_int64_values(*c_src);
    auto dst_vals = get_int64_values(*c_dst);

    std::vector<double> weight_vals(num_edges_in, 1.0);
    if (!weight_col.empty() && edge_table.has_column(weight_col)) {
        auto c_w = edge_table.get_column(weight_col);
        if (c_w->type() == DataType::Float64) {
            const double* w_ptr = c_w->data<double>();
            std::copy(w_ptr, w_ptr + num_edges_in, weight_vals.begin());
        } else if (c_w->type() == DataType::Float32) {
            const float* w_ptr = c_w->data<float>();
            for (size_t i = 0; i < num_edges_in; ++i) weight_vals[i] = static_cast<double>(w_ptr[i]);
        }
    }

    auto g = std::make_shared<CSRGraph>();
    g->directed_ = directed;

    // Collect all unique node IDs
    for (size_t i = 0; i < num_edges_in; ++i) {
        int64_t u = src_vals[i];
        int64_t v = dst_vals[i];
        if (g->external_to_internal_.find(u) == g->external_to_internal_.end()) {
            g->external_to_internal_[u] = g->internal_to_external_.size();
            g->internal_to_external_.push_back(u);
        }
        if (g->external_to_internal_.find(v) == g->external_to_internal_.end()) {
            g->external_to_internal_[v] = g->internal_to_external_.size();
            g->internal_to_external_.push_back(v);
        }
    }

    size_t V = g->internal_to_external_.size();
    g->num_nodes_ = V;

    // Build adjacency list
    std::vector<std::vector<std::pair<uint64_t, double>>> adj(V);
    for (size_t i = 0; i < num_edges_in; ++i) {
        uint64_t u = g->external_to_internal_[src_vals[i]];
        uint64_t v = g->external_to_internal_[dst_vals[i]];
        double w = weight_vals[i];

        adj[u].push_back({v, w});
        if (!directed) {
            adj[v].push_back({u, w});
        }
    }

    // Convert adjacency to CSR
    g->row_offsets_.resize(V + 1, 0);
    for (size_t u = 0; u < V; ++u) {
        g->row_offsets_[u + 1] = g->row_offsets_[u] + adj[u].size();
        for (const auto& edge : adj[u]) {
            g->col_indices_.push_back(edge.first);
            g->weights_.push_back(edge.second);
        }
    }

    return g;
}

int64_t CSRGraph::node_to_id(uint64_t internal_idx) const {
    if (internal_idx < internal_to_external_.size()) {
        return internal_to_external_[internal_idx];
    }
    return -1;
}

int64_t CSRGraph::id_to_node(int64_t external_id) const {
    auto it = external_to_internal_.find(external_id);
    if (it != external_to_internal_.end()) {
        return static_cast<int64_t>(it->second);
    }
    return -1;
}

// ==============================================================================
// PageRank Algorithm
// ==============================================================================

std::shared_ptr<Table> CSRGraph::pagerank(double damping, int max_iter, double tol) const {
    size_t V = num_nodes_;
    if (V == 0) {
        return Table::create({});
    }

    std::vector<double> pr(V, 1.0 / V);
    std::vector<double> next_pr(V, 0.0);
    double base_score = (1.0 - damping) / V;

    for (int iter = 0; iter < max_iter; ++iter) {
        std::fill(next_pr.begin(), next_pr.end(), base_score);
        double dangling_sum = 0.0;

        for (size_t u = 0; u < V; ++u) {
            uint64_t start = row_offsets_[u];
            uint64_t end = row_offsets_[u + 1];
            size_t out_deg = end - start;

            if (out_deg == 0) {
                dangling_sum += pr[u];
            } else {
                double contrib = damping * pr[u] / out_deg;
                for (uint64_t e = start; e < end; ++e) {
                    uint64_t v = col_indices_[e];
                    next_pr[v] += contrib;
                }
            }
        }

        double dangling_contrib = (damping * dangling_sum) / V;
        double diff = 0.0;
        for (size_t v = 0; v < V; ++v) {
            next_pr[v] += dangling_contrib;
            diff += std::abs(next_pr[v] - pr[v]);
        }

        pr = next_pr;
        if (diff < tol) {
            break;
        }
    }

    auto node_col = Column::from_vector<int64_t>(internal_to_external_, DeviceType::CPU, "node_id");
    auto score_col = Column::from_vector<double>(pr, DeviceType::CPU, "pagerank");
    return Table::create({node_col, score_col});
}

// ==============================================================================
// Breadth-First Search (BFS)
// ==============================================================================

std::shared_ptr<Table> CSRGraph::bfs(int64_t source_id) const {
    int64_t src = id_to_node(source_id);
    if (src < 0) {
        throw std::invalid_argument("Source node ID not found in graph");
    }

    size_t V = num_nodes_;
    std::vector<int64_t> dist(V, -1);
    std::queue<uint64_t> q;

    dist[src] = 0;
    q.push(static_cast<uint64_t>(src));

    while (!q.empty()) {
        uint64_t u = q.front();
        q.pop();

        uint64_t start = row_offsets_[u];
        uint64_t end = row_offsets_[u + 1];
        for (uint64_t e = start; e < end; ++e) {
            uint64_t v = col_indices_[e];
            if (dist[v] == -1) {
                dist[v] = dist[u] + 1;
                q.push(v);
            }
        }
    }

    auto node_col = Column::from_vector<int64_t>(internal_to_external_, DeviceType::CPU, "node_id");
    auto dist_col = Column::from_vector<int64_t>(dist, DeviceType::CPU, "distance");
    return Table::create({node_col, dist_col});
}

// ==============================================================================
// Connected Components (Union-Find)
// ==============================================================================

struct DSU {
    std::vector<uint64_t> parent;
    DSU(size_t n) : parent(n) {
        for (size_t i = 0; i < n; ++i) parent[i] = i;
    }
    uint64_t find(uint64_t i) {
        if (parent[i] == i) return i;
        return parent[i] = find(parent[i]);
    }
    void unite(uint64_t i, uint64_t j) {
        uint64_t root_i = find(i);
        uint64_t root_j = find(j);
        if (root_i != root_j) {
            parent[root_i] = root_j;
        }
    }
};

std::shared_ptr<Table> CSRGraph::connected_components() const {
    size_t V = num_nodes_;
    DSU dsu(V);

    for (size_t u = 0; u < V; ++u) {
        uint64_t start = row_offsets_[u];
        uint64_t end = row_offsets_[u + 1];
        for (uint64_t e = start; e < end; ++e) {
            uint64_t v = col_indices_[e];
            dsu.unite(u, v);
        }
    }

    std::vector<int64_t> comp_ids(V);
    for (size_t u = 0; u < V; ++u) {
        uint64_t root = dsu.find(u);
        comp_ids[u] = internal_to_external_[root];
    }

    auto node_col = Column::from_vector<int64_t>(internal_to_external_, DeviceType::CPU, "node_id");
    auto comp_col = Column::from_vector<int64_t>(comp_ids, DeviceType::CPU, "component_id");
    return Table::create({node_col, comp_col});
}

// ==============================================================================
// Shortest Path (Dijkstra)
// ==============================================================================

double CSRGraph::shortest_path(int64_t source_id, int64_t target_id, std::vector<int64_t>& path_out) const {
    path_out.clear();
    int64_t src = id_to_node(source_id);
    int64_t dst = id_to_node(target_id);

    if (src < 0 || dst < 0) {
        return -1.0; // Node not found
    }
    if (src == dst) {
        path_out.push_back(source_id);
        return 0.0;
    }

    size_t V = num_nodes_;
    std::vector<double> dist(V, std::numeric_limits<double>::infinity());
    std::vector<int64_t> prev(V, -1);

    using Pair = std::pair<double, uint64_t>; // (distance, node)
    std::priority_queue<Pair, std::vector<Pair>, std::greater<Pair>> pq;

    dist[src] = 0.0;
    pq.push({0.0, static_cast<uint64_t>(src)});

    while (!pq.empty()) {
        auto [d, u] = pq.top();
        pq.pop();

        if (d > dist[u]) continue;
        if (u == static_cast<uint64_t>(dst)) break;

        uint64_t start = row_offsets_[u];
        uint64_t end = row_offsets_[u + 1];
        for (uint64_t e = start; e < end; ++e) {
            uint64_t v = col_indices_[e];
            double weight = weights_[e];
            if (dist[u] + weight < dist[v]) {
                dist[v] = dist[u] + weight;
                prev[v] = u;
                pq.push({dist[v], v});
            }
        }
    }

    if (dist[dst] == std::numeric_limits<double>::infinity()) {
        return -1.0; // Unreachable
    }

    // Reconstruct path
    std::vector<int64_t> rev_path;
    int64_t curr = dst;
    while (curr != -1) {
        rev_path.push_back(internal_to_external_[curr]);
        curr = prev[curr];
    }
    std::reverse(rev_path.begin(), rev_path.end());
    path_out = rev_path;

    return dist[dst];
}

} // namespace graph
} // namespace openkl
