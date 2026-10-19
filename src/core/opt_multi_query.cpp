#include "openkl/optimizer/multi_query.hpp"
#include <algorithm>
#include <iomanip>

namespace openkl {
namespace optimizer {

std::string QueryExprNode::canonical_fingerprint() const {
    std::string fp = std::string(query_op_type_to_string(op)) + "{" + table_name + "|" + expression + "}";
    if (!children.empty()) {
        fp += "<";
        for (size_t i = 0; i < children.size(); ++i) {
            if (i > 0) fp += ",";
            fp += children[i] ? children[i]->canonical_fingerprint() : "null";
        }
        fp += ">";
    }
    return fp;
}

std::string QueryExprNode::explain(int depth) const {
    std::ostringstream oss;
    std::string indent(depth * 2, ' ');
    oss << indent << "+- " << query_op_type_to_string(op);
    if (!table_name.empty()) oss << " [" << table_name << "]";
    if (!expression.empty()) oss << " (" << expression << ")";
    oss << " #id=" << node_id << "\n";
    for (const auto& child : children) {
        if (child) oss << child->explain(depth + 1);
    }
    return oss.str();
}

void MultiQueryOptimizer::clear() {
    queries_.clear();
    node_id_gen_ = 0;
}

uint32_t MultiQueryOptimizer::add_query(const std::shared_ptr<QueryExprNode>& root) {
    uint32_t qid = static_cast<uint32_t>(queries_.size());
    queries_.push_back(root);
    return qid;
}

static size_t count_nodes(const std::shared_ptr<QueryExprNode>& node) {
    if (!node) return 0;
    size_t count = 1;
    for (const auto& child : node->children) {
        count += count_nodes(child);
    }
    return count;
}

std::shared_ptr<QueryExprNode> MultiQueryOptimizer::deduplicate_recursive(
    const std::shared_ptr<QueryExprNode>& node,
    std::unordered_map<std::string, std::shared_ptr<QueryExprNode>>& fingerprint_cache,
    size_t& shared_count) {
    if (!node) return nullptr;

    // Deduplicate children first
    std::vector<std::shared_ptr<QueryExprNode>> deduped_children;
    for (const auto& child : node->children) {
        deduped_children.push_back(deduplicate_recursive(child, fingerprint_cache, shared_count));
    }

    auto copy_node = std::make_shared<QueryExprNode>(*node);
    copy_node->children = deduped_children;
    std::string fp = copy_node->canonical_fingerprint();

    auto it = fingerprint_cache.find(fp);
    if (it != fingerprint_cache.end()) {
        shared_count++;
        return it->second;
    }

    fingerprint_cache[fp] = copy_node;
    return copy_node;
}

MergedPlanDAG MultiQueryOptimizer::optimize() {
    MergedPlanDAG result;
    size_t total_orig = 0;
    for (const auto& q : queries_) {
        total_orig += count_nodes(q);
    }
    result.total_original_nodes = total_orig;

    std::unordered_map<std::string, std::shared_ptr<QueryExprNode>> fp_cache;
    size_t shared_count = 0;

    for (const auto& q : queries_) {
        auto deduped_root = deduplicate_recursive(q, fp_cache, shared_count);
        result.root_nodes.push_back(deduped_root);
    }

    result.merged_nodes_count = fp_cache.size();
    result.shared_subexpressions_found = shared_count;

    if (total_orig > 0 && result.merged_nodes_count < total_orig) {
        result.estimated_bandwidth_savings_pct = (1.0 - (static_cast<double>(result.merged_nodes_count) / static_cast<double>(total_orig))) * 100.0;
    } else {
        result.estimated_bandwidth_savings_pct = 0.0;
    }

    return result;
}

// -----------------------------------------------------------------------------
// SharedScanPipeline Implementation
// -----------------------------------------------------------------------------

SharedScanPipeline::SharedScanPipeline(size_t chunk_size)
    : chunk_size_(std::max<size_t>(64, chunk_size)) {}

uint32_t SharedScanPipeline::add_consumer(const std::string& col_name, const std::string& op, double threshold) {
    uint32_t cid = static_cast<uint32_t>(consumers_.size());
    consumers_.push_back({cid, col_name, op, threshold, 0});
    return cid;
}

static double extract_val_double(const Column& col, size_t i) {
    switch (col.type()) {
        case DataType::Float64: {
            const double* p = col.data<double>();
            return p ? p[i] : 0.0;
        }
        case DataType::Float32: {
            const float* p = col.data<float>();
            return p ? static_cast<double>(p[i]) : 0.0;
        }
        case DataType::Int32: {
            const int32_t* p = col.data<int32_t>();
            return p ? static_cast<double>(p[i]) : 0.0;
        }
        case DataType::Int64: {
            const int64_t* p = col.data<int64_t>();
            return p ? static_cast<double>(p[i]) : 0.0;
        }
        default: return 0.0;
    }
}

void SharedScanPipeline::execute_scan(const Table& source_table) {
    size_t n = source_table.num_rows();
    if (n == 0 || consumers_.empty()) return;

    size_t row_width = 0;
    for (const auto& name : source_table.column_names()) {
        auto c = source_table.get_column(name);
        if (c) row_width += data_type_size(c->type());
    }
    physical_bytes_read_ = n * row_width;
    chunks_processed_ = 0;

    for (auto& consumer : consumers_) {
        consumer.matched_rows = 0;
    }

    for (size_t offset = 0; offset < n; offset += chunk_size_) {
        size_t current_chunk = std::min(chunk_size_, n - offset);
        chunks_processed_++;

        for (auto& consumer : consumers_) {
            auto col_ptr = source_table.get_column(consumer.col_name);
            if (!col_ptr) continue;
            double th = consumer.threshold;
            const std::string& op = consumer.op;

            for (size_t i = offset; i < offset + current_chunk; ++i) {
                double val = extract_val_double(*col_ptr, i);
                bool match = false;
                if (op == ">") match = (val > th);
                else if (op == ">=") match = (val >= th);
                else if (op == "<") match = (val < th);
                else if (op == "<=") match = (val <= th);
                else if (op == "==" || op == "=") match = (std::abs(val - th) < 1e-9);
                else if (op == "!=") match = (std::abs(val - th) >= 1e-9);

                if (match) {
                    consumer.matched_rows++;
                }
            }
        }
    }
}

} // namespace optimizer
} // namespace openkl
